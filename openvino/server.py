"""K13 AI server (port 11434): embeddings with OpenVINO on the Intel NPU, chat with llama.cpp on the Intel Arc GPU.

Embeddings (bge) are compiled by OpenVINO for the NPU, in this process. Chat runs in llama.cpp's llama-server
(Vulkan or SYCL build, GGUF models), started and supervised by this process (openvino/llama_chat.py). The API is
unchanged for the portal, the RSS sync and the brief script: Ollama-style /api/chat, /api/generate, /api/embed,
/api/embeddings, /api/count_tokens, /api/switch-model, /healthz, plus OpenAI /v1/embeddings.
"""
import os
import sys
import subprocess

# Keep PyTorch out of this process. transformers (used here only for the embedding tokenizer) imports torch whenever
# it is installed, and on Windows a failed `import torch` can never be retried in the same process ("torch can only
# be initialized once per process"). A None entry in sys.modules makes `import torch` raise ImportError and
# importlib.util.find_spec("torch") return None, so transformers treats torch as not installed (USE_TORCH=0 no
# longer works in transformers 5). The model export, the one step that needs torch, runs in a child process.
sys.modules["torch"] = None
import asyncio
import time
import json
import queue
import threading
import logging
from typing import List, Optional, Dict, Any, Union
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
import numpy as np
import openvino as ov
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("openvino-server")

import llama_chat  # noqa: E402  (after logging is configured)
import local_models  # noqa: E402
from llama_chat import LlamaServer, ThinkFilter  # noqa: E402

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------
MODELS_DIR = os.getenv("MODELS_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
CACHE_DIR = os.getenv("OV_CACHE_DIR", os.path.join(MODELS_DIR, ".cache"))
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

EMBED_DEVICE = os.getenv("EMBED_DEVICE", "NPU")
DEFAULT_LLM_REPO = (os.getenv("CHAT_MODEL") or "").strip() or llama_chat.DEFAULT_CHAT_MODEL
DEFAULT_EMBED_REPO = os.getenv("EMBED_MODEL") or os.getenv("DEFAULT_EMBED_REPO", "BAAI/bge-base-en-v1.5")
# A model switch that only fits on the CPU is treated as a failure (and rolled back) unless this is on.
SWITCH_ALLOW_CPU = os.getenv("SWITCH_ALLOW_CPU", "off").strip().lower() in ("on", "1", "true", "yes")
LLM_THINKING = llama_chat.LLAMA_THINKING
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "2048"))
# The prompt size is set only by the portal's Prompt Token Allowance slider; the server sends prompts as they are.
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or None
if HF_TOKEN:
    HF_TOKEN = HF_TOKEN.strip() or None

# The NPU embedding model is not thread-safe: one embedding at a time. llama-server queues chat requests itself
# (one slot), and llm_lock only serialises model switches and reloads against each other.
llm_lock = threading.Lock()
embed_lock = threading.Lock()


def process_rss_mb() -> Optional[float]:
    """Resident memory of this process in MB."""
    return llama_chat.rss_mb(os.getpid())


def child_rss_mb(pid: Optional[int]) -> Optional[float]:
    return llama_chat.rss_mb(pid)


def memory_report() -> Dict[str, Any]:
    """Where the memory is: this server, llama-server (RAM + GPU buffers), the system, and leftover llama-servers."""
    pid = llama.proc.pid if llama.alive() else None
    return {
        "ai_server_rss_mb": process_rss_mb(),
        "llama_rss_mb": llama_chat.rss_mb(pid),
        "llama_gpu_mb": llama_chat.gpu_mb(pid),
        "ai_server_gpu_npu_mb": llama_chat.gpu_mb(os.getpid()),
        "stray_llama_servers": llama_chat.stray_llama_pids(pid),
        **llama_chat.system_memory(),
    }


def release_memory():
    """Run the garbage collector, then hand freed heap pages back to the OS (glibc's malloc_trim on Linux; the
    Windows heap gives large blocks back by itself)."""
    import gc
    gc.collect()
    if os.name != "nt":
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


llama = LlamaServer()
embed_model = None
embed_tokenizer = None
active_models_metadata = {}
active_embed_device = "Unknown"
llm_init_error = None
embed_init_error = None
embed_fallback_reason = None
_embed_retry_at = 0.0
current_llm_repo = DEFAULT_LLM_REPO
current_embed_repo = DEFAULT_EMBED_REPO
model_switch_status: Dict[str, Any] = {"state": "idle", "model": DEFAULT_LLM_REPO, "error": None}
embed_switch_status: Dict[str, Any] = {"state": "idle", "model": DEFAULT_EMBED_REPO, "error": None}


def llm_ready() -> bool:
    return llama.alive() and model_switch_status["state"] != "loading"


def llm_max_context() -> Optional[int]:
    return llama.ctx if llama.alive() else None


# ------------------------------------------------------------------------------
# OpenVINO embeddings on the NPU
# ------------------------------------------------------------------------------
def check_inference_devices():
    """(chat device, embedding device). Chat always targets the GPU through llama.cpp; the embedding model targets
    the NPU when OpenVINO sees one."""
    try:
        devices = ov.Core().available_devices
        logger.info(f"OpenVINO detected available devices: {devices}")
        req_embed = os.getenv("EMBED_DEVICE", "NPU")
        embed_dev = next((d for d in devices if d == req_embed or d.startswith(req_embed)), req_embed)
        return "GPU", embed_dev
    except Exception as e:
        logger.error(f"Error checking OpenVINO devices: {e}")
        return "GPU", "NPU"


_EXPORT_CODE = (
    "import sys\n"
    "from optimum.intel.openvino import OVModelForFeatureExtraction\n"
    "repo, out = sys.argv[1], sys.argv[2]\n"
    "m = OVModelForFeatureExtraction.from_pretrained(repo, export=True, device='CPU')\n"
    "m.save_pretrained(out)\n"
)


def export_embed_ir(repo: str, out_dir: str) -> None:
    """Export a Hugging Face embedding model to OpenVINO IR in a separate Python process.

    The export needs PyTorch. Done inside the server, a failed `import torch` (on Windows typically a DLL error such
    as WinError 1114/126) poisons the process: every later attempt only says "torch can only be initialized once per
    process" and the real error is lost. In a child process the server never loads torch (~300 MB saved), a failure
    shows its real cause, and a retry starts clean. HF_TOKEN reaches the child through the environment."""
    os.makedirs(out_dir, exist_ok=True)
    r = subprocess.run([sys.executable, "-c", _EXPORT_CODE, repo, out_dir], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=3600,
                       creationflags=0x08000000 if os.name == "nt" else 0)
    if r.returncode != 0 or not os.path.exists(os.path.join(out_dir, "openvino_model.xml")):
        lines = [l for l in (r.stderr or r.stdout or "").strip().splitlines() if l.strip()]
        tail = " | ".join(lines[-3:]) or f"exit code {r.returncode}"
        hint = ""
        if os.name == "nt" and any(x in tail for x in ("WinError", "DLL", ".dll", "c10")):
            hint = (" -> PyTorch could not load its DLLs. Install the Microsoft Visual C++ Redistributable "
                    "(scripts\\install.cmd does it, or: winget install Microsoft.VCRedist.2015+.x64), then restart.")
        raise RuntimeError(f"export subprocess failed: {tail}{hint}")


def load_embed_model(device: str = "NPU", repo_id: str = None):
    global embed_model, embed_tokenizer, active_embed_device, embed_init_error, current_embed_repo, embed_fallback_reason
    import openvino as ov
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download

    target_repo = repo_id or DEFAULT_EMBED_REPO
    repo_name = target_repo.split("/")[-1].lower()
    embed_base_dir = os.path.join(MODELS_DIR, repo_name)
    model_path = os.path.join(embed_base_dir, "openvino_model.xml")

    # Embedding ALWAYS targets NPU — env var override is respected but the
    # argument 'device' passed by the caller is ignored in favour of the env.
    # This prevents a runtime race where check_inference_devices() might return
    # a different device if the NPU driver enumeration is slow at startup.
    target_embed_device = os.getenv("EMBED_DEVICE", "NPU")
    logger.info(f"Loading embedding model ({target_repo}) targeting {target_embed_device}...")

    # 1. Safely load tokenizer
    try:
        if os.path.exists(os.path.join(embed_base_dir, "tokenizer_config.json")):
            embed_tokenizer = AutoTokenizer.from_pretrained(embed_base_dir)
            logger.info(f"[✓] Embedding tokenizer loaded from local cache: {embed_base_dir}")
        else:
            embed_tokenizer = AutoTokenizer.from_pretrained(target_repo, token=HF_TOKEN)
            logger.info(f"[✓] Embedding tokenizer loaded from {target_repo}")
    except Exception as te:
        logger.warning(f"Could not load tokenizer from local cache: {te}. Retrying with remote repo...")
        try:
            embed_tokenizer = AutoTokenizer.from_pretrained(target_repo, token=HF_TOKEN)
        except Exception as te2:
            logger.error(f"Fatal error loading tokenizer: {te2}")
            embed_init_error = f"Tokenizer failed: {te2}"

    # 2. Ensure base OpenVINO IR exists on disk (export via optimum-intel if needed)
    if not os.path.exists(model_path):
        logger.info(f"Exporting embedding model ({target_repo}) to OpenVINO IR...")
        try:
            export_embed_ir(target_repo, embed_base_dir)
            if embed_tokenizer:
                embed_tokenizer.save_pretrained(embed_base_dir)
            logger.info(f"[✓] Embedding IR saved to {embed_base_dir}")
        except Exception as ee:
            logger.error(f"Failed to export embedding model: {ee}")
            embed_init_error = f"Export failed: {ee}"
            return

    core = ov.Core()

    # 3. Always attempt NPU first with static shape (required by NPU driver).
    # The device is NOT taken from the caller argument to avoid accidental
    # CPU routing when the NPU driver is still initialising at startup.
    if target_embed_device == "NPU":
        try:
            logger.info("Reading model IR and applying static shape for Intel NPU...")
            model = core.read_model(model_path)

            shapes = {"input_ids": [1, 512], "attention_mask": [1, 512]}
            for inp in model.inputs:
                name = inp.get_any_name()
                if name not in shapes:
                    shapes[name] = [1, 512]
            model.reshape(shapes)
            logger.info(f"[✓] Model reshaped to static shape: {shapes}")

            npu_cache = os.path.join(CACHE_DIR, "npu")
            os.makedirs(npu_cache, exist_ok=True)
            core.set_property("NPU", {"CACHE_DIR": npu_cache})

            logger.info("Compiling model for device: NPU...")
            compiled_embed_model = core.compile_model(model, device_name="NPU")
            embed_model = compiled_embed_model
            active_embed_device = "NPU"
            embed_fallback_reason = None
            current_embed_repo = target_repo
            embed_init_error = None
            logger.info("[✓] Embedding model compiled and ready on Intel NPU.")
            return
        except Exception as ne:
            logger.error(f"Failed to compile embedding model on NPU: {ne}")
            embed_init_error = f"NPU compilation failed: {ne}"
            embed_fallback_reason = embed_init_error
            logger.warning("NPU unavailable — falling back to CPU for embeddings.")

    # 4. Fallback: CPU only (never GPU for embeddings — NPU is the target).
    logger.warning("Compiling embedding model on Intel CPU (OpenVINO accelerated fallback)...")
    try:
        model_cpu = core.read_model(model_path)
        cpu_cache = os.path.join(CACHE_DIR, "cpu")
        os.makedirs(cpu_cache, exist_ok=True)
        core.set_property("CPU", {"CACHE_DIR": cpu_cache})
        embed_model = core.compile_model(model_cpu, device_name="CPU")
        active_embed_device = "CPU"
        current_embed_repo = target_repo
        embed_init_error = None
        logger.info("[✓] Embedding model compiled and ready on Intel CPU fallback.")
        return
    except Exception as ce:
        logger.error(f"CPU fallback compilation failed: {ce}")
        embed_init_error = f"CPU fallback failed: {ce}"



# ------------------------------------------------------------------------------
# llama.cpp chat model
# ------------------------------------------------------------------------------
def load_chat_model(repo_id: str) -> None:
    """Download (if needed) and start llama-server with this model. Sets llm_init_error on failure."""
    global current_llm_repo, llm_init_error
    try:
        path = llama_chat.ensure_gguf(repo_id)
    except Exception as e:
        llm_init_error = f"Download error for {repo_id}: {e}"
        logger.error(f"[chat] {llm_init_error}")
        raise
    ctx = llama_chat.context_for(repo_id)
    try:
        llama.start(repo_id, path, ctx)
    except Exception as e:
        llm_init_error = str(e)
        logger.error(f"[chat] {llm_init_error}")
        raise
    current_llm_repo = repo_id
    llm_init_error = None


def _update_active_model_metadata():
    """Refresh active_models_metadata to reflect the current chat model."""
    for k in [k for k, v in active_models_metadata.items() if v.get("details", {}).get("format") == "gguf"]:
        del active_models_metadata[k]
    is_file = current_llm_repo.lower().endswith(".gguf") and os.path.isabs(current_llm_repo)
    short = os.path.basename(current_llm_repo)[:-5] if is_file else current_llm_repo.split("/")[-1]
    quant = (local_models._quant_from_name(current_llm_repo) or "?") if is_file else llama_chat._split_id(current_llm_repo)[1]
    entry = {"name": short, "model": short,
             "details": {"family": "llama.cpp", "quantization_level": quant, "format": "gguf"}}
    for alias in (short, current_llm_repo):
        active_models_metadata[alias] = entry


def _set_embed_metadata():
    embed_short = current_embed_repo.split("/")[-1]
    entry = {"name": embed_short, "model": embed_short,
             "details": {"family": "bert", "parameter_size": "base" if "base" in embed_short.lower() else "small",
                         "format": "openvino"}}
    for alias in [embed_short, "nomic-embed-text", "bge-small-en-v1.5", "bge-base-en-v1.5", current_embed_repo]:
        active_models_metadata[alias] = entry


def _watchdog():
    """Restart llama-server if it dies outside a switch or reload (e.g. killed for using too much memory)."""
    global llm_init_error
    while True:
        time.sleep(10)
        p = llama.proc
        if p is None or p.poll() is None or model_switch_status["state"] == "loading":
            continue
        if not llm_lock.acquire(blocking=False):
            continue
        try:
            if llama.proc is p and p.poll() is not None:
                why = f"llama-server stopped unexpectedly (exit code {llama_chat.explain_exit(p.returncode)}): {llama.last_error()}"
                logger.error(f"[watchdog] {why}. Restarting {current_llm_repo}...")
                model_switch_status.update(state="loading", model=current_llm_repo, error=None)
                try:
                    load_chat_model(current_llm_repo)
                    model_switch_status["state"] = "ready"
                except Exception as e:
                    llama.proc = None   # give up until the next switch / reload
                    model_switch_status.update(state="error", error=f"{why}. Restart failed: {e}")
        finally:
            llm_lock.release()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting the K13 AI server: OpenVINO embeddings (NPU) + llama.cpp chat (GPU)...")
    _, embed_dev = check_inference_devices()

    # 1. Embeddings first (a few seconds), so the RSS sync is unblocked right away
    try:
        await asyncio.to_thread(load_embed_model, embed_dev)
    except Exception as e:
        logger.error(f"Error loading embedding model: {e}")
    if active_embed_device != "NPU":
        logger.warning(f"⚠️  Embeddings running on [{active_embed_device}], not the NPU. Check the Intel NPU "
                       f"driver (Device Manager > Neural processors; scripts\\diagnose-gpu.cmd). Embed error: {embed_init_error}")
    _set_embed_metadata()

    # 2. Chat model in the background: the first start downloads the GGUF, and the API should answer meanwhile
    def _start_chat():
        model_switch_status.update(state="loading", model=DEFAULT_LLM_REPO, error=None)
        with llm_lock:
            try:
                load_chat_model(DEFAULT_LLM_REPO)
                model_switch_status["state"] = "ready"
            except Exception as e:
                model_switch_status.update(state="error", error=str(e))
            _update_active_model_metadata()
    threading.Thread(target=_start_chat, daemon=True).start()
    threading.Thread(target=_watchdog, daemon=True).start()
    yield
    logger.info("Shutting down: stopping llama-server...")
    llama.stop()


app = FastAPI(title="K13 AI server (OpenVINO NPU embeddings + llama.cpp chat)", version="2.0.0", lifespan=lifespan)


# ------------------------------------------------------------------------------
# Schemas
# ------------------------------------------------------------------------------
class OllamaChatMessage(BaseModel):
    role: str
    content: str

class OllamaChatRequest(BaseModel):
    model: str = ""
    messages: List[OllamaChatMessage]
    stream: Optional[bool] = False
    options: Optional[Dict[str, Any]] = None

class OllamaGenerateRequest(BaseModel):
    model: str = ""
    prompt: str
    system: Optional[str] = None
    stream: Optional[bool] = False
    options: Optional[Dict[str, Any]] = None

class OllamaEmbedRequest(BaseModel):
    model: Optional[str] = "nomic-embed-text"
    prompt: Optional[str] = None
    input: Optional[Union[str, List[str]]] = None

class OpenAIEmbeddingRequest(BaseModel):
    model: str = "nomic-embed-text"
    input: Union[str, List[str]]

class SwitchModelRequest(BaseModel):
    model: str = Field(..., description="GGUF model: '<hf-repo>:<quant>', e.g. 'Qwen/Qwen3-8B-GGUF:Q4_K_M'.")

class SwitchEmbedModelRequest(BaseModel):
    model: str = Field(..., description="Hugging Face repo ID of the embedding model to switch to, e.g. 'BAAI/bge-base-en-v1.5'")

class CountTokensRequest(BaseModel):
    messages: List[OllamaChatMessage]


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------
def compute_embedding(text: str) -> List[float]:
    """Blocking NPU/CPU embedding. Call via asyncio.to_thread() from async handlers."""
    with embed_lock:
        return _compute_embedding(text)

def _compute_embedding(text: str) -> List[float]:
    global embed_model, embed_tokenizer, active_embed_device, embed_init_error
    global _embed_retry_at
    if (not embed_model or not embed_tokenizer) and time.time() >= _embed_retry_at:
        # Retry at most every 2 minutes: the RSS sync asks for thousands of embeddings, and each failed attempt
        # can mean a model export.
        _embed_retry_at = time.time() + 120
        logger.warning("Embedding model not ready. Attempting on-demand initialization...")
        try:
            _, embed_dev = check_inference_devices()
            load_embed_model(embed_dev)
        except Exception as e:
            logger.error(f"On-demand initialization error: {e}")
            embed_init_error = f"On-demand initialization error: {e}"
        _set_embed_metadata()

    if not embed_model or not embed_tokenizer:
        detail_msg = f"Embedding model not initialized: {embed_init_error}" if embed_init_error else "Embedding model not initialized. Check OpenVINO drivers and local model cache."
        raise HTTPException(
            status_code=503,
            detail=detail_msg
        )
    
    pad_max = (active_embed_device == "NPU")
    import openvino as ov
    if isinstance(embed_model, ov.CompiledModel):
        inputs = embed_tokenizer(
            text,
            padding="max_length" if pad_max else True,
            truncation=True,
            max_length=512,
            return_tensors="np"
        )
        input_names = [inp.get_any_name() for inp in embed_model.inputs]
        feed_dict = {k: v for k, v in inputs.items() if k in input_names}
        results = embed_model(feed_dict)
        last_hidden = list(results.values())[0]
        attention_mask = np.expand_dims(inputs["attention_mask"], axis=-1)
        embeddings = np.sum(last_hidden * attention_mask, axis=1) / np.clip(np.sum(attention_mask, axis=1), a_min=1e-9, a_max=None)
        norm = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norm_embeddings = (embeddings / np.clip(norm, a_min=1e-9, a_max=None))[0].tolist()
        return norm_embeddings
    else:
        import torch  # only for a non-OpenVINO embedding model; importing it at start-up costs ~300 MB of RAM
        inputs = embed_tokenizer(
            text, 
            padding="max_length" if pad_max else True, 
            truncation=True, 
            max_length=512, 
            return_tensors="pt"
        )
        with torch.no_grad():
            outputs = embed_model(**inputs)
            # Sentence embedding directly available in some models
            if hasattr(outputs, "sentence_embedding") and outputs.sentence_embedding is not None:
                norm_embeddings = torch.nn.functional.normalize(outputs.sentence_embedding, p=2, dim=1)
                return norm_embeddings[0].tolist()

            # Mean pooling over last_hidden_state
            last_hidden = getattr(outputs, "last_hidden_state", None)
            if last_hidden is None:
                if isinstance(outputs, (list, tuple)):
                    last_hidden = outputs[0]
                elif isinstance(outputs, dict) and "last_hidden_state" in outputs:
                    last_hidden = outputs["last_hidden_state"]

            attention_mask = inputs["attention_mask"].unsqueeze(-1)
            embeddings = torch.sum(last_hidden * attention_mask, dim=1) / torch.clamp(attention_mask.sum(dim=1), min=1e-9)
            norm_embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            return norm_embeddings[0].tolist()

def ensure_llm():
    if model_switch_status["state"] == "loading":
        raise HTTPException(status_code=503, detail=f"Loading chat model {model_switch_status['model']}...")
    if not llama.alive():
        raise HTTPException(status_code=503, detail=f"Chat model is not running: {llm_init_error or 'llama-server stopped'}")


def format_chat_prompt(messages: List[Dict[str, str]]) -> str:
    """The prompt exactly as llama-server will see it, from the model's own chat template."""
    return llama.format_prompt(messages)


def answer_token_limit(n_prompt: int) -> int:
    """max_new_tokens for this prompt: MAX_NEW_TOKENS, but never past the context llama-server was started with."""
    ctx = llm_max_context()
    if ctx:
        if n_prompt >= ctx - 16:
            raise HTTPException(status_code=400, detail=(
                f"The prompt is {n_prompt:,} tokens, but {current_llm_repo} runs with a {ctx:,}-token context "
                "(prompt + answer) on this machine. Lower the Prompt Token Allowance or pick another model."))
        return max(1, min(MAX_NEW_TOKENS, ctx - n_prompt - 8))
    return MAX_NEW_TOKENS


def prepare(messages: List[Dict[str, str]]):
    """(prompt, n_prompt_tokens, n_new). Blocking: call through asyncio.to_thread."""
    ensure_llm()
    try:
        prompt = format_chat_prompt(messages)
        n_prompt = llama.count_tokens(prompt)
    except requests.RequestException as e:
        raise HTTPException(status_code=503, detail=f"llama-server did not answer: {e}")
    return prompt, n_prompt, answer_token_limit(n_prompt)


def build_gen_stats(final: dict, n_prompt: int, n_new: int, out_text: str, t0: float, t_first, t_end: float):
    """Ollama-style token/timing stats from llama-server's final chunk. Durations are in nanoseconds."""
    timings = final.get("timings") or {}
    total_s = max(t_end - t0, 1e-9)
    n_out = final.get("tokens_predicted", timings.get("predicted_n"))
    exact = n_out is not None
    if n_out is None:
        n_out = int(len(out_text) / 3.5)
    ttft_s = (timings["prompt_ms"] / 1000.0) if timings.get("prompt_ms") else ((t_first - t0) if t_first else total_s)
    eval_s = (timings["predicted_ms"] / 1000.0) if timings.get("predicted_ms") else max(total_s - ttft_s, 1e-9)
    limited = final.get("stop_type") == "limit" or n_out >= n_new
    return {
        "prompt_eval_count": n_prompt,
        "prompt_eval_new": timings.get("prompt_n"),   # tokens not served from llama-server's prompt cache
        "eval_count": n_out,
        "prompt_eval_duration": int(ttft_s * 1e9),
        "eval_duration": int(eval_s * 1e9),
        "total_duration": int(total_s * 1e9),
        "done_reason": "length" if limited else "stop",
        "metrics_exact": exact,
        "device": llama.device,
    }


def run_generation(prompt: str, n_prompt: int, n_new: int, on_text, cancelled: threading.Event) -> dict:
    """Stream one answer from llama-server, calling on_text(piece) for visible text. Returns the stats dict."""
    t0, first = time.time(), [None]
    parts, final = [], {}
    think = ThinkFilter(enabled=not LLM_THINKING)

    def emit(text):
        if text:
            if first[0] is None:
                first[0] = time.time()
            parts.append(text)
            on_text(text)

    for chunk in llama.completion_stream(prompt, n_new, cancelled.is_set):
        emit(think.feed(chunk.get("content") or ""))
        if chunk.get("stop"):
            final = chunk
    emit(think.flush())
    t_end = time.time()
    out = "".join(parts)
    release_memory()   # hand the request's buffers back to the OS (glibc keeps them otherwise)
    logger.info(f"[answer] {current_llm_repo}: prompt {n_prompt:,} tokens, answer limit {n_new:,}, "
                f"{len(out):,} chars in {t_end - t0:.1f}s: {out[:120]!r}")
    return {**build_gen_stats(final, n_prompt, n_new, out, t0, first[0], t_end),
            "prompt_trimmed": False, "prompt_tokens_capped": n_prompt}


def stream_answer(model: str, prompt: str, n_prompt: int, n_new: int, key: str):
    """NDJSON stream in Ollama's format; key is 'message' (/api/chat) or 'response' (/api/generate)."""
    def piece(text, done, extra=None):
        body = {"model": model, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        body[key] = {"role": "assistant", "content": text} if key == "message" else text
        return json.dumps({**body, "done": done, **(extra or {})}) + "\n"

    async def gen():
        q: "queue.Queue" = queue.Queue()
        cancelled = threading.Event()

        def work():
            try:
                q.put({"__stats__": run_generation(prompt, n_prompt, n_new, q.put, cancelled)})
            except Exception as ex:
                logger.error(f"Inference error during stream: {ex}")
                q.put({"__stats__": {"error": f"Inference error: {ex}", "prompt_trimmed": False}})
            finally:
                q.put(None)

        threading.Thread(target=work, daemon=True).start()
        stats = {}
        try:
            while True:
                item = await asyncio.to_thread(q.get)
                if item is None:
                    yield piece("", True, stats)
                    break
                if isinstance(item, dict):
                    stats = item["__stats__"]
                    continue
                yield piece(item, False)
        finally:
            cancelled.set()   # client went away: closing the connection stops llama-server

    return StreamingResponse(gen(), media_type="application/x-ndjson")


def loaded_chat_model() -> str:
    """The chat model llama-server is actually running, whatever name the client sent in its request. Responses
    report this in "model" so logs and reports record the real model, not a config default."""
    return (llama.model_id if llama.alive() and llama.model_id else None) or current_llm_repo


def answer_once(prompt: str, n_prompt: int, n_new: int):
    parts = []
    stats = run_generation(prompt, n_prompt, n_new, parts.append, threading.Event())
    return "".join(parts), stats


# ------------------------------------------------------------------------------
# Ollama-compatible endpoints (/api/*)
# ------------------------------------------------------------------------------
@app.get("/api/tags")
@app.get("/api/models")
async def get_tags():
    return {"models": list({id(v): v for v in active_models_metadata.values()}.values())}


def _local_models_report() -> Dict[str, Any]:
    known_chat = [current_llm_repo, DEFAULT_LLM_REPO, model_switch_status.get("model") or "", *llama_chat.CHAT_MODELS]
    known_embed = [current_embed_repo, DEFAULT_EMBED_REPO, "BAAI/bge-base-en-v1.5", "BAAI/bge-small-en-v1.5"]
    rep = local_models.scan_all(llama_chat.LLAMA_MODELS_DIR, MODELS_DIR, known_chat, known_embed,
                                llama_chat.local_dir_for, llama_chat._pick_files)
    cur_llm_path = None
    if llama.alive() and getattr(llama, "model_path", None):
        cur_llm_path = os.path.normcase(os.path.abspath(llama.model_path))
    embed_folder = current_embed_repo.split("/")[-1].lower()
    for m in rep["models"]:
        if m["kind"] == "chat":
            m["active"] = bool(m["switch_id"]) and (
                m["switch_id"] == current_llm_repo or os.path.normcase(os.path.abspath(m["path"])) == cur_llm_path)
            m["context"] = llama_chat.context_for(m["switch_id"]) if m["switch_id"] else None
        elif m["kind"] == "embedding":
            # the loaded embedding model is the OpenVINO IR copy, not the HF-cache source files
            m["active"] = m["format"] == "OpenVINO IR" and bool(m["switch_id"]) and (
                m["switch_id"] == current_embed_repo or os.path.basename(m["path"]).lower() == embed_folder)
        else:
            m["active"] = False
    rep.update(current_chat_model=current_llm_repo, current_embed_model=current_embed_repo)
    return rep


@app.get("/api/local-models")
async def local_models_list():
    """Every model downloaded on this computer (GGUF folders, HF cache, llama.cpp cache, OpenVINO IR folder),
    with size, type, quantization, the id to switch to it and which ones are active."""
    return await asyncio.to_thread(_local_models_report)


@app.get("/api/version")
async def get_version():
    return {"version": "2.0.0-openvino-npu+llama.cpp"}


_device_info_cache = None
_device_info_lock = threading.Lock()


def get_device_info():
    """Return (available_devices, {device: full name}); computed once and cached."""
    global _device_info_cache
    with _device_info_lock:
        if _device_info_cache is None:
            devices, details = [], {}
            try:
                core = ov.Core()
                devices = list(core.available_devices)
                for d in devices:
                    try:
                        details[d] = core.get_property(d, "FULL_DEVICE_NAME")
                    except Exception:
                        details[d] = d
            except Exception:
                pass
            _device_info_cache = (devices, details)
        return _device_info_cache



@app.get("/")
@app.get("/healthz")
async def health():
    chat_ok = llama.alive()
    is_healthy = chat_ok and embed_model is not None
    status_str = "healthy" if is_healthy else ("degraded" if (chat_ok or embed_model is not None) else "unhealthy")
    detected_devices, device_details = await asyncio.to_thread(get_device_info)
    details = dict(device_details)
    if llama.device_name:
        details["llama.cpp"] = f"{llama.device_name} ({llama.backend or '?'})"
    return {
        "status": status_str,
        "llm_hardware": llama.device if chat_ok else "Unknown",
        "embed_hardware": active_embed_device if embed_model is not None else "not loaded",
        "llm_loaded": chat_ok,
        "embed_loaded": embed_model is not None,
        "available_devices": detected_devices,
        "device_details": details,
        "llm_error": llm_init_error,
        "embed_error": embed_init_error,
        "llm_fallback_reason": (f"only {llama.offload} layers on the GPU" if chat_ok and llama.device != "GPU" else None),
        "embed_fallback_reason": embed_fallback_reason,
        "llm_engine": "llama.cpp",
        "llm_pipeline": f"llama.cpp {llama.backend or ''}".strip(),
        "llm_backend": llama.backend,
        "llm_device_name": llama.device_name,
        "llm_gpu_layers": llama.offload,
        "llm_gpu_buffers_mib": llama.gpu_buffers,
        "llm_device_log": list(llama.device_log),
        "process_rss_mb": process_rss_mb(),
        "llama_rss_mb": child_rss_mb(llama.proc.pid) if chat_ok else None,
        "memory": memory_report(),
        "llm_max_context": llm_max_context(),
        "max_new_tokens": MAX_NEW_TOKENS,
        "current_model": current_llm_repo,
        "model_switch": model_switch_status,
        "models": list(active_models_metadata.keys()),
    }


@app.get("/api/diag")
def diag():
    """Runs a short generation and reports llama-server's measured speed."""
    prompt, n_prompt, _ = prepare([{"role": "user", "content": "Count from 1 to 40."}])
    text, stats = answer_once(prompt, n_prompt, 200)
    eval_s = stats["eval_duration"] / 1e9
    return {
        "llm_hardware": llama.device,
        "model": current_llm_repo,
        "elapsed_sec": round(stats["total_duration"] / 1e9, 2),
        "tokens_per_sec": round(stats["eval_count"] / eval_s, 2) if eval_s > 0 else None,
        "output_preview": text[:100],
    }


def _reload_current_models():
    """Restart llama-server with the current model (frees its KV cache) and reload the embedding model."""
    global embed_model
    with llm_lock:
        model_switch_status.update(state="loading", model=current_llm_repo, error=None)
        try:
            load_chat_model(current_llm_repo)
            model_switch_status["state"] = "ready"
        except Exception as e:
            model_switch_status.update(state="error", error=str(e))
    _, embed_dev = check_inference_devices()
    with embed_lock:
        repo = current_embed_repo
        embed_model = None
        release_memory()
        try:
            load_embed_model(embed_dev, repo_id=repo)
        except Exception as e:
            logger.error(f"Manual reload embedding error: {e}")
    _update_active_model_metadata()
    release_memory()


@app.post("/api/reload")
@app.get("/api/reload")
async def reload_models():
    await asyncio.to_thread(_reload_current_models)
    return await health()


@app.post("/api/free-memory")
async def free_memory(reload_models: bool = False):
    """Give unused memory back to the OS. reload_models=true also restarts llama-server and reloads embeddings."""
    before = memory_report()
    if reload_models:
        await asyncio.to_thread(_reload_current_models)
    else:
        await asyncio.to_thread(release_memory)
    after = memory_report()
    logger.info(f"[free-memory] reload_models={reload_models}: before {before} | after {after}")
    return {"rss_mb_before": before["ai_server_rss_mb"], "rss_mb_after": after["ai_server_rss_mb"],
            "before": before, "after": after, "reloaded": reload_models}


@app.post("/api/switch-model")
async def switch_model(req: SwitchModelRequest):
    """Switch the chat model (restarts llama-server). The previous model is restored if the new one fails."""
    requested = req.model.strip()
    if not requested:
        raise HTTPException(status_code=400, detail="'model' field is required.")
    if model_switch_status["state"] == "loading":
        return JSONResponse(status_code=409, content={"status": "busy", "message": "A model switch is already in progress.",
                                                      "model": model_switch_status["model"]})
    model_switch_status.update(state="loading", model=requested, error=None)

    def _do_switch():
        previous = current_llm_repo if llama.alive() else None
        # 1. Download first: a wrong name or a network error leaves the current model running.
        try:
            llama_chat.ensure_gguf(requested)
        except Exception as e:
            model_switch_status.update(state="error", error=f"Download error for {requested}: {e}. The current model is still loaded.")
            logger.error(f"[switch-model] {model_switch_status['error']}")
            return
        with llm_lock:
            failure = None
            try:
                load_chat_model(requested)
                if llama.device != "GPU" and not SWITCH_ALLOW_CPU:
                    failure = (f"{requested} did not fit on the Intel GPU (layers on GPU: {llama.offload or '0'}), "
                               "which makes it far too slow. Pick a smaller model, or set SWITCH_ALLOW_CPU=on.")
            except Exception as e:
                failure = str(e)
            if failure is None:
                model_switch_status["state"] = "ready"
                logger.info(f"[switch-model] ✓ {requested} on {llama.device}, context {llama.ctx:,}")
            else:
                logger.error(f"[switch-model] ✗ {requested}: {failure}")
                restored = False
                if previous and previous != requested:
                    logger.warning(f"[switch-model] Restoring previous model {previous}...")
                    try:
                        load_chat_model(previous)
                        restored = True
                    except Exception as e:
                        logger.error(f"[switch-model] Restore failed: {e}")
                model_switch_status.update(state="error", model=requested,
                                           error=failure + (f" Restored previous model {previous}." if restored else ""))
            _update_active_model_metadata()

    threading.Thread(target=_do_switch, daemon=True).start()
    return {"status": "loading", "model": requested,
            "message": "Model switch started. Poll GET /api/switch-model/status for progress."}


@app.get("/api/switch-model/status")
async def switch_model_status():
    return {
        "switch_status": model_switch_status,
        "current_model": current_llm_repo,
        "llm_loaded": llama.alive(),
        "llm_hardware": llama.device,
        "llm_max_context": llm_max_context(),
    }


@app.post("/api/switch-embed-model")
async def switch_embed_model(req: SwitchEmbedModelRequest):
    """Hot-swap the active embedding model without restarting the service.

    NOTE: After switching, any downstream vector store that was indexed with the
    previous model's dimensions will be incompatible.  Re-index before querying.
    """
    global embed_model, embed_switch_status

    requested_repo = req.model.strip()
    if not requested_repo:
        raise HTTPException(status_code=400, detail="'model' field is required.")

    if embed_switch_status["state"] == "loading":
        return JSONResponse(
            status_code=409,
            content={
                "status": "busy",
                "message": "An embedding model switch is already in progress.",
                "model": embed_switch_status["model"]
            }
        )

    embed_switch_status["state"] = "loading"
    embed_switch_status["model"] = requested_repo
    embed_switch_status["error"] = None

    def _do_embed_switch():
        global embed_model, embed_switch_status
        logger.info(f"[switch-embed-model] Unloading current embedding model ({current_embed_repo})...")
        with embed_lock:
            embed_model = None  # release reference
            release_memory()
        import gc
        time.sleep(1) # Give driver a moment to flush memory

        _, embed_dev = check_inference_devices()
        load_embed_model(device=embed_dev, repo_id=requested_repo)

        # Refresh metadata aliases
        embed_short = current_embed_repo.split("/")[-1]
        _embed_entry = {
            "name": embed_short,
            "model": embed_short,
            "details": {"family": "bert", "parameter_size": "base" if "base" in embed_short.lower() else "small", "format": "openvino"}
        }
        for alias in [embed_short, "nomic-embed-text", "bge-small-en-v1.5", "bge-base-en-v1.5", current_embed_repo]:
            active_models_metadata[alias] = _embed_entry

        if embed_model is not None:
            embed_switch_status["state"] = "ready"
            logger.info(f"[switch-embed-model] ✓ Switch complete → {requested_repo}")
        else:
            embed_switch_status["state"] = "error"
            embed_switch_status["error"] = embed_init_error or "Unknown error during embedding model load."
            logger.error(f"[switch-embed-model] ✗ Failed to load {requested_repo}: {embed_switch_status['error']}")

    threading.Thread(target=_do_embed_switch, daemon=True).start()
    return {
        "status": "loading",
        "model": requested_repo,
        "message": "Embedding model switch started. Poll GET /api/switch-embed-model/status for progress."
    }


@app.get("/api/switch-embed-model/status")
async def switch_embed_model_status():
    """Returns current embedding model switch progress."""
    return {
        "switch_status": embed_switch_status,
        "current_model": current_embed_repo,
        "embed_loaded": embed_model is not None,
        "embed_hardware": active_embed_device if embed_model is not None else "not loaded",
    }

@app.post("/api/embeddings")
async def ollama_embeddings(req: OllamaEmbedRequest):
    """Ollama-compatible single embedding generation."""
    query = req.prompt or (req.input if isinstance(req.input, str) else req.input[0] if req.input else "")
    if not query:
        raise HTTPException(status_code=400, detail="Missing prompt or input text.")
    
    vec = await asyncio.to_thread(compute_embedding, query)
    return {"embedding": vec}



@app.post("/api/count_tokens")
async def api_count_tokens(req: CountTokensRequest):
    """Exact prompt size in the chat model's own tokens (chat template included), from llama-server's tokenizer.
    The portal uses it to fit the excerpts to the Prompt Token Allowance."""
    if not llama.alive():
        return {"tokens": None, "exact": False, "model": current_llm_repo}
    msgs = [{"role": m.role, "content": m.content} for m in req.messages]
    try:
        prompt = await asyncio.to_thread(format_chat_prompt, msgs)
        n = await asyncio.to_thread(llama.count_tokens, prompt)
    except requests.RequestException as e:
        return {"tokens": None, "exact": False, "model": current_llm_repo, "error": str(e)}
    return {"tokens": n, "exact": True, "model": current_llm_repo}


@app.post("/api/chat")
async def ollama_chat(req: OllamaChatRequest):
    """Ollama-compatible chat, answered by llama-server."""
    msgs = [{"role": m.role, "content": m.content} for m in req.messages]
    prompt, n_prompt, n_new = await asyncio.to_thread(prepare, msgs)
    if req.stream:
        return stream_answer(loaded_chat_model(), prompt, n_prompt, n_new, "message")
    model = loaded_chat_model()
    text, stats = await asyncio.to_thread(answer_once, prompt, n_prompt, n_new)
    return {"model": model, "requested_model": req.model, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "message": {"role": "assistant", "content": text}, "done": True, **stats}


@app.post("/api/generate")
async def ollama_generate(req: OllamaGenerateRequest):
    """Ollama-compatible single-prompt generation, answered by llama-server."""
    msgs = ([{"role": "system", "content": req.system}] if req.system else []) + [{"role": "user", "content": req.prompt}]
    prompt, n_prompt, n_new = await asyncio.to_thread(prepare, msgs)
    if req.stream:
        return stream_answer(loaded_chat_model(), prompt, n_prompt, n_new, "response")
    model = loaded_chat_model()
    text, stats = await asyncio.to_thread(answer_once, prompt, n_prompt, n_new)
    return {"model": model, "requested_model": req.model, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "response": text, "done": True, **stats}


# ------------------------------------------------------------------------------
# OpenAI-compatible endpoints (/v1/*)
# ------------------------------------------------------------------------------
@app.get("/v1/models")
async def openai_models():
    return {"object": "list", "data": [{"id": m, "object": "model", "owned_by": "k13"} for m in active_models_metadata]}

@app.post("/api/embed")
async def ollama_embed(req: OllamaEmbedRequest):
    """Ollama batch embed endpoint."""
    inputs = req.input or ([req.prompt] if req.prompt else [])
    if isinstance(inputs, str):
        inputs = [inputs]
    
    results = await asyncio.to_thread(lambda: [compute_embedding(t) for t in inputs])
    return {"model": current_embed_repo, "embeddings": results}

@app.post("/v1/embeddings")
async def openai_embeddings(req: OpenAIEmbeddingRequest):
    inputs = [req.input] if isinstance(req.input, str) else req.input
    data = []
    for idx, text in enumerate(inputs):
        vec = await asyncio.to_thread(compute_embedding, text)
        data.append({
            "object": "embedding",
            "index": idx,
            "embedding": vec
        })
    return {
        "object": "list",
        "data": data,
        "model": current_embed_repo,
        "usage": {"prompt_tokens": 0, "total_tokens": 0}
    }


if __name__ == "__main__":
    import uvicorn
    host = os.getenv("SERVER_HOST", "127.0.0.1")
    port = int(os.getenv("SERVER_PORT", "11434"))
    logger.info(f"Starting the K13 AI server on {host}:{port}...")
    uvicorn.run(app, host=host, port=port, log_level="info")
