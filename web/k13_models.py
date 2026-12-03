"""Model catalog and switch-status helpers shared by the RAG page and the Model Switcher page."""
from __future__ import annotations

from dataclasses import dataclass

import requests


@dataclass(frozen=True)
class LLMModel:
    repo: str
    name: str
    params: str
    size_gb: float
    context: int          # model's context window, in tokens
    categories: tuple     # any of: reasoning, coding, general, heavy
    desc: str
    recommended: bool = False
    default: bool = False
    badge: str = ""       # small emoji after the name

    @property
    def label(self) -> str:
        """One-line label used in drop-downs and the status card."""
        star = " ⭐" if self.recommended else ""
        return f"{self.name}{star}  •  {self.params}  •  ~{self.size_gb:g} GB"


CATEGORY_LABELS = {
    "reasoning": ("Reasoning", ":material/psychology:"),
    "coding": ("Coding", ":material/code:"),
    "general": ("General & RAG", ":material/auto_awesome:"),
    "heavy": ("Heavyweight", ":material/stacks:"),
}

# GGUF chat models run by llama.cpp (llama-server) on the Intel Arc GPU. The id is "<hf-repo>:<quant>"; the first
# switch to a model downloads it. `context` is the window llama-server is started with on this machine and must match
# CHAT_MODELS in openvino/llama_chat.py (the server reports it as llm_max_context, which wins if they differ).
# llama-server reserves the whole KV cache at load time, so a model that does not fit fails the switch (rolled back).
CURATED_LLMS: tuple[LLMModel, ...] = (
    LLMModel("Qwen/Qwen3-8B-GGUF:Q4_K_M", "Qwen3 8B", "8B", 5.0, 32_768, ("reasoning", "coding", "general"),
             "Default model. Best quality in the 8B class for analysis, RAG and code; answers directly "
             "(thinking off, LLM_THINKING in .env).", default=True, recommended=True, badge="🔥"),
    LLMModel("unsloth/gemma-4-E4B-it-GGUF:Q4_K_M", "Gemma 4 E4B", "4B effective", 5.0, 32_768, ("general",),
             "Strong instruction following and clean summaries. On OpenVINO it ran out of memory at 32K; "
             "llama.cpp's sliding-window KV cache is much smaller. Check with scripts\\k13ctl probe."),
    LLMModel("unsloth/Phi-4-mini-instruct-GGUF:Q4_K_M", "Phi-4 Mini", "3.8B", 2.5, 32_768, ("general", "coding"),
             "Fast and compact. llama.cpp handles its long-context (LongRoPE) mode, which broke past 4K on OpenVINO."),
    LLMModel("Qwen/Qwen3-4B-GGUF:Q4_K_M", "Qwen3 4B", "4B", 2.5, 32_768, ("reasoning", "coding"),
             "Small, quick Qwen3. Good when you want faster answers than the 8B."),
    LLMModel("ggml-org/gemma-3-4b-it-GGUF:Q4_K_M", "Gemma 3 4B", "4B", 2.5, 32_768, ("general",),
             "Proven fallback if the Gemma 4 GGUF does not load on your llama.cpp build."),
    LLMModel("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF:Q4_K_M", "Llama 3.1 8B Instruct", "8B", 4.9, 32_768,
             ("general",), "Meta's dependable 8B model."),
)
LLM_BY_REPO = {m.repo: m for m in CURATED_LLMS}

CURATED_EMBED_MODELS = {
    "BAAI/bge-base-en-v1.5": "BGE Base ⭐  •  768 dims  •  ~430 MB  (default, OpenVINO on the NPU)",
    "BAAI/bge-small-en-v1.5": "BGE Small  •  384 dims  •  ~90 MB  (faster, lower quality)",
}
EMBED_DIMS = {"BAAI/bge-base-en-v1.5": 768, "BAAI/bge-small-en-v1.5": 384}


def model_label(repo: str) -> str:
    m = LLM_BY_REPO.get(repo)
    if m:
        return m.name
    repo = repo or "?"
    if repo.lower().endswith(".gguf"):          # a local file: C:\...\my-model-Q4_K_M.gguf
        return repo.replace("\\", "/").split("/")[-1][:-5]
    return repo.split("/")[-1]


def local_models(base: str, timeout: float = 30) -> tuple[dict | None, str | None]:
    """(report, error) from GET /api/local-models: every model downloaded on this computer."""
    try:
        r = requests.get(f"{base.rstrip('/')}/api/local-models", timeout=timeout)
        if r.status_code == 200:
            return r.json(), None
        if r.status_code == 404:
            return None, "The AI server is older than the portal: restart it (scripts\\k13ctl restart openvino)."
        return None, f"Server error {r.status_code}: {r.text[:160]}"
    except Exception as e:
        return None, f"No answer from the AI server: {e}"


def switch_status(base: str, kind: str = "llm", default_model: str = "") -> tuple[str, str, str | None]:
    """(current_model, state, error) from /api/switch-model/status or /api/switch-embed-model/status."""
    path = "/api/switch-model/status" if kind == "llm" else "/api/switch-embed-model/status"
    try:
        r = requests.get(f"{base.rstrip('/')}{path}", timeout=3)
        if r.status_code == 200:
            j = r.json()
            sw = j.get("switch_status", {}) or {}
            return j.get("current_model", default_model), sw.get("state", "idle"), sw.get("error")
    except Exception:
        pass
    return default_model, "unknown", None


def request_switch(base: str, model: str, kind: str = "llm") -> tuple[bool, str]:
    path = "/api/switch-model" if kind == "llm" else "/api/switch-embed-model"
    try:
        r = requests.post(f"{base.rstrip('/')}{path}", json={"model": model}, timeout=5)
    except Exception as e:
        return False, f"Connection error: {e}"
    if r.status_code == 200:
        return True, "Switch started. The server answers 503 until the new model is loaded."
    if r.status_code == 409:
        return False, "A switch is already in progress."
    return False, f"Server error {r.status_code}: {r.text[:160]}"
