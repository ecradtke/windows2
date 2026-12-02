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

# Pre-converted OpenVINO INT4 models on the Hugging Face Hub. The 12-14B class needs a lot of GPU-accessible
# memory: if a model does not fit on the GPU the switch is rolled back and the previous model stays loaded.
CURATED_LLMS: tuple[LLMModel, ...] = (
    # Gemma 4 E4B: 128k advertised, but on the K13 32K tokens ran out of memory; 24.6K worked (llm-probe --sizes)
    LLMModel("OpenVINO/gemma-4-E4B-it-int4-ov", "Gemma 4 E4B", "4B effective", 6.5, 24_576, ("general",),
             "Default model. Strong instruction following; ~24K tokens of context fit this machine's memory. "
             "Needs OpenVINO 2026.4+.",
             default=True),
    # Phi Mini models advertise 128k, but their long-context (LongRoPE) mode gives garbage on OpenVINO: past 4096
    # tokens the answers are nonsense on GPU and CPU (measured with scripts/llm-probe.sh), so they are 4k here.
    LLMModel("OpenVINO/Phi-4-mini-instruct-int4-ov", "Phi-4 Mini", "3.8B", 2.5, 4_096, ("general", "coding"),
             "Fast and compact, but only ~4K tokens of context work on OpenVINO, so RAG gets few excerpts."),
    LLMModel("OpenVINO/Phi-3.5-mini-instruct-int4-ov", "Phi-3.5 Mini", "3.8B", 2.2, 4_096, ("general",),
             "Light and small, but only ~4K tokens of context work on OpenVINO."),
    LLMModel("OpenVINO/Qwen3-4B-int4-ov", "Qwen3 4B", "4B", 2.8, 32_000, ("reasoning", "coding"),
             "Small reasoning model (hidden <think> reasoning) that is also good at code."),
    LLMModel("OpenVINO/Llama-3.2-3B-Instruct-int4-ov", "Llama 3.2 3B", "3B", 2.0, 128_000, ("general",),
             "Meta's dependable small model. Quick answers, low VRAM."),
    LLMModel("OpenVINO/gemma-3-4b-it-int4-ov", "Gemma 3 4B", "4B", 2.5, 128_000, ("general",),
             "Google's 4B model. Proven fallback if Gemma 4 does not load on your OpenVINO version."),
    LLMModel("OpenVINO/Qwen2.5-7B-Instruct-int4-ov", "Qwen2.5 7B Instruct", "7B", 4.3, 32_000, ("general", "coding"),
             "Excellent news summaries. Small KV cache, so long RAG contexts stay affordable.", recommended=True),
    LLMModel("OpenVINO/Mistral-7B-Instruct-v0.3-int4-ov", "Mistral 7B v0.3", "7B", 4.2, 32_000, ("general",),
             "Clean, concise writing style. 32k context."),
    LLMModel("OpenVINO/Llama-3.1-8B-Instruct-int4-ov", "Llama 3.1 8B Instruct", "8B", 4.8, 128_000, ("general",),
             "Larger Meta model with a 128k context window."),
    LLMModel("OpenVINO/Qwen3-8B-int4-ov", "Qwen3 8B", "8B", 5.5, 32_000, ("reasoning", "coding", "general"),
             "Best quality in the 8B class for analysis and code. Needs 6 GB+ of GPU memory.", badge="🔥"),
    LLMModel("OpenVINO/gemma-3-12b-it-int4-ov", "Gemma 3 12B", "12B", 7.5, 128_000, ("heavy", "general"),
             "Needs more than 8 GB of GPU memory."),
    LLMModel("OpenVINO/Qwen3-14B-int4-ov", "Qwen3 14B", "14B", 8.5, 32_000, ("heavy", "reasoning"),
             "Deep reasoning. Needs more than 9 GB of GPU memory."),
    LLMModel("OpenVINO/Qwen2.5-14B-Instruct-int4-ov", "Qwen2.5 14B Instruct", "14B", 8.5, 32_000, ("heavy", "general"),
             "Higher quality summaries. Needs more than 9 GB of GPU memory."),
    LLMModel("OpenVINO/phi-4-int4-ov", "Phi-4 14B", "14B", 8.5, 16_000, ("heavy", "reasoning"),
             "Strong math and logic. Needs more than 9 GB of GPU memory; 16k context."),
)
LLM_BY_REPO = {m.repo: m for m in CURATED_LLMS}

CURATED_EMBED_MODELS = {
    "BAAI/bge-base-en-v1.5": "BGE Base ⭐  •  768 dims  •  ~430 MB  (default, NPU)",
    "BAAI/bge-small-en-v1.5": "BGE Small  •  384 dims  •  ~90 MB  (faster, lower quality)",
}
EMBED_DIMS = {"BAAI/bge-base-en-v1.5": 768, "BAAI/bge-small-en-v1.5": 384}


def model_label(repo: str) -> str:
    m = LLM_BY_REPO.get(repo)
    return m.name if m else (repo or "?").split("/")[-1]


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
