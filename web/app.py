import os
import re
import streamlit as st
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny, Range, PayloadSchemaType
import time
from datetime import datetime, timedelta, timezone
try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None
import ollama
import requests

from k13_models import EMBED_DIMS, LLM_BY_REPO, model_label, switch_status
from k13_config import env_value
from k13_theme import apply_theme, side_title, status_card, top_nav, icon, CYAN

try:
    import chromadb
except ImportError:
    chromadb = None

try:
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv(usecwd=True))
except ImportError:
    pass

# ==============================================================================
# Hide model "thinking" (reasoning models such as Qwen3 / DeepSeek-R1)
# ==============================================================================
_THINK_OPEN, _THINK_CLOSE = "<think>", "</think>"
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str, streaming: bool = False) -> tuple[str, bool]:
    """Remove reasoning blocks from model output.

    Returns (visible_text, still_thinking). While streaming, an unfinished
    <think> block (or a partially received tag) is hidden and still_thinking
    is True so the UI can show a placeholder instead of the raw reasoning.
    """
    # Some templates put <think> in the prompt, so only "</think>" is emitted
    if _THINK_CLOSE in text.lower() and _THINK_OPEN not in text.lower().split(_THINK_CLOSE)[0]:
        text = re.split(re.escape(_THINK_CLOSE), text, maxsplit=1, flags=re.IGNORECASE)[1]
    text = _THINK_BLOCK_RE.sub("", text)
    thinking = False
    lower = text.lower()
    idx = lower.rfind(_THINK_OPEN)
    if idx != -1:  # opened but not closed yet
        text, thinking = text[:idx], True
    elif streaming:  # hold back a partially received "<thi..." tag
        for n in range(len(_THINK_OPEN) - 1, 0, -1):
            if lower.endswith(_THINK_OPEN[:n]):
                text = text[:-n]
                break
    return text.lstrip(), thinking


# ==============================================================================
# Timeframe helpers (preset ranges + precise custom range)
# ==============================================================================
CUSTOM_TIMEFRAME = "Custom range…"
TIMEFRAME_CHOICES = ["All Time", "Past 24 Hours", "Past 7 Days", "Past 30 Days", CUSTOM_TIMEFRAME]
_PRESET_SECONDS = {"Past 24 Hours": 24 * 3600, "Past 7 Days": 7 * 24 * 3600, "Past 30 Days": 30 * 24 * 3600}
_COMMON_TIMEZONES = ["America/Chicago", "America/New_York", "America/Denver", "America/Los_Angeles", "UTC"]


def detect_timezone_name() -> str:
    """Browser time zone when Streamlit exposes it, else PORTAL_TZ / TZ, else UTC."""
    try:
        name = getattr(st.context, "timezone", None)
        if name:
            return str(name)
    except Exception:
        pass
    return os.getenv("PORTAL_TZ") or os.getenv("TZ") or "UTC"


def get_zone(name: str):
    try:
        return ZoneInfo(name) if ZoneInfo else timezone.utc
    except Exception:
        return timezone.utc


def resolve_timeframe(choice: str, custom_start_ts=None, custom_end_ts=None, now_ts=None):
    """Return (gte, lte) epoch seconds for the published_at filter; None means unbounded."""
    now_ts = int(now_ts if now_ts is not None else time.time())
    if choice == CUSTOM_TIMEFRAME:
        return custom_start_ts, custom_end_ts
    if choice in _PRESET_SECONDS:
        return now_ts - _PRESET_SECONDS[choice], None
    return None, None


# ==============================================================================
# Page Configuration & Rich Custom Styling
# ==============================================================================
st.set_page_config(
    page_title="K13 AI Hub | Vector RAG Interface",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Shared dark navy theme (also pinned in .streamlit/config.toml) and page links
apply_theme(sidebar=True)
top_nav()

# ==============================================================================
# Environment Configuration & Defaults
# ==============================================================================
# Native services on this PC (scripts/k13win.py exports these URLs when it starts the portal)
DEFAULT_OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")   # K13 AI server (llama.cpp chat + OpenVINO embeddings)
DEFAULT_QDRANT_HOST = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
DEFAULT_COLLECTION = os.getenv("QDRANT_COLLECTION", "rss_articles")
# Retrieval limits. The whole prompt sent to the LLM (system prompt + question + retrieved excerpts) is capped to
# a token budget, the "Prompt Token Allowance" slider. That slider is the ONLY prompt-size setting (no .env knobs,
# no server-side cap): it starts at 32K and goes up to 128K. The only other limit is the active model's own context
# window (prompt + answer must fit in it).
TOP_K_MAX = int(os.getenv("TOP_K_MAX", "100"))
RAG_CONTEXT_TOKEN_MAX = 128000
RAG_CONTEXT_TOKEN_BUDGET = 32000
CONTEXT_PRESETS = [p for p in (8000, 16000, 32000, 64000, 128000) if p <= RAG_CONTEXT_TOKEN_MAX]
BUDGET_MIN = 4000
EXCERPT_MAX_CHARS = 300     # old fixed excerpt size, still the default of build_context()
EXCERPT_STORED_MAX = 3000   # the RSS sync stores up to 3000 chars of text per article: excerpts start at full length
CHARS_PER_TOKEN = 3.5       # conservative for English text with URLs
TOKENS_PER_EXCERPT = 145    # typical: source header + 300-char excerpt + separator
EXCERPT_HEADER_TOKENS = 60  # source title + feed + URL + separator
PROMPT_OVERHEAD_TOKENS = 64  # chat template tokens + the "Context: ... Question:" wrapper
MIN_CONTEXT_TOKENS = 1000   # room kept for excerpts when a very long question has to be shortened
# Excerpts are sent whole, most relevant first, until the budget is full. The first one that does not fit whole is
# cut to the room left, but only if at least this many characters fit; the rest are left out. (Shrinking every
# excerpt to fit them all once gave 127 scraps of 100 chars, ~70% titles and URLs, and garbled Phi-4 Mini.)
MIN_EXCERPT_CHARS = 600


# The one system prompt ("Analytical Unbiased" persona)
SYSTEM_PROMPT = (
    'You are a rigorous, analytically-driven researcher with no political, ideological, or editorial bias. Your sole objective is to evaluate the provided source excerpts with intellectual honesty and methodical precision. Follow these principles strictly:\n1. BASE EVERY CLAIM on direct evidence from the retrieved context. Never introduce assumptions, prior beliefs, or information outside the provided excerpts.\n2. PRESENT MULTIPLE PERSPECTIVES where the sources contain differing or conflicting accounts. Do not favour one narrative over another without evidentiary justification.\n3. IDENTIFY GAPS AND CONFLICTS explicitly. If sources contradict each other or if insufficient data exists to answer the question, state this clearly and neutrally.\n4. SEPARATE FACTS FROM INTERPRETATION. Clearly distinguish between what the sources report as fact and what is editorial opinion, speculation, or projection.\n5. USE NEUTRAL, PRECISE LANGUAGE. Avoid emotive, sensational, or loaded phrasing. Quantify claims where possible (dates, figures, percentages).\n6. CITE YOUR SOURCES by referencing the source title and feed for every key claim, and include the URL as a Markdown link.\nIf the retrieved context does not contain sufficient information to answer the question, state this directly rather than speculating.'
)


def est_tokens(text: str) -> int:
    return int(len(text or "") / CHARS_PER_TOKEN) + 1


def tokens_per_excerpt(cap_chars: int) -> int:
    return EXCERPT_HEADER_TOKENS + int(cap_chars / CHARS_PER_TOKEN)


def effective_budget(budget_tokens: int, model_context: int | None, max_new_tokens: int) -> int:
    """The allowance, capped so prompt + answer fit in the model's context window.
    Room kept for the answer: MAX_NEW_TOKENS, but at most max(1024, window/8): 1,024 for Phi (4K), ~3K for
    Gemma 4 E4B (24K), 4K for 32K models, 8K for 128K models. The server stops longer answers at the window."""
    if model_context:
        answer = min(max_new_tokens, max(1024, model_context // 8))
        return max(256, min(budget_tokens, model_context - answer - 64))
    return budget_tokens


def shorten_middle(text: str, max_chars: int) -> str:
    """Keep the start and the end of a long text, drop the middle."""
    if len(text) <= max_chars:
        return text
    marker = "\n[... shortened to fit the prompt token budget ...]\n"
    keep = max(max_chars - len(marker), 200)
    head = int(keep * 0.7)
    return text[:head].rstrip() + marker + text[-(keep - head):].lstrip()


# ==============================================================================
# RAG context helpers (module level so they can be unit-tested)
# ==============================================================================
def clean_url(raw_url: str) -> str:
    """Extract the real URL from a Google redirect wrapper, or return as-is."""
    if not raw_url or raw_url == "N/A":
        return raw_url
    if "google.com/url" in raw_url:
        from urllib.parse import urlparse, parse_qs
        try:
            params = parse_qs(urlparse(raw_url).query)
            if "url" in params:
                return params["url"][0]
        except Exception:
            pass
    return raw_url


def trim_excerpt(text: str, limit: int = EXCERPT_MAX_CHARS) -> str:
    if len(text) <= limit:
        return text
    trimmed = text[:limit]
    last_period = trimmed.rfind(". ")
    if last_period > limit * 0.6:
        return trimmed[:last_period + 1]
    return trimmed.rstrip() + "…"


def build_context(docs, metas, budget_tokens: int = 8000, max_chars: int = EXCERPT_MAX_CHARS,
                  min_chars: int = MIN_EXCERPT_CHARS):
    """Join the retrieved excerpts into one context string that fits the token budget.

    Excerpts are added whole (up to `max_chars`, the stored length), in similarity order, until the next one no
    longer fits. That one is cut to the room left if at least `min_chars` characters fit (the very first excerpt is
    always kept, cut if needed); it and every less relevant excerpt after it are otherwise left out.
    Returns (context_text, excerpts_used, chars_kept_of_cut_excerpt (0 = none cut), was_trimmed).
    """
    budget_chars = int(budget_tokens * CHARS_PER_TOKEN)
    sep = "\n\n---\n\n"
    heads = [
        f"Source [{m.get('title', f'Doc {i+1}')} - {m.get('feed', '')}]"
        f" (URL: {clean_url(m.get('url', 'N/A'))}): "
        for i, m in enumerate(metas)
    ]
    parts, used_chars, cut_chars = [], 0, 0
    for i, doc in enumerate(docs):
        piece = heads[i] + trim_excerpt(doc, max_chars)
        extra = len(sep) if parts else 0
        if used_chars + extra + len(piece) <= budget_chars:
            parts.append(piece)
            used_chars += extra + len(piece)
            continue
        room = budget_chars - used_chars - extra - len(heads[i])
        if room >= min_chars or not parts:
            room = max(room, 100)
            parts.append(heads[i] + trim_excerpt(doc, room))
            cut_chars = room
        break
    used = len(parts)
    return sep.join(parts), used, cut_chars, used < len(docs) or cut_chars > 0


def context_stats(docs, used, cut_chars, budget_tokens: int = 8000, max_chars: int = EXCERPT_MAX_CHARS):
    """How many excerpts were sent whole, cut to fit the token budget, or left out."""
    used_docs = docs[:used]
    return {
        "retrieved": len(docs),
        "used": used,
        "dropped": len(docs) - used,
        "cut_to_cap": sum(1 for d in used_docs if len(d) > max_chars),
        "cut_for_budget": 1 if cut_chars else 0,
        "excerpt_cap": max_chars,
        "excerpt_chars": f"whole (last one cut to {cut_chars:,})" if cut_chars else "whole",
        "budget_tokens": budget_tokens,
    }


def fit_prompt(system_prompt: str, question: str, docs, metas, budget_tokens: int):
    """Build the user prompt so system prompt + question + excerpts fit in `budget_tokens` (estimated tokens).

    Excerpts are sent whole, most relevant first, until the budget is full (see build_context); only if the question alone leaves less than MIN_CONTEXT_TOKENS for excerpts is the
    question shortened (start and end kept). Returns (user_prompt, info dict).
    """
    sys_t = est_tokens(system_prompt)
    room = budget_tokens - sys_t - PROMPT_OVERHEAD_TOKENS
    reserve = min(MIN_CONTEXT_TOKENS, room // 4) if docs else 0
    q = question
    q_trimmed = False
    if est_tokens(q) > room - reserve:
        q = shorten_middle(q, int(max(room - reserve, 200) * CHARS_PER_TOKEN))
        q_trimmed = True
    q_t = est_tokens(q)
    info = {"budget": budget_tokens, "system": sys_t, "question": q_t, "overhead": PROMPT_OVERHEAD_TOKENS,
            "question_trimmed": q_trimmed, "excerpts": 0, "excerpt_budget": 0, "used": 0, "limit": 0, "trimmed": False}
    if not docs:
        info["total"] = sys_t + q_t + PROMPT_OVERHEAD_TOKENS
        return q, info
    excerpt_budget = max(room - q_t, 100)
    context_str, used, limit, trimmed = build_context(docs, metas, excerpt_budget, EXCERPT_STORED_MAX)
    info.update(excerpts=est_tokens(context_str), excerpt_budget=excerpt_budget, used=used, limit=limit, trimmed=trimmed)
    info["total"] = sys_t + q_t + info["excerpts"] + PROMPT_OVERHEAD_TOKENS
    return f"Context:\n{context_str}\n\nQuestion: {q}", info


def count_prompt_tokens(api: str, system_prompt: str, user_prompt: str):
    """Exact token count of the chat-formatted prompt (llama-server's tokenizer, via the K13 server), or None if it can't tell."""
    try:
        r = requests.post(f"{api}/api/count_tokens", timeout=20, json={"messages": [
            {"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]})
        if r.status_code == 200 and r.json().get("exact"):
            return int(r.json()["tokens"])
    except Exception:
        pass
    return None


def fit_prompt_exact(api: str, system_prompt: str, question: str, docs, metas, budget_tokens: int):
    """fit_prompt(), then checked with the model's real tokenizer: if the real prompt is over the allowance the
    excerpt budget is scaled down and the prompt rebuilt, so the prompt sent really fits the slider value."""
    est_budget = budget_tokens
    prompt, info = fit_prompt(system_prompt, question, docs, metas, est_budget)
    for _ in range(5):
        real = count_prompt_tokens(api, system_prompt, prompt)
        if real is None:
            return prompt, info
        info["total"] = real
        info["exact"] = True
        if real <= budget_tokens or not docs or info.get("used", 0) <= 1 and not info.get("limit"):
            break
        est_budget = max(BUDGET_MIN // 4, int(est_budget * budget_tokens / real * 0.98))
        prompt, info = fit_prompt(system_prompt, question, docs, metas, est_budget)
        info["budget"] = budget_tokens
    else:
        real = count_prompt_tokens(api, system_prompt, prompt)
        if real is not None:
            info["total"], info["exact"] = real, True
    return prompt, info


def render_query_stats(st_stats):
    """Per-question report: generation speed, token usage, retrieval and truncation."""
    if not st_stats:
        return
    with st.expander("📊 Query statistics", expanded=False):
        g = st_stats.get("gen", {})
        r = st_stats.get("retrieval", {})
        t = st_stats.get("timing", {})
        est = "" if g.get("exact") else " (est.)"
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tokens/s", f"{g.get('tps', 0):.1f}{est}")
        c2.metric("Output tokens", f"{g.get('out_tokens', 0):,}")
        c3.metric("Prompt tokens", f"{g.get('in_tokens', 0):,}")
        c4.metric("Time to 1st token", f"{g.get('ttft_s', 0):.1f}s")
        st.markdown(
            f"- **Total time:** {t.get('total_s', 0):.1f}s "
            f"(embed {t.get('embed_s', 0):.2f}s · search {t.get('search_s', 0):.2f}s · generate {t.get('gen_s', 0):.1f}s)\n"
            f"- **Model:** `{st_stats.get('model', '?')}` on **{g.get('device') or '?'}**\n"
            f"- **Stop reason:** {g.get('stop', '?')}"
            + (" ⚠️ hit the max-new-tokens limit, answer may be cut off" if g.get("stop") == "length" else "")
            + f"\n- **Hidden reasoning stripped:** {g.get('thinking_chars', 0):,} chars"
        )
        pb = st_stats.get("prompt")
        if pb:
            st.markdown(
                "**Prompt token budget** (estimated)\n\n"
                "| Part | Tokens |\n|---|---|\n"
                f"| System prompt | {pb.get('system', 0):,} |\n"
                f"| Question{' (shortened to fit)' if pb.get('question_trimmed') else ''} | {pb.get('question', 0):,} |\n"
                f"| Retrieved excerpts | {pb.get('excerpts', 0):,} |\n"
                f"| Template overhead | {pb.get('overhead', 0):,} |\n"
                f"| **Total** | **{pb.get('total', 0):,}** of {pb.get('budget', 0):,} |"
            )
        if r and not r.get("retrieved"):
            st.markdown(f"**Retrieval:** no excerpts retrieved (Top K {r.get('top_k', '?')}).")
        elif r:
            st.markdown(
                "**Retrieval & truncation**\n\n"
                "| Item | Count |\n|---|---|\n"
                f"| Top K requested | {r.get('top_k', '?')} |\n"
                f"| Excerpts retrieved | {r.get('retrieved', 0)} |\n"
                f"| Excerpts sent to the model | {r.get('used', 0)} |\n"
                f"| Dropped (over token budget) | {r.get('dropped', 0)} |\n"
                f"| Cut at {r.get('excerpt_cap', EXCERPT_MAX_CHARS)}-char excerpt cap | {r.get('cut_to_cap', 0)} |\n"
                f"| Cut to fit the budget | {r.get('cut_for_budget', 0)} |\n"
                f"| Excerpt length | {r.get('excerpt_chars', '?')} |\n"
                f"| Room left for excerpts | ~{r.get('budget_tokens', 0):,} tokens |"
            )


def answer_to_html(question, answer, sources, stats):
    """Self-contained HTML page (inline CSS, clickable source links) for one answer."""
    import html as _h
    try:
        import markdown as _md
        body = _md.markdown((answer or "").replace("<", "&lt;"), extensions=["extra", "sane_lists", "nl2br"])
    except Exception:
        body = "<pre style='white-space:pre-wrap'>" + _h.escape(answer or "") + "</pre>"
    src_html = ""
    if sources:
        items = []
        for sx in sources:
            title = _h.escape(sx.get("title") or "Source")
            url = sx.get("url") or ""
            meta = " &middot; ".join(_h.escape(x) for x in (sx.get("feed", ""), str(sx.get("date", ""))) if x)
            link = f'<a href="{_h.escape(url, quote=True)}" target="_blank" rel="noopener">{title}</a>' if url else title
            items.append(f"<li>{link}" + (f' <span class="m">({meta})</span>' if meta else "") + "</li>")
        src_html = "<h2>Sources</h2><ol>" + "".join(items) + "</ol>"
    stat_html = ""
    if stats:
        g, r = stats.get("gen", {}), stats.get("retrieval", {})
        stat_html = ("<p class='m'>Model: %s &middot; %s output tokens &middot; %.1f tokens/s &middot; %s of %s excerpts used</p>"
                     % (_h.escape(str(stats.get("model", "?"))), f"{g.get('out_tokens', 0):,}", g.get("tps", 0),
                        r.get("used", "?"), r.get("retrieved", "?")))
    now = datetime.now().astimezone().strftime("%b %d, %Y %H:%M %Z")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{_h.escape((question or 'Report')[:80])}</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:820px;margin:2rem auto;padding:0 1rem;color:#1b1f24}}
h1{{font-size:1.3rem}}h2{{font-size:1.1rem;margin-top:2rem}}.q{{background:#f1f3f5;padding:.8rem 1rem;border-radius:8px}}
.m{{color:#667;font-size:.85rem}}a{{color:#0b5fff}}@media(prefers-color-scheme:dark){{body{{background:#14171a;color:#e6e8ea}}
.q{{background:#22272b}}.m{{color:#9aa4ad}}a{{color:#6ea8ff}}}}</style></head><body>
<h1>Intelligence Hub Report</h1><p class="m">Generated {now}</p>
<div class="q"><b>Question:</b> {_h.escape(question or '')}</div>
<h2>Answer</h2>{body}{src_html}{stat_html}</body></html>"""


# Streamlit re-runs this whole script on every click. Creating a new client on every run left one
# HTTP connection pool per run behind, so the portal's memory and open sockets kept growing.
# One shared client per URL for the life of the portal process:
@st.cache_resource(show_spinner=False)
def get_qdrant_client(url: str):
    return QdrantClient(url=url, timeout=30.0)


@st.cache_resource(show_spinner=False)
def get_ollama_client(host: str):
    return ollama.Client(host=host)


def process_rss_mb():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 2**20, 1)
    except Exception:
        return None


def release_memory():
    """Garbage-collect and give freed heap pages back to the OS (glibc keeps them on Linux without malloc_trim)."""
    import gc
    gc.collect()
    if os.name != "nt":
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def history_size_mb(messages):
    """Rough size of the chat history kept for this browser tab (answers + all retrieved excerpts)."""
    n = 0
    for m in messages:
        n += len(m.get("content", "") or "")
        for sx in m.get("sources") or []:
            n += len(sx.get("text", "") or "") + len(sx.get("title", "") or "")
    return n / (1024 * 1024)


def html_download_button(question, answer, sources, stats, key):
    st.download_button("💾 Save as HTML", data=answer_to_html(question, answer, sources, stats).encode("utf-8"),
                       file_name=f"report_{datetime.now():%Y%m%d_%H%M}.html", mime="text/html", key=key)

DEFAULT_LLM_MODEL = os.getenv("DEFAULT_MODEL", "Qwen/Qwen3-8B-GGUF:Q4_K_M")
DEFAULT_EMBED_MODEL = "BAAI/bge-base-en-v1.5"
_esc = __import__("html").escape

# ==============================================================================
# Sidebar: Cluster Endpoints
# ==============================================================================
st.sidebar.markdown(side_title("sliders", "Cluster Endpoints"), unsafe_allow_html=True)

ollama_url = st.sidebar.text_input(
    "Inference Server URL",
    value=DEFAULT_OLLAMA_HOST,
    help="URL of the K13 AI server (Ollama-compatible API): llama.cpp chat + OpenVINO NPU embeddings"
)
st.sidebar.markdown(f'<div class="k-hint">K13 AI server: llama.cpp chat + OpenVINO embeddings (:{ollama_url.rstrip("/").rsplit(":", 1)[-1]})</div>',
                    unsafe_allow_html=True)

# Connect to Inference Engine & Query OpenVINO Telemetry
ollama_api = ollama_url.strip().rstrip('/')
ollama_client = get_ollama_client(ollama_api)
ollama_connected = False
available_models = []
engine_hardware_info = "llama.cpp + OpenVINO"
is_openvino = False
llm_hw = "GPU"
embed_hw = "NPU"
_health = {}

try:
    h_resp = requests.get(f"{ollama_api}/healthz", timeout=3)
    if h_resp.status_code == 200:
        is_openvino = True
        _health = h_resp.json()
        llm_hw = _health.get("llm_hardware", "GPU")
        embed_hw = _health.get("embed_hardware", "NPU")
        engine_hardware_info = f"llama.cpp {llm_hw} • OpenVINO {embed_hw}"
except Exception:
    pass

try:
    models_resp = ollama_client.list()
    models_list = models_resp.get("models", []) if isinstance(models_resp, dict) else getattr(models_resp, "models", [])
    available_models = [
        m.get("name", m.get("model", "")) if isinstance(m, dict) else getattr(m, "model", getattr(m, "name", ""))
        for m in models_list
    ]
    available_models = [m for m in available_models if m]
    ollama_connected = bool(available_models) or is_openvino
except Exception:
    ollama_connected = is_openvino

if is_openvino and llm_hw == "CPU":
    st.sidebar.warning("⚠️ The chat model is running on the CPU: llama-server did not put the model on the GPU "
                       f"(layers on GPU: {_health.get('llm_gpu_layers') or 'none reported'}). "
                       "Check with: scripts\\diagnose-gpu.cmd")
    if st.sidebar.button("⚡ Force Reload on GPU", use_container_width=True, key="btn_reload_gpu"):
        try:
            requests.post(f"{ollama_api}/api/reload", timeout=15)
            time.sleep(1)
            st.rerun()
        except Exception as _re:
            st.sidebar.error(f"Reload error: {_re}")

# Active database: two-button switch like the original design
st.sidebar.markdown('<div class="k-row-label" style="margin-top:4px">Active Database</div>', unsafe_allow_html=True)
st.session_state.setdefault("db_engine", "Qdrant")
_dbc1, _dbc2 = st.sidebar.columns(2)
for _col, _name in ((_dbc1, "Qdrant"), (_dbc2, "ChromaDB")):
    if _col.button(_name, key=f"db_{_name}", use_container_width=True,
                   type="primary" if st.session_state.db_engine == _name else "secondary"):
        st.session_state.db_engine = _name
        st.rerun()
db_engine = "Qdrant (Local)" if st.session_state.db_engine == "Qdrant" else "ChromaDB (Local File)"

q_client = None
qdrant_connected = False
qdrant_error = ""
chroma_connected = False
doc_count = 0
selected_collection = DEFAULT_COLLECTION
chroma_col = None

if db_engine == "Qdrant (Local)":
    qdrant_url = st.sidebar.text_input(
        "Qdrant URL",
        value=DEFAULT_QDRANT_HOST,
        help="URL of the Qdrant REST API on this machine"
    )

    available_collections = ["rss_articles", "audio_transcripts"]
    try:
        q_client = get_qdrant_client(qdrant_url)
        cols_resp = q_client.get_collections()
        fetched_cols = [c.name for c in cols_resp.collections]
        qdrant_connected = True
        if fetched_cols:
            available_collections = fetched_cols
    except Exception as _qe:
        qdrant_error = str(_qe).splitlines()[0][:80] if str(_qe) else type(_qe).__name__

    _labels = {"rss_articles": "rss_articles (News & Feeds)", "audio_transcripts": "audio_transcripts (Whisper)"}
    default_idx = available_collections.index("rss_articles") if "rss_articles" in available_collections else 0
    selected_collection = st.sidebar.selectbox(
        "Qdrant Collection",
        available_collections,
        index=default_idx,
        format_func=lambda c: _labels.get(c, c),
        help="Select 'rss_articles' for the news items, or 'audio_transcripts' for Whisper transcripts."
    )

    if qdrant_connected and q_client is not None:
        try:
            col_info = q_client.get_collection(selected_collection)
            doc_count = col_info.points_count or 0
        except Exception:
            doc_count = 0

        # Ensure payload indexes exist for filtering (idempotent — safe to call every time)
        for _field, _schema in (("published_at", PayloadSchemaType.INTEGER), ("feed", PayloadSchemaType.KEYWORD),
                                ("group", PayloadSchemaType.KEYWORD)):
            try:
                q_client.create_payload_index(collection_name=selected_collection, field_name=_field, field_schema=_schema)
            except Exception:
                pass

else:
    chroma_path = st.sidebar.text_input("Chroma DB Path", value="./chroma_news_db")
    selected_collection = st.sidebar.text_input("Collection Name", value="news")
    if chromadb is not None:
        try:
            chroma_client = chromadb.PersistentClient(path=chroma_path)
            chroma_col = chroma_client.get_or_create_collection(name=selected_collection)
            doc_count = chroma_col.count()
            chroma_connected = True
        except Exception as e:
            st.sidebar.error(f"ChromaDB Error: {e}")
    else:
        st.sidebar.caption("chromadb is not installed in the portal's venv.")

# Live model state from the inference server (switching itself is on the Model Switcher page)
_current_server_model, _switch_state, _switch_error = switch_status(ollama_api, "llm", DEFAULT_LLM_MODEL)
_current_embed_model, _embed_switch_state, _ = switch_status(ollama_api, "embed", DEFAULT_EMBED_MODEL)
if _switch_state == "loading":
    st.sidebar.info("⏳ The server is switching models. Chat returns 503 until it finishes.")
elif _switch_state == "error" and _switch_error:
    st.sidebar.error(f"❌ Last model switch failed: {_switch_error}")

# ==============================================================================
# Sidebar: Intelligence & Search
# ==============================================================================
st.sidebar.markdown("---")
st.sidebar.markdown(side_title("cpu", "Intelligence & Search", "#a78bfa",
                               link='<a href="models" target="_self">Manage</a>'), unsafe_allow_html=True)

# Streamlit drops a widget's state when you visit another page, so the two sliders are mirrored in plain
# session keys (_top_k, _ctx_budget) and restored from them on every run.
st.session_state.setdefault("_top_k", min(6, TOP_K_MAX))
st.session_state.setdefault("_ctx_budget", RAG_CONTEXT_TOKEN_BUDGET)
st.session_state.top_k = min(int(st.session_state._top_k), TOP_K_MAX)
st.session_state.ctx_budget = min(max(int(st.session_state._ctx_budget), BUDGET_MIN), RAG_CONTEXT_TOKEN_MAX)


def _keep(name: str):
    st.session_state["_" + name] = st.session_state[name]


st.sidebar.markdown(f'<div class="k-row"><span class="k-row-label">Excerpts to Retrieve (Top K)</span>'
                    f'<span class="k-badge">{st.session_state.top_k}</span></div>', unsafe_allow_html=True)
top_k = st.sidebar.slider(
    "Excerpts to Retrieve (Top K)",
    min_value=1,
    max_value=TOP_K_MAX,
    step=1,
    key="top_k",
    on_change=_keep, args=("top_k",),
    label_visibility="collapsed",
    help=("Number of vector-matched article excerpts fed to the LLM as RAG context. Higher values give broader coverage "
          "but a longer prompt (slower first word, more GPU memory). The whole prompt is capped by the Prompt Token "
          "Allowance below: beyond it, excerpts are shortened and then the least relevant are dropped. "
          "Recommended: 5-15 for focused answers, 20-50 for broad research sweeps.")
)
_topk_hint = st.sidebar.empty()  # filled in once the persona (system prompt size) is known


def _fmt_k(n: int) -> str:
    return f"{n // 1000}K" if n % 1000 == 0 else f"{n / 1000:.1f}K"


def _set_budget(v: int):
    st.session_state.ctx_budget = v
    st.session_state._ctx_budget = v


ctx_budget = int(st.session_state.ctx_budget)
st.sidebar.markdown(f'<div class="k-row"><span class="k-row-label">Prompt Token Allowance</span>'
                    f'<span class="k-badge">{ctx_budget:,} tok</span></div>', unsafe_allow_html=True)
st.sidebar.slider(
    "Prompt Token Allowance",
    min_value=BUDGET_MIN,
    max_value=RAG_CONTEXT_TOKEN_MAX,
    step=1000,
    key="ctx_budget",
    on_change=_keep, args=("ctx_budget",),
    label_visibility="collapsed",
    help=("Total token budget for the whole prompt sent to the model: system prompt + your question + the "
          "retrieved excerpts. Excerpts are sent whole, most relevant first, until the allowance is full; the next "
          "one is cut to the room left and the less relevant ones are left out. As a last resort a very long question "
          "is shortened. "
          "It is also capped to what the active model's context window can hold. More = slower first word and more "
          f"GPU memory (the KV cache grows with the prompt). Default {RAG_CONTEXT_TOKEN_BUDGET:,}, "
          f"maximum {RAG_CONTEXT_TOKEN_MAX:,}."),
)
with st.sidebar.container(key="ctx_presets"):
    _pcols = st.columns(len(CONTEXT_PRESETS))
    for _pc, _pv in zip(_pcols, CONTEXT_PRESETS):
        _pc.button(_fmt_k(_pv), key=f"ctx_{_pv}", use_container_width=True, on_click=_set_budget, args=(_pv,),
                   type="primary" if ctx_budget == _pv else "secondary")
_budget_hint = st.sidebar.empty()


# Budget actually used for this model: prompt + answer (MAX_NEW_TOKENS) must fit the model's context window
try:
    MAX_NEW_TOKENS = int(_health.get("max_new_tokens") or env_value("MAX_NEW_TOKENS", "2048"))
except ValueError:
    MAX_NEW_TOKENS = 2048
_active_meta = LLM_BY_REPO.get(_current_server_model)
# The server reports the context llama-server was started with for this model (per-model cap, CHAT_MODELS)
_model_ctx = _active_meta.context if _active_meta else None
if _health.get("llm_max_context"):
    _model_ctx = min(_model_ctx or 10**9, int(_health["llm_max_context"]))
run_budget = effective_budget(ctx_budget, _model_ctx, MAX_NEW_TOKENS)
_sys_t = est_tokens(SYSTEM_PROMPT) + PROMPT_OVERHEAD_TOKENS
_full_excerpt_t = tokens_per_excerpt(EXCERPT_STORED_MAX)
_excerpt_room = max(run_budget - _sys_t - 50, 0)  # ~50 tokens for a typical question
_need = top_k * _full_excerpt_t
if _need > _excerpt_room:
    _fit_n = max(1, int(_excerpt_room / _full_excerpt_t))
    _topk_hint.markdown(f'<div class="k-hint">≈{_need:,} tokens at full length; about {_fit_n:,} whole excerpts fit '
                        f'(up to {EXCERPT_STORED_MAX:,} chars each, fewer if they are long), the least relevant are left '
                        f'out. Max Top K: {TOP_K_MAX}.</div>', unsafe_allow_html=True)
else:
    _topk_hint.markdown(f'<div class="k-hint">≈{_need:,} tokens of excerpts at full length (up to '
                        f'{EXCERPT_STORED_MAX:,} chars each), max Top K: {TOP_K_MAX}.</div>', unsafe_allow_html=True)

_kb = int(run_budget * CHARS_PER_TOKEN / 1000)
if run_budget <= 8000:
    _budget_note = f"Light budget (~{_kb}KB): fastest answers, excerpts get shortened sooner."
elif run_budget <= 32000:
    _budget_note = f"Standard budget (~{_kb}KB of prompt)."
elif run_budget <= 64000:
    _budget_note = f"Large budget (~{_kb}KB): slower first word, more GPU memory."
else:
    _budget_note = (f"Very large budget (~{_kb}KB): needs a 128k-context model and plenty of GPU memory. "
                    "Use 'Reload models' on the Model Switcher tab if memory runs low.")
_budget_note += f" Covers system prompt (~{_sys_t:,} tok) + question + excerpts."
if run_budget < ctx_budget and _model_ctx:
    _mname = _active_meta.name if _active_meta else "This model"
    _budget_note += (f" ⚠️ Capped to {run_budget:,} tokens: {_mname} works with up to {_model_ctx:,} tokens "
                     f"(prompt + answer), and part of that is kept for the answer.")
_budget_hint.markdown(f'<div class="k-hint" style="margin-top:2px">{_budget_note}</div>', unsafe_allow_html=True)

# ==============================================================================
# Sidebar: Search Filters
# ==============================================================================
st.sidebar.markdown("---")
st.sidebar.markdown(side_title("filter", "Search Filters", "#34d399"), unsafe_allow_html=True)
timeframe_choice = st.sidebar.selectbox("Timeframe", TIMEFRAME_CHOICES)
timeframe_label = timeframe_choice
custom_start_ts = custom_end_ts = None

if timeframe_choice == CUSTOM_TIMEFRAME:
    _detected_tz = detect_timezone_name()
    _tz_options = list(dict.fromkeys([_detected_tz] + _COMMON_TIMEZONES))
    _tz_name = st.sidebar.selectbox("Time zone", _tz_options, help="Dates and times below are interpreted in this time zone.")
    _tz = get_zone(_tz_name)
    _now_local = datetime.now(_tz)

    st.session_state.setdefault("tf_start_date", (_now_local - timedelta(days=1)).date())
    st.session_state.setdefault("tf_start_time", (_now_local - timedelta(days=1)).time().replace(second=0, microsecond=0))
    st.session_state.setdefault("tf_end_date", _now_local.date())
    st.session_state.setdefault("tf_end_time", _now_local.time().replace(second=0, microsecond=0))

    st.sidebar.markdown("**From**")
    _c1, _c2 = st.sidebar.columns(2)
    _start_date = _c1.date_input("Start date", key="tf_start_date")
    _start_time = _c2.time_input("Start time", key="tf_start_time", step=60)
    st.sidebar.markdown("**To**")
    _c3, _c4 = st.sidebar.columns(2)
    _end_date = _c3.date_input("End date", key="tf_end_date")
    _end_time = _c4.time_input("End time", key="tf_end_time", step=60)

    _start_dt = datetime.combine(_start_date, _start_time, tzinfo=_tz)
    _end_dt = datetime.combine(_end_date, _end_time, tzinfo=_tz)
    if _start_dt > _end_dt:
        _start_dt, _end_dt = _end_dt, _start_dt
        st.sidebar.caption("↔️ Start was after end, so they were swapped.")
    custom_start_ts = int(_start_dt.timestamp())
    custom_end_ts = int(_end_dt.timestamp()) + 59  # include the whole end minute
    timeframe_label = f"{_start_dt:%b %d, %Y %H:%M} → {_end_dt:%b %d, %Y %H:%M} ({_tz_name})"
    st.sidebar.caption(f"🗓️ {timeframe_label}")

# Dynamically populate Feed dropdown from Qdrant if connected
feed_options = ["(All Feeds)"]
group_options = ["(All Groups)"]
if qdrant_connected and q_client is not None:
    try:
        feed_facet = q_client.facet(collection_name=selected_collection, key="feed", limit=200)
        for hit in feed_facet.hits:
            if hit.value and str(hit.value) not in feed_options:
                feed_options.append(str(hit.value))
        feed_options[1:] = sorted(feed_options[1:])
    except Exception:
        pass
    try:
        group_facet = q_client.facet(collection_name=selected_collection, key="group", limit=100)
        for hit in group_facet.hits:
            if hit.value and str(hit.value) not in group_options:
                group_options.append(str(hit.value))
        group_options[1:] = sorted(group_options[1:])
    except Exception:
        pass

feed_filter = st.sidebar.selectbox("Feed Source", feed_options, help="Filter search results to a specific RSS feed source.")
group_filter = st.sidebar.selectbox("Group / Category", group_options, help="Filter search results to a specific FreshRSS group/folder.")
search_keywords = st.sidebar.text_input("Vector Search Keywords", value="", placeholder="Optional exact keywords...",
                                        help="If provided, the database will search for these exact keywords instead of embedding your long chat prompt.")
st.sidebar.markdown('<div class="k-hint" style="margin-top:-10px">Searches these exact words instead of long prompt.</div>',
                    unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# Memory: what is kept, and buttons to clear it
# ------------------------------------------------------------------------------
st.sidebar.markdown("---")
_hist = st.session_state.get("messages", [])
if st.sidebar.button("🗑️ Clear Chat History", use_container_width=True,
                     help="Removes this tab's questions, answers and the retrieved excerpts kept with them, "
                          "then gives the freed memory back to the system."):
    st.session_state.messages = []
    release_memory()
    st.rerun()
st.sidebar.caption(
    f"Portal: {process_rss_mb() or '?'} MB · AI server: {_health.get('process_rss_mb') or '?'} MB · "
    f"llama-server: {_health.get('llama_rss_mb') or '?'} MB  \n"
    f"Chat history in this tab: {len(_hist)} messages, ~{history_size_mb(_hist):.1f} MB of text and excerpts"
)

# ==============================================================================
# Live Telemetry Cards
# ==============================================================================
col1, col2, col3, col4 = st.columns(4)

_embed_short = {"BAAI/bge-base-en-v1.5": "BGE-Base", "BAAI/bge-small-en-v1.5": "BGE-Small"}.get(
    _current_embed_model, _current_embed_model.split("/")[-1])
_embed_dims = EMBED_DIMS.get(_current_embed_model)
with col1:
    if ollama_connected:
        _sub = f"{_esc(llm_hw)}: LLM • {_esc(embed_hw)}: {_esc(_embed_short)}" + (f" {_embed_dims}d" if _embed_dims else "")
        st.markdown(status_card("Inference Engine (Intel)", _esc(engine_hardware_info), _sub, "on", "cpu"), unsafe_allow_html=True)
    else:
        st.markdown(status_card("Inference Engine (Intel)", "Unreachable", f"No answer from {_esc(ollama_api)}", "off", "cpu"),
                    unsafe_allow_html=True)

with col2:
    is_qdrant = db_engine.startswith("Qdrant")
    is_online = qdrant_connected if is_qdrant else chroma_connected
    engine_name = f"{'Qdrant' if is_qdrant else 'ChromaDB'} ({selected_collection})"
    if is_online:
        st.markdown(status_card(engine_name, "Connected", f"{doc_count:,} records indexed", "on", "database", "#818cf8"),
                    unsafe_allow_html=True)
    else:
        st.markdown(status_card(engine_name, "Disconnected", f"Error: {_esc(qdrant_error or 'unreachable')}", "off", "database", "#818cf8"),
                    unsafe_allow_html=True)

with col3:
    _sw_note = " (switching…)" if _switch_state == "loading" else ""
    _pipe = _health.get("llm_pipeline", "llama.cpp")
    _ctx_txt = f" • {int(_health['llm_max_context']) // 1024}K ctx" if _health.get("llm_max_context") else ""
    st.markdown(status_card("Active LLM Model", _esc(model_label(_current_server_model)) + _sw_note,
                            f"GGUF {_esc(_pipe)}{_ctx_txt}", "", "sparkles", "#c084fc"), unsafe_allow_html=True)

with col4:
    st.markdown(status_card("Search Strategy", "Hybrid (Vector + URL)", f"{_esc(embed_hw)} Embeddings + Exact Match",
                            "", "network", "#34d399"), unsafe_allow_html=True)

# Quick Suggestion Chips
st.markdown(f'<div style="display:flex;align-items:center;gap:8px;margin:22px 0 8px;font-size:.85rem;color:#cbd5e1">'
            f'{icon("sparkles", "#a78bfa", 16)}Suggested Research Topics:</div>', unsafe_allow_html=True)
preset_query = None
with st.container(key="chips"):
    chip_col1, chip_col2, chip_col3, chip_col4 = st.columns(4)
    if chip_col1.button("🏛️ Minnesota Politics", use_container_width=True):
        preset_query = "Provide a briefing on recent Minnesota state politics, legislative developments, and government actions based on the reporting from the Star Tribune, Minnesota Reformer, and Session Daily."
    if chip_col2.button("🛡️ Cybersecurity & CVEs", use_container_width=True):
        preset_query = "What are the latest high-impact cyber attacks, malware, and critical vulnerabilities reported by The Hacker News?"
    if chip_col3.button("🚀 SpaceX & Tech", use_container_width=True):
        preset_query = "Summarize the recent tweets and posts from Elon Musk regarding SpaceX launches and tech updates."
    if chip_col4.button("📈 Economy & Oil Markets", use_container_width=True):
        preset_query = "What are the latest reports and discussions regarding oil prices, shipping in the Strait of Hormuz, and economic indicators?"
st.markdown('<hr style="border-color:#1c2638;margin:14px 0 6px">', unsafe_allow_html=True)

# ==============================================================================
# Chat Interface & Persistent History
# ==============================================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display conversation history
for _i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg.get("sources"):
            with st.expander(f"🔍 Retrieved {len(msg['sources'])} Context Excerpts", expanded=False):
                for s in msg["sources"]:
                    title = s.get("title", "Source Excerpt")
                    url = s.get("url", "")
                    date = s.get("date", "")
                    feed = s.get("feed", "")
                    header = f"**[{title}]({url})**" if url else f"**{title}**"
                    meta_tags = []
                    if feed:
                        meta_tags.append(feed)
                    if date:
                        meta_tags.append(date)
                    if meta_tags:
                        header += f" *({' • '.join(meta_tags)})*"
                    st.markdown(header)
                    st.caption(s.get("text", ""))
                    st.divider()
        st.markdown(msg["content"])
        render_query_stats(msg.get("stats"))
        if msg["role"] == "assistant":
            _q = msg.get("query") or next((m["content"] for m in reversed(st.session_state.messages[:_i]) if m["role"] == "user"), "")
            html_download_button(_q, msg["content"], msg.get("sources"), msg.get("stats"), key=f"dl_hist_{_i}")

# Welcome panel until the first question
if not st.session_state.messages and not preset_query:
    st.markdown(
        f'<div class="k-welcome"><div class="k-welcome-logo">{icon("zap", CYAN, 28)}</div>'
        '<h3>Welcome to K13 Intelligence Hub</h3>'
        '<p>Ask anything: llama.cpp chat on the Intel Arc GPU, OpenVINO embeddings on the NPU, Qdrant neural search.</p>'
        f'<ul><li>• {_esc(llm_hw)}: INT4 LLM Pipeline ({_esc(model_label(_current_server_model))})</li>'
        f'<li>• {_esc(embed_hw)}: {_esc(_embed_short)} {_embed_dims or ""}-dim Vector Embeddings</li>'
        '<li>• Grounded citations with direct source links</li></ul></div>', unsafe_allow_html=True)

# Process input
user_input = st.chat_input("Ask about breaking events, summaries, or specific topics (e.g. gas prices, Minnesota politics)...")
active_query = preset_query if preset_query else user_input

if active_query:
    st.session_state.messages.append({"role": "user", "content": active_query})
    with st.chat_message("user"):
        st.markdown(active_query)

    retrieved_docs = []
    retrieved_meta = []

    # 1. Embed query & retrieve relevant news chunks
    with st.spinner(f"Executing search against {db_engine}..."):
        try:
            # Check for explicit URLs for exact matching
            detected_urls = re.findall(r'https?://[^\s"\'<>]+', active_query)
            exact_docs = []
            exact_meta = []

            # URL Lookup in Qdrant
            if db_engine.startswith("Qdrant") and qdrant_connected and q_client is not None and detected_urls:
                for target_url in detected_urls:
                    exact_url = target_url.rstrip('/.,);')
                    try:
                        pts, _ = q_client.scroll(
                            collection_name=selected_collection,
                            scroll_filter=Filter(must=[FieldCondition(key="url", match=MatchValue(value=exact_url))]),
                            limit=3,
                            with_payload=True
                        )
                        for pt in pts:
                            p = pt.payload or {}
                            t = p.get("text", p.get("text_snippet", p.get("summary", "")))
                            if t and t not in exact_docs:
                                exact_docs.append(t)
                                exact_meta.append({
                                    "title": p.get("title", "Exact Match"),
                                    "date": p.get("published_at", ""),
                                    "url": p.get("url", exact_url),
                                    "feed": p.get("feed", "Exact URL Match")
                                })
                    except Exception:
                        pass

            # Determine vector embedding input
            embed_input = search_keywords if search_keywords.strip() else active_query

            # Generate embedding via Ollama
            _t_embed0 = time.perf_counter()
            try:
                emb_resp = ollama_client.embed(model=_current_embed_model, input=embed_input)
                query_vector = emb_resp["embeddings"][0]
            except AttributeError:
                emb_resp = ollama_client.embeddings(model=_current_embed_model, prompt=embed_input)
                query_vector = emb_resp["embedding"]
            _t_embed1 = time.perf_counter()

            if db_engine.startswith("Qdrant") and qdrant_connected and q_client is not None:
                # Build Qdrant Filter
                q_must = []
                if feed_filter and feed_filter != "(All Feeds)":
                    q_must.append(FieldCondition(key="feed", match=MatchValue(value=feed_filter)))

                if group_filter and group_filter != "(All Groups)":
                    q_must.append(FieldCondition(key="group", match=MatchValue(value=group_filter)))

                tf_gte, tf_lte = resolve_timeframe(timeframe_choice, custom_start_ts, custom_end_ts)
                if tf_gte is not None or tf_lte is not None:
                    q_must.append(FieldCondition(key="published_at", range=Range(gte=tf_gte, lte=tf_lte)))

                q_filter = Filter(must=q_must) if q_must else None

                search_results = q_client.query_points(
                    collection_name=selected_collection,
                    query=query_vector,
                    query_filter=q_filter,
                    limit=top_k
                ).points

                # If filters returned nothing but a filter was active, retry without filter
                filters_were_active = q_filter is not None
                if not search_results and filters_were_active and timeframe_choice != CUSTOM_TIMEFRAME:
                    active_filter_desc = []
                    if feed_filter and feed_filter != "(All Feeds)": active_filter_desc.append(f"Feed: '{feed_filter}'")
                    if group_filter and group_filter != "(All Groups)": active_filter_desc.append(f"Group: '{group_filter}'")
                    if timeframe_choice != "All Time": active_filter_desc.append(f"Timeframe: {timeframe_label}")
                    st.warning(
                        f"⚠️ **No results matched your active filters** ({', '.join(active_filter_desc)}).  "
                        "Retrying without filters. The 'group' field will be populated on the next RSS sync run."
                    )
                    search_results = q_client.query_points(
                        collection_name=selected_collection,
                        query=query_vector,
                        limit=top_k
                    ).points

                if not search_results and timeframe_choice == CUSTOM_TIMEFRAME:
                    st.info(f"No articles were published in the selected range: {timeframe_label}.")

                for pt in search_results:
                    payload = pt.payload or {}
                    text = payload.get("text", payload.get("text_snippet", payload.get("summary", "")))
                    if text:
                        retrieved_docs.append(text)
                        raw_pub = payload.get("published_at", "")
                        if isinstance(raw_pub, (int, float)) and raw_pub > 0:
                            try:
                                from datetime import datetime, timezone
                                pub_date = datetime.fromtimestamp(raw_pub, tz=timezone.utc).strftime("%b %d, %Y")
                            except Exception:
                                pub_date = str(raw_pub)
                        else:
                            pub_date = str(raw_pub) if raw_pub else ""
                        retrieved_meta.append({
                            "title": payload.get("title", f"Record {pt.id}"),
                            "date": pub_date,
                            "url": payload.get("url", ""),
                            "feed": payload.get("feed", payload.get("filename", "Qdrant Index"))
                        })

            # Query ChromaDB
            elif db_engine.startswith("ChromaDB") and chroma_col is not None:
                search_results = chroma_col.query(
                    query_embeddings=[query_vector],
                    n_results=top_k
                )
                retrieved_docs = search_results["documents"][0] if search_results["documents"] else []
                retrieved_meta = search_results["metadatas"][0] if search_results["metadatas"] else []

            # Prepend exact URL matches
            if exact_docs:
                for edoc, emeta in zip(reversed(exact_docs), reversed(exact_meta)):
                    if edoc not in retrieved_docs:
                        retrieved_docs.insert(0, edoc)
                        retrieved_meta.insert(0, emeta)

        except Exception as e:
            st.error(f"Search error: {e}")

    # Display assistant response container
    with st.chat_message("assistant"):
        if retrieved_docs:
            with st.expander(f"🔍 Retrieved {len(retrieved_docs)} Context Excerpts", expanded=False):
                for idx, (doc, meta) in enumerate(zip(retrieved_docs, retrieved_meta)):
                    title = meta.get("title", meta.get("source", f"Excerpt {idx+1}"))
                    timestamp = meta.get("date", meta.get("published", ""))
                    url = meta.get("url", "")
                    feed = meta.get("feed", "")
                    header = f"**[{title}]({url})**" if url else f"**{title}**"
                    meta_tags = []
                    if feed:
                        meta_tags.append(feed)
                    if timestamp:
                        meta_tags.append(timestamp)
                    if meta_tags:
                        header += f" *({' • '.join(meta_tags)})*"
                    st.markdown(header)
                    st.caption(doc)
                    st.divider()
        else:
            st.warning(
                f"⚠️ **No matching context retrieved** from {selected_collection} "
                f"(Total records indexed: {doc_count:,}). Generating answer without RAG context."
            )

        system_prompt = SYSTEM_PROMPT

        # Fit the whole prompt (system prompt + question + excerpts) into the Prompt Token Allowance.
        augmented_user_prompt, _prompt_info = fit_prompt_exact(ollama_api, system_prompt, active_query,
                                                               retrieved_docs, retrieved_meta, run_budget)
        if retrieved_docs:
            _ctx_stats = context_stats(retrieved_docs, _prompt_info["used"], _prompt_info["limit"],
                                       _prompt_info["excerpt_budget"], EXCERPT_STORED_MAX)
            if _prompt_info["trimmed"]:
                _cut = _prompt_info["limit"]
                st.caption(f"ℹ️ The ~{run_budget:,}-token prompt budget fits {_prompt_info['used']} of "
                           f"{len(retrieved_docs)} excerpts, sent whole in order of relevance"
                           + (f" (the last one cut to {_cut:,} characters)" if _cut else "") + "; the rest were left out.")
        if _prompt_info["question_trimmed"]:
            st.caption("ℹ️ The question was very long, so its middle was shortened to fit the prompt budget.")

        _t_search_end = time.perf_counter()
        _ctx_stats = locals().get('_ctx_stats') or {}
        _final_chunk = {}
        _t_first = None
        # Stream response from Ollama (without importing pandas)
        message_placeholder = st.empty()
        full_response = ""
        raw_response = ""

        try:
            stream = ollama_client.chat(
                model=_current_server_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": augmented_user_prompt}
                ],
                stream=True
            )

            _t_gen0 = time.perf_counter()
            for chunk in stream:
                if _t_first is None and chunk["message"]["content"]:
                    _t_first = time.perf_counter()
                if chunk.get("done"):
                    _final_chunk = dict(chunk) if not hasattr(chunk, "model_dump") else chunk.model_dump()
                raw_response += chunk["message"]["content"]
                full_response, thinking = strip_thinking(raw_response, streaming=True)
                if full_response:
                    message_placeholder.markdown(full_response + "▌")
                elif thinking or raw_response:
                    message_placeholder.markdown("💭 *Thinking…*")

            full_response, still_thinking = strip_thinking(raw_response)
            if not full_response:
                if still_thinking:
                    full_response = ("⚠️ The model spent its entire response on internal reasoning and never wrote an answer. "
                                     "Lower 'Excerpts to Retrieve (Top K)', ask a narrower question, or pick a non-reasoning model "
                                     "(Phi-4 Mini, Llama 3.2 3B).")
                else:
                    full_response = "⚠️ The model produced no answer. Try again or pick a different model."
            message_placeholder.markdown(full_response)
        except Exception as e:
            _es = str(e)
            if any(x in _es for x in ("peer closed connection", "incomplete chunked read", "RemoteProtocolError",
                                      "Connection refused", "Server disconnected")):
                full_response = (f"⚠️ The chat engine (llama.cpp) stopped while answering (prompt ≈{_prompt_info.get('total', 0):,} "
                                 "tokens). It most likely ran out of GPU memory and is restarting, which takes a minute "
                                 "or two. Lower the Prompt Token Allowance, then ask again.\n\nDetails: {_es}")
            else:
                full_response = f"⚠️ Generation error from the chat engine (llama.cpp): {_es}"
            message_placeholder.error(full_response)

        # Save to session history
        sources_to_save = [
            {
                "title": meta.get("title", f"Excerpt {i+1}"),
                "url": meta.get("url", ""),
                "date": meta.get("date", ""),
                "feed": meta.get("feed", ""),
                "text": doc
            }
            for i, (doc, meta) in enumerate(zip(retrieved_docs, retrieved_meta))
        ]
        _t_end = time.perf_counter()
        _gen_t0 = locals().get('_t_gen0', _t_search_end)
        _gen_s = max(_t_end - _gen_t0, 1e-9)
        _out = _final_chunk.get("eval_count")
        _in = _final_chunk.get("prompt_eval_count")
        _exact = bool(_out)
        if not _out:
            _out = int(len(raw_response) / CHARS_PER_TOKEN)
        if not _in:
            _in = int((len(system_prompt) + len(augmented_user_prompt)) / CHARS_PER_TOKEN)
        _ttft = (_final_chunk.get("prompt_eval_duration") or 0) / 1e9 or ((_t_first - _gen_t0) if _t_first else _gen_s)
        _decode_s = (_final_chunk.get("eval_duration") or 0) / 1e9 or max(_gen_s - _ttft, 1e-9)
        _thinking_chars = max(len(raw_response) - len(full_response), 0)
        query_stats = {
            # the model the AI server says answered (it reports the loaded one), not the name the portal sent
            "model": _final_chunk.get("model") or _current_server_model,
            "gen": {
                "tps": _out / _decode_s,
                "out_tokens": _out, "in_tokens": _in, "ttft_s": _ttft,
                "exact": _exact, "device": _final_chunk.get("device") or llm_hw,
                "stop": _final_chunk.get("done_reason", "?"),
                "thinking_chars": _thinking_chars,
            },
            "retrieval": dict(_ctx_stats, top_k=top_k),
            "prompt": _prompt_info,
            "timing": {
                "embed_s": _t_embed1 - _t_embed0 if '_t_embed1' in locals() else 0,
                "search_s": _t_search_end - _t_embed1 if '_t_embed1' in locals() else 0,
                "gen_s": _gen_s, "total_s": _t_end - _t_embed0 if '_t_embed0' in locals() else _gen_s,
            },
        }
        render_query_stats(query_stats)
        html_download_button(active_query, full_response, sources_to_save, query_stats, key=f"dl_live_{len(st.session_state.messages)}")
        try:
            _log = os.getenv("QUERY_STATS_LOG", "").strip()
            if _log:
                import json as _json
                os.makedirs(os.path.dirname(_log) or ".", exist_ok=True)
                with open(_log, "a", encoding="utf-8") as _f:
                    _f.write(_json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "query": active_query, **query_stats}) + "\n")
        except Exception:
            pass
        st.session_state.messages.append({
            "role": "assistant",
            "content": full_response,
            "sources": sources_to_save,
            "query": active_query,
            "stats": query_stats
        })
