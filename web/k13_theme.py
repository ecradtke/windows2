"""Shared look and navigation for every page of the K13 portal.

Layout: a sticky top bar (brand, page tabs, GPU/NPU pill), the RAG page's sidebar, and dark
cards. The colors are pinned two ways so the portal looks the same in every browser:
  1. web/.streamlit/config.toml sets Streamlit's own theme to a fixed dark palette, so widgets
     (inputs, sliders, the chat box, the sidebar) are dark no matter what the browser prefers.
  2. The CSS below paints the backgrounds and text with explicit colors and declares
     `color-scheme: dark`, and none of it depends on `prefers-color-scheme`.
"""
import html
import os

import requests
import streamlit as st

# Palette (keep in sync with web/.streamlit/config.toml)
BG_DEEP = "#030712"
PANEL = "#070d1c"
CARD = "#0b1221"
BORDER = "#1c2638"
TEXT = "#e5e7eb"
TEXT_MUTED = "#94a3b8"
ACCENT = "#5b45f5"
CYAN = "#38bdf8"

OPENVINO_URL = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")

# (path, label, material icon). Order = order of the tabs in the top bar.
PAGES = [
    ("app.py", "Intelligence RAG", ":material/sensors:"),
    ("pages/models.py", "Model Switcher", ":material/memory:"),
    ("pages/brief.py", "Daily Brief", ":material/description:"),
    ("pages/services.py", "k13ctl Services", ":material/dns:"),
    ("pages/config.py", "Config (.env)", ":material/settings:"),
]

# Lucide-style line icons (inline SVG, so they work offline)
_ICON_PATHS = {
    "zap": '<path d="M13 2 3 14h9l-1 8 10-12h-9l1-8z"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/>'
           '<path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/>',
    "sparkles": '<path d="M12 3l1.8 5.4L19 10l-5.2 1.6L12 17l-1.8-5.4L5 10l5.2-1.6z"/><path d="M19 3v4M17 5h4M5 17v3M3.5 18.5h3"/>',
    "network": '<rect x="16" y="16" width="6" height="6" rx="1"/><rect x="2" y="16" width="6" height="6" rx="1"/>'
               '<rect x="9" y="2" width="6" height="6" rx="1"/><path d="M5 16v-3a1 1 0 0 1 1-1h12a1 1 0 0 1 1 1v3M12 12V8"/>',
    "sliders": '<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"/>',
    "filter": '<path d="M22 3H2l8 9.5V19l4 2v-8.5z"/>',
    "server": '<rect x="2" y="2" width="20" height="8" rx="2"/><rect x="2" y="14" width="20" height="8" rx="2"/>'
              '<path d="M6 6h.01M6 18h.01"/>',
    "terminal": '<path d="m4 17 6-6-6-6M12 19h8"/>',
    "layers": '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 17 10 5 10-5M2 12l10 5 10-5"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M16 13H8M16 17H8M10 9H8"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 '
                '1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1'
                'a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1'
                'a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 '
                '1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z"/>',
    "brain": '<path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z"/>'
             '<path d="M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77 4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z"/><path d="M12 5v13"/>',
}


def icon(name: str, color: str = CYAN, size: int = 18) -> str:
    return (f'<svg class="k-ico" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{_ICON_PATHS.get(name, "")}</svg>')


_CSS = f"""
<style>
    :root {{ color-scheme: dark; }}

    /* Page background and base text, on every page, whatever the browser prefers */
    html, body, .stApp, [data-testid="stAppViewContainer"] {{
        background: {BG_DEEP} !important;
        color: {TEXT} !important;
    }}
    [data-testid="stHeader"] {{ background: transparent !important; height: 0 !important; }}
    [data-testid="stDecoration"] {{ display: none; }}
    [data-testid="stBottom"], [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] {{ background: {BG_DEEP} !important; }}
    .block-container {{ padding: 0 2rem 2rem 2rem !important; max-width: 100%; }}

    /* ---------------------------------------------------------------- top bar */
    .st-key-k13_topnav {{
        position: sticky; top: 0; z-index: 990;
        background: rgba(3, 7, 18, 0.97);
        /* full-bleed bar: paint the background past the content edges */
        box-shadow: 0 0 0 100vmax rgba(3, 7, 18, 0.97); clip-path: inset(0 -100vmax);
        margin: 0 0 18px 0; padding: 10px 0;
        backdrop-filter: blur(10px);
    }}
    .st-key-k13_topnav::after {{ content: ""; position: absolute; left: -100vmax; right: -100vmax; bottom: 0;
        border-bottom: 1px solid {BORDER}; }}
    .k-brand {{ display: flex; align-items: center; gap: 12px; white-space: nowrap; }}
    .k-brand-logo {{
        width: 40px; height: 40px; border-radius: 11px; display: flex; align-items: center; justify-content: center;
        border: 1.5px solid #6d5cf6; background: rgba(91, 69, 245, 0.12); box-shadow: 0 0 14px rgba(91, 69, 245, .35);
    }}
    .k-brand-title {{ font-size: 1.2rem; font-weight: 700; line-height: 1.1;
        background: linear-gradient(90deg, {CYAN} 0%, #a78bfa 100%);
        -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; }}
    .k-brand-badge {{ font-size: .62rem; font-weight: 700; letter-spacing: .06em; color: {CYAN};
        border: 1px solid rgba(56, 189, 248, .45); background: rgba(56, 189, 248, .1);
        border-radius: 999px; padding: 2px 8px; margin-left: 6px; vertical-align: middle; -webkit-text-fill-color: {CYAN}; }}
    .k-brand-sub {{ font-size: .74rem; color: {TEXT_MUTED}; margin-top: 3px; }}
    .k-hwpill {{ display: inline-flex; align-items: center; gap: 6px; white-space: nowrap;
        font: 600 .68rem ui-monospace, SFMono-Regular, Menlo, monospace; color: {TEXT_MUTED};
        border: 1px solid {BORDER}; background: {CARD}; border-radius: 9px; padding: 7px 12px; float: right; }}
    .k-hwpill b {{ color: {CYAN}; }} .k-hwpill i {{ color: #c084fc; font-style: normal; font-weight: 700; }}

    /* columns size to their content: brand, tabs, then the pill pushed to the right */
    .st-key-k13_topnav [data-testid="stHorizontalBlock"] {{ flex-wrap: nowrap; gap: 4px; }}
    .st-key-k13_topnav [data-testid="stColumn"] {{ flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; }}
    .st-key-k13_topnav [data-testid="stColumn"]:first-child {{ margin-right: 18px; }}
    .st-key-k13_topnav [data-testid="stColumn"]:last-child {{ margin-left: auto; }}

    /* Page tabs (st.page_link) */
    .st-key-k13_topnav [data-testid="stPageLink"] a {{
        border-radius: 9px; padding: 6px 12px; border: 1px solid transparent; white-space: nowrap;
        background: transparent; justify-content: center;
    }}
    .st-key-k13_topnav [data-testid="stPageLink"] a p,
    .st-key-k13_topnav [data-testid="stPageLink"] a span {{ color: #cbd5e1 !important; font-weight: 600; font-size: .9rem; white-space: nowrap; }}
    .st-key-k13_topnav [data-testid="stPageLink"] a:hover {{ background: rgba(91, 69, 245, .14); }}
    .st-key-k13_topnav [data-testid="stPageLink"] a[aria-current="page"],
    .st-key-k13_topnav [data-testid="stPageLink-NavLink"][aria-current="page"] {{
        background: {ACCENT}; box-shadow: 0 0 18px rgba(91, 69, 245, .45);
    }}
    .st-key-k13_topnav [data-testid="stPageLink"] a[aria-current="page"] p,
    .st-key-k13_topnav [data-testid="stPageLink"] a[aria-current="page"] span {{ color: #fff !important; }}

    /* ---------------------------------------------------------------- sidebar */
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div {{ background: {PANEL} !important; color: {TEXT} !important; }}
    [data-testid="stSidebar"] {{ border-right: 1px solid {BORDER}; }}
    [data-testid="stSidebar"] hr {{ border-color: {BORDER}; margin: 18px 0; }}
    [data-testid="stSidebar"] label p {{ font-weight: 600; font-size: .82rem; color: {TEXT}; }}
    .k-side-title {{ display: flex; align-items: center; justify-content: space-between;
        font-size: .8rem; font-weight: 700; letter-spacing: .07em; text-transform: uppercase; color: #cbd5e1; margin: 4px 0 10px; }}
    .k-side-title span {{ display: flex; align-items: center; gap: 8px; }}
    .k-side-title a {{ font-size: .72rem; letter-spacing: 0; text-transform: none; color: #818cf8 !important; text-decoration: underline; }}
    .k-row {{ display: flex; align-items: center; justify-content: space-between; margin: 6px 0 -6px; }}
    .k-row-label {{ font-weight: 600; font-size: .8rem; }}
    .k-badge {{ font: 600 .68rem ui-monospace, SFMono-Regular, Menlo, monospace; color: #7dd3fc;
        border: 1px solid {BORDER}; background: #0b1730; border-radius: 6px; padding: 2px 6px; }}
    [data-testid="stSidebar"] [data-testid="stSliderThumbValue"],
    [data-testid="stSidebar"] [data-testid="stSliderTickBarMin"],
    [data-testid="stSidebar"] [data-testid="stSliderTickBarMax"] {{ display: none; }}
    .k-row-label, .k-badge {{ white-space: nowrap; }}
    .k-hint {{ font-size: .72rem; color: {TEXT_MUTED}; margin-top: -8px; margin-bottom: 6px; }}
    [data-testid="stSidebar"] .st-key-ctx_presets div.stButton > button {{
        padding: 2px 0; min-height: 28px; font: 600 .66rem ui-monospace, SFMono-Regular, Menlo, monospace;
    }}
    [data-testid="stSidebar"] .st-key-ctx_presets [data-testid="stHorizontalBlock"] {{ gap: 6px; }}
    [data-testid="stSidebar"] .st-key-ctx_presets [data-testid="stColumn"] {{ min-width: 0 !important; }}

    /* ---------------------------------------------------------------- text */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
    .stApp p, .stApp li, .stApp label, .stApp span {{ color: inherit; }}
    .stApp a {{ color: #7dd3fc; }}
    [data-testid="stCaptionContainer"], .stApp small {{ color: {TEXT_MUTED} !important; }}
    .stApp code {{ background: rgba(30, 41, 59, 0.8) !important; color: #e2e8f0 !important; }}
    .stApp pre {{ background: #050a17 !important; color: #e2e8f0 !important; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}

    /* Expanders and bordered containers (cards built with st.container(border=True)) */
    [data-testid="stExpander"] details {{ background: {CARD}; border-color: {BORDER} !important; border-radius: 12px; }}
    [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {{ border-radius: 14px; }}
    div[class*="st-key-card_"] {{
        background: {CARD}; border: 1px solid {BORDER} !important; border-radius: 14px; padding: 18px 20px !important;
    }}

    /* ---------------------------------------------------------------- page heading */
    .k-page-title {{ display: flex; align-items: center; gap: 10px; font-size: 1.65rem; font-weight: 700; margin: 6px 0 2px;
        background: linear-gradient(90deg, {CYAN} 0%, #a78bfa 60%, #c084fc 100%);
        -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; }}
    .k-page-sub {{ color: {TEXT_MUTED}; font-size: .92rem; margin-bottom: 18px; }}
    .k-section {{ display: flex; align-items: center; gap: 8px; font-size: 1.15rem; font-weight: 700; margin: 22px 0 2px; }}

    /* ---------------------------------------------------------------- status cards */
    .k-card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 14px; padding: 16px 18px; height: 100%; }}
    .k-card-head {{ display: flex; justify-content: space-between; align-items: center; }}
    .k-label {{ font-size: .74rem; font-weight: 600; letter-spacing: .07em; text-transform: uppercase; color: {TEXT_MUTED}; }}
    .k-value {{ font-size: 1.22rem; font-weight: 700; color: #f8fafc; margin-top: 8px; display: flex; align-items: center; gap: 8px;
        overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
    .k-sub {{ font: .72rem ui-monospace, SFMono-Regular, Menlo, monospace; color: {TEXT_MUTED}; margin-top: 8px; line-height: 1.55; }}
    .k-dot {{ height: 10px; width: 10px; border-radius: 50%; display: inline-block; flex: none; }}
    .k-dot.on {{ background: #10b981; box-shadow: 0 0 8px #10b981; }}
    .k-dot.off {{ background: #e11d48; box-shadow: 0 0 8px #e11d48; }}
    .k-dot.wait {{ background: #f59e0b; box-shadow: 0 0 8px #f59e0b; }}
    .k-dot.idle {{ background: #64748b; }}
    /* older class names, still used by a few messages */
    .status-dot {{ height: 9px; width: 9px; border-radius: 50%; display: inline-block; margin-right: 6px; }}
    .status-online {{ background-color: #10b981; box-shadow: 0 0 8px #10b981; }}
    .status-offline {{ background-color: #ef4444; box-shadow: 0 0 8px #ef4444; }}
    .status-pending {{ background-color: #f59e0b; box-shadow: 0 0 8px #f59e0b; }}
    .status-idle {{ background-color: #64748b; }}

    /* pills and tags */
    .k-pill {{ display: inline-flex; align-items: center; gap: 6px; font-size: .78rem; font-weight: 600;
        border-radius: 999px; padding: 4px 11px; white-space: nowrap; }}
    .k-pill.on {{ color: #34d399; background: rgba(16, 185, 129, .12); border: 1px solid rgba(16, 185, 129, .45); }}
    .k-pill.off {{ color: #fb7185; background: rgba(225, 29, 72, .14); border: 1px solid rgba(225, 29, 72, .5); }}
    .k-pill.wait {{ color: #fbbf24; background: rgba(245, 158, 11, .12); border: 1px solid rgba(245, 158, 11, .45); }}
    .k-pill.idle {{ color: {TEXT_MUTED}; background: rgba(100, 116, 139, .14); border: 1px solid rgba(100, 116, 139, .45); }}
    .k-tag {{ display: inline-block; font-size: .68rem; font-weight: 600; border-radius: 5px; padding: 2px 7px; margin-left: 6px;
        vertical-align: middle; }}
    .k-tag.reasoning {{ color: #e9d5ff; background: rgba(147, 51, 234, .35); border: 1px solid rgba(168, 85, 247, .6); }}
    .k-tag.coding {{ color: #bae6fd; background: rgba(14, 116, 144, .35); border: 1px solid rgba(56, 189, 248, .5); }}
    .k-tag.general {{ color: #c7d2fe; background: rgba(67, 56, 202, .3); border: 1px solid rgba(129, 140, 248, .5); }}
    .k-tag.heavy {{ color: #fecdd3; background: rgba(190, 18, 60, .28); border: 1px solid rgba(251, 113, 133, .5); }}
    .k-tag.rec {{ color: #7dd3fc; background: rgba(8, 47, 73, .6); border: 1px solid rgba(56, 189, 248, .35); }}
    .k-tag.active {{ color: #34d399; background: rgba(6, 78, 59, .5); border: 1px solid rgba(16, 185, 129, .5); }}
    .k-unit {{ font: .68rem ui-monospace, SFMono-Regular, Menlo, monospace; color: #cbd5e1; border: 1px solid {BORDER};
        background: #060b17; border-radius: 6px; padding: 3px 7px; margin-left: 8px; vertical-align: middle; }}
    .k-size {{ font: 700 .74rem ui-monospace, SFMono-Regular, Menlo, monospace; color: #e2e8f0; border: 1px solid #334155;
        background: #060b17; border-radius: 6px; padding: 3px 8px; float: right; }}

    /* info grid inside a service card */
    .k-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px 16px; background: #070d1b;
        border: 1px solid {BORDER}; border-radius: 10px; padding: 12px 14px; margin: 12px 0 4px; }}
    .k-grid .l {{ font-size: .64rem; letter-spacing: .06em; text-transform: uppercase; color: {TEXT_MUTED}; }}
    .k-grid .v {{ font: .8rem ui-monospace, SFMono-Regular, Menlo, monospace; color: #f1f5f9; margin-top: 2px; }}

    /* chips (suggested topics) */
    .st-key-chips div.stButton > button {{ justify-content: flex-start; background: {CARD}; border-color: {BORDER};
        color: #e2e8f0; font-weight: 600; }}

    /* welcome / empty state */
    .k-welcome {{ text-align: center; padding: 70px 0 40px; }}
    .k-welcome-logo {{ width: 62px; height: 62px; margin: 0 auto 18px; border-radius: 14px; display: flex; align-items: center;
        justify-content: center; background: #141a3a; border: 1px solid #2b3366; }}
    .k-welcome h3 {{ font-size: 1.15rem; font-weight: 700; margin: 0 0 8px; }}
    .k-welcome p {{ color: #cbd5e1; font-size: .92rem; margin: 0 auto; max-width: 460px; }}
    .k-welcome ul {{ list-style: none; padding: 0; margin: 16px 0 0; color: {TEXT_MUTED}; font-size: .78rem; line-height: 1.8; }}

    /* Excerpt box */
    .excerpt-card {{ background: {CARD}; border-left: 3px solid {ACCENT}; border-radius: 6px; padding: 10px 14px; margin-bottom: 12px; }}

    /* ---------------------------------------------------------------- buttons */
    div.stButton > button, div.stDownloadButton > button {{
        border-radius: 8px; border: 1px solid {BORDER}; background: #111a2c; color: #cbd5e1;
        transition: all 0.15s ease; padding: 6px 14px; font-size: 0.84rem;
    }}
    div.stButton > button:hover, div.stDownloadButton > button:hover {{ border-color: {ACCENT}; color: #fff; background: rgba(91, 69, 245, .2); }}
    div.stButton > button[kind="primary"], div.stButton > button[data-testid="stBaseButton-primary"] {{
        background: {ACCENT}; border-color: {ACCENT}; color: #fff; box-shadow: 0 0 14px rgba(91, 69, 245, .35);
    }}
    div.stButton > button[kind="primary"] p {{ color: #fff !important; }}
    div[class*="st-key-go_"] div.stButton > button {{ background: #047857; border-color: #059669; color: #ecfdf5; }}
    div[class*="st-key-stop_"] div.stButton > button {{ background: #7f1d1d; border-color: #b91c1c; color: #fee2e2; }}

    /* chat input */
    [data-testid="stChatInput"] {{ background: {CARD} !important; border: 1px solid {BORDER} !important; border-radius: 14px !important; }}
    [data-testid="stChatInput"] textarea {{ color: {TEXT} !important; }}
    [data-testid="stChatInputSubmitButton"] {{ background: {ACCENT} !important; border-radius: 9px !important; }}
</style>
"""

_HIDE_SIDEBAR = """
<style>
    [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"],
    [data-testid="collapsedControl"] { display: none !important; }
</style>
"""


def apply_theme(sidebar: bool = False) -> None:
    """Inject the portal's CSS. Call right after st.set_page_config on every page.
    Only the RAG page has a sidebar; the others hide it so they use the full width."""
    st.markdown(_CSS + ("" if sidebar else _HIDE_SIDEBAR), unsafe_allow_html=True)


@st.cache_data(ttl=10, show_spinner=False)
def server_health(url: str = OPENVINO_URL):
    """/healthz of the OpenVINO server (cached 10 s so every page and the top bar share one call)."""
    try:
        r = requests.get(f"{url}/healthz", timeout=3)
        if r.ok:
            return r.json()
    except Exception:
        pass
    return None


def top_nav() -> None:
    """Sticky top bar: brand, a tab per page, and the live GPU/NPU devices."""
    h = server_health()
    if h:
        pill = (f'<span class="k-dot on"></span>GPU: <b>{html.escape(str(h.get("llm_hardware", "?")))}</b>'
                f' &bull; NPU: <i>{html.escape(str(h.get("embed_hardware", "?")))}</i>')
    else:
        pill = '<span class="k-dot off"></span>OpenVINO server offline'
    with st.container(key="k13_topnav"):
        cols = st.columns([2.5, 1.45, 1.4, 1.15, 1.45, 1.3, 1.75], vertical_alignment="center", gap="small")
        cols[0].markdown(
            f'<div class="k-brand"><div class="k-brand-logo">{icon("zap", CYAN, 22)}</div><div>'
            f'<div class="k-brand-title">K13 AI Hub<span class="k-brand-badge">UBUNTU DESKTOP</span></div>'
            f'<div class="k-brand-sub">Native OpenVINO &bull; GPU LLM + NPU Embeddings</div></div></div>',
            unsafe_allow_html=True)
        for col, (path, label, ico) in zip(cols[1:6], PAGES):
            with col:
                st.page_link(path, label=label, icon=ico)
        cols[6].markdown(f'<div class="k-hwpill">{pill}</div>', unsafe_allow_html=True)


# Kept for older pages/imports: the top bar replaces the old row of links.
nav_links = top_nav


def page_title(icon_name: str, title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="k-page-title">{icon(icon_name, CYAN, 26)}{html.escape(title)}</div>'
                + (f'<div class="k-page-sub">{subtitle}</div>' if subtitle else ""), unsafe_allow_html=True)


def section(icon_name: str, title: str, color: str = "#a78bfa") -> None:
    st.markdown(f'<div class="k-section">{icon(icon_name, color, 20)}{html.escape(title)}</div>', unsafe_allow_html=True)


def status_card(label: str, value: str, sub: str = "", dot: str = "", icon_name: str = "", icon_color: str = CYAN) -> str:
    """HTML for one status card. `value` and `sub` may contain HTML; pass escaped text."""
    dot_html = f'<span class="k-dot {dot}"></span>' if dot else ""
    ico = icon(icon_name, icon_color, 17) if icon_name else ""
    return (f'<div class="k-card"><div class="k-card-head"><span class="k-label">{html.escape(label)}</span>{ico}</div>'
            f'<div class="k-value">{dot_html}{value}</div>' + (f'<div class="k-sub">{sub}</div>' if sub else "") + '</div>')


def side_title(icon_name: str, title: str, color: str = CYAN, link: str = "") -> str:
    return (f'<div class="k-side-title"><span>{icon(icon_name, color, 16)}{html.escape(title)}</span>{link}</div>')


def header(title: str, subtitle: str) -> None:
    """Old big header box, kept so older code keeps working."""
    st.markdown(f'<div class="k-page-title">{title}</div><div class="k-page-sub">{subtitle}</div>', unsafe_allow_html=True)
