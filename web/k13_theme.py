"""Shared look and navigation for every page of the K13 portal.

The colors are pinned two ways so the portal looks the same in every browser:
  1. web/.streamlit/config.toml sets Streamlit's own theme to a fixed dark palette, so widgets
     (inputs, sliders, the chat box, the sidebar) are dark no matter what the browser prefers.
  2. The CSS below paints the backgrounds and text with explicit colors and declares
     `color-scheme: dark`, and none of it depends on `prefers-color-scheme`.
"""
import streamlit as st

# Palette (keep in sync with web/.streamlit/config.toml)
BG_DEEP = "#030712"
BG_NAVY = "#111827"
PANEL = "#0f172a"
TEXT = "#f3f4f6"
TEXT_MUTED = "#94a3b8"
ACCENT = "#6366f1"

PAGES = [
    ("app.py", "Research Hub", "⚡"),
    ("pages/services.py", "Services", "🛠️"),
]

_CSS = f"""
<style>
    :root {{ color-scheme: dark; }}

    /* Page background and base text, on every page, whatever the browser prefers */
    html, body, .stApp, [data-testid="stAppViewContainer"] {{
        background: radial-gradient(circle at 20% 20%, {BG_NAVY} 0%, {BG_DEEP} 100%) fixed !important;
        background-color: {BG_DEEP} !important;
        color: {TEXT} !important;
    }}
    [data-testid="stHeader"] {{ background: transparent !important; }}
    [data-testid="stBottom"], [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] {{ background: transparent !important; }}

    /* Sidebar */
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div {{
        background: linear-gradient(180deg, {PANEL} 0%, #0b1120 100%) !important;
        color: #e2e8f0 !important;
    }}
    [data-testid="stSidebar"] {{ border-right: 1px solid rgba(255, 255, 255, 0.06); }}

    /* Text elements */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
    .stApp p, .stApp li, .stApp label, .stApp span {{ color: inherit; }}
    .stApp a {{ color: #7dd3fc; }}
    [data-testid="stCaptionContainer"], .stApp small {{ color: {TEXT_MUTED} !important; }}
    .stApp code {{ background: rgba(30, 41, 59, 0.8) !important; color: #e2e8f0 !important; }}
    .stApp pre {{ background: rgba(2, 6, 23, 0.85) !important; color: #e2e8f0 !important; }}

    /* Expanders and bordered containers */
    [data-testid="stExpander"] details,
    [data-testid="stVerticalBlockBorderWrapper"] {{
        background: rgba(15, 23, 42, 0.55);
        border-color: rgba(255, 255, 255, 0.08) !important;
        border-radius: 12px;
    }}

    /* Header container */
    .header-box {{
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.8) 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px 32px;
        margin-bottom: 24px;
        backdrop-filter: blur(12px);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    }}
    .header-title {{
        font-size: 2.1rem;
        font-weight: 700;
        background: linear-gradient(90deg, #38bdf8 0%, #818cf8 50%, #c084fc 100%);
        -webkit-background-clip: text;
        background-clip: text;
        -webkit-text-fill-color: transparent;
        color: transparent;
        margin: 0;
        letter-spacing: -0.02em;
    }}
    .header-subtitle {{
        color: {TEXT_MUTED} !important;
        font-size: 0.95rem;
        margin-top: 6px;
        margin-bottom: 0;
    }}

    /* Metric cards */
    .metric-card {{
        background: rgba(15, 23, 42, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 12px;
        padding: 14px 18px;
        backdrop-filter: blur(8px);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }}
    .metric-card:hover {{
        border-color: rgba(99, 102, 241, 0.4);
        transform: translateY(-2px);
    }}
    .metric-label {{
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: {TEXT_MUTED};
        margin-bottom: 4px;
    }}
    .metric-value {{
        font-size: 1.25rem;
        font-weight: 600;
        color: #f8fafc;
    }}
    .metric-sub {{ font-size: 0.8rem; color: {TEXT_MUTED}; margin-top: 4px; }}
    .status-dot {{
        height: 9px;
        width: 9px;
        border-radius: 50%;
        display: inline-block;
        margin-right: 6px;
    }}
    .status-online {{ background-color: #10b981; box-shadow: 0 0 8px #10b981; }}
    .status-offline {{ background-color: #ef4444; box-shadow: 0 0 8px #ef4444; }}
    .status-pending {{ background-color: #f59e0b; box-shadow: 0 0 8px #f59e0b; }}
    .status-idle {{ background-color: #64748b; }}

    /* Excerpt box */
    .excerpt-card {{
        background: rgba(15, 23, 42, 0.5);
        border-left: 3px solid {ACCENT};
        border-radius: 6px;
        padding: 10px 14px;
        margin-bottom: 12px;
    }}

    /* Buttons */
    div.stButton > button, div.stDownloadButton > button {{
        border-radius: 8px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        background: rgba(30, 41, 59, 0.5);
        color: #cbd5e1;
        transition: all 0.2s ease;
        padding: 6px 14px;
        font-size: 0.85rem;
    }}
    div.stButton > button:hover, div.stDownloadButton > button:hover {{
        border-color: {ACCENT};
        color: #ffffff;
        background: rgba(99, 102, 241, 0.2);
    }}

    /* Navigation links */
    [data-testid="stPageLink"] a {{
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        background: rgba(15, 23, 42, 0.55);
        padding: 4px 12px;
    }}
    [data-testid="stPageLink"] a:hover {{ border-color: {ACCENT}; background: rgba(99, 102, 241, 0.15); }}
    [data-testid="stPageLink"] a[aria-current="page"],
    [data-testid="stPageLink-NavLink"][aria-current="page"] {{ border-color: {ACCENT}; background: rgba(99, 102, 241, 0.25); }}
</style>
"""


def apply_theme() -> None:
    """Inject the portal's CSS. Call right after st.set_page_config on every page."""
    st.markdown(_CSS, unsafe_allow_html=True)


def nav_links() -> None:
    """Row of links to every portal page."""
    cols = st.columns([1.4, 1.2] + [6.0])
    for col, (path, label, icon) in zip(cols, PAGES):
        with col:
            st.page_link(path, label=label, icon=icon)


def header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="header-box"><h1 class="header-title">{title}</h1>'
        f'<p class="header-subtitle">{subtitle}</p></div>',
        unsafe_allow_html=True,
    )
