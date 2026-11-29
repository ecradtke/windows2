"""Daily Brief page: run brief/brief.py (dry run) from the portal and read the briefs it saved."""
import html
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

from k13_config import ROOT
from k13_theme import apply_theme, page_title, section, top_nav

st.set_page_config(page_title="K13 AI Hub | Daily Brief", page_icon="⚡", layout="wide",
                   initial_sidebar_state="collapsed")
apply_theme()
top_nav()

BRIEF_SCRIPT = ROOT / "brief" / "brief.py"
OUT_DIR = ROOT / "brief" / "output"
QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/")
COLLECTION = os.getenv("QDRANT_COLLECTION", "rss_articles")
esc = html.escape

page_title("file", "Daily Intelligence Brief",
           "Last-N-hours articles from one feed → four summaries + a synopsis, with the real source links. "
           "Runs brief/brief.py as a dry run and saves Markdown and Facebook-ready text to brief/output/.")


@st.cache_data(ttl=300, show_spinner=False)
def feed_names() -> list[str]:
    try:
        from qdrant_client import QdrantClient
        q = QdrantClient(url=QDRANT_URL, timeout=10)
        return sorted(str(h.value) for h in q.facet(collection_name=COLLECTION, key="feed", limit=300).hits if h.value)
    except Exception:
        return []


# ------------------------------------------------------------------------------ generate
with st.container(key="card_brief_form"):
    feeds = feed_names()
    default_feed = "Google Alert - gas price"
    c1, c2 = st.columns([2, 1])
    if feeds:
        feed = c1.selectbox("Feed", feeds, index=feeds.index(default_feed) if default_feed in feeds else 0)
    else:
        feed = c1.text_input("Feed (Qdrant is not reachable, type the exact feed name)", value=default_feed)
    topic = c2.text_input("Brief title", value="Gas Price Brief")
    query = st.text_area("What should the brief cover?",
                         value=f'Give me a summary of the last 24 hours about gas prices from the feed "{feed}"', height=80)
    c3, c4, c5 = st.columns([1, 1, 2], vertical_alignment="bottom")
    hours = c3.number_input("Hours back", min_value=1, max_value=24 * 30, value=24, step=1)
    top_k = c4.number_input("Articles (Top K)", min_value=1, max_value=50, value=12, step=1)
    run = c5.button(":material/play_arrow: Generate brief (dry run)", type="primary", use_container_width=True)
    st.caption("The portal never posts to Facebook. To publish, run ./scripts/run-brief.sh --post on the server.")

if run:
    cmd = [sys.executable, str(BRIEF_SCRIPT), "--query", query, "--feed", feed, "--topic", topic,
           "--hours", str(int(hours)), "--top-k", str(int(top_k)), "--out-dir", str(OUT_DIR)]
    with st.spinner("Generating the brief on the GPU (can take a few minutes)..."):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=1200, cwd=str(ROOT))
            st.session_state.brief_run = (r.returncode, (r.stdout or "") + (r.stderr or ""))
        except subprocess.TimeoutExpired:
            st.session_state.brief_run = (1, "Timed out after 20 minutes.")

if st.session_state.get("brief_run"):
    code, out = st.session_state.brief_run
    (st.success if code == 0 else st.error)("Brief generated." if code == 0 else f"brief.py exited with code {code}.")
    with st.expander("Run output", expanded=code != 0):
        st.code(out.strip()[-8000:] or "(no output)", language=None)

# ------------------------------------------------------------------------------ saved briefs
section("file", "Saved briefs")
files = sorted(OUT_DIR.glob("brief_*.md"), reverse=True) if OUT_DIR.exists() else []
files = [f for f in files if not f.name.endswith("_facebook.md")]
if not files:
    st.caption("No briefs yet. Generate one above, or run ./scripts/run-brief.sh on the server.")
else:
    def label(p: Path) -> str:
        try:
            return datetime.strptime(p.stem.replace("brief_", ""), "%Y%m%d_%H%M").strftime("%a %b %d, %Y %H:%M")
        except ValueError:
            return p.name

    pick = st.selectbox("Brief", files[:100], format_func=label, key="brief_pick")
    pick = pick or files[0]
    md = pick.read_text(encoding="utf-8", errors="replace")
    fb_path = pick.with_name(pick.stem + "_facebook.txt")
    tab_md, tab_fb = st.tabs(["Brief", "Facebook text"])
    with tab_md:
        with st.container(key="card_brief_view"):
            st.markdown(md)
        st.download_button("💾 Download Markdown", md.encode("utf-8"), file_name=pick.name, mime="text/markdown")
    with tab_fb:
        if fb_path.exists():
            fb = fb_path.read_text(encoding="utf-8", errors="replace")
            st.code(fb, language=None, wrap_lines=True)
            st.download_button("💾 Download text", fb.encode("utf-8"), file_name=fb_path.name, mime="text/plain")
        else:
            st.caption("No Facebook text saved for this brief.")
