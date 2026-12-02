"""Config (.env) page: read-only view of the project's .env, with passwords, tokens and PINs masked."""
import html
from collections import OrderedDict

import streamlit as st

from k13_config import ENV_PATH, EXAMPLE_PATH, is_secret, mask, parse_env
from k13_theme import apply_theme, page_title, top_nav

st.set_page_config(page_title="K13 AI Hub | Config", page_icon="⚡", layout="wide",
                   initial_sidebar_state="collapsed")
apply_theme()
top_nav()
esc = html.escape

page_title("settings", "Configuration (.env)",
           f"Read-only view of <span class='mono'>{esc(str(ENV_PATH))}</span>. Passwords, tokens and PINs are masked. "
           "Edit the file on the server (notepad .env), then restart the affected service from the k13ctl Services tab.")

rows = parse_env(ENV_PATH)
using_example = False
if not rows and EXAMPLE_PATH.exists():
    rows = parse_env(EXAMPLE_PATH)
    using_example = True
    st.warning(f"{ENV_PATH} was not found, so the defaults from .env.example are shown. "
               "Copy it to .env (scripts\\install.cmd does this) and fill in real values.")
elif not rows:
    st.error(f"Neither {ENV_PATH} nor .env.example could be read.")

example_keys = {k for _, k, _ in parse_env(EXAMPLE_PATH)} if EXAMPLE_PATH.exists() else set()
query = st.text_input("Filter", placeholder="Search keys or values, e.g. PORT, QDRANT, MODEL", label_visibility="collapsed")

sections: "OrderedDict[str, list]" = OrderedDict()
for sec, k, v in rows:
    if query and query.lower() not in k.lower() and (is_secret(k) or query.lower() not in v.lower()):
        continue
    sections.setdefault(sec, []).append((k, v))

cols = st.columns(2, gap="medium")
for i, (sec, items) in enumerate(sections.items()):
    body = "".join(
        f'<div style="display:flex;justify-content:space-between;gap:14px;padding:6px 0;border-bottom:1px solid #141c2c">'
        f'<span class="mono" style="font-size:.8rem;color:#c4b5fd">{esc(k)}</span>'
        f'<span class="mono" style="font-size:.8rem;color:{"#64748b" if not v else "#e2e8f0"};text-align:right;'
        f'word-break:break-all">{esc(mask(k, v)) or "(empty)"}</span></div>'
        for k, v in items)
    with cols[i % 2]:
        st.markdown(f'<div class="k-card" style="margin-bottom:16px"><div class="k-label" style="margin-bottom:6px">'
                    f'{esc(sec)}</div>{body}</div>', unsafe_allow_html=True)

if not using_example and example_keys:
    missing = sorted(example_keys - {k for _, k, _ in rows})
    if missing:
        st.info("Settings in .env.example that your .env does not set (their defaults apply): " + ", ".join(missing))
