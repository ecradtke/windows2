"""Services page: status, recent logs and start/stop/restart for the K13 systemd units."""
import hmac
import os
from datetime import datetime

import requests
import streamlit as st

from k13_services import BY_KEY, SERVICES, control, format_bytes, unit_logs, unit_status
from k13_theme import apply_theme, header, nav_links

st.set_page_config(page_title="K13 AI Hub | Services", page_icon="🛠️", layout="wide",
                   initial_sidebar_state="collapsed")
apply_theme()

OPENVINO_URL = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/")
CONTROLS_ON = os.getenv("SERVICE_CONTROLS", "on").strip().lower() not in ("off", "0", "false", "no")
CONTROLS_PIN = os.getenv("SERVICE_CONTROLS_PIN", "").strip()

nav_links()
header("🛠️ Services", "Status, recent logs and controls for the K13 systemd units on this machine")


# ------------------------------------------------------------------------------ health probes
def probe_health(kind: str) -> tuple[bool, str]:
    try:
        if kind == "qdrant":
            r = requests.get(f"{QDRANT_URL}/healthz", timeout=3)
            return r.ok, "healthz OK" if r.ok else f"HTTP {r.status_code}"
        if kind == "openvino":
            r = requests.get(f"{OPENVINO_URL}/healthz", timeout=5)
            if not r.ok:
                return False, f"HTTP {r.status_code} (still loading models?)"
            d = r.json()
            model = str(d.get("current_model", "")).split("/")[-1]
            return True, f"{d.get('status', 'ok')} · LLM {d.get('llm_hardware', '?')} {model} · embeddings {d.get('embed_hardware', '?')}"
    except requests.RequestException:
        return False, "not responding"
    except ValueError:
        return False, "bad health response"
    return False, ""


def dot_class(active: str) -> str:
    return {"active": "status-online", "failed": "status-offline", "activating": "status-pending",
            "deactivating": "status-pending", "reloading": "status-pending"}.get(active, "status-idle")


def clean_ts(value: str) -> str:
    return "" if not value or value in ("n/a", "0") else value


def card_html(svc, s: dict, health) -> str:
    if "error" in s:
        return (f'<div class="metric-card"><div class="metric-label">{svc.unit}</div>'
                f'<div class="metric-value"><span class="status-dot status-idle"></span>unknown</div>'
                f'<div class="metric-sub">{s["error"]}</div></div>')
    active, sub = s.get("ActiveState", "?"), s.get("SubState", "")
    if s.get("LoadState") == "not-found":
        active, sub = "not installed", ""
    lines = [svc.role, f"Boot: {s.get('UnitFileState') or 'static'}"]
    if active == "active" and clean_ts(s.get("ActiveEnterTimestamp")):
        lines.append(f"Since: {s['ActiveEnterTimestamp']}")
    elif clean_ts(s.get("InactiveEnterTimestamp")):
        lines.append(f"Stopped: {s['InactiveEnterTimestamp']}")
    if svc.unit.endswith(".service") and s.get("Result") not in ("", "success", None):
        lines.append(f"Last result: {s['Result']} (exit {s.get('ExecMainStatus', '?')})")
    if svc.unit.endswith(".timer"):
        if clean_ts(s.get("LastTriggerUSec")):
            lines.append(f"Last run: {s['LastTriggerUSec']}")
        if clean_ts(s.get("NextElapseUSecRealtime")):
            lines.append(f"Next run: {s['NextElapseUSecRealtime']}")
    mem = format_bytes(s.get("MemoryCurrent", ""))
    pid = s.get("MainPID", "0")
    if pid not in ("", "0") or mem:
        lines.append(" · ".join(p for p in (f"PID {pid}" if pid not in ("", "0") else "", f"Memory {mem}" if mem else "") if p))
    if s.get("NRestarts", "0") not in ("", "0"):
        lines.append(f"Auto-restarts: {s['NRestarts']}")
    if health is not None:
        ok, msg = health
        lines.append(f'<span class="status-dot {"status-online" if ok else "status-offline"}"></span>Health: {msg}')
    state = f"{active} ({sub})" if sub and sub != active else active
    sub_html = "<br>".join(lines)
    return (f'<div class="metric-card"><div class="metric-label">{svc.name} · {svc.unit}</div>'
            f'<div class="metric-value"><span class="status-dot {dot_class(active)}"></span>{state}</div>'
            f'<div class="metric-sub">{sub_html}</div></div>')


# ------------------------------------------------------------------------------ status grid
top_l, top_r = st.columns([3, 1])
with top_r:
    auto = st.toggle("Auto-refresh every 10 s", value=False, key="svc_auto")
    if st.button("↻ Refresh now", use_container_width=True):
        st.rerun()


@st.fragment(run_every=10 if auto else None)
def status_grid():
    statuses = {svc.key: unit_status(svc.unit) for svc in SERVICES}
    cols = st.columns(3)
    for i, svc in enumerate(SERVICES):
        health = probe_health(svc.health) if svc.health else None
        with cols[i % 3]:
            st.markdown(card_html(svc, statuses[svc.key], health), unsafe_allow_html=True)
            st.write("")
    st.caption(f"Updated {datetime.now().strftime('%H:%M:%S')}")


with top_l:
    st.markdown("##### Service status")
status_grid()

# ------------------------------------------------------------------------------ controls
st.markdown("##### Controls")
if not CONTROLS_ON:
    st.info("Controls are turned off (SERVICE_CONTROLS=off in .env). Use ./scripts/k13ctl.sh on the server instead.")
else:
    unlocked = not CONTROLS_PIN or st.session_state.get("svc_unlocked", False)
    if not unlocked:
        pin = st.text_input("Enter the service-control PIN (SERVICE_CONTROLS_PIN in .env)", type="password")
        if pin:
            if hmac.compare_digest(pin.encode(), CONTROLS_PIN.encode()):
                st.session_state.svc_unlocked = True
                st.rerun()
            else:
                st.error("Wrong PIN.")
    else:
        flash = st.session_state.pop("svc_flash", None)
        if flash:
            (st.success if flash[0] else st.error)(flash[1])

        pending = st.session_state.get("svc_pending")
        if pending:
            svc, action = BY_KEY[pending[0]], pending[1]
            warn = ""
            if svc.key == "web":
                warn = " The page will disconnect for a few seconds and reconnect on its own."
            elif svc.key == "openvino" and action in ("stop", "restart"):
                warn = " Chat and search stop working until the models finish loading again (can take minutes)."
            elif svc.key == "qdrant" and action == "stop":
                warn = " Search and the RSS sync fail until Qdrant is started again."
            st.warning(f"{action.capitalize()} **{svc.unit}**?{warn}")
            c1, c2, _ = st.columns([1, 1, 4])
            if c1.button(f"Yes, {action}", type="primary", use_container_width=True, key="svc_confirm"):
                st.session_state.svc_pending = None
                st.session_state.svc_flash = control(svc.unit, action)
                st.rerun()
            if c2.button("Cancel", use_container_width=True, key="svc_cancel"):
                st.session_state.svc_pending = None
                st.rerun()

        icons = {"start": "▶️", "stop": "⏹️", "restart": "🔄"}
        for svc in SERVICES:
            row = st.columns([3, 1, 1, 1])
            row[0].markdown(f"**{svc.name}**  \n`{svc.unit}`")
            for j, action in enumerate(("start", "stop", "restart"), start=1):
                if action in svc.actions:
                    label = "Sync now" if (svc.key == "rss" and action == "start") else action.capitalize()
                    if row[j].button(f"{icons[action]} {label}", key=f"svc_{svc.key}_{action}", use_container_width=True):
                        st.session_state.svc_pending = (svc.key, action)
                        st.rerun()
        st.caption("Actions are queued with systemd and return right away; press Refresh to see the new state. "
                   "The portal can only control the units listed here (see /etc/sudoers.d/k13-services).")

# ------------------------------------------------------------------------------ logs
st.markdown("##### Recent logs")
lc1, lc2, lc3 = st.columns([2, 1, 1])
log_svc = lc1.selectbox("Service", [s.key for s in SERVICES], format_func=lambda k: f"{BY_KEY[k].name} ({BY_KEY[k].journal_unit})")
n_lines = lc2.selectbox("Lines", [50, 100, 200, 500, 1000], index=1)
level = lc3.selectbox("Level", ["all", "info", "notice", "warning", "err"], index=0,
                      help="Show this priority and more severe")
st.code(unit_logs(BY_KEY[log_svc].journal_unit, n_lines, "" if level == "all" else level), language=None)
