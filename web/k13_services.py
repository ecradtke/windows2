"""Status, logs and start/stop/restart for the K13 services on Windows (for the portal's Services page).

The services are background processes run by scripts/k13win.py (see that file), not systemd units, and the RSS
schedule is the "K13 RSS Sync" task in Windows Task Scheduler. Everything runs as your own user, so no sudo /
admin rule is needed. Only the services in SERVICES can be controlled, and only with the actions listed for each.

Actions are handed to a separate, hidden `k13ctl.py <action> <service>` process and return right away (like
`systemctl --no-block`), so a slow start or a restart of this very portal does not hang the page.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import k13win  # noqa: E402


@dataclass(frozen=True)
class Service:
    key: str
    unit: str               # what the page shows as the service's id
    name: str
    role: str
    actions: tuple[str, ...]
    log_key: str = ""       # k13win service whose log to show
    health: str = ""        # "qdrant" or "openvino": also probe the HTTP health endpoint

    @property
    def journal_unit(self) -> str:
        return self.log_key or self.key


# The allowlist. The portal can't stop itself (it would have no page left to start it again from),
# so the portal only offers restart. Starting "rss" runs one sync right away.
SERVICES: tuple[Service, ...] = (
    Service("openvino", "openvino", "AI server (llama.cpp + OpenVINO)",
            "Chat LLM on the Intel GPU, embeddings on the Intel NPU", ("start", "stop", "restart"), health="openvino"),
    Service("qdrant", "qdrant", "Qdrant", "Vector database (rss_articles)", ("start", "stop", "restart"), health="qdrant"),
    Service("web", "web", "Web portal", "This Streamlit portal", ("restart",)),
    Service("rss-timer", k13win.TASK_RSS, "RSS sync schedule",
            "Runs the FreshRSS → Postgres → Qdrant sync every 5 minutes", ("start", "stop", "restart"), log_key="rss"),
    Service("rss", "rss", "RSS sync run", "One sync run (Start = sync now)", ("start", "stop")),
)
BY_KEY = {s.key: s for s in SERVICES}
ALLOWED = frozenset((s.key, a) for s in SERVICES for a in s.actions)
LOG_KEYS = {s.journal_unit for s in SERVICES}


def format_bytes(n) -> str:
    try:
        n = float(n)
    except (TypeError, ValueError):
        return ""
    if n <= 0:
        return ""
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return ""


def service_status(key: str) -> dict:
    """{'state': active|activating|inactive|failed|not-installed, 'uptime', 'memory', 'restarts', 'last_exit', ...}.
    For the "rss-timer" card: the scheduled task's state (Ready / Running / Disabled / not-found) and its times."""
    if key == "rss-timer":
        t = k13win.task_info(k13win.TASK_RSS)
        if "error" in t:
            return {"state": "unknown", "error": t["error"]}
        st = {"Ready": "active", "Running": "active", "Queued": "active", "Disabled": "inactive",
              "not-found": "not-installed"}.get(t.get("state", ""), "unknown")
        out = {"state": st, "task_state": t.get("state"), "next_run": t.get("next_run", ""),
               "last_run": t.get("last_run", ""), "last_result": t.get("last_result")}
        if st == "not-installed":
            out["error"] = r"Task not registered: run scripts\install.cmd -TasksOnly"
        return out
    try:
        return k13win.status(BY_KEY[key].unit)
    except Exception as e:  # noqa: BLE001
        return {"state": "unknown", "error": str(e)}


def unit_logs(log_key: str, lines: int = 100, priority: str = "") -> str:
    """Last `lines` lines of an allowlisted service's log (logs/<service>.log)."""
    if log_key not in LOG_KEYS:
        raise ValueError(f"{log_key} is not one of the portal's services")
    lines = max(10, min(int(lines), 2000))
    level = {"err": "err", "warning": "warning"}.get(priority, "")
    path = k13win.log_path(log_key)
    if not path.exists():
        return f"No log yet ({path}). It appears when the service first starts."
    text = "\n".join(k13win.tail(path, lines, level)).strip()
    return text or "No matching lines."


def control(key: str, action: str) -> tuple[bool, str]:
    """Queue an allowlisted action in a separate hidden k13ctl process. Returns (ok, message)."""
    if (key, action) not in ALLOWED:
        return False, f"'{action}' is not allowed for {key}."
    if key == "rss-timer":
        args = ["timer", "off"] if action == "stop" else ["timer", "on"]
    elif key == "rss":   # one run only; the schedule is the rss-timer card
        args = ["sync"] if action == "start" else ["_stop", "rss"]
    else:
        args = [action, key]
    try:
        k13win.spawn_detached(k13win.ctl_argv(*args), cwd=k13win.BASE_DIR, log=k13win.LOG_DIR / "k13ctl.log")
    except OSError as e:
        return False, f"Could not run k13ctl: {e}"
    label = "Sync" if (key == "rss" and action == "start") else action.capitalize()
    return True, f"{label} queued for {BY_KEY[key].name}. Details: logs\\k13ctl.log"
