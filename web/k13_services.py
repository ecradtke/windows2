"""Status, logs and start/stop/restart for the K13 systemd units.

Only the units in SERVICES can be controlled, and only with the actions listed for each one.
The portal runs as your normal user, so control commands go through
`sudo -n /usr/bin/systemctl --no-block <action> <unit>`, which works only because
scripts/install.sh installs /etc/sudoers.d/k13-services allowing exactly those commands
(no wildcards, no shell). Reading status needs no privileges; reading the logs needs the
portal's user to be in the systemd-journal (or adm) group, which install.sh also handles.

Run `python3 k13_services.py --sudoers <user>` to print the sudoers rules.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass

SUDO = "/usr/bin/sudo"
SYSTEMCTL = "/usr/bin/systemctl"
JOURNALCTL = "/usr/bin/journalctl"
SUDOERS_PATH = "/etc/sudoers.d/k13-services"


@dataclass(frozen=True)
class Service:
    key: str
    unit: str
    name: str
    role: str
    actions: tuple[str, ...]
    log_unit: str = ""      # unit whose journal to show (a timer shows its service's runs)
    health: str = ""        # "qdrant" or "openvino": also probe the HTTP health endpoint

    @property
    def journal_unit(self) -> str:
        return self.log_unit or self.unit


# The allowlist. The portal can't stop itself (it would have no page left to start it again from),
# so k13-web only offers restart. Starting k13-rss-sync.service runs one sync right away.
SERVICES: tuple[Service, ...] = (
    Service("openvino", "k13-openvino.service", "AI server (llama.cpp + OpenVINO)",
            "Chat LLM on the Intel GPU, embeddings on the Intel NPU", ("start", "stop", "restart"), health="openvino"),
    Service("qdrant", "k13-qdrant.service", "Qdrant", "Vector database (rss_articles)",
            ("start", "stop", "restart"), health="qdrant"),
    Service("web", "k13-web.service", "Web portal", "This Streamlit portal", ("restart",)),
    Service("rss-timer", "k13-rss-sync.timer", "RSS sync schedule", "Runs the FreshRSS → Postgres → Qdrant sync every 5 minutes",
            ("start", "stop", "restart"), log_unit="k13-rss-sync.service"),
    Service("rss", "k13-rss-sync.service", "RSS sync run", "One sync run (Start = sync now)", ("start", "stop")),
)
BY_KEY = {s.key: s for s in SERVICES}
ALLOWED = frozenset((s.unit, a) for s in SERVICES for a in s.actions)

_PROPS = ("Id", "Description", "LoadState", "ActiveState", "SubState", "UnitFileState", "MainPID",
          "ActiveEnterTimestamp", "InactiveEnterTimestamp", "ExecMainStatus", "Result", "MemoryCurrent",
          "NRestarts", "LastTriggerUSec", "NextElapseUSecRealtime", "ActiveEnterTimestampMonotonic")
_USER_RE = re.compile(r"^[a-z_][a-z0-9_-]{0,31}$")


def _run(cmd: list[str], timeout: float = 15) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False,
                          env={**os.environ, "SYSTEMD_COLORS": "0", "SYSTEMD_PAGER": "", "LC_ALL": "C.UTF-8"})


def parse_show(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        k, sep, v = line.partition("=")
        if sep:
            out[k] = v
    return out


def unit_status(unit: str) -> dict[str, str]:
    """`systemctl show` properties for one unit; {"error": ...} if systemctl can't be run."""
    try:
        r = _run([SYSTEMCTL, "show", unit, "--no-pager", "-p", ",".join(_PROPS)])
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"error": str(e)}
    if r.returncode != 0 and not r.stdout:
        return {"error": (r.stderr or "systemctl failed").strip()}
    return parse_show(r.stdout)


def format_bytes(raw: str) -> str:
    try:
        n = int(raw)
    except (TypeError, ValueError):
        return ""
    if n <= 0 or n >= 2**63:       # "[not set]" / infinity
        return ""
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return ""


def uptime(status: dict[str, str]) -> str:
    """How long an active unit has been running, e.g. "3h 12m", from systemd's monotonic start time."""
    if status.get("ActiveState") != "active":
        return ""
    try:
        started_us = int(status.get("ActiveEnterTimestampMonotonic", "0"))
    except ValueError:
        return ""
    if started_us <= 0:
        return ""
    import time
    secs = int(time.clock_gettime(time.CLOCK_MONOTONIC) - started_us / 1e6)
    if secs < 0:
        return ""
    d, rem = divmod(secs, 86400)
    h, rem = divmod(rem, 3600)
    m, s = divmod(rem, 60)
    if d:
        return f"{d}d {h}h"
    if h:
        return f"{h}h {m}m"
    return f"{m}m {s}s" if m else f"{s}s"


def unit_logs(unit: str, lines: int = 100, priority: str = "") -> str:
    """Last `lines` journal lines for an allowlisted unit."""
    if unit not in {s.unit for s in SERVICES} | {s.journal_unit for s in SERVICES}:
        raise ValueError(f"{unit} is not one of the portal's services")
    lines = max(10, min(int(lines), 2000))
    cmd = [JOURNALCTL, "-u", unit, "-n", str(lines), "--no-pager", "-o", "short-iso"]
    if priority in {"err", "warning", "notice", "info"}:
        cmd += ["-p", priority]
    try:
        r = _run(cmd, timeout=20)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"Could not read the journal: {e}"
    text = (r.stdout or "").strip()
    if r.returncode != 0 and not text:
        return f"journalctl failed: {(r.stderr or '').strip()}"
    if not text or text == "-- No entries --":
        return ("No log entries visible. If the service has run, the portal's user probably can't read the "
                "system journal yet: run ./scripts/install.sh --units-only (adds it to the systemd-journal group), "
                "then restart the portal.")
    return text


def control(unit: str, action: str) -> tuple[bool, str]:
    """Run an allowlisted action through the narrow sudoers rule. Returns (ok, message)."""
    if (unit, action) not in ALLOWED:
        return False, f"'{action}' is not allowed for {unit}."
    # --no-block: queue the job and return, so a slow start (OpenVINO compiling models) or a restart of
    # this very portal doesn't hang or kill the request.
    cmd = [SUDO, "-n", SYSTEMCTL, "--no-block", action, unit]
    try:
        r = _run(cmd, timeout=20)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"Could not run systemctl: {e}"
    if r.returncode == 0:
        return True, f"{action.capitalize()} queued for {unit}."
    err = (r.stderr or r.stdout or "").strip()
    if "password is required" in err or "a terminal is required" in err or "not allowed" in err:
        err += (f"\nThe sudoers rule is missing or out of date. Run ./scripts/install.sh --units-only "
                f"to install {SUDOERS_PATH}.")
    return False, err or f"systemctl exited with code {r.returncode}"


def sudoers_rules(user: str) -> str:
    """Contents of /etc/sudoers.d/k13-services for `user`: one exact command per allowed action."""
    if not _USER_RE.match(user):
        raise ValueError(f"unsafe user name: {user!r}")
    cmds = [f"{SYSTEMCTL} --no-block {a} {s.unit}" for s in SERVICES for a in s.actions]
    body = ", \\\n    ".join(cmds)
    return (
        "# Installed by K13 scripts/install.sh: lets the web portal start/stop/restart only the K13 units.\n"
        "# Generated from web/k13_services.py (SERVICES). Do not edit by hand; rerun install.sh --units-only.\n"
        f"{user} ALL=(root) NOPASSWD: \\\n    {body}\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--sudoers":
        sys.stdout.write(sudoers_rules(sys.argv[2]))
    else:
        sys.exit("usage: k13_services.py --sudoers <user>")
