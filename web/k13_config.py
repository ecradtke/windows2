"""Read the project's .env (KEY=VALUE text, never executed), for the Config and Model Switcher pages."""
from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = Path(os.getenv("K13_ENV_FILE", str(ROOT / ".env")))
EXAMPLE_PATH = ROOT / ".env.example"

_SECRET_RE = re.compile(r"(PASS|SECRET|API_KEY|PRIVATE|(^|_)PIN$|(^|_)TOKEN$)", re.I)


def is_secret(key: str) -> bool:
    return bool(_SECRET_RE.search(key))


def mask(key: str, value: str) -> str:
    if not value:
        return ""
    return "•" * 8 if is_secret(key) else value


def parse_env(path: Path = ENV_PATH) -> list[tuple[str, str, str]]:
    """[(section, key, value)] in file order. Sections come from the '# --- Name ---' comment lines."""
    rows: list[tuple[str, str, str]] = []
    if not path.exists():
        return rows
    section = "General"
    for raw in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = raw.strip()
        m = re.match(r"^#\s*-{2,}\s*(.+?)\s*-{2,}\s*$", line)
        if m:
            section = m.group(1)
            continue
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        rows.append((section, k.strip(), v.strip().strip('"').strip("'")))
    return rows


def env_value(key: str, default: str = "") -> str:
    """Real environment first, then .env, then default."""
    if os.getenv(key):
        return os.environ[key]
    for _, k, v in parse_env():
        if k == key:
            return v
    return default
