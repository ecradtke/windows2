"""K13 service layer for Windows: what systemd, the unit files and scripts/run-*.sh did on Ubuntu.

Every K13 service runs as a hidden background process started by a small *supervisor* (this module, run as
`k13ctl.py _supervise <svc>`). The supervisor
  - builds the service's command line and environment from .env (re-read on every (re)start, like run-*.sh did),
  - appends the service's output to logs/<svc>.log (the journal on Ubuntu),
  - restarts a daemon that exits with an error after 10 s (systemd's Restart=on-failure),
  - records pid, start time, restarts and the last exit code in <K13_DATA_DIR>/run/<svc>.json.
Stopping a service kills the supervisor first (so it cannot restart anything) and then its whole process tree,
which includes the llama-server child of the AI server.

Windows Task Scheduler replaces the systemd timers and boot start:
  "K13 AI Hub"   at logon: k13ctl.py start all
  "K13 RSS Sync" every 5 minutes: k13ctl.py sync
  "K13 Backup", "K13 Postgres Backup"  nightly (scripts/install-backups.ps1)
  "K13 Reports"         00:00: k13ctl.py reports (scripts/install-reports.ps1)

Standard library + psutil only. It also runs on Linux/macOS (handy for tests), using sessions instead of
Windows process flags.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import psutil
except ImportError:  # k13ctl.cmd runs this with the project venv, which has psutil
    psutil = None

IS_WIN = os.name == "nt"
BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = Path(os.getenv("K13_ENV_FILE") or (BASE_DIR / ".env"))
LOG_DIR = BASE_DIR / "logs"

TASK_HUB = "K13 AI Hub"
TASK_RSS = "K13 RSS Sync"
TASK_BACKUP = "K13 Backup"
TASK_PG_BACKUP = "K13 Postgres Backup"

# Windows process creation flags
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_NO_WINDOW = 0x08000000
CREATE_BREAKAWAY_FROM_JOB = 0x01000000


# ==============================================================================
# .env  (parsed, never executed; same rules as the Ubuntu _lib.sh)
# ==============================================================================
def read_env(path: Path = ENV_FILE) -> Dict[str, str]:
    out: Dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return out
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        out[k] = v
    return out


class Env:
    """KEY lookups: .env first, then the real environment, then the default. Blank counts as unset.

    .env wins over the environment on purpose: a service restarted from the portal inherits the portal's
    environment, which holds the values from when the portal started, not your latest .env edits."""

    def __init__(self, path: Path = ENV_FILE):
        self.path = path
        self.values = read_env(path)

    def get(self, key: str, default: str = "") -> str:
        v = self.values.get(key) or os.environ.get(key) or ""
        v = v or str(default)
        return os.path.expandvars(v) if v else v

    def flag(self, key: str, default: str = "off") -> bool:
        return self.get(key, default).strip().lower() in ("on", "1", "true", "yes")


def local_appdata() -> Path:
    return Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))


def venv_python(venv: Path, windowless: bool = False) -> Path:
    if IS_WIN:
        exe = "pythonw.exe" if windowless else "python.exe"
        return venv / "Scripts" / exe
    return venv / "bin" / "python"


@dataclass
class Config:
    env: Env
    home: Path            # K13_HOME: installed binaries (Qdrant, llama.cpp) and, by default, the data folder
    data: Path            # K13_DATA_DIR
    ov_models: Path
    gguf: Path
    qdrant_dir: Path
    qdrant_exe: Path
    qdrant_storage: Path
    qdrant_snapshots: Path
    llama_bin: Path
    ov_python: Path
    py: Path              # project venv (portal, RSS sync, brief, k13ctl)
    ov_port: str
    ov_host: str
    qdrant_port: str
    web_port: str

    @property
    def run_dir(self) -> Path:
        return self.data / "run"


def load_config(path: Path = ENV_FILE) -> Config:
    e = Env(path)
    home = Path(e.get("K13_HOME", local_appdata() / "K13"))
    data = Path(e.get("K13_DATA_DIR", home / "data"))
    qdir = Path(e.get("QDRANT_DIR", home / "qdrant"))
    exe = ".exe" if IS_WIN else ""
    ov_py = e.get("OPENVINO_PYTHON")
    return Config(
        env=e, home=home, data=data,
        ov_models=Path(e.get("OV_MODELS_DIR", data / "openvino")),
        gguf=Path(e.get("LLAMA_MODELS_DIR", data / "gguf")),
        qdrant_dir=qdir, qdrant_exe=qdir / f"qdrant{exe}",
        qdrant_storage=Path(e.get("QDRANT_STORAGE_DIR", data / "qdrant" / "storage")),
        qdrant_snapshots=Path(e.get("QDRANT_SNAPSHOTS_DIR", data / "qdrant" / "snapshots")),
        llama_bin=Path(e.get("LLAMA_SERVER_BIN", home / "llama.cpp" / f"llama-server{exe}")),
        ov_python=Path(ov_py) if ov_py else venv_python(BASE_DIR / ".venv-openvino"),
        py=venv_python(BASE_DIR / ".venv"),
        ov_port=e.get("OV_PORT", "11434"), ov_host=e.get("OV_HOST", "127.0.0.1"),
        qdrant_port=e.get("QDRANT_PORT", "6333"), web_port=e.get("WEB_PORT", "8501"),
    )


def batch_env(script: str) -> Dict[str, str]:
    """Environment after running a .bat setup script (OpenVINO setupvars.bat, oneAPI setvars.bat).
    The Windows version of `source setupvars.sh`."""
    if not IS_WIN:
        r = subprocess.run(["bash", "-c", f'source "{script}" >/dev/null 2>&1; env -0'], capture_output=True)
        return dict(kv.split("=", 1) for kv in r.stdout.decode(errors="replace").split("\0") if "=" in kv)
    r = subprocess.run(f'cmd /d /c ""{script}" >nul 2>&1 && set"', capture_output=True, text=True,
                       errors="replace", creationflags=CREATE_NO_WINDOW)
    if r.returncode != 0:
        raise RuntimeError(f"{script} failed (exit {r.returncode})")
    return dict(l.split("=", 1) for l in r.stdout.splitlines() if "=" in l and not l.startswith("="))


# ==============================================================================
# Services  (the run-*.sh wrappers, in Python)
# ==============================================================================
@dataclass(frozen=True)
class Service:
    key: str
    name: str
    kind: str = "daemon"   # daemon (restart on failure) or oneshot (rss)


SERVICES: Dict[str, Service] = {
    "qdrant": Service("qdrant", "Qdrant"),
    "openvino": Service("openvino", "AI server (llama.cpp + OpenVINO)"),
    "web": Service("web", "Web portal"),
    "rss": Service("rss", "RSS sync", "oneshot"),
}
START_ORDER = ["qdrant", "openvino", "web"]


class ConfigError(RuntimeError):
    pass


def _need(path: Path, what: str, fix: str) -> None:
    if not path.exists():
        raise ConfigError(f"{what} not found: {path} ({fix})")


def build(key: str, cfg: Optional[Config] = None) -> Tuple[List[str], Dict[str, str], Path]:
    """(argv, environment, working directory) for one service, from the current .env."""
    cfg = cfg or load_config()
    e = cfg.env
    env = dict(os.environ)
    env.update(PYTHONUNBUFFERED="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    for d in (cfg.data, cfg.run_dir, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    if key == "qdrant":
        _need(cfg.qdrant_exe, "Qdrant", r"run scripts\install.ps1")
        cfg.qdrant_storage.mkdir(parents=True, exist_ok=True)
        cfg.qdrant_snapshots.mkdir(parents=True, exist_ok=True)
        env.update({
            "QDRANT__STORAGE__STORAGE_PATH": str(cfg.qdrant_storage),
            "QDRANT__STORAGE__SNAPSHOTS_PATH": str(cfg.qdrant_snapshots),
            "QDRANT__SERVICE__HOST": e.get("QDRANT_BIND", "0.0.0.0"),
            "QDRANT__SERVICE__HTTP_PORT": cfg.qdrant_port,
            "QDRANT__SERVICE__ENABLE_STATIC_CONTENT": "true",
            "QDRANT__SERVICE__STATIC_CONTENT_DIR": str(cfg.qdrant_dir / "static"),
            "QDRANT__SERVICE__MAX_REQUEST_SIZE_MB": "64",
            "QDRANT__TELEMETRY_DISABLED": "true",
        })
        return [str(cfg.qdrant_exe)], env, cfg.qdrant_dir

    if key == "openvino":
        _need(cfg.ov_python, "OpenVINO Python", r"run scripts\install.ps1 or set OPENVINO_PYTHON in .env")
        for var in ("OPENVINO_SETUPVARS", "LLAMA_SETUPVARS"):
            script = e.get(var)
            if script:
                _need(Path(script), var, "fix the path in .env or leave it blank")
                env.update(batch_env(script))
        cfg.ov_models.mkdir(parents=True, exist_ok=True)
        cfg.gguf.mkdir(parents=True, exist_ok=True)
        env.update({
            "CHAT_MODEL": e.get("CHAT_MODEL", "Qwen/Qwen3-8B-GGUF:Q4_K_M"),
            "LLAMA_SERVER_BIN": str(cfg.llama_bin),
            "LLAMA_MODELS_DIR": str(cfg.gguf),
            "LLAMA_PORT": e.get("LLAMA_PORT", "8081"),
            "LLAMA_EXTRA_ARGS": e.get("LLAMA_EXTRA_ARGS"),
            "EMBED_MODEL": e.get("EMBED_MODEL", "BAAI/bge-base-en-v1.5"),
            "EMBED_DEVICE": e.get("EMBED_DEVICE", "NPU"),
            "LLM_THINKING": e.get("LLM_THINKING", "off"),
            "MAX_NEW_TOKENS": e.get("MAX_NEW_TOKENS", "2048"),
            "SWITCH_ALLOW_CPU": e.get("SWITCH_ALLOW_CPU", "off"),
            "HF_TOKEN": e.get("HF_TOKEN"),
            "MODELS_DIR": str(cfg.ov_models),
            "EXTRA_MODEL_DIRS": e.get("EXTRA_MODEL_DIRS"),
            "SERVER_HOST": cfg.ov_host, "SERVER_PORT": cfg.ov_port,
            "ZE_INIT_ALL_DRIVER_TYPES_ENABLE": "1",
            "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
        })
        return [str(cfg.ov_python), str(BASE_DIR / "openvino" / "server.py")], env, BASE_DIR

    if key == "web":
        _need(cfg.py, "Project venv", r"run scripts\install.ps1")
        env.update({
            "QDRANT_URL": e.get("QDRANT_URL", f"http://127.0.0.1:{cfg.qdrant_port}"),
            "OLLAMA_HOST": e.get("OPENVINO_URL", f"http://127.0.0.1:{cfg.ov_port}"),
            "QDRANT_COLLECTION": e.get("QDRANT_COLLECTION", "rss_articles"),
            "DEFAULT_MODEL": e.get("CHAT_MODEL", "Qwen/Qwen3-8B-GGUF:Q4_K_M"),
            "TOP_K_MAX": e.get("TOP_K_MAX", "100"),
            "SERVICE_CONTROLS": e.get("SERVICE_CONTROLS", "on"),
            "SERVICE_CONTROLS_PIN": e.get("SERVICE_CONTROLS_PIN"),
            "QUERY_STATS_LOG": e.get("QUERY_STATS_LOG", cfg.data / "query_stats.jsonl"),
        })
        argv = [str(cfg.py), "-m", "streamlit", "run", "app.py", "--server.port", cfg.web_port,
                "--server.address", e.get("WEB_HOST", "0.0.0.0"), "--server.headless", "true",
                "--browser.gatherUsageStats", "false", "--theme.base", "dark"]
        return argv, env, BASE_DIR / "web"

    if key == "rss":
        _need(cfg.py, "Project venv", r"run scripts\install.ps1")
        for k in ("FRESHRSS_BASE_URL", "FRESHRSS_USER", "FRESHRSS_API_PASS", "PG_HOST", "PG_PORT", "PG_DB",
                  "PG_USER", "PG_PASS"):
            env[k] = e.get(k)
        env.update({
            "EMBEDDING_HOST": f"http://127.0.0.1:{cfg.ov_port}", "OLLAMA_HOST": f"http://127.0.0.1:{cfg.ov_port}",
            "EMBED_MODEL": "bge-base-en-v1.5",
            "QDRANT_HOST": "127.0.0.1", "QDRANT_PORT": cfg.qdrant_port,
            "QDRANT_RETENTION_DAYS": e.get("QDRANT_RETENTION_DAYS", "30"),
        })
        return [str(cfg.py), str(BASE_DIR / "rss" / "sync_freshrss.py")], env, BASE_DIR

    raise ConfigError(f"unknown service '{key}' ({'|'.join(SERVICES)})")


def missing_install(key: str, cfg: Optional[Config] = None) -> Optional[str]:
    """Why a service cannot start (its program is not installed), or None."""
    try:
        cfg = cfg or load_config()
        path = {"qdrant": cfg.qdrant_exe, "openvino": cfg.ov_python, "web": cfg.py, "rss": cfg.py}[key]
        return None if path.exists() else f"{path} not found"
    except Exception as ex:  # noqa: BLE001
        return str(ex)


# ==============================================================================
# State files and processes
# ==============================================================================
def _state_path(key: str, cfg: Config) -> Path:
    return cfg.run_dir / f"{key}.json"


def read_state(key: str, cfg: Optional[Config] = None) -> dict:
    cfg = cfg or load_config()
    try:
        return json.loads(_state_path(key, cfg).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_state(key: str, cfg: Config, **changes) -> dict:
    st = read_state(key, cfg)
    st.update(changes)
    p = _state_path(key, cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
    os.replace(tmp, p)
    return st


def _proc(pid: Optional[int], create_time: Optional[float]):
    """The live psutil.Process for (pid, create_time), or None (a reused pid does not count)."""
    if not pid or psutil is None:
        return None
    try:
        p = psutil.Process(int(pid))
        if create_time and abs(p.create_time() - float(create_time)) > 2:
            return None
        if p.status() == psutil.STATUS_ZOMBIE:
            return None
        return p
    except (psutil.Error, ValueError):
        return None


def supervisor(key: str, cfg: Optional[Config] = None):
    st = read_state(key, cfg)
    return _proc(st.get("pid"), st.get("create_time"))


def child(key: str, cfg: Optional[Config] = None):
    st = read_state(key, cfg)
    return _proc(st.get("child_pid"), st.get("child_create_time"))


def is_running(key: str, cfg: Optional[Config] = None) -> bool:
    return supervisor(key, cfg) is not None


def log_path(key: str) -> Path:
    return LOG_DIR / f"{key}.log"


def _rotate(path: Path, max_bytes: int = 20 * 2**20) -> None:
    try:
        if path.stat().st_size > max_bytes:
            old = path.with_suffix(".log.1")
            if old.exists():
                old.unlink()
            path.rename(old)
    except OSError:
        pass


def _log(key: str, msg: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(log_path(key), "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [k13ctl] {msg}\n")


def _popen_flags() -> dict:
    if IS_WIN:
        return {"creationflags": CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW}
    return {"start_new_session": True}


def spawn_detached(argv: List[str], cwd: Optional[Path] = None, log: Optional[Path] = None) -> int:
    """Start a hidden process that outlives its parent (the portal, a scheduled task, a console)."""
    out = open(log, "ab") if log else subprocess.DEVNULL
    try:
        kw = _popen_flags()
        if IS_WIN:
            try:  # leave the parent's job object, so closing the parent does not kill it
                return subprocess.Popen(argv, cwd=cwd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                        close_fds=True, creationflags=kw["creationflags"] | CREATE_BREAKAWAY_FROM_JOB).pid
            except OSError:
                pass
        return subprocess.Popen(argv, cwd=cwd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                close_fds=True, **kw).pid
    finally:
        if log:
            out.close()


def ctl_argv(*args: str, windowless: bool = True) -> List[str]:
    """Command line that runs k13ctl.py with the project venv (pythonw on Windows: no console window)."""
    py = venv_python(BASE_DIR / ".venv", windowless=windowless)
    if not py.exists():
        py = Path(sys.executable)
    return [str(py), str(BASE_DIR / "scripts" / "k13ctl.py"), *args]


# ------------------------------------------------------------------------------ supervisor loop
def supervise(key: str) -> int:
    """Run one service in the foreground of this process, restarting a daemon that fails. Returns its exit code."""
    svc = SERVICES[key]
    cfg = load_config()
    me = psutil.Process() if psutil else None
    write_state(key, cfg, pid=os.getpid(), create_time=me.create_time() if me else None, child_pid=None,
                child_create_time=None, supervisor_started=time.time(), restarts=0, gave_up=False)
    restarts, quick_fails, code = 0, 0, 0
    while True:
        cfg = load_config()
        _rotate(log_path(key))
        started = time.time()
        try:
            argv, env, cwd = build(key, cfg)
        except Exception as ex:  # noqa: BLE001
            _log(key, f"cannot start: {ex}")
            code = 127
        else:
            _log(key, f"starting: {' '.join(argv)}")
            with open(log_path(key), "ab") as lf:
                try:
                    p = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=lf,
                                         stderr=subprocess.STDOUT,
                                         creationflags=CREATE_NO_WINDOW if IS_WIN else 0)
                except OSError as ex:
                    _log(key, f"cannot start: {ex}")
                    code = 127
                else:
                    ct = psutil.Process(p.pid).create_time() if psutil else None
                    write_state(key, cfg, child_pid=p.pid, child_create_time=ct, child_started=started)
                    code = p.wait()
        write_state(key, cfg, child_pid=None, child_create_time=None, last_exit=code, last_exit_at=time.time())
        _log(key, f"exited with code {code}")
        if svc.kind == "oneshot" or code == 0:
            break
        quick_fails = quick_fails + 1 if time.time() - started < 60 else 0
        if quick_fails >= 5:
            _log(key, "failed 5 times in a row within a minute of starting; giving up (fix the error above, then start it again)")
            write_state(key, cfg, gave_up=True)
            break
        restarts += 1
        write_state(key, cfg, restarts=restarts)
        _log(key, "restarting in 10 s")
        time.sleep(10)
    write_state(key, cfg, pid=None, create_time=None)
    return code


# ------------------------------------------------------------------------------ start / stop
def start(key: str) -> Tuple[bool, str]:
    if key not in SERVICES:
        return False, f"unknown service '{key}'"
    cfg = load_config()
    if is_running(key, cfg):
        return True, f"{key} is already running"
    why = missing_install(key, cfg)
    if why:
        return False, f"{key} is not installed: {why}"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    pid = spawn_detached(ctl_argv("_supervise", key), cwd=BASE_DIR, log=LOG_DIR / "k13ctl.log")
    # wait until the supervisor has registered itself, so a status right after shows it
    for _ in range(50):
        if read_state(key, cfg).get("pid") == pid:
            break
        time.sleep(0.1)
    return True, f"{key} started (supervisor pid {pid})"


def _protected_pids() -> set:
    """This process and its ancestors: a restart launched from the portal must not kill itself."""
    out = {os.getpid()}
    if psutil:
        try:
            out |= {p.pid for p in psutil.Process().parents()}
        except psutil.Error:
            pass
    return out


def kill_tree(proc, timeout: float = 20) -> None:
    keep = _protected_pids()
    try:
        kids = proc.children(recursive=True)
    except psutil.Error:
        kids = []
    procs = [p for p in [proc, *kids] if p.pid not in keep]
    for p in procs:          # the parent first, so a supervisor cannot restart what we stop next
        try:
            p.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(procs, timeout=timeout)
    for p in alive:
        try:
            p.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(alive, timeout=5)


def stop(key: str) -> Tuple[bool, str]:
    if key not in SERVICES:
        return False, f"unknown service '{key}'"
    cfg = load_config()
    sup, kid = supervisor(key, cfg), child(key, cfg)
    if sup is None and kid is None:
        return True, f"{key} is not running"
    for p in (sup, kid):
        if p is not None:
            kill_tree(p)
    write_state(key, cfg, pid=None, create_time=None, child_pid=None, child_create_time=None,
                stopped_at=time.time(), last_exit=None)
    _log(key, "stopped by k13ctl")
    return True, f"{key} stopped"


def restart(key: str) -> Tuple[bool, str]:
    stop(key)
    return start(key)


# ------------------------------------------------------------------------------ status (systemd-like fields)
def human_duration(secs: float) -> str:
    secs = int(secs)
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


def tree_rss(proc) -> Optional[int]:
    if proc is None:
        return None
    total = 0
    try:
        for p in [proc, *proc.children(recursive=True)]:
            try:
                total += p.memory_info().rss
            except psutil.Error:
                pass
    except psutil.Error:
        return None
    return total


def status(key: str, cfg: Optional[Config] = None) -> dict:
    """{'state': active|activating|inactive|failed|not-installed, 'pid', 'uptime', 'memory', 'restarts', ...}"""
    cfg = cfg or load_config()
    st = read_state(key, cfg)
    sup = _proc(st.get("pid"), st.get("create_time"))
    kid = _proc(st.get("child_pid"), st.get("child_create_time"))
    out = {"key": key, "name": SERVICES[key].name, "pid": kid.pid if kid else None,
           "restarts": st.get("restarts", 0), "last_exit": st.get("last_exit"), "uptime": "", "memory": None,
           "log": str(log_path(key))}
    if sup and kid:
        out["state"] = "active"
        out["uptime"] = human_duration(time.time() - float(st.get("child_started") or time.time()))
        out["memory"] = tree_rss(kid)
    elif sup:
        out["state"] = "activating"   # between restarts
    elif kid:                          # supervisor gone, service still up (should not happen)
        out["state"] = "active"
        out["memory"] = tree_rss(kid)
    elif st.get("last_exit") not in (None, 0) or st.get("gave_up"):
        out["state"] = "failed"
    else:
        out["state"] = "inactive"
    if out["state"] in ("inactive", "failed"):
        why = missing_install(key, cfg)
        if why:
            out["state"], out["error"] = "not-installed", why
    if st.get("last_exit_at"):
        out["last_run"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st["last_exit_at"]))
    return out


# ==============================================================================
# Logs
# ==============================================================================
_LEVELS = {
    "err": re.compile(r"error|exception|traceback|critical|fatal|failed", re.I),
    "warning": re.compile(r"error|exception|traceback|critical|fatal|failed|warn", re.I),
}


def tail(path: Path, lines: int = 100, level: str = "") -> List[str]:
    """Last `lines` lines of a log (optionally only error / warning lines)."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            want = lines * (40 if level in _LEVELS else 1)
            block, data = 65536, b""
            while size > 0 and data.count(b"\n") <= want:
                step = min(block, size)
                size -= step
                f.seek(size)
                data = f.read(step) + data
                block *= 2
    except OSError:
        return []
    out = data.decode("utf-8", errors="replace").splitlines()
    if level in _LEVELS:
        out = [l for l in out if _LEVELS[level].search(l)]
    return out[-lines:]


# ==============================================================================
# Task Scheduler (the systemd timers)
# ==============================================================================
def _ps(script: str, timeout: float = 30) -> subprocess.CompletedProcess:
    return subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                           "-Command", script], capture_output=True, text=True, timeout=timeout, errors="replace",
                          creationflags=CREATE_NO_WINDOW if IS_WIN else 0)


def _ps_quote(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def task_info(name: str) -> dict:
    """{'state': Ready|Running|Disabled|not-found, 'next_run', 'last_run', 'last_result'} or {'error': ...}."""
    if not IS_WIN:
        return {"error": "Task Scheduler is only available on Windows"}
    ps = (f"$t = Get-ScheduledTask -TaskName {_ps_quote(name)} -ErrorAction SilentlyContinue; "
          "if (-not $t) { '{\"state\":\"not-found\"}'; exit 0 }; $i = $t | Get-ScheduledTaskInfo; "
          "$f = 'yyyy-MM-dd HH:mm:ss'; "
          "[pscustomobject]@{ state = [string]$t.State; "
          "next_run = $(if ($i.NextRunTime) { $i.NextRunTime.ToString($f) } else { '' }); "
          "last_run = $(if ($i.LastRunTime -and $i.LastRunTime.Year -gt 2000) { $i.LastRunTime.ToString($f) } else { '' }); "
          "last_result = $i.LastTaskResult } | ConvertTo-Json -Compress")
    try:
        r = _ps(ps)
        return json.loads(r.stdout.strip() or "{}") if r.returncode == 0 else {"error": (r.stderr or "").strip()[:300]}
    except (OSError, ValueError, subprocess.TimeoutExpired) as ex:
        return {"error": str(ex)}


def task_set(name: str, action: str) -> Tuple[bool, str]:
    """enable | disable | run a scheduled task (schtasks.exe: no PowerShell start-up, locale independent)."""
    if not IS_WIN:
        return False, "Task Scheduler is only available on Windows"
    flag = {"enable": ["/Change", "/ENABLE"], "disable": ["/Change", "/DISABLE"], "run": ["/Run"]}[action]
    try:
        r = subprocess.run(["schtasks.exe", *flag[:1], "/TN", name, *flag[1:]], capture_output=True, text=True,
                           timeout=30, errors="replace", creationflags=CREATE_NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired) as ex:
        return False, str(ex)
    if r.returncode == 0:
        return True, f"{name}: {action} done"
    return False, (r.stderr or r.stdout or f"schtasks exited with {r.returncode}").strip()
