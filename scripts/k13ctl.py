"""Control the K13 services on Windows (the Ubuntu k13ctl.sh).

    k13ctl status
    k13ctl {start|stop|restart} {qdrant|openvino|web|rss|all}
    k13ctl logs {qdrant|openvino|web|rss} [lines]   follow live in a console; piped, print the last lines
    k13ctl sync            run one RSS sync now and wait for it (what the "K13 RSS Sync" task runs)
    k13ctl timer {on|off}  turn the 5-minute RSS sync task on or off
    k13ctl test            wait for the models, then embedding + chat smoke tests
    k13ctl mem             memory per process (RAM + GPU), leftover llama-servers
    k13ctl probe [--sizes 4000,12000]   chat answers at several prompt sizes
    k13ctl brief [brief.py args]        daily news brief (dry run unless --post)
    k13ctl backup {k13|postgres} [--keep N] [--dest DIR]   backup to DROPIT_DIR, output appended to logs\backup_*.log
    k13ctl reports [run_reports.py args]   nightly batch reports (reports\reports.json); --dry-run, --groups, --date

"start/stop/restart rss" turns the scheduled sync on/off; "start rss" also runs one sync right away.
Run it as scripts\\k13ctl.cmd (uses the project's .venv).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k13win as k  # noqa: E402

ALL = k.START_ORDER + ["rss"]


def usage(code: int = 1):
    print(__doc__.strip())
    sys.exit(code)


def targets(name: str):
    if name == "all":
        return ALL
    if name not in k.SERVICES:
        sys.exit(f"[!] unknown service '{name}' (qdrant|openvino|web|rss|all)")
    return [name]


def health_line(cfg) -> None:
    def get(url, timeout):
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read()
    print("\n--- health ---")
    try:
        get(f"http://127.0.0.1:{cfg.qdrant_port}/healthz", 3)
        print("qdrant  : ok")
    except Exception:
        print("qdrant  : not responding")
    try:
        d = json.loads(get(f"http://127.0.0.1:{cfg.ov_port}/healthz", 20))
        print(f"openvino: {d.get('status')} | chat: {d.get('llm_pipeline')} on {d.get('llm_hardware')} "
              f"{d.get('current_model')} ctx {d.get('llm_max_context')} | embeddings: OpenVINO on {d.get('embed_hardware')}")
        sw = d.get("model_switch") or {}
        print(f"          chat model {sw.get('state')} {sw.get('error') or ''}")
        if d.get("embed_hardware") != "NPU":
            why = d.get("embed_error") or d.get("embed_fallback_reason") or "see scripts\\k13ctl logs openvino"
            print(f"[!] embeddings are not on the NPU ({d.get('embed_hardware')}): {why}")
    except Exception:
        print("openvino: not responding yet (starting or loading models: scripts\\k13ctl logs openvino)")


def cmd_status() -> None:
    cfg = k.load_config()
    for key in ALL:
        s = k.status(key, cfg)
        mem = f"{s['memory'] / 2**20:,.0f} MB" if s.get("memory") else ""
        extra = s.get("error") or (f"last exit {s['last_exit']}" if s["state"] == "failed" else "")
        if key == "rss" and s.get("last_run"):
            extra = (extra + " " if extra else "") + f"last run {s['last_run']} (exit {s.get('last_exit')})"
        print(f"{key:9s} {s['state']:13s} {('pid ' + str(s['pid'])) if s['pid'] else '':11s} {s['uptime']:9s} {mem:>10s}  {extra}")
        if s["state"] == "failed":
            errs = k.tail(k.log_path(key), 3, "err")
            if errs:
                print(f"{'':9s} last error: {errs[-1].strip()[:200]}   (more: scripts\\k13ctl logs {key} 60)")
    t = k.task_info(k.TASK_RSS)
    if "error" not in t:
        print(f"{'rss timer':9s} {t.get('state', '?'):13s} next {t.get('next_run') or '-'}  last {t.get('last_run') or '-'}")
    h = k.task_info(k.TASK_HUB)
    if "error" not in h:
        print(f"{'autostart':9s} {h.get('state', '?'):13s} (Task Scheduler '{k.TASK_HUB}', at logon)")
    health_line(cfg)


def cmd_logs(key: str, lines: int) -> None:
    path = k.log_path(key)
    if not path.exists():
        sys.exit(f"[!] no log yet: {path}")
    for line in k.tail(path, lines):
        print(line)
    if not sys.stdout.isatty():
        return
    with open(path, "rb") as f:   # follow, like journalctl -f
        f.seek(0, os.SEEK_END)
        try:
            while True:
                chunk = f.read()
                if chunk:
                    sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                    sys.stdout.flush()
                else:
                    if path.stat().st_size < f.tell():   # rotated
                        f.seek(0)
                    time.sleep(0.5)
        except KeyboardInterrupt:
            pass


def cmd_sync() -> int:
    """One RSS sync in this process (skipped if one is already running, like flock / systemd did)."""
    if k.is_running("rss"):
        print("[*] an RSS sync is already running")
        return 0
    return k.supervise("rss")


def run_py(script: str, *args: str) -> int:
    cfg = k.load_config()
    py = cfg.py if cfg.py.exists() else Path(sys.executable)
    return subprocess.call([str(py), str(k.BASE_DIR / script), *args],
                           env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})


def cmd_backup(which: str, args) -> int:
    """Run a backup script; from a scheduled task (no console) its output goes to logs\\backup_<which>.log."""
    return run_logged(f"scripts/backup_{which}.py", f"backup_{which}", args)


def run_logged(script: str, logname: str, args) -> int:
    """Run a script in a console as usual; from a scheduled task (no console) append its output to logs\\<logname>.log."""
    if sys.stdout is not None and sys.stdout.isatty():
        return run_py(script, *args)
    k.LOG_DIR.mkdir(parents=True, exist_ok=True)
    cfg = k.load_config()
    py = cfg.py if cfg.py.exists() else Path(sys.executable)
    with open(k.LOG_DIR / f"{logname}.log", "ab") as log:
        log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n".encode())
        log.flush()
        return subprocess.call([str(py), str(k.BASE_DIR / script), *args], stdout=log, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, creationflags=k.CREATE_NO_WINDOW if k.IS_WIN else 0,
                               env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"})


def main(argv) -> int:
    if not argv:
        argv = ["status"]
    cmd, rest = argv[0], argv[1:]
    if cmd in ("-h", "--help", "help"):
        usage(0)
    if cmd == "status":
        cmd_status()
    elif cmd in ("start", "stop", "restart"):
        if not rest:
            usage()
        ok_all = True
        for key in targets(rest[0]):
            if key == "rss":
                ok, msg = k.task_set(k.TASK_RSS, "disable" if cmd == "stop" else "enable")
                print(("[+] " if ok else "[!] ") + f"rss timer: {msg}")
                if cmd == "stop":
                    ok, msg = k.stop("rss")
                elif rest[0] == "rss":           # "start rss" = sync now as well
                    ok, msg = k.start("rss")
                else:
                    continue
            else:
                ok, msg = getattr(k, cmd)(key)
            ok_all &= ok
            print(("[+] " if ok else "[!] ") + msg)
        return 0 if ok_all else 1
    elif cmd == "timer":
        if not rest or rest[0] not in ("on", "off"):
            usage()
        ok, msg = k.task_set(k.TASK_RSS, "enable" if rest[0] == "on" else "disable")
        print(("[+] " if ok else "[!] ") + msg)
        return 0 if ok else 1
    elif cmd == "logs":
        if not rest:
            usage()
        cmd_logs(targets(rest[0])[0], int(rest[1]) if len(rest) > 1 else 100)
    elif cmd == "sync":
        return cmd_sync()
    elif cmd == "_supervise":           # internal: what start() launches in the background
        return k.supervise(rest[0])
    elif cmd == "_stop":                # internal: stop a service only (the portal's "stop this sync run")
        ok, msg = k.stop(targets(rest[0])[0])
        print(msg)
        return 0 if ok else 1
    elif cmd == "test":
        cfg = k.load_config()
        return run_py("openvino/smoke_test.py", "--url", f"http://127.0.0.1:{cfg.ov_port}", *rest)
    elif cmd == "mem":
        return run_py("openvino/mem_report.py", k.load_config().ov_port)
    elif cmd == "probe":
        cfg = k.load_config()
        return run_py("openvino/chat_probe.py", "--url", f"http://127.0.0.1:{cfg.ov_port}", *rest)
    elif cmd == "brief":
        return run_py("brief/brief.py", *rest)
    elif cmd == "reports":
        return run_logged("reports/run_reports.py", "reports", rest)
    elif cmd == "backup":
        if not rest or rest[0] not in ("k13", "postgres"):
            usage()
        return cmd_backup(rest[0], rest[1:])
    else:
        usage()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) or 0)
