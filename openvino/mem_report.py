"""Where the K13's memory goes. Used by `scripts\\k13ctl mem`.

Prints the portal, the AI server and every llama-server (RAM and GPU memory), leftover llama-servers, and the
system's available memory and file cache. Run it before and after chatting / switching models to see what grows.
Needs psutil (in both venvs).
"""
import json
import os
import re
import sys
import urllib.request

import psutil

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llama_chat import gpu_mb, rss_mb, system_memory  # noqa: E402


def procs():
    rows = []
    for p in psutil.process_iter(["pid", "ppid", "name", "cmdline"]):
        try:
            exe = (p.info["name"] or "").lower()
            argv = p.info["cmdline"] or []
            cmd = " ".join(argv).replace("\\", "/")
        except psutil.Error:
            continue
        exe = exe[:-4] if exe.endswith(".exe") else exe
        if "k13ctl.py" in cmd:          # the k13ctl supervisors themselves
            continue
        if exe == "llama-server" or (exe.startswith("python") or exe == "qdrant") and re.search(
                r"openvino/server\.py|streamlit run|sync_freshrss|qdrant", cmd):
            name = ("llama-server" if exe == "llama-server" else "AI server" if "server.py" in cmd else
                    "portal" if "streamlit" in cmd else "rss sync" if "sync_freshrss" in cmd else "qdrant")
            rows.append((name, p.info["pid"], p.info["ppid"] or 0, rss_mb(p.info["pid"]), gpu_mb(p.info["pid"])))
    return sorted(rows)


def main():
    port = sys.argv[1] if len(sys.argv) > 1 else "11434"
    rows = procs()
    print(f"{'process':14s} {'pid':>8s} {'parent':>8s} {'RAM MB':>9s} {'GPU MB':>9s}")
    for name, pid, ppid, ram, gpu in rows:
        print(f"{name:14s} {pid:8d} {ppid:8d} {ram or 0:9.0f} {gpu if gpu is not None else '-':>9}")
    servers = [r for r in rows if r[0] == "AI server"]
    llamas = [r for r in rows if r[0] == "llama-server"]
    own = {r[1] for r in servers}
    stray = [r for r in llamas if r[2] not in own]
    if len(llamas) > 1 or stray:
        print(f"\n[!] {len(llamas)} llama-server processes; not started by the AI server: {[r[1] for r in stray]}")
    m = system_memory()
    print(f"\nsystem: {m.get('total_mb')} MB total, {m.get('available_mb')} MB available, "
          f"{m.get('page_cache_mb')} MB file cache (reclaimable)")
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=10) as r:
            h = json.load(r)
        print(f"chat model: {h.get('current_model')} on {h.get('llm_hardware')}, context {h.get('llm_max_context')}")
    except Exception as e:
        print(f"AI server not answering: {e}")


if __name__ == "__main__":
    main()
