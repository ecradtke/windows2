"""K13 AI Stack backup: the Qdrant vector database + the project folder in one .tar.gz on the "dropit" share.

    .venv\\Scripts\\python.exe scripts\\backup_k13.py [--no-env] [--keep N] [--dest DIR]

    --no-env    leave .env (passwords/tokens) out of the archive
    --keep N    keep only the newest N backups in dropit (default: keep all)
    --dest DIR  override the dropit folder (default: DROPIT_DIR in .env, e.g. \\\\192.168.4.22\\dropit)

Output: <dropit>/fetch42_backup_YYYYmmdd_HHMMSS.tar.gz
  fetch42/          project folder (minus .git, venvs, caches, logs)
  qdrant_snapshot/  Qdrant full-storage snapshot (or a raw copy of the storage folder as a fallback)
  restore.txt       how to restore
Standard library only (opens with 7-Zip, or `tar -xzf` in a Windows terminal).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from k13win import BASE_DIR, load_config  # noqa: E402

SKIP_DIRS = {".git", ".venv", ".venv-openvino", "venv", "__pycache__", "openvino_models", "logs"}


def http(method: str, url: str, timeout: float = 600) -> bytes:
    req = urllib.request.Request(url, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def prune(dest: Path, pattern: str, keep: int) -> None:
    if keep <= 0:
        return
    old = sorted(dest.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)[keep:]
    for f in old:
        print(f"[*] Pruning old backup: {f.name}")
        f.unlink(missing_ok=True)


def publish(local: Path, dest: Path) -> Path:
    """Copy onto the share under a temporary name first, so readers never see a partial file."""
    part = dest / f".{local.name}.part"
    final = dest / local.name
    shutil.copyfile(local, part)
    os.replace(part, final)
    with tarfile.open(final, "r:gz") as t:   # verify it reads back
        t.getmembers()
    return final


def main() -> int:
    ap = argparse.ArgumentParser(description="Back up the project + Qdrant to the dropit folder.")
    ap.add_argument("--no-env", action="store_true")
    ap.add_argument("--keep", type=int, default=0)
    ap.add_argument("--dest", default="")
    a = ap.parse_args()

    cfg = load_config()
    dest = Path(a.dest or cfg.env.get("DROPIT_DIR", r"\\192.168.4.22\dropit"))
    qdrant_url = cfg.env.get("QDRANT_URL", f"http://localhost:{cfg.qdrant_port}").rstrip("/")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    name = f"fetch42_backup_{stamp}.tar.gz"
    print("=" * 50)
    print(f"  K13 AI Stack: Backup\n  Project:  {BASE_DIR}\n  Target:   {dest / name}")
    print("=" * 50)

    if not dest.is_dir():
        print(f"[!] ERROR: dropit folder not found: {dest}\n    Check the share is reachable (open it in Explorer once "
              f"to save the login), or set DROPIT_DIR in .env / pass --dest.")
        return 1

    with tempfile.TemporaryDirectory(prefix="k13-backup-") as tmp:
        stage = Path(tmp)
        snapdir = stage / "qdrant_snapshot"
        snapdir.mkdir()
        print(f"[*] Requesting Qdrant snapshot from {qdrant_url}...")
        snap = ""
        try:
            http("GET", f"{qdrant_url}/healthz", 5)
            snap = json.loads(http("POST", f"{qdrant_url}/snapshots?wait=true"))["result"]["name"]
        except Exception as e:  # noqa: BLE001
            print(f"[!] Qdrant snapshot failed: {e}")
        if snap:
            local = cfg.qdrant_snapshots / snap
            if local.is_file():
                shutil.copy2(local, snapdir / snap)
                print(f"[+] Snapshot {snap} captured.")
            else:
                with urllib.request.urlopen(f"{qdrant_url}/snapshots/{snap}", timeout=3600) as r, \
                        open(snapdir / snap, "wb") as f:
                    shutil.copyfileobj(r, f)
                print(f"[+] Snapshot {snap} downloaded over HTTP.")
            try:   # do not let snapshots pile up on the server
                http("DELETE", f"{qdrant_url}/snapshots/{snap}?wait=true", 60)
            except Exception:  # noqa: BLE001
                pass
        elif cfg.qdrant_storage.is_dir():
            print(f"[!] Qdrant API unavailable: copying {cfg.qdrant_storage} as is "
                  "(stop Qdrant first with `scripts\\k13ctl stop qdrant` if you need it crash-consistent).")
            shutil.copytree(cfg.qdrant_storage, snapdir / "storage")
        else:
            print("[!] WARNING: no Qdrant data found; continuing with the project files only.")

        (stage / "restore.txt").write_text(
            f"Backup created {stamp} on {socket.gethostname()}\n"
            "Project files : extract, then copy fetch42\\ wherever you keep the project.\n"
            "Qdrant (snapshot file):\n"
            '  curl.exe -X POST "http://localhost:6333/snapshots/upload?priority=snapshot" -F "snapshot=@qdrant_snapshot\\<file>.snapshot"\n'
            "  (or start qdrant.exe with: --storage-snapshot <file>.snapshot)\n"
            "Qdrant (raw storage fallback): scripts\\k13ctl stop qdrant, replace QDRANT_STORAGE_DIR\n"
            "  with qdrant_snapshot\\storage, then scripts\\k13ctl start qdrant.\n", encoding="utf-8")

        skip_paths = {p.resolve() for p in (cfg.qdrant_storage, cfg.qdrant_snapshots)}

        def keep(ti: tarfile.TarInfo):
            parts = Path(ti.name).parts
            if any(p in SKIP_DIRS for p in parts) or ti.name.endswith((".pyc", ".gguf")):
                return None
            if a.no_env and len(parts) == 2 and parts[1] == ".env":
                return None
            rel = Path(*parts[1:]) if len(parts) > 1 else Path()
            if (BASE_DIR / rel).resolve() in skip_paths:
                return None
            return ti

        print("[*] Compressing project + vector DB...")
        archive = stage / name
        with tarfile.open(archive, "w:gz", compresslevel=6) as t:
            t.add(BASE_DIR, arcname="fetch42", filter=keep)
            t.add(snapdir, arcname="qdrant_snapshot")
            t.add(stage / "restore.txt", arcname="restore.txt")
        final = publish(archive, dest)

    print(f"[+] Backup written: {final} ({final.stat().st_size / 2**20:,.1f} MB)")
    if not a.no_env:
        print("[!] The archive contains .env credentials: keep the share access-restricted (or use --no-env).")
    prune(dest, "fetch42_backup_*.tar.gz", a.keep)
    print("[+] Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
