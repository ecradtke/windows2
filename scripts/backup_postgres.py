"""K13 AI Stack PostgreSQL backup: dumps the databases on the NAS (PG_HOST:PG_PORT from .env) into one .tar.gz
on the "dropit" share.

    .venv\\Scripts\\python.exe scripts\\backup_postgres.py [--db NAME]... [--keep N] [--dest DIR]

    --db NAME   database to dump (repeatable). Default: fetch42 and freshrss
    --keep N    keep only the newest N postgres backups in dropit (default: all)
    --dest DIR  override the dropit folder (default: DROPIT_DIR in .env)

Output: <dropit>/fetch42_postgres_YYYYmmdd_HHMMSS.tar.gz with one <db>.dump per database (pg_dump custom format)
plus restore.txt.

Needs pg_dump.exe (PostgreSQL client tools: `winget install PostgreSQL.PostgreSQL.17`, client tools are enough),
on PATH, in C:\\Program Files\\PostgreSQL\\<version>\\bin, or set PG_DUMP in .env. pg_dump must be the same major
version as the server or newer. The password goes through a private temporary pgpass file, never the command line.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backup_k13 import prune, publish  # noqa: E402
from k13win import load_config  # noqa: E402


def find_pg_dump(configured: str) -> str:
    if configured:
        return configured
    found = shutil.which("pg_dump")
    if found:
        return found
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    cands = glob.glob(os.path.join(pf, "PostgreSQL", "*", "bin", "pg_dump.exe"))
    cands.sort(key=lambda p: [int(x) if x.isdigit() else 0 for x in Path(p).parts[-3].split(".")], reverse=True)
    return cands[0] if cands else ""


def esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace(":", "\\:")


def main() -> int:
    ap = argparse.ArgumentParser(description="Dump the NAS PostgreSQL databases to the dropit folder.")
    ap.add_argument("--db", action="append", default=[])
    ap.add_argument("--keep", type=int, default=0)
    ap.add_argument("--dest", default="")
    a = ap.parse_args()

    cfg = load_config()
    e = cfg.env
    dest = Path(a.dest or e.get("DROPIT_DIR", r"\\192.168.4.22\dropit"))
    host = e.get("PG_HOST", e.get("NAS_HOST", "192.168.4.22"))
    port = e.get("PG_PORT", "5433")
    user = e.get("PG_USER", "freshrss_user")
    pw = e.get("PG_PASS")
    dbs = a.db or ["fetch42", "freshrss"]

    if not pw:
        print("[!] ERROR: PG_PASS is not set in .env.")
        return 1
    pg_dump = find_pg_dump(e.get("PG_DUMP"))
    if not pg_dump or not Path(pg_dump).exists() and not shutil.which(pg_dump):
        print("[!] ERROR: pg_dump not found. Install the PostgreSQL client tools "
              "(winget install PostgreSQL.PostgreSQL.17) or set PG_DUMP in .env to pg_dump.exe.")
        return 1
    if not dest.is_dir():
        print(f"[!] ERROR: dropit folder {dest} is missing or not reachable.")
        return 1

    stamp = time.strftime("%Y%m%d_%H%M%S")
    name = f"fetch42_postgres_{stamp}.tar.gz"
    print("=" * 50)
    print(f"  K13 AI Stack: PostgreSQL Backup\n  Server:  {user}@{host}:{port}\n  Target:  {dest / name}")
    print("=" * 50)

    with tempfile.TemporaryDirectory(prefix="k13-pg-") as tmp:
        stage = Path(tmp)
        pgdir = stage / "pg"
        pgdir.mkdir()
        passfile = stage / "pgpass.conf"
        passfile.write_text(f"{esc(host)}:{port}:*:{esc(user)}:{esc(pw)}\n", encoding="utf-8")
        env = {**os.environ, "PGPASSFILE": str(passfile), "PGCONNECT_TIMEOUT": "10"}
        for db in dbs:
            print(f"[*] Dumping database: {db}")
            out = pgdir / f"{db}.dump"
            r = subprocess.run([pg_dump, "-h", host, "-p", port, "-U", user, "-d", db, "-Fc", "-Z", "6",
                                "--no-password", "-f", str(out)], env=env)
            if r.returncode != 0:
                print(f"[!] ERROR: pg_dump failed for {db} (exit {r.returncode})")
                return r.returncode
            print(f"[+] {db}.dump ({out.stat().st_size / 2**20:,.1f} MB)")
        (pgdir / "restore.txt").write_text(
            f"Backup created {stamp} from {host}:{port} (databases: {' '.join(dbs)})\n"
            "Restore one database (create it first if it doesn't exist):\n"
            "  createdb -h HOST -p PORT -U USER <db>\n"
            "  pg_restore -h HOST -p PORT -U USER -d <db> --no-owner --clean --if-exists <db>.dump\n"
            "List contents without restoring:  pg_restore -l <db>.dump\n", encoding="utf-8")
        passfile.unlink()
        archive = stage / name
        with tarfile.open(archive, "w:gz") as t:
            for f in sorted(pgdir.iterdir()):
                t.add(f, arcname=f.name)
        final = publish(archive, dest)

    print(f"[+] Backup written: {final} ({final.stat().st_size / 2**20:,.1f} MB)")
    prune(dest, "fetch42_postgres_*.tar.gz", a.keep)
    print("[+] Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
