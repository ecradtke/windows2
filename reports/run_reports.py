#!/usr/bin/env python3
"""Nightly batch reports: Qdrant articles from a time window -> local LLM -> Markdown/JSON files + Firestore.

Each report is one entry in reports/reports.json (id, group, window, prompt, ...). The scheduled task
"K13 Reports" runs this at 00:00 local time (scripts\\install-reports.cmd), so "yesterday" is the whole
previous calendar day: 00:00:00 to 23:59:59 in REPORT_TZ (default America/Chicago), DST-safe.

    scripts\\k13ctl reports                      run every enabled report for yesterday
    scripts\\k13ctl reports --report ai_headlines --date 2026-12-01
    scripts\\k13ctl reports --dry-run            show the window and matching articles, no LLM, no saving
    scripts\\k13ctl reports --groups             list the categories (FreshRSS groups) in Qdrant, with counts
    scripts\\k13ctl reports --no-firestore       local files only

Articles come from the Qdrant payload written by rss/sync_freshrss.py: "group" (the FreshRSS folder, e.g.
TechNews) and "published_at" (Unix seconds). Sources are added from the real article URLs, never by the model.
Firestore uses Application Default Credentials (gcloud auth application-default login) and the database in
FIRESTORE_DATABASE (default eve42), collection FIRESTORE_COLLECTION (default k13_reports).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None

ROOT = Path(__file__).resolve().parent.parent
CONFIG = Path(__file__).resolve().parent / "reports.json"
TEMPLATES = Path(__file__).resolve().parent / "templates"
SYSTEM_PROMPT = ("You are an objective, analytical news editor. You write short, factual briefs using only "
                 "the articles you are given, and you never invent facts, names, figures or links.")


# ---------------------------------------------------------------- config
def load_env(path: Path = ROOT / ".env") -> dict:
    """Read .env as KEY=VALUE text (never sourced). The real environment wins."""
    env = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = os.path.expandvars(v.strip().strip('"').strip("'"))
    env.update({k: v for k, v in os.environ.items() if v})
    return {k: v for k, v in env.items() if v != ""}


def load_reports(path: Path = CONFIG) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    reports = data["reports"] if isinstance(data, dict) else data
    ids = [r.get("id") for r in reports]
    for r in reports:
        missing = [k for k in ("id", "prompt") if not r.get(k)]
        if missing:
            raise ValueError(f"report {r!r} is missing {missing}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate report ids in {path}")
    return reports


def output_dir(env: dict) -> Path:
    if env.get("REPORTS_DIR"):
        return Path(env["REPORTS_DIR"])
    home = Path(env.get("K13_HOME") or Path(os.environ.get("LOCALAPPDATA", Path.home())) / "K13")
    return Path(env.get("K13_DATA_DIR") or home / "data") / "reports"


# ---------------------------------------------------------------- time window
def get_tz(name: str):
    if ZoneInfo is None:
        sys.exit("Python zoneinfo is missing (needs Python 3.9+ and the tzdata package on Windows).")
    return ZoneInfo(name)


def day_window(day: date, tz) -> tuple[datetime, datetime]:
    """[start, end) of one calendar day in tz. end is the next midnight, so 23:59:59.999 is included
    and DST days are 23 or 25 hours long, as they really are."""
    start = datetime(day.year, day.month, day.day, tzinfo=tz)
    nxt = day + timedelta(days=1)
    return start, datetime(nxt.year, nxt.month, nxt.day, tzinfo=tz)


def resolve_window(report: dict, tz, run_date: date | None, now: datetime | None = None):
    """(start, end, label) for the report's window. run_date (--date) pins the day to report on."""
    kind = report.get("window", "yesterday")
    if run_date is not None:
        day = run_date
    elif kind == "yesterday":
        day = (now or datetime.now(tz)).astimezone(tz).date() - timedelta(days=1)
    elif kind == "today":
        day = (now or datetime.now(tz)).astimezone(tz).date()
    else:
        raise ValueError(f"unknown window {kind!r} (use 'yesterday' or 'today')")
    start, end = day_window(day, tz)
    return start, end, day.isoformat()


# ---------------------------------------------------------------- Qdrant
def qdrant_filter(report: dict, start_ts: int, end_ts: int):
    from qdrant_client.models import FieldCondition, Filter, MatchValue, Range
    must = [FieldCondition(key="published_at", range=Range(gte=start_ts, lt=end_ts))]
    if report.get("group"):
        must.append(FieldCondition(key="group", match=MatchValue(value=report["group"])))
    if report.get("feed"):
        must.append(FieldCondition(key="feed", match=MatchValue(value=report["feed"])))
    return Filter(must=must)


def list_groups(q, coll: str) -> list[tuple[str, int]]:
    hits = q.facet(collection_name=coll, key="group", limit=200, exact=True).hits
    return sorted(((str(h.value), h.count) for h in hits), key=lambda x: -x[1])


def ensure_indexes(q, coll: str) -> None:
    """Keyword/integer indexes make the filters fast (and are required for facets)."""
    from qdrant_client.models import PayloadSchemaType
    for field, schema in (("published_at", PayloadSchemaType.INTEGER), ("group", PayloadSchemaType.KEYWORD),
                          ("feed", PayloadSchemaType.KEYWORD)):
        try:
            q.create_payload_index(coll, field_name=field, field_schema=schema)
        except Exception:
            pass  # already exists


def to_article(payload: dict, pid=None) -> dict:
    return {"id": pid, "title": payload.get("title") or "Untitled", "url": payload.get("url") or "",
            "feed": payload.get("feed") or "", "group": payload.get("group") or "",
            "ts": int(payload.get("published_at") or 0), "text": payload.get("text") or ""}


def dedupe(arts: list[dict]) -> list[dict]:
    seen, out = set(), []
    for a in arts:
        key = a["url"] or a["title"].strip().lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(a)
    return out


def fetch_window(q, coll: str, flt) -> list[dict]:
    """Every article in the window (scrolls through all pages)."""
    arts, offset = [], None
    while True:
        pts, offset = q.scroll(collection_name=coll, scroll_filter=flt, limit=256, offset=offset,
                               with_payload=True, with_vectors=False)
        arts += [to_article(p.payload or {}, p.id) for p in pts]
        if offset is None:
            return dedupe(arts)


def keyword_pattern(kw: str) -> re.Pattern:
    """Whole-word start match, case-insensitive: 'gas' also hits 'gasoline' (not 'Vegas'); a plural like
    'prices' also hits 'price' and 'priced'."""
    kw = kw.strip().lower()
    stem = kw[:-1] if len(kw) > 3 and kw.endswith("s") else kw
    return re.compile(r"\b" + re.escape(stem) + r"\w*", re.I)


def keyword_filter(arts: list[dict], report: dict) -> list[dict]:
    """Keep articles whose title or text has the report's keywords: all of them (default) or, with
    "keyword_match": "any", at least one."""
    kws = [k for k in report.get("keywords") or [] if str(k).strip()]
    if not kws:
        return arts
    pats = [keyword_pattern(str(k)) for k in kws]
    test = any if str(report.get("keyword_match", "all")).lower() == "any" else all
    return [a for a in arts if test(p.search(a["title"] + "\n" + a["text"]) for p in pats)]


def select_articles(q, coll: str, flt, arts: list[dict], report: dict, embed) -> list[dict]:
    """All of the day's articles if they fit, else the max_articles most relevant to the prompt."""
    limit = int(report.get("max_articles", 40))
    if len(arts) <= limit:
        chosen = arts
    else:
        try:
            vec = embed(report.get("search_query") or report["prompt"])
            if report.get("keywords"):  # rank only the keyword matches
                from qdrant_client.models import Filter, HasIdCondition
                flt = Filter(must=list(flt.must or []) + [HasIdCondition(has_id=[a["id"] for a in arts])])
            pts = q.query_points(collection_name=coll, query=vec, query_filter=flt, limit=limit * 2,
                                 with_payload=True).points
            chosen = dedupe([to_article(p.payload or {}, p.id) for p in pts])[:limit]
            print(f"  {len(arts)} articles in the window; kept the {len(chosen)} most relevant to the prompt")
        except Exception as e:
            print(f"  [!] semantic ranking failed ({e}); keeping the {limit} newest articles")
            chosen = sorted(arts, key=lambda a: a["ts"], reverse=True)[:limit]
    return sorted(chosen, key=lambda a: a["ts"])


# ---------------------------------------------------------------- templated reports
# A report with "template": "<name>" asks the model for JSON items (headline + summary), checks them with
# Pydantic, and lays them out with reports/templates/<name>.txt.j2 (Jinja2). Reports without it are unchanged.
TEMPLATE_INSTRUCTIONS = (
    "Answer the request using ONLY these articles. Neutral, factual tone; keep figures, names and dates exact.\n"
    "Return ONLY a JSON object, with no other text, in exactly this shape:\n"
    '{"items": [{"headline": "...", "summary": "..."}]}\n'
    "One item per story the request asks for. headline: one short line. summary: one to three plain sentences. "
    "No article numbers, citations, URLs, Markdown or numbering in the text.")


def _one_line(v: str) -> str:
    v = re.sub(r"\s+", " ", str(v)).strip()
    v = re.sub(r"^(#+\s*|[-*\u2022]\s+|\d+[.)]\s+)", "", v)          # leading '#', bullet or '1.'
    v = re.sub(r"\s*(\[\d+\])+", "", v)                               # stray [2] citations
    return v.strip().strip("*_").strip()


def _models():
    from pydantic import BaseModel, Field, field_validator

    class Item(BaseModel):
        headline: str = Field(min_length=1)
        summary: str = Field(min_length=1)

        @field_validator("headline", "summary", mode="before")
        @classmethod
        def clean(cls, v):
            return _one_line(v)

    class Brief(BaseModel):
        items: list[Item] = Field(min_length=1)

    return Brief


def parse_items(text: str) -> list[dict] | None:
    """The model's JSON answer as [{'headline', 'summary'}], or None if it is not valid."""
    from pydantic import ValidationError
    t = strip_thinking(text)
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t.strip())
    if t.startswith("["):
        t = '{"items": ' + t + "}"
    elif "{" in t:
        t = t[t.index("{"): t.rindex("}") + 1]
    try:
        return [i.model_dump() for i in _models().model_validate_json(t).items]
    except (ValidationError, ValueError):
        return None


def render_template(name: str, items: list[dict], **extra) -> str:
    from jinja2 import Environment, FileSystemLoader, StrictUndefined
    env = Environment(loader=FileSystemLoader(str(TEMPLATES)), trim_blocks=True, lstrip_blocks=True,
                      keep_trailing_newline=True, undefined=StrictUndefined, autoescape=False)
    return env.get_template(f"{name}.txt.j2").render(items=items, **extra)


# ---------------------------------------------------------------- LLM
def strip_thinking(t: str) -> str:
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S)
    return re.sub(r"^.*?</think>", "", t, flags=re.S).strip() if "</think>" in t else t.strip()


def build_prompt(report: dict, arts: list[dict], tz, label: str) -> str:
    chars = int(report.get("chars_per_article", 600))
    ctx = "\n\n".join(
        f"[{i}] {a['title']} ({a['feed']}, {datetime.fromtimestamp(a['ts'], tz):%b %d %H:%M %Z})\n"
        f"{a['text'][:chars]}" for i, a in enumerate(arts, 1))
    return (
        f"Request: {report['prompt']}\n\n"
        f"\"Yesterday\" means {label} ({tz.key}). Here are the {len(arts)} articles published that day"
        f"{' in the ' + report['group'] + ' category' if report.get('group') else ''}"
        f"{' that mention ' + ', '.join(repr(k) for k in report['keywords']) if report.get('keywords') else ''}, numbered:\n\n{ctx}\n\n"
        + (TEMPLATE_INSTRUCTIONS if report.get("template") else
        "Answer the request using ONLY these articles. Neutral, factual tone; keep figures, names and dates exact.\n"
        "After each statement, cite the article numbers it came from, like [2] or [1][4].\n"
        "Do not write a sources list or URLs (they are added for you). If the articles do not support the "
        "request, say so briefly.")
        + (f"\n{report['format']}" if report.get("format") else "")
    )


def post_with_retry(requests, url: str, payload: dict, timeout: int, wait_s: int):
    """The AI server answers 503 while the chat model loads; keep retrying for up to wait_s seconds."""
    deadline = time.time() + wait_s
    while True:
        try:
            r = requests.post(url, json=payload, timeout=timeout)
            if r.status_code != 503:
                r.raise_for_status()
                return r.json()
            why = r.text[:200]
        except requests.exceptions.ConnectionError as e:
            why = f"cannot connect ({e.__class__.__name__})"
        if time.time() > deadline:
            raise RuntimeError(f"AI server not ready after {wait_s}s: {why}")
        print(f"  AI server not ready ({why}); retrying in 30s")
        time.sleep(30)


# ---------------------------------------------------------------- output
def render(body: str, arts: list[dict], report: dict, label: str, tz, markdown: bool = True) -> str:
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", body) if 0 < int(n) <= len(arts)})
    if markdown:
        body = re.sub(r"\[(\d+)\]", lambda m: f"[[{m.group(1)}]]({arts[int(m.group(1)) - 1]['url']})"
                      if 0 < int(m.group(1)) <= len(arts) and arts[int(m.group(1)) - 1]["url"] else m.group(0), body)
    title = report.get("title") or report["id"]
    when = datetime.strptime(label, "%Y-%m-%d").strftime("%A, %B %d, %Y")
    scope = f" · {report['group']}" if report.get("group") else ""
    if report.get("keywords"):
        scope += f" · keywords: {', '.join(report['keywords'])}"
    out = [f"# {title}" if markdown else title, f"_{when} ({tz.key}){scope} · {len(arts)} articles_\n" if markdown
           else f"{when} ({tz.key}){scope} - {len(arts)} articles\n", body, "", "## Sources" if markdown else "Sources:"]
    for n in cited or range(1, len(arts) + 1):
        a = arts[n - 1]
        out.append(f"{n}. [{a['title']}]({a['url']}) - {a['feed']}" if markdown else f"{n}. {a['title']}\n   {a['url']}")
    return "\n".join(out) + "\n"


def save_local(out_dir: Path, rec: dict) -> Path:
    d = out_dir / rec["report_date"]
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{rec['report_id']}.md").write_text(rec["markdown"], encoding="utf-8")
    (d / f"{rec['report_id']}.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False, default=str),
                                                encoding="utf-8")
    return d / f"{rec['report_id']}.md"


def firestore_client(env: dict):
    from google.cloud import firestore  # pip install google-cloud-firestore
    project = env.get("FIRESTORE_PROJECT") or env.get("GOOGLE_CLOUD_PROJECT") or None
    return firestore.Client(project=project, database=env.get("FIRESTORE_DATABASE", "eve42"))


def save_firestore(client, env: dict, rec: dict) -> str:
    """One document per report per day (<date>_<id>), so a rerun overwrites instead of duplicating."""
    from google.cloud import firestore
    doc_id = f"{rec['report_date']}_{rec['report_id']}"
    data = {**rec, "window_start": datetime.fromisoformat(rec["window_start"]),
            "window_end": datetime.fromisoformat(rec["window_end"]), "saved_at": firestore.SERVER_TIMESTAMP}
    client.collection(env.get("FIRESTORE_COLLECTION", "k13_reports")).document(doc_id).set(data)
    return doc_id


# ---------------------------------------------------------------- main
def run_report(report, env, q, coll, tz, args, fs, requests) -> bool:
    ov = env.get("OPENVINO_URL", f"http://127.0.0.1:{env.get('OV_PORT', '11434')}")
    wait_s = int(env.get("REPORTS_WAIT_SECONDS", "900"))
    start, end, label = resolve_window(report, tz, args.date)
    start_ts, end_ts = int(start.timestamp()), int(end.timestamp())
    print(f"\n=== {report['id']}: {report.get('title', '')}\n  window {start:%Y-%m-%d %H:%M:%S} to "
          f"{end - timedelta(seconds=1):%Y-%m-%d %H:%M:%S} {tz.key}  (published_at {start_ts}..{end_ts - 1})"
          f"  group={report.get('group') or '(any)'}" + (f" feed={report['feed']}" if report.get("feed") else "")
          + (f" keywords={report['keywords']} ({report.get('keyword_match', 'all')})" if report.get("keywords") else ""))

    flt = qdrant_filter(report, start_ts, end_ts)
    arts = fetch_window(q, coll, flt)
    print(f"  {len(arts)} articles found")
    if report.get("keywords"):
        arts = keyword_filter(arts, report)
        print(f"  {len(arts)} of them mention the keywords")
    if not arts:
        groups = [g for g, _ in list_groups(q, coll)]
        hint = "" if not report.get("group") or report.get("group") in groups else f" Group {report.get('group')!r} is not in Qdrant; groups: {groups}"
        print(f"  [!] nothing to report for {label}.{hint}")
        return not args.strict

    def embed(text):
        r = post_with_retry(requests, f"{ov}/api/embed", {"model": env.get("EMBED_MODEL", "BAAI/bge-base-en-v1.5"),
                                                          "input": text}, 120, wait_s)
        return r["embeddings"][0]

    arts = select_articles(q, coll, flt, arts, report, embed)
    prompt = build_prompt(report, arts, tz, label)
    if args.dry_run:
        for i, a in enumerate(arts, 1):
            print(f"  [{i}] {datetime.fromtimestamp(a['ts'], tz):%m-%d %H:%M} {a['title'][:90]}  ({a['feed']})")
        print(f"  dry run: prompt is {len(prompt):,} characters; not calling the LLM or saving")
        return True

    t0 = time.time()
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]

    def chat(msgs):
        return post_with_retry(requests, f"{ov}/api/chat", {"model": env.get("CHAT_MODEL", ""), "stream": False,
                               "messages": msgs}, int(env.get("REPORTS_LLM_TIMEOUT", "1800")), wait_s)

    resp = chat(messages)
    body = strip_thinking(resp["message"]["content"])
    items = None
    if report.get("template"):
        items = parse_items(body)
        if items is None:  # one retry, showing the model its own answer
            print("  answer was not valid JSON items; asking once more")
            resp = chat(messages + [{"role": "assistant", "content": body}, {"role": "user", "content":
                        'That was not valid. Reply with ONLY the JSON object {"items": [{"headline": "...", "summary": "..."}]}.'}])
            body = strip_thinking(resp["message"]["content"])
            items = parse_items(body)
        if items is None:
            print(f"  [!] still not valid JSON items; saving the plain answer without the {report['template']!r} template")
    took = round(time.time() - t0, 1)
    print(f"  generated in {took}s")
    if items is not None:
        markdown = text = render_template(report["template"], items, report=report, date=label)
    else:
        markdown, text = render(body, arts, report, label, tz, True), render(body, arts, report, label, tz, False)

    rec = {
        "report_id": report["id"], "title": report.get("title") or report["id"], "report_date": label,
        "timezone": tz.key, "window_start": start.isoformat(), "window_end": end.isoformat(),
        "group": report.get("group") or "", "feed": report.get("feed") or "",
        "keywords": report.get("keywords") or [], "prompt": report["prompt"],
        "model": resp.get("model") or env.get("CHAT_MODEL", ""), "body": body,
        "template": report.get("template") if items is not None else "", "items": items or [],
        "markdown": markdown, "text": text,
        "article_count": len(arts),
        "sources": [{"n": i, "title": a["title"], "url": a["url"], "feed": a["feed"],
                     "published_at": datetime.fromtimestamp(a["ts"], tz).isoformat()} for i, a in enumerate(arts, 1)],
        "generated_at": datetime.now(timezone.utc).isoformat(), "generation_seconds": took,
        "host": socket.gethostname(),
    }
    path = save_local(args.out_dir, rec)
    print(f"  saved {path}")
    print("\n" + rec["text"])
    if fs is not None:
        try:
            doc = save_firestore(fs, env, rec)
            print(f"  Firestore: {env.get('FIRESTORE_DATABASE', 'eve42')}/"
                  f"{env.get('FIRESTORE_COLLECTION', 'k13_reports')}/{doc}")
        except Exception as e:
            print(f"  [!] Firestore save failed (the local copy is kept): {e}")
            return False
    return True


def main(argv=None) -> int:
    env = load_env()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="append", help="run only this report id (repeatable)")
    ap.add_argument("--date", type=date.fromisoformat, help="report on this day (YYYY-MM-DD) instead of yesterday")
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--out-dir", type=Path, default=output_dir(env))
    ap.add_argument("--no-firestore", action="store_true", help="save local files only")
    ap.add_argument("--dry-run", action="store_true", help="show the window and articles; no LLM, no saving")
    ap.add_argument("--groups", action="store_true", help="list the categories (groups) in Qdrant and exit")
    ap.add_argument("--strict", action="store_true", help="treat a report with no articles as a failure")
    args = ap.parse_args(argv)

    import requests
    from qdrant_client import QdrantClient

    tz = get_tz(env.get("REPORT_TZ", "America/Chicago"))
    coll = env.get("QDRANT_COLLECTION", "rss_articles")
    q = QdrantClient(url=env.get("QDRANT_URL", f"http://127.0.0.1:{env.get('QDRANT_PORT', '6333')}"),
                     check_compatibility=False)
    ensure_indexes(q, coll)
    if args.groups:
        for g, n in list_groups(q, coll):
            print(f"{n:7d}  {g or '(no group)'}")
        return 0

    reports = [r for r in load_reports(args.config) if r.get("enabled", True)]
    if args.report:
        reports = [r for r in load_reports(args.config) if r["id"] in args.report]
        unknown = set(args.report) - {r["id"] for r in reports}
        if unknown:
            sys.exit(f"unknown report id(s): {sorted(unknown)}")
    print(f"[reports] {datetime.now(tz):%Y-%m-%d %H:%M:%S %Z}: {len(reports)} report(s) -> {args.out_dir}")

    fs, fs_error = None, False
    if not (args.no_firestore or args.dry_run or env.get("FIRESTORE_ENABLED", "on").lower() in ("off", "0", "false")):
        try:
            fs = firestore_client(env)
            print(f"[reports] Firestore project {fs.project}, database {env.get('FIRESTORE_DATABASE', 'eve42')}")
        except Exception as e:
            print(f"[!] Firestore unavailable, saving local copies only: {e}\n"
                  "    Fix: gcloud auth application-default login   (and pip install google-cloud-firestore)")
            fs_error = True

    failed = ["firestore"] if fs_error else []
    for r in reports:
        try:
            if not run_report(r, env, q, coll, tz, args, fs, requests):
                failed.append(r["id"])
        except Exception as e:
            print(f"  [!] {r['id']} failed: {e}")
            failed.append(r["id"])
    print(f"\n[reports] done: {len(reports) - len(failed)} ok, {len(failed)} failed {failed or ''}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
