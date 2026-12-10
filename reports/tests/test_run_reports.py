"""Offline tests for reports/run_reports.py: in-memory Qdrant, fake AI server, no Firestore.

    .venv\\Scripts\\python -m pytest reports\\tests -q
"""
import json
import sys
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_reports as rr  # noqa: E402

TZ = rr.get_tz("America/Chicago")


def ts(y, m, d, hh=0, mm=0, ss=0):
    return int(datetime(y, m, d, hh, mm, ss, tzinfo=TZ).timestamp())


def test_yesterday_window_is_whole_local_day():
    now = datetime(2026, 12, 3, 0, 0, 5, tzinfo=TZ)   # the task fires just after midnight
    start, end, label = rr.resolve_window({"window": "yesterday"}, TZ, None, now)
    assert label == "2026-12-02"
    assert start.isoformat() == "2026-12-02T00:00:00-06:00"
    assert end.isoformat() == "2026-12-03T00:00:00-06:00"


@pytest.mark.parametrize("day,hours", [(date(2026, 3, 8), 23), (date(2026, 11, 1), 25), (date(2026, 7, 4), 24)])
def test_dst_days(day, hours):
    start, end = rr.day_window(day, TZ)
    assert (end.timestamp() - start.timestamp()) / 3600 == hours


def test_date_override():
    _, _, label = rr.resolve_window({"window": "yesterday"}, TZ, date(2026, 11, 30))
    assert label == "2026-11-30"


def test_config_loads():
    reps = rr.load_reports()
    r = next(r for r in reps if r["id"] == "ai_headlines")
    assert r["group"] == "TechNews" and r["window"] == "yesterday"
    assert r["prompt"] == "Generate a 3 headline brief about the biggest stories in AI from yesterday."
    mn = next(r for r in reps if r["id"] == "mn_headlines")
    assert mn["group"] == "Minnesota" and mn["window"] == "yesterday" and mn.get("enabled", True)
    assert mn["prompt"] == "Generate a 3 headline brief about the biggest stories in Minnesota from yesterday."
    assert len({r["id"] for r in reps}) == len(reps)


@pytest.fixture
def qdrant():
    q = QdrantClient(":memory:")
    q.create_collection("rss_articles", vectors_config=VectorParams(size=4, distance=Distance.COSINE))
    rows = [  # (group, published_at, title)
        ("TechNews", ts(2026, 12, 1, 23, 59, 59), "day before - excluded"),
        ("TechNews", ts(2026, 12, 2, 0, 0, 0), "first second - included"),
        ("TechNews", ts(2026, 12, 2, 13, 30), "midday AI story - included"),
        ("TechNews", ts(2026, 12, 2, 23, 59, 59), "last second - included"),
        ("TechNews", ts(2026, 12, 3, 0, 0, 0), "today - excluded"),
        ("Politics", ts(2026, 12, 2, 12, 0), "other group - excluded"),
    ]
    q.upsert("rss_articles", [PointStruct(id=i, vector=[1, 0, 0, i / 10], payload={
        "title": t, "group": g, "feed": "Feed", "url": f"https://x/{i}", "text": t, "published_at": p})
        for i, (g, p, t) in enumerate(rows)])
    return q


def test_filter_selects_group_and_day(qdrant):
    report = {"id": "t", "group": "TechNews", "prompt": "p"}
    start, end = rr.day_window(date(2026, 12, 2), TZ)
    arts = rr.fetch_window(qdrant, "rss_articles", rr.qdrant_filter(report, int(start.timestamp()), int(end.timestamp())))
    assert sorted(a["title"] for a in arts) == ["first second - included", "last second - included",
                                                "midday AI story - included"]


class FakeResp:
    status_code = 200
    def __init__(self, data): self.data = data
    def raise_for_status(self): pass
    def json(self): return self.data


def _run(qdrant, tmp_path, report_id, answers):
    """Run one report against the fake AI server; answers are the chat replies, in order."""
    answers, sent = list(answers), []

    def post(url, json, timeout):
        if url.endswith("/api/embed"):
            return FakeResp({"embeddings": [[1, 0, 0, 0]]})
        sent.append(json["messages"])
        return FakeResp({"model": "fake", "message": {"content": answers.pop(0)}})

    fake_requests = SimpleNamespace(post=post, exceptions=SimpleNamespace(ConnectionError=ConnectionError))
    args = SimpleNamespace(date=date(2026, 12, 2), dry_run=False, strict=False, out_dir=tmp_path)
    report = next(r for r in rr.load_reports() if r["id"] == report_id)
    if report_id == "gas_prices":  # the fixture has no gas articles; reuse TechNews ones
        report = {**report, "keywords": ["included"], "group": "TechNews"}
    ok = rr.run_report(report, {"CHAT_MODEL": "fake"}, qdrant, "rss_articles", TZ, args, None, fake_requests)
    assert ok
    return (tmp_path / "2026-12-02" / f"{report_id}.md").read_text(encoding="utf-8"), sent


EXPECTED = "Headline1\nSummary\n\nHeadline2\nSummary\n\nHeadline3\nSummary\n"
JSON_ANSWER = ('<think>x</think>```json\n{"items": [{"headline": "1. Headline1", "summary": "Summary [2]"},'
               ' {"headline": "**Headline2**", "summary": "Summary"}, {"headline": "Headline3", "summary": "Summary"}]}\n```')


@pytest.mark.parametrize("report_id", ["ai_headlines", "mn_headlines"])
def test_headline_reports_use_template(report_id):
    assert next(r for r in rr.load_reports() if r["id"] == report_id)["template"] == "headlines"


def test_template_matches_eric_layout():
    items = [{"headline": f"Headline{i}", "summary": "Summary"} for i in (1, 2, 3)]
    assert rr.render_template("headlines", items) == EXPECTED


def test_parse_items_cleans_and_rejects():
    assert rr.parse_items(JSON_ANSWER) == [{"headline": f"Headline{i}", "summary": "Summary"} for i in (1, 2, 3)]
    assert rr.parse_items('[{"headline": "H", "summary": "S"}]') == [{"headline": "H", "summary": "S"}]
    assert rr.parse_items("1. Big AI news [2]") is None
    assert rr.parse_items('{"items": []}') is None
    assert rr.parse_items('{"items": [{"headline": "H"}]}') is None


def test_ai_report_follows_template(qdrant, tmp_path):
    md, sent = _run(qdrant, tmp_path, "ai_headlines", [JSON_ANSWER])
    assert md == EXPECTED and len(sent) == 1
    assert "TechNews" in sent[0][1]["content"] and '"items"' in sent[0][1]["content"]
    rec = json.loads((tmp_path / "2026-12-02" / "ai_headlines.json").read_text(encoding="utf-8"))
    assert rec["template"] == "headlines" and len(rec["items"]) == 3 and rec["sources"]


def test_template_retries_once_then_falls_back(qdrant, tmp_path):
    md, sent = _run(qdrant, tmp_path, "ai_headlines", ["not json", JSON_ANSWER])
    assert md == EXPECTED and len(sent) == 2
    md, sent = _run(qdrant, tmp_path, "ai_headlines", ["not json", "1. Big AI news [2]"])
    assert "Big AI news [[2]](https://x/2)" in md and "## Sources" in md


def test_gas_report_is_unchanged(qdrant, tmp_path):
    assert "template" not in next(r for r in rr.load_reports() if r["id"] == "gas_prices")
    md, sent = _run(qdrant, tmp_path, "gas_prices", ["<think>x</think>Public Sentiment: calm [2]"])
    assert "cite the article numbers" in sent[0][1]["content"] and '"items"' not in sent[0][1]["content"]
    assert md.startswith("# I've got gas!") and "calm [[2]](https://x/2)" in md and "## Sources" in md


def test_gas_report_config():
    r = next(r for r in rr.load_reports() if r["id"] == "gas_prices")
    assert r["title"] == "I've got gas!" and r["keywords"] == ["gas", "prices"] and not r.get("group")
    assert r["prompt"].startswith("Build me a 3 topic synopsis of the messages being stated by these feeds about gas prices.")


def _art(title, text=""):
    return {"id": title, "title": title, "text": text, "url": "", "feed": "", "group": "", "ts": 0}


def test_keyword_filter_all_and_any():
    arts = [_art("Gas prices fall again"), _art("Gasoline price jumps", "at the pump"),
            _art("Natural gas leak downtown"), _art("Egg prices soar"), _art("Las Vegas price war"),
            _art("Weekend weather", "drivers paid less for gas; prices at stations fell")]
    report = {"keywords": ["gas", "prices"]}
    assert [a["title"] for a in rr.keyword_filter(arts, report)] == [
        "Gas prices fall again", "Gasoline price jumps", "Weekend weather"]
    report["keyword_match"] = "any"
    assert len(rr.keyword_filter(arts, report)) == 6  # every one mentions gas or a price
    assert rr.keyword_filter([_art("Las Vegas shows")], {"keywords": ["gas"]}) == []  # word starts only
    assert rr.keyword_filter(arts, {}) == arts


def test_ranking_stays_inside_keyword_matches(qdrant):
    report = {"id": "t", "prompt": "p", "keywords": ["included"], "max_articles": 1}
    start, end = rr.day_window(date(2026, 12, 2), TZ)
    flt = rr.qdrant_filter(report, int(start.timestamp()), int(end.timestamp()))
    arts = rr.keyword_filter(rr.fetch_window(qdrant, "rss_articles", flt), report)
    assert len(arts) == 3  # 'other group - excluded' is in the window but lacks the keyword
    chosen = rr.select_articles(qdrant, "rss_articles", flt, arts, report, lambda t: [1, 0, 0, 1])
    assert len(chosen) == 1 and "included" in chosen[0]["title"]
