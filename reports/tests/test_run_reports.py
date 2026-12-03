"""Offline tests for reports/run_reports.py: in-memory Qdrant, fake AI server, no Firestore.

    .venv\\Scripts\\python -m pytest reports\\tests -q
"""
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


def test_full_run_saves_local_copy(qdrant, tmp_path, monkeypatch):
    class FakeResp:
        status_code = 200
        def __init__(self, data): self.data = data
        def raise_for_status(self): pass
        def json(self): return self.data

    def post(url, json, timeout):
        if url.endswith("/api/embed"):
            return FakeResp({"embeddings": [[1, 0, 0, 0]]})
        assert "TechNews" in json["messages"][1]["content"]
        return FakeResp({"model": "fake", "message": {"content": "<think>x</think>1. Big AI news [2]\n2. More [1]\n3. Last [3]"}})

    fake_requests = SimpleNamespace(post=post, exceptions=SimpleNamespace(ConnectionError=ConnectionError))
    args = SimpleNamespace(date=date(2026, 12, 2), dry_run=False, strict=False, out_dir=tmp_path)
    report = rr.load_reports()[0]
    ok = rr.run_report(report, {"CHAT_MODEL": "fake"}, qdrant, "rss_articles", TZ, args, None, fake_requests)
    assert ok
    md = (tmp_path / "2026-12-02" / "ai_headlines.md").read_text(encoding="utf-8")
    assert "Big AI news [[2]](https://x/2)" in md and "<think>" not in md
    assert (tmp_path / "2026-12-02" / "ai_headlines.json").exists()
