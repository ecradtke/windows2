"""Tests for rss/sync_freshrss.py: in-memory Qdrant and, for the locking tests, a scratch PostgreSQL database.

    .venv\\Scripts\\python -m pytest rss\\tests -q

The PostgreSQL tests are skipped unless K13_TEST_PG_DSN points at a scratch database. They DROP rss_articles there,
so never point it at fetch42.
"""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import psycopg2
import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

RSS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RSS_DIR))
import sync_freshrss as sf  # noqa: E402

DSN = os.getenv("K13_TEST_PG_DSN")
needs_pg = pytest.mark.skipif(not DSN, reason="K13_TEST_PG_DSN is not set")


@pytest.fixture
def qdrant():
    q = QdrantClient(":memory:")
    q.create_collection(sf.QDRANT_COLLECTION, vectors_config=VectorParams(size=4, distance=Distance.COSINE))
    return q


@pytest.fixture
def connect():
    conns = []

    def make():
        conns.append(psycopg2.connect(DSN))
        return conns[-1]

    c = make()
    with c.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS rss_articles;")
    sf.init_db(c)
    yield make
    for c in conns:
        c.close()


def add_articles(conn, n):
    with conn.cursor() as cur:
        cur.execute("INSERT INTO rss_articles (id, title, clean_content, published_at) "
                    "SELECT 'a' || lpad(g::text, 4, '0'), 't', 'text', now() FROM generate_series(1, %s) g;", (n,))
    conn.commit()


def flags(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FILTER (WHERE vector_indexed), count(*) FROM rss_articles;")
        row = cur.fetchone()
    conn.commit()
    return row


def point(pid, article_id, title="t"):
    return PointStruct(id=pid, vector=[1, 0, 0, 0], payload={"article_id": article_id, "title": title})


def test_point_id_is_the_same_in_every_process():
    code = "import sync_freshrss as s; print(s.article_point_id('tag:google.com,2005:reader/item/1'))"
    ids = {subprocess.run([sys.executable, "-c", code], cwd=RSS_DIR, capture_output=True, text=True, check=True,
                          env={**os.environ, "PYTHONHASHSEED": seed}).stdout for seed in ("1", "2")}
    assert len(ids) == 1


def test_upsert_replaces_old_duplicates_and_leaves_other_articles(qdrant):
    qdrant.upsert(sf.QDRANT_COLLECTION, [point(11, "a"), point(12, "a"), point(13, "b")])
    new = point(sf.article_point_id("a"), "a", "new")
    sf.upsert_articles(qdrant, [new])
    sf.upsert_articles(qdrant, [new])
    pts, _ = qdrant.scroll(sf.QDRANT_COLLECTION, limit=10)
    assert sorted((p.payload["article_id"], p.payload["title"]) for p in pts) == [("a", "new"), ("b", "t")]


@needs_pg
def test_only_one_sync_at_a_time(connect, capsys):
    first, second = connect(), connect()
    assert sf.acquire_sync_lock(first)
    first.rollback()                          # a rollback must not release it
    assert not sf.acquire_sync_lock(second)
    assert "already running" in capsys.readouterr().out
    first.close()                             # a crash does
    for _ in range(50):
        if sf.acquire_sync_lock(second):
            return
        time.sleep(0.1)
    pytest.fail("the lock was not released when the connection closed")


@needs_pg
def test_mark_indexed_survives_a_deadlock_with_an_old_version(connect, monkeypatch):
    """A PC still running the old script does not take the lock. Lose a deadlock to it and still finish."""
    ours, other, check = connect(), connect(), connect()
    add_articles(ours, 2)
    with ours.cursor() as cur:
        cur.execute("SET deadlock_timeout = '100ms';")     # we notice first, so we are the victim
    ours.commit()
    with other.cursor() as cur:
        cur.execute("SET deadlock_timeout = '30s';")
    other.commit()
    o = other.cursor()
    o.execute("UPDATE rss_articles SET vector_indexed = TRUE WHERE id = 'a0002';")
    attempts = []

    def slow_batch(cur, sql, rows):
        attempts.append(1)
        for n, row in enumerate(rows):
            cur.execute(sql, row)
            if n == 0 and len(attempts) == 1:
                def finish():
                    o.execute("UPDATE rss_articles SET vector_indexed = TRUE WHERE id = 'a0001';")
                    other.commit()
                t = threading.Thread(target=finish)
                t.start()
                threads.append(t)
                time.sleep(0.5)

    threads = []
    monkeypatch.setattr(sf, "execute_batch", slow_batch)
    sf.mark_indexed(ours, ["a0002", "a0001"])
    threads[0].join(10)
    assert len(attempts) == 2
    assert flags(check) == (2, 2)


@needs_pg
def test_run_that_dies_before_marking_leaves_no_duplicates(connect, qdrant, monkeypatch):
    conn = connect()
    add_articles(conn, 150)
    monkeypatch.setattr(sf, "get_embedding", lambda *a, **k: [1, 0, 0, 0])
    real = sf.mark_indexed

    def crash(*a):
        raise RuntimeError("crash after the Qdrant write")

    monkeypatch.setattr(sf, "mark_indexed", crash)
    with pytest.raises(RuntimeError):
        sf.drain_unvectorized_to_qdrant(None, conn, qdrant)
    monkeypatch.setattr(sf, "mark_indexed", real)
    sf.drain_unvectorized_to_qdrant(None, conn, qdrant)
    assert flags(conn) == (150, 150)
    assert qdrant.count(sf.QDRANT_COLLECTION).count == 150
