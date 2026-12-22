import os
import re
import socket
import time
import uuid
import requests
import psycopg2
from psycopg2 import errors as pg_errors
from psycopg2.extras import execute_batch
from bs4 import BeautifulSoup
from qdrant_client import QdrantClient
from qdrant_client.models import (PointStruct, VectorParams, Distance, Filter, FieldCondition,
                                  Range, FilterSelector, HasIdCondition, MatchAny, PayloadSchemaType)

# --- Configuration ---
FRESHRSS_BASE_URL = os.getenv("FRESHRSS_BASE_URL", "http://192.168.4.22:9801")
FRESHRSS_USER = os.getenv("FRESHRSS_USER", "admin")
FRESHRSS_API_PASS = os.getenv("FRESHRSS_API_PASS", "your_api_password")

PG_HOST = os.getenv("PG_HOST", "192.168.4.22")
PG_PORT = int(os.getenv("PG_PORT", "5433"))
PG_DB = os.getenv("PG_DB", "fetch42")
PG_USER = os.getenv("PG_USER", "postgres")
PG_PASS = os.getenv("PG_PASS", "postgres_password")

EMBEDDING_HOST = os.getenv("EMBEDDING_HOST", os.getenv("OPENVINO_HOST", os.getenv("OLLAMA_HOST", "http://k13-openvino:11434")))
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-base-en-v1.5")
QDRANT_HOST = os.getenv("QDRANT_HOST", "k13-qdrant")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_COLLECTION = "rss_articles"
BATCH_SIZE = 100
# Qdrant is the "hot" search window: only articles published in the last N days are embedded, and
# older points are purged on every run. PostgreSQL keeps every article forever as cold storage.
# 0 = no limit (embed and keep everything).
RETENTION_DAYS = int(os.getenv("QDRANT_RETENTION_DAYS", "30") or 0)


def retention_cutoff_ts():
    """Unix time before which articles are outside the Qdrant window (None = no limit)."""
    return int(time.time()) - RETENTION_DAYS * 86400 if RETENTION_DAYS > 0 else None


# One sync at a time per database, whichever PC or process it runs on. k13ctl only knows about syncs on its own
# PC, and loses track of one whose supervisor was killed. PostgreSQL drops this lock by itself when the connection
# ends, so a crashed sync never leaves it behind. Any fixed number works, but every copy of this script must use the same.
SYNC_LOCK_KEY = 4213001
DEADLOCK_RETRIES = 5


def acquire_sync_lock(pg_conn):
    """True if this process may sync; False (after saying who holds the lock) if another sync is running."""
    with pg_conn.cursor() as cur:
        cur.execute("SELECT pg_try_advisory_lock(%s);", (SYNC_LOCK_KEY,))
        if cur.fetchone()[0]:
            pg_conn.commit()   # the lock belongs to the connection, not to this transaction
            return True
        cur.execute("""
            SELECT a.application_name, host(a.client_addr), to_char(a.backend_start, 'YYYY-MM-DD HH24:MI:SS TZ')
            FROM pg_locks l JOIN pg_stat_activity a USING (pid)
            WHERE l.locktype = 'advisory' AND l.granted AND l.classid = 0 AND l.objid = %s
              AND l.database = (SELECT oid FROM pg_database WHERE datname = current_database());
        """, (SYNC_LOCK_KEY,))
        holder = cur.fetchone()
    pg_conn.commit()
    who = "{} at {}, connected since {}".format(*holder) if holder else "it has just finished"
    print(f"[Postgres] Another RSS sync is already running ({who}). Skipping this run.")
    return False


def run_write(pg_conn, write):
    """Run write(cursor) and commit. If PostgreSQL picks us as a deadlock victim, roll back and try again."""
    for attempt in range(1, DEADLOCK_RETRIES + 1):
        try:
            with pg_conn.cursor() as cur:
                result = write(cur)
            pg_conn.commit()
            return result
        except pg_errors.DeadlockDetected:
            pg_conn.rollback()
            if attempt == DEADLOCK_RETRIES:
                raise
            print(f"[Postgres] Deadlock with another writer on rss_articles; retrying ({attempt}/{DEADLOCK_RETRIES - 1}).")
            time.sleep(0.5 * attempt)


def init_db(pg_conn):
    schema_sql = """
    CREATE TABLE IF NOT EXISTS rss_articles (
        id VARCHAR(512) PRIMARY KEY,
        feed_title VARCHAR(255),
        title TEXT NOT NULL,
        url TEXT,
        author VARCHAR(255),
        clean_content TEXT,
        "group" TEXT,
        published_at TIMESTAMP WITH TIME ZONE,
        fetched_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
        vector_indexed BOOLEAN DEFAULT FALSE
    );

    -- Add group column if upgrading existing table (replaces old categories TEXT[] column)
    ALTER TABLE rss_articles ADD COLUMN IF NOT EXISTS "group" TEXT;

    CREATE INDEX IF NOT EXISTS idx_rss_articles_unindexed 
        ON rss_articles(vector_indexed) WHERE vector_indexed = FALSE;
    """
    with pg_conn.cursor() as cur:
        cur.execute(schema_sql)
    pg_conn.commit()
    print(f"[Postgres] Connected to '{pg_conn.info.dbname}'. Schema verified.")


def get_freshrss_auth(session):
    login_url = f"{FRESHRSS_BASE_URL.rstrip('/')}/api/greader.php/accounts/ClientLogin"
    data = {"Email": FRESHRSS_USER, "Passwd": FRESHRSS_API_PASS}
    resp = session.post(login_url, data=data, timeout=10)
    resp.raise_for_status()

    match = re.search(r"Auth=(.+)", resp.text)
    if not match:
        raise ValueError("Could not extract Auth token from FreshRSS response.")
    return match.group(1).strip()


def get_action_token(session, auth_token):
    token_url = f"{FRESHRSS_BASE_URL.rstrip('/')}/api/greader.php/reader/api/0/token"
    headers = {"Authorization": f"GoogleLogin auth={auth_token}"}
    try:
        resp = session.get(token_url, headers=headers, timeout=5)
        if resp.status_code == 200:
            return resp.text.strip()
    except Exception as e:
        print(f"[FreshRSS] Warning: Could not fetch action token: {e}")
    return ""


def fetch_unread_articles(session, auth_token, limit=BATCH_SIZE):
    stream_url = f"{FRESHRSS_BASE_URL.rstrip('/')}/api/greader.php/reader/api/0/stream/contents/reading-list"
    headers = {"Authorization": f"GoogleLogin auth={auth_token}"}
    params = {
        "xt": "user/-/state/com.google/read",
        "n": limit
    }
    resp = session.get(stream_url, headers=headers, params=params, timeout=20)
    resp.raise_for_status()
    return resp.json().get("items", [])


def mark_articles_as_read(session, auth_token, action_token, item_ids):
    if not item_ids:
        return
    edit_url = f"{FRESHRSS_BASE_URL.rstrip('/')}/api/greader.php/reader/api/0/edit-tag"
    headers = {"Authorization": f"GoogleLogin auth={auth_token}"}

    data = [
        ("a", "user/-/state/com.google/read"),
        ("async", "true"),
    ]
    if action_token:
        data.append(("T", action_token))
    for iid in item_ids:
        data.append(("i", iid))

    try:
        r = session.post(edit_url, headers=headers, data=data, timeout=15)
        if r.status_code == 200:
            print(f"[FreshRSS] Marked {len(item_ids)} articles as read.")
        else:
            print(f"[FreshRSS] Edit-tag warning ({r.status_code}): {r.text.strip()}")
    except Exception as e:
        print(f"[FreshRSS] Failed to mark articles as read: {e}")


def clean_html(raw_html):
    if not raw_html:
        return ""
    soup = BeautifulSoup(raw_html, "html.parser")
    return soup.get_text(separator=" ", strip=True)


def get_embedding(session, text, max_retries=2):
    url = f"{EMBEDDING_HOST.rstrip('/')}/api/embeddings"
    for attempt in range(max_retries + 1):
        try:
            res = session.post(url, json={"model": EMBED_MODEL, "prompt": text}, timeout=30)
            if res.status_code != 200:
                err_detail = res.text.strip()[:200]
                raise requests.exceptions.HTTPError(
                    f"{res.status_code} Server Error ({err_detail}) for url: {url}",
                    response=res
                )
            return res.json()["embedding"]
        except (requests.exceptions.RequestException, requests.exceptions.Timeout) as e:
            if attempt == max_retries:
                raise
            time.sleep(1.0 * (attempt + 1))


def stage_to_postgres(pg_conn, items):
    records = []
    for item in items:
        item_id = item.get("id")
        title = item.get("title", "Untitled")
        author = item.get("author", "")
        feed_title = item.get("origin", {}).get("title", "")

        pub = item.get("published", time.time())
        try:
            pub_ts = float(pub)
            if pub_ts > 1e11:
                pub_ts /= 1000.0
        except (ValueError, TypeError):
            pub_ts = time.time()

        url = ""
        if item.get("canonical"):
            url = item["canonical"][0].get("href", "")
        elif item.get("alternate"):
            url = item["alternate"][0].get("href", "")

        raw_content = ""
        if "content" in item and "content" in item["content"]:
            raw_content = item["content"]["content"]
        elif "summary" in item and "content" in item["summary"]:
            raw_content = item["summary"]["content"]

        clean_content = clean_html(raw_content)

        # Extract the FreshRSS group/folder — the single user/-/label/<name> entry
        raw_cats = item.get("categories", [])
        group = None
        for c in raw_cats:
            if isinstance(c, str) and "/label/" in c:
                label = c.rsplit("/label/", 1)[-1].strip()
                if label:
                    group = label
                    break  # Only one group per feed; take the first match

        records.append((
            item_id, feed_title, title, url, author, clean_content, group, pub_ts
        ))

    query = """
    INSERT INTO rss_articles (id, feed_title, title, url, author, clean_content, "group", published_at)
    VALUES (%s, %s, %s, %s, %s, %s, %s, to_timestamp(%s))
    ON CONFLICT (id) DO UPDATE SET
        title = EXCLUDED.title,
        clean_content = EXCLUDED.clean_content,
        "group" = EXCLUDED."group",
        vector_indexed = CASE
            WHEN rss_articles.clean_content IS DISTINCT FROM EXCLUDED.clean_content THEN FALSE
            ELSE rss_articles.vector_indexed
        END;
    """
    records.sort(key=lambda r: r[0] or "")   # every writer locks rows in id order, so two of them cannot deadlock

    def write(cur):
        execute_batch(cur, query, records)
        cur.execute("SELECT COUNT(*) FROM rss_articles;")
        return cur.fetchone()[0]

    total_staged = run_write(pg_conn, write)
    print(f"[Postgres] Staged batch of {len(records)} articles (Total rows in DB: {total_staged}).")


def purge_expired_from_qdrant(pg_conn, q_client):
    """Delete Qdrant points older than the retention window. PostgreSQL rows are never deleted:
    only their vector_indexed flag is cleared, so the flag keeps meaning "this article is in Qdrant"
    (and a longer QDRANT_RETENTION_DAYS later re-embeds them from cold storage)."""
    cutoff = retention_cutoff_ts()
    if not cutoff or not q_client.collection_exists(QDRANT_COLLECTION):
        return
    try:
        # An index on the timestamp keeps the range delete (and the portal's time filters) fast.
        q_client.create_payload_index(QDRANT_COLLECTION, field_name="published_at",
                                      field_schema=PayloadSchemaType.INTEGER)
    except Exception:
        pass  # already exists
    old = Filter(must=[FieldCondition(key="published_at", range=Range(lt=cutoff))])
    try:
        expired = q_client.count(QDRANT_COLLECTION, count_filter=old, exact=True).count
        if expired:
            q_client.delete(QDRANT_COLLECTION, points_selector=FilterSelector(filter=old), wait=True)
        with pg_conn.cursor() as cur:
            cur.execute("""UPDATE rss_articles SET vector_indexed = FALSE
                           WHERE vector_indexed = TRUE AND published_at < to_timestamp(%s);""", (cutoff,))
            unflagged = cur.rowcount
        pg_conn.commit()
        print(f"[Qdrant] Retention {RETENTION_DAYS} days: purged {expired} points older than "
              f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(cutoff))} "
              f"({unflagged} Postgres rows kept as cold storage).")
    except Exception as e:
        pg_conn.rollback()
        print(f"[Qdrant] Retention purge skipped this run: {e}")


def article_point_id(article_id):
    """The same Qdrant point ID for an article on every run (Python's hash() of a string changes per process)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, article_id))


def upsert_articles(q_client, points):
    """Write the points, then delete any other point of the same articles (older versions of this script gave an
    article a new ID on every run, so indexing it again left a duplicate)."""
    q_client.upsert(collection_name=QDRANT_COLLECTION, points=points, wait=True)
    stale = Filter(must=[FieldCondition(key="article_id", match=MatchAny(any=[p.payload["article_id"] for p in points]))],
                   must_not=[HasIdCondition(has_id=[p.id for p in points])])
    q_client.delete(QDRANT_COLLECTION, points_selector=FilterSelector(filter=stale), wait=True)


def mark_indexed(pg_conn, article_ids):
    """Set vector_indexed for the articles, locking the rows in id order."""
    rows = [(i,) for i in sorted(article_ids)]
    run_write(pg_conn, lambda cur: execute_batch(
        cur, "UPDATE rss_articles SET vector_indexed = TRUE WHERE id = %s;", rows))


def drain_unvectorized_to_qdrant(session, pg_conn, q_client):
    """Processes all unindexed articles in Postgres in batches until empty."""
    # 1. Dynamically probe inference server to get active vector dimension
    try:
        sample_emb = get_embedding(session, "dimension_probe")
        active_dim = len(sample_emb)
        print(f"[Qdrant] Detected active embedding dimension from inference server: {active_dim} dims.")
    except Exception as e:
        print(f"[Qdrant] Warning: Could not probe embedding dimension ({e}). Defaulting to 768.")
        active_dim = 768

    # 2. Reconcile Qdrant collection schema
    if not q_client.collection_exists(QDRANT_COLLECTION):
        q_client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=active_dim, distance=Distance.COSINE)
        )
        print(f"[Qdrant] Created collection '{QDRANT_COLLECTION}' (dim={active_dim}).")
        # Collection is brand new — any existing Postgres rows marked as indexed are stale.
        # Reset all flags so the full backlog gets vectorized into the fresh collection.
        with pg_conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM rss_articles WHERE vector_indexed = TRUE;")
            stale_count = cur.fetchone()[0]
            if stale_count > 0:
                print(f"[Qdrant] New empty collection but {stale_count} rows marked indexed in Postgres. Resetting flags for full re-index...")
                cur.execute("UPDATE rss_articles SET vector_indexed = FALSE;")
        pg_conn.commit()
    else:
        try:
            col_info = q_client.get_collection(QDRANT_COLLECTION)
            existing_dim = None
            if hasattr(col_info.config.params, "vectors"):
                vparams = col_info.config.params.vectors
                existing_dim = getattr(vparams, "size", None)

            # Auto-recreate collection if vector dimension changed
            if existing_dim and existing_dim != active_dim:
                print(f"[Qdrant] Dimension mismatch: Qdrant collection is {existing_dim}d, but model outputs {active_dim}d.")
                print(f"[Qdrant] Recreating collection '{QDRANT_COLLECTION}' to match {active_dim}d and resetting Postgres flags...")
                q_client.delete_collection(QDRANT_COLLECTION)
                q_client.create_collection(
                    collection_name=QDRANT_COLLECTION,
                    vectors_config=VectorParams(size=active_dim, distance=Distance.COSINE)
                )
                with pg_conn.cursor() as cur:
                    cur.execute("UPDATE rss_articles SET vector_indexed = FALSE;")
                pg_conn.commit()
                print(f"[Qdrant] Collection recreated with dim={active_dim}. Staged articles reset for re-indexing.")
            elif (col_info.points_count or 0) == 0:
                with pg_conn.cursor() as cur:
                    cur.execute("SELECT COUNT(*) FROM rss_articles WHERE vector_indexed = TRUE;")
                    already_indexed = cur.fetchone()[0]
                    if already_indexed > 0:
                        print(f"[Qdrant] Detected 0 vectors in Qdrant but {already_indexed} staged in Postgres.")
                        print(f"[Qdrant] Auto-resetting vector_indexed flags to re-index all articles...")
                        cur.execute("UPDATE rss_articles SET vector_indexed = FALSE;")
                        pg_conn.commit()
        except Exception as e:
            print(f"[Qdrant] Health check notice: {e}")

    try:
        # upsert_articles() looks points up by article_id; the index keeps that fast.
        q_client.create_payload_index(QDRANT_COLLECTION, field_name="article_id",
                                      field_schema=PayloadSchemaType.KEYWORD)
    except Exception as e:
        print(f"[Qdrant] Could not index article_id (indexing still works, only slower): {e}")

    cutoff = retention_cutoff_ts()
    if cutoff:
        print(f"[Qdrant] Embedding only articles published in the last {RETENTION_DAYS} days.")
    total_vectorized = 0
    circuit_broken = False
    while True:
        with pg_conn.cursor() as cur:
            cur.execute("""
                SELECT id, title, feed_title, url, clean_content, "group",
                       EXTRACT(EPOCH FROM published_at)::BIGINT AS published_ts
                FROM rss_articles
                WHERE vector_indexed = FALSE
                  AND (%s::BIGINT IS NULL OR published_at >= to_timestamp(%s))
                ORDER BY published_at DESC
                LIMIT %s;
            """, (cutoff, cutoff, BATCH_SIZE))
            rows = cur.fetchall()
        pg_conn.commit()   # do not hold a transaction open while the batch is embedded

        if not rows:
            break

        points = []
        processed_ids = []
        consecutive_connection_errors = 0

        for item_id, title, feed_title, url, clean_content, group, published_ts in rows:
            prompt_text = f"Title: {title}\nFeed: {feed_title}\n\n{clean_content[:1800]}"
            try:
                emb = get_embedding(session, prompt_text)
                consecutive_connection_errors = 0
                point_id = article_point_id(item_id)
                points.append(PointStruct(
                    id=point_id,
                    vector=emb,
                    payload={
                        "article_id": item_id,
                        "title": title,
                        "feed": feed_title,
                        "group": group or "",
                        "url": url,
                        "text": clean_content[:3000],
                        "published_at": int(published_ts) if published_ts else 0
                    }
                ))
                processed_ids.append(item_id)
            except requests.exceptions.RequestException as e:
                consecutive_connection_errors += 1
                print(f"[Error] Embedding connection/HTTP error for article {item_id}: {e}")
                if consecutive_connection_errors >= 3:
                    print("[Qdrant] 3 consecutive connection failures. Embedding service is offline or unreachable.")
                    circuit_broken = True
                    break
            except Exception as e:
                print(f"[Error] Failed to embed article {item_id}: {e}")

        if points:
            upsert_articles(q_client, points)
            mark_indexed(pg_conn, processed_ids)
            total_vectorized += len(points)
            print(f"[Qdrant] Vectorized batch of {len(points)} (Total this run: {total_vectorized}).")

        if circuit_broken or not points:
            print("[Qdrant] Halting vector indexing pass (embedding service down or 0 progress). Will resume on next cycle.")
            break

    if total_vectorized == 0 and not circuit_broken:
        print("[Qdrant] No pending articles to vectorize.")


def main():
    print("[Pipeline] Starting full FreshRSS backlog drain...")
    http_session = requests.Session()

    pg_conn = psycopg2.connect(
        host=PG_HOST, port=PG_PORT, dbname=PG_DB, user=PG_USER, password=PG_PASS,
        application_name=f"k13-rss-sync on {socket.gethostname()}"[:63]
    )
    try:
        if not acquire_sync_lock(pg_conn):
            return
        init_db(pg_conn)
        q_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, check_compatibility=False)

        token = get_freshrss_auth(http_session)
        action_token = get_action_token(http_session, token)

        seen_ids = set()
        batch_num = 1
        total_ingested = 0

        # Continuous loop draining FreshRSS unread queue
        while True:
            articles = fetch_unread_articles(http_session, token, limit=BATCH_SIZE)
            if not articles:
                print("[FreshRSS] Unread queue completely empty.")
                break

            current_ids = [item["id"] for item in articles if "id" in item]

            # Safeguard: detect if FreshRSS returned the same batch to prevent infinite loop
            if set(current_ids).issubset(seen_ids):
                print("[FreshRSS] Detected repeated IDs (read status pending server flush). Finishing cycle.")
                break

            seen_ids.update(current_ids)
            print(f"\n--- [Batch {batch_num}] Ingesting {len(articles)} articles ---")

            stage_to_postgres(pg_conn, articles)
            mark_articles_as_read(http_session, token, action_token, current_ids)

            total_ingested += len(articles)
            batch_num += 1
            time.sleep(0.5)

        print(f"\n[Postgres] Finished staging {total_ingested} total unread articles.")
        print("[Qdrant] Commencing vector indexing for all pending records...")
        drain_unvectorized_to_qdrant(http_session, pg_conn, q_client)
        purge_expired_from_qdrant(pg_conn, q_client)

    finally:
        pg_conn.close()
    print("[Pipeline] Full backlog sync completed.")


if __name__ == "__main__":
    main()
