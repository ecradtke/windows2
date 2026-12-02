"""K13 smoke test (standard library only): wait until the AI server has both models loaded, then run one embedding
and one short chat answer. Prints plain messages, never tracebacks. Used by `./scripts/k13ctl.sh test`.

    python3 smoke_test.py [--url http://127.0.0.1:11434] [--wait 900]
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def call(url, path, body=None, timeout=10):
    """(status, json or None, error text)."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null"), None
    except urllib.error.HTTPError as e:
        text = e.read().decode(errors="replace")
        try:
            text = json.loads(text).get("detail", text)
        except Exception:
            pass
        return e.code, None, str(text)[:400]
    except (urllib.error.URLError, OSError, ValueError) as e:
        return None, None, str(getattr(e, "reason", e))


def wait_ready(url, max_wait):
    """Wait for /healthz to show both models loaded. Returns the last health dict (or None)."""
    t0, last, shown = time.time(), None, ""
    while True:
        status, h, err = call(url, "/healthz", timeout=20)
        if h:
            last = h
            sw = h.get("model_switch") or {}
            if h.get("embed_loaded") and h.get("llm_loaded") and sw.get("state") != "loading":
                return h
            if sw.get("state") == "error" and not h.get("llm_loaded"):
                print(f"[!] Chat model failed to start: {sw.get('error') or h.get('llm_error')}")
                return h
            msg = (f"embeddings {'ready on ' + str(h.get('embed_hardware')) if h.get('embed_loaded') else 'loading'}, "
                   f"chat {sw.get('state', '?')} ({sw.get('model', '?')})")
        else:
            msg = f"server not answering yet ({err or 'HTTP ' + str(status)})"
        waited = int(time.time() - t0)
        if waited >= max_wait:
            print(f"[!] Gave up after {waited}s: {msg}. Look at: ./scripts/k13ctl.sh logs openvino")
            return last
        if msg != shown or waited % 60 < 5:
            print(f"[*] Waiting ({waited}s): {msg}")
            shown = msg
        time.sleep(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--wait", type=int, default=900, help="seconds to wait for the models (first start downloads ~5 GB)")
    a = ap.parse_args()
    url = a.url.rstrip("/")
    h = wait_ready(url, a.wait)
    ok = True

    print("[*] Embedding test...")
    status, j, err = call(url, "/api/embeddings", {"prompt": "High-NA EUV lithography"}, timeout=120)
    if j and j.get("embedding"):
        print(f"    OK: {len(j['embedding'])} dimensions on {(h or {}).get('embed_hardware', '?')}")
    else:
        ok = False
        print(f"[!] Embedding test failed: {err or 'HTTP ' + str(status)}")

    print("[*] Chat test...")
    status, j, err = call(url, "/api/generate", {"prompt": "Reply with the single word: ready", "stream": False}, timeout=600)
    if j and "response" in j:
        eval_s = (j.get("eval_duration") or 0) / 1e9
        tps = f"{j.get('eval_count', 0) / eval_s:.1f} tokens/s" if eval_s else "speed n/a"
        print(f"    OK: {j['response'].strip()[:200]!r} | {tps} on {j.get('device', '?')} "
              f"({(h or {}).get('llm_pipeline', '?')}, {(h or {}).get('llm_device_name', '?')})")
    else:
        ok = False
        print(f"[!] Chat test failed: {err or 'HTTP ' + str(status)}")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
