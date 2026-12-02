"""Check that the active chat model gives sane answers at several prompt sizes (through the K13 server on :11434).

Each test builds a prompt of about N real tokens (filler news-style text with one planted fact in the middle),
asks for that fact, and prints the answer, the speed and whether the fact came back. Use it after switching
models to confirm the model's context cap (llama_chat.CHAT_MODELS) works on this machine.

    python chat_probe.py [--url http://127.0.0.1:11434] [--sizes 2000,8000,16000,30000]
"""
import argparse
import sys
import time

import requests

FILLER = ("The regional council met on Tuesday to review the quarterly budget, transport plans and the state of "
          "local parks. Members discussed bus timetables, road repairs and library opening hours at some length. ")
FACT = "The secret project codename mentioned in the minutes is BLUE HERON 47."
QUESTION = "What is the secret project codename mentioned in the minutes? Answer with the codename only."


def count(url, text):
    r = requests.post(f"{url}/api/count_tokens", timeout=120, json={"messages": [{"role": "user", "content": text}]})
    j = r.json() if r.ok else {}
    if not j.get("exact"):
        sys.exit("The server cannot count tokens yet (chat model not loaded?). Check: ./scripts/k13ctl.sh status")
    return int(j["tokens"])


def build(url, target):
    per = max(count(url, FILLER * 20) / 20, 1)
    n = max(1, int((target - 80) / per))
    for _ in range(4):
        half = FILLER * (n // 2)
        text = f"{half}\n{FACT}\n{FILLER * (n - n // 2)}\n\n{QUESTION}"
        real = count(url, text)
        if abs(real - target) <= max(64, target * 0.01):
            break
        n = max(1, int(n * target / real))
    return text, real


def wait_ready(url, max_wait):
    """Wait until the chat model is loaded; return /healthz or None (with a plain message)."""
    t0 = time.time()
    while True:
        try:
            h = requests.get(f"{url}/healthz", timeout=20).json()
            sw = h.get("model_switch") or {}
            if h.get("llm_loaded") and sw.get("state") != "loading":
                return h
            if sw.get("state") == "error":
                print(f"[!] Chat model failed to start: {sw.get('error') or h.get('llm_error')}")
                return None
            msg = f"chat model {sw.get('state', '?')} ({sw.get('model', '?')})"
        except (requests.RequestException, ValueError) as e:
            msg = f"server not answering yet ({type(e).__name__})"
        if time.time() - t0 > max_wait:
            print(f"[!] Gave up waiting: {msg}. Look at: ./scripts/k13ctl.sh logs openvino")
            return None
        print(f"[*] Waiting ({int(time.time() - t0)}s): {msg}")
        time.sleep(10)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--wait", type=int, default=900, help="seconds to wait for the chat model (default: %(default)s)")
    ap.add_argument("--sizes", default="2000,8000,16000,24000,30000",
                    help="comma-separated prompt sizes in tokens (default: %(default)s)")
    a = ap.parse_args()
    url = a.url.rstrip("/")
    h = wait_ready(url, a.wait)
    if not h:
        return 1
    ctx = h.get("llm_max_context")
    print(f"Model: {h.get('current_model')} | engine: {h.get('llm_pipeline')} on {h.get('llm_hardware')} "
          f"({h.get('llm_device_name')}, layers on GPU {h.get('llm_gpu_layers')}) | context: {ctx}")
    ok_all = True
    for size in [int(s) for s in a.sizes.split(",") if s.strip()]:
        if ctx and size > ctx - 64:
            print(f"\n--- {size:,} tokens: skipped (over the model's {ctx:,}-token context)")
            continue
        text, real = build(url, size)
        t0 = time.time()
        try:
            r = requests.post(f"{url}/api/chat", timeout=1800, json={
                "stream": False, "messages": [{"role": "user", "content": text}]})
        except requests.RequestException as e:
            print(f"\n--- {real:,} tokens: request failed: {e}")
            ok_all = False
            continue
        dt = time.time() - t0
        if r.status_code != 200:
            print(f"\n--- {real:,} tokens: HTTP {r.status_code}: {r.text[:300]}")
            ok_all = False
            continue
        j = r.json()
        ans = j["message"]["content"].strip()
        good = "HERON" in ans.upper() and "47" in ans
        ok_all &= good
        eval_s = (j.get("eval_duration") or 0) / 1e9
        tps = (j.get("eval_count") or 0) / eval_s if eval_s else 0
        ttft = (j.get("prompt_eval_duration") or 0) / 1e9
        print(f"\n--- {real:,} tokens: {'OK' if good else 'WRONG'} in {dt:.1f}s "
              f"(first token {ttft:.1f}s, {tps:.1f} tokens/s)\n    {ans[:200]!r}")
    print("\nAll answers correct." if ok_all else "\nSome sizes failed: lower the model's cap in openvino/llama_chat.py (CHAT_MODELS).")
    return 0 if ok_all else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except requests.RequestException as e:
        sys.exit(f"[!] Lost the connection to the server: {e}. Look at: ./scripts/k13ctl.sh logs openvino")
    except KeyboardInterrupt:
        sys.exit(130)
