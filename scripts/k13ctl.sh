#!/usr/bin/env bash
# Control the K13 services.
#   k13ctl.sh status
#   k13ctl.sh {start|stop|restart} {qdrant|openvino|web|rss|all}
#   k13ctl.sh logs {qdrant|openvino|web|rss}
#   k13ctl.sh test          wait for the models, then embedding + chat smoke tests
#   k13ctl.sh mem           memory per process (RAM + GPU buffers), leftover llama-servers, page cache
#   k13ctl.sh probe         chat answers at several prompt sizes (scripts/chat-probe.sh)
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
load_k13_env

unit_of() {
  case "$1" in
    qdrant) echo k13-qdrant.service ;; openvino) echo k13-openvino.service ;;
    web) echo k13-web.service ;; rss) echo k13-rss-sync.timer ;;
    *) die "unknown service '$1' (qdrant|openvino|web|rss|all)" ;;
  esac
}
ALL=(qdrant openvino web rss)

case "${1:-status}" in
  status)
    for s in "${ALL[@]}"; do
      u="$(unit_of "$s")"; printf '%-8s %-10s' "$s" "$(systemctl is-active "$u" 2>/dev/null)"
      printf ' (%s)\n' "$(systemctl is-enabled "$u" 2>/dev/null)"
    done
    echo
    echo "--- health ---"
    printf 'qdrant : '; curl -fs --max-time 3 "http://127.0.0.1:${QDRANT_PORT}/healthz" || echo "not responding"; echo
    printf 'openvino: '; curl -fs --max-time 20 "http://127.0.0.1:${OV_PORT}/healthz" | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d["status"], "| chat:", d.get("llm_pipeline"), "on", d.get("llm_hardware"), d.get("current_model"), "ctx", d.get("llm_max_context"), "| embeddings: OpenVINO on", d.get("embed_hardware")); sw=d.get("model_switch") or {}; print("          chat model", sw.get("state"), sw.get("error") or "")' 2>/dev/null || echo "not responding yet (starting or loading models: ./scripts/k13ctl.sh logs openvino)"
    ;;
  start|stop|restart)
    act="$1"; target="${2:-}"; [[ -n "$target" ]] || die "usage: $0 $act {qdrant|openvino|web|rss|all}"
    if [[ "$target" == all ]]; then for s in "${ALL[@]}"; do sudo systemctl "$act" "$(unit_of "$s")"; done
    else sudo systemctl "$act" "$(unit_of "$target")"; fi
    ;;
  logs)
    [[ -n "${2:-}" ]] || die "usage: $0 logs {qdrant|openvino|web|rss}"
    u="$(unit_of "$2")"; [[ "$2" == rss ]] && u=k13-rss-sync.service
    # follow live only in a terminal; piped (| tail, | grep) it prints the last lines and exits
    if [[ -t 1 ]]; then journalctl -fu "$u" -n 100; else journalctl -u "$u" -n "${3:-200}" --no-pager; fi
    ;;
  test)
    # waits for the models (first start downloads them), then one embedding + one chat answer
    python3 "$BASE_DIR/openvino/smoke_test.py" --url "http://127.0.0.1:${OV_PORT}" "${@:2}"
    ;;
  mem)
    python3 "$BASE_DIR/openvino/mem_report.py" "$OV_PORT"
    ;;
  probe)
    shift; exec "$BASE_DIR/scripts/chat-probe.sh" "$@"
    ;;
  *) sed -n 2,10p "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
