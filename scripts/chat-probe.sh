#!/usr/bin/env bash
# Ask the active chat model to find a planted fact in prompts of several sizes, to check its context cap.
#   ./scripts/chat-probe.sh                         sizes 2000,8000,16000,24000,30000 tokens
#   ./scripts/chat-probe.sh --sizes 4000,12000      your own sizes
# Switch models first in the portal (Model Switcher) or with:
#   curl -s localhost:11434/api/switch-model -H 'Content-Type: application/json' -d '{"model":"unsloth/Phi-4-mini-instruct-GGUF:Q4_K_M"}'
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
load_k13_env
exec "$BASE_DIR/.venv/bin/python" "$BASE_DIR/openvino/chat_probe.py" --url "http://127.0.0.1:${OV_PORT}" "$@"
