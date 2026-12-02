#!/usr/bin/env bash
# Test an LLM under several GPU/CPU settings and print its answers (diagnoses garbled output).
#   ./scripts/llm-probe.sh [model-folder-name]      default: phi-4-mini-instruct-int4-ov
# Stops k13-openvino while it runs (the GPU is needed) and starts it again afterwards.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
load_k13_env
PY="$(env_get OPENVINO_PYTHON)"; PY="${PY:-$BASE_DIR/.venv-openvino/bin/python}"
SETUP="$(env_get OPENVINO_SETUPVARS)"
if [[ -n "$SETUP" ]]; then set +u; source "$SETUP"; set -u; fi
MODEL="$OV_MODELS_DIR/${1:-phi-4-mini-instruct-int4-ov}"; shift || true
[[ -d "$MODEL" ]] || die "Model folder not found: $MODEL (ls $OV_MODELS_DIR)"
log "Stopping k13-openvino for the test..."
sudo systemctl stop k13-openvino.service
trap 'log "Starting k13-openvino again..."; sudo systemctl start k13-openvino.service' EXIT
export ZE_INIT_ALL_DRIVER_TYPES_ENABLE=1 PYTHONUNBUFFERED=1
"$PY" -c 'import openvino, openvino_genai, transformers; print("openvino", openvino.__version__, "| genai", openvino_genai.__version__, "| transformers", transformers.__version__)'
"$PY" "$BASE_DIR/openvino/llm_probe.py" "$MODEL" "$@"
