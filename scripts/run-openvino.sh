#!/usr/bin/env bash
# systemd ExecStart for k13-openvino: the K13 AI server on :11434.
#   embeddings: OpenVINO on the Intel NPU (in this process)
#   chat:       llama.cpp llama-server on the Intel Arc GPU (started and supervised by this process)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
load_k13_env
PY="$(env_get OPENVINO_PYTHON)"; PY="${PY:-$BASE_DIR/.venv-openvino/bin/python}"
[[ -x "$PY" ]] || die "OpenVINO python not found: $PY (run scripts/install.sh or set OPENVINO_PYTHON in .env)"
SETUP="$(env_get OPENVINO_SETUPVARS)"
if [[ -n "$SETUP" ]]; then [[ -f "$SETUP" ]] || die "OPENVINO_SETUPVARS not found: $SETUP"; set +u; source "$SETUP"; set -u; fi
# SYCL builds of llama.cpp need the oneAPI runtime (scripts/install-llama.sh --backend sycl sets this)
LSETUP="$(env_get LLAMA_SETUPVARS)"
if [[ -n "$LSETUP" ]]; then [[ -f "$LSETUP" ]] || die "LLAMA_SETUPVARS not found: $LSETUP"; set +u; source "$LSETUP" --force >/dev/null; set -u; fi

export CHAT_MODEL="$(env_get CHAT_MODEL Qwen/Qwen3-8B-GGUF:Q4_K_M)"
export LLAMA_SERVER_BIN="$(env_get LLAMA_SERVER_BIN /opt/k13/llama.cpp/build/bin/llama-server)"
export LLAMA_MODELS_DIR="$(env_get LLAMA_MODELS_DIR "$K13_DATA_DIR/gguf")"
export LLAMA_PORT="$(env_get LLAMA_PORT 8081)" LLAMA_EXTRA_ARGS="$(env_get LLAMA_EXTRA_ARGS)"
export EMBED_MODEL="$(env_get EMBED_MODEL BAAI/bge-base-en-v1.5)"
export EMBED_DEVICE="$(env_get EMBED_DEVICE NPU)"
export LLM_THINKING="$(env_get LLM_THINKING off)" MAX_NEW_TOKENS="$(env_get MAX_NEW_TOKENS 2048)"
export SWITCH_ALLOW_CPU="$(env_get SWITCH_ALLOW_CPU off)"
export HF_TOKEN="$(env_get HF_TOKEN)"
export MODELS_DIR="$OV_MODELS_DIR"
export SERVER_HOST="$OV_HOST" SERVER_PORT="$OV_PORT"
export ZE_INIT_ALL_DRIVER_TYPES_ENABLE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
# Fewer malloc arenas: threaded Python servers otherwise keep many partly-empty heaps reserved
export MALLOC_ARENA_MAX=2
mkdir -p "$OV_MODELS_DIR" "$LLAMA_MODELS_DIR"
exec "$PY" "$BASE_DIR/openvino/server.py"
