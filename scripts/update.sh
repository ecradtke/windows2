#!/usr/bin/env bash
# Pull the latest code, refresh Python packages and units, and restart the services.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
cd "$BASE_DIR"
log "Pulling latest code..."
git pull --ff-only
log "Updating Python packages..."
"$BASE_DIR/.venv/bin/pip" install -q -U -r web/requirements.txt
OV_PY="$(env_get OPENVINO_PYTHON)"; OV_PY="${OV_PY:-$BASE_DIR/.venv-openvino/bin/python}"
"$OV_PY" -m pip install -q -r openvino/requirements.txt || warn "OpenVINO server packages not updated"
"$BASE_DIR/scripts/install.sh" --units-only
LLAMA_BIN="$(env_get LLAMA_SERVER_BIN /opt/k13/llama.cpp/build/bin/llama-server)"
if [[ ! -x "$LLAMA_BIN" ]]; then
  log "llama-server not found: building llama.cpp (chat engine)..."
  "$BASE_DIR/scripts/install-llama.sh" --no-restart || warn "llama.cpp build failed: run ./scripts/install-llama.sh and read the error"
else
  log "llama.cpp already built ($(cat /opt/k13/llama.cpp/K13_BUILD 2>/dev/null || echo "$LLAMA_BIN")). Upgrade with: ./scripts/install-llama.sh"
fi
sudo systemctl restart k13-openvino.service k13-web.service
sudo systemctl try-restart k13-qdrant.service
ok "Updated. Check with: ./scripts/k13ctl.sh status"
