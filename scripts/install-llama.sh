#!/usr/bin/env bash
# ==============================================================================
# Build llama.cpp's llama-server for the Intel Arc iGPU (chat engine of the K13 server).
#
# Usage: ./scripts/install-llama.sh [--backend vulkan|sycl] [--ref <git tag or branch>] [--no-restart]
#   --backend vulkan   (default) Mesa Vulkan driver, nothing else to install. Works well on Lunar Lake (Arc 140V).
#   --backend sycl     Intel oneAPI build (needs the oneAPI Base Toolkit in /opt/intel/oneapi). Can be faster at
#                      prompt processing on Intel GPUs, but is a much bigger install.
#   --ref TAG          llama.cpp release to build (default: the newest b#### release tag)
#   --no-restart       do not restart k13-openvino afterwards
# Installs into /opt/k13/llama.cpp (binary: /opt/k13/llama.cpp/build/bin/llama-server). Safe to run again to
# upgrade: it fetches the newest release and rebuilds.
# ==============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"

BACKEND=vulkan; REF=""; RESTART=true
while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) BACKEND="${2:-}"; shift 2 ;;
    --ref) REF="${2:-}"; shift 2 ;;
    --no-restart) RESTART=false; shift ;;
    -h|--help) sed -n 2,14p "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "Unknown option: $1" ;;
  esac
done
[[ "$BACKEND" == vulkan || "$BACKEND" == sycl ]] || die "--backend must be vulkan or sycl"
[[ $EUID -ne 0 ]] || die "Run this as your normal user, not root (it calls sudo when needed)."
# Never exit silently: name the step that failed
trap 'rc=$?; printf "[!] ERROR: install-llama.sh failed (exit %s) at line %s: %s\n" "$rc" "$LINENO" "$BASH_COMMAND" >&2' ERR

SRC=/opt/k13/llama.cpp
BIN="$SRC/build/bin/llama-server"

# ---- 1. Packages ---------------------------------------------------------------------
log "Installing build packages..."
sudo apt-get update -qq || warn "apt update reported errors; continuing with the package lists apt already has."
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git cmake build-essential pkg-config ccache \
  libcurl4-openssl-dev libssl-dev >/dev/null
if [[ "$BACKEND" == vulkan ]]; then
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libvulkan-dev mesa-vulkan-drivers vulkan-tools >/dev/null
  # glslc compiles the Vulkan shaders; spirv-headers is not always pulled in by libvulkan-dev
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq glslc spirv-headers >/dev/null \
    || die "Could not install glslc / spirv-headers (Ubuntu 24.04 or newer has them in 'universe': sudo add-apt-repository universe)."
  log "Vulkan devices:"
  vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|driverName|deviceType' | sed 's/^/    /' || true
  vulkaninfo --summary 2>/dev/null | grep -qi 'deviceName.*intel' \
    || warn "vulkaninfo does not list an Intel GPU. Check: groups (render/video), 'ls -l /dev/dri', and that mesa-vulkan-drivers is installed. Log out and in after install.sh added you to the groups."
else
  [[ -f /opt/intel/oneapi/setvars.sh ]] || die "SYCL needs the Intel oneAPI Base Toolkit in /opt/intel/oneapi (see https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit-download.html), or use --backend vulkan."
fi

# ---- 2. Source -----------------------------------------------------------------------
sudo mkdir -p /opt/k13 && sudo chown "$(id -un):$(id -gn)" /opt/k13
if [[ ! -d "$SRC/.git" ]]; then
  log "Cloning llama.cpp..."
  git clone --quiet https://github.com/ggml-org/llama.cpp "$SRC"
fi
cd "$SRC"
git fetch --quiet --tags origin
if [[ -z "$REF" ]]; then
  # sed reads the whole list (head would close the pipe early and SIGPIPE would abort the script under pipefail)
  REF="$(git tag -l 'b[0-9]*' --sort=-v:refname | sed -n 1p)"
  [[ -n "$REF" ]] || die "Could not find a llama.cpp release tag; pass one with --ref"
fi
log "Checking out llama.cpp $REF..."
git -c advice.detachedHead=false checkout --quiet --force "$REF"

# ---- 3. Build ------------------------------------------------------------------------
JOBS="$(nproc)"
OPTS=(-DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DBUILD_SHARED_LIBS=OFF)
if [[ "$BACKEND" == vulkan ]]; then
  OPTS+=(-DGGML_VULKAN=ON)
else
  set +u; source /opt/intel/oneapi/setvars.sh --force >/dev/null; set -u
  OPTS+=(-DGGML_SYCL=ON -DGGML_SYCL_F16=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx)
fi
rm -rf build
log "Configuring ($BACKEND)..."
cmake -B build "${OPTS[@]}" >/dev/null
log "Building llama-server with $JOBS jobs (5-15 minutes the first time)..."
cmake --build build --config Release -j "$JOBS" --target llama-server || true
[[ -x "$BIN" ]] || die "Build failed: $BIN was not created. Re-run with: cmake --build $SRC/build --config Release --target llama-server"
VER="$("$BIN" --version 2>&1 | sed -n '/version/{p;q}' || true)"
ok "Built llama-server ${VER:-$REF} -> $BIN"
echo "$BACKEND $REF" > "$SRC/K13_BUILD"

# ---- 4. Settings + restart -------------------------------------------------------------
if [[ -f "$ENV_FILE" ]]; then
  if grep -qE '^[[:space:]]*LLAMA_SERVER_BIN=' "$ENV_FILE"; then
    sed -i -E "s#^[[:space:]]*LLAMA_SERVER_BIN=.*#LLAMA_SERVER_BIN=$BIN#" "$ENV_FILE"
  else
    printf '\n# llama.cpp chat engine (scripts/install-llama.sh)\nLLAMA_SERVER_BIN=%s\n' "$BIN" >> "$ENV_FILE"
  fi
  if [[ "$BACKEND" == sycl ]] && ! grep -qE '^[[:space:]]*LLAMA_SETUPVARS=' "$ENV_FILE"; then
    printf 'LLAMA_SETUPVARS=/opt/intel/oneapi/setvars.sh\n' >> "$ENV_FILE"
  fi
  ok "LLAMA_SERVER_BIN=$BIN in .env"
fi
log "Devices llama.cpp can use:"
"$BIN" --list-devices 2>&1 | sed 's/^/    /' | tail -n 8 || true
if $RESTART && systemctl list-unit-files k13-openvino.service >/dev/null 2>&1; then
  log "Restarting k13-openvino (it starts llama-server)..."
  sudo systemctl restart k13-openvino.service || warn "restart failed: ./scripts/k13ctl.sh logs openvino"
fi
ok "llama.cpp is ready. The first start downloads the chat model (Qwen3 8B Q4_K_M, ~5 GB): ./scripts/k13ctl.sh logs openvino"
