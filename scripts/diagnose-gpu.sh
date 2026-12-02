#!/usr/bin/env bash
# ==============================================================================
# Diagnose why the LLM / embeddings run on the CPU instead of the Intel GPU / NPU.
# Read-only: it changes nothing. Paste the whole output when asking for help.
# Usage: ./scripts/diagnose-gpu.sh
# ==============================================================================
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
load_k13_env
PY="$(env_get OPENVINO_PYTHON)"; PY="${PY:-$BASE_DIR/.venv-openvino/bin/python}"
hdr() { printf '\n===== %s =====\n' "$*"; }

hdr "System"
. /etc/os-release 2>/dev/null; echo "OS: ${PRETTY_NAME:-unknown}   kernel: $(uname -r)"
lscpu 2>/dev/null | grep -m1 'Model name' || true

hdr "PCI graphics / NPU devices and the kernel driver in use"
lspci -nnk 2>/dev/null | grep -A3 -iE 'vga|display|3d controller|processing accelerator|signal processing' || echo "lspci not available"

hdr "Device nodes (GPU = /dev/dri/renderD*, NPU = /dev/accel/accel0)"
ls -l /dev/dri 2>&1; ls -l /dev/accel 2>&1
echo; echo "Kernel modules loaded:"; lsmod 2>/dev/null | grep -E '^(xe|i915|intel_vpu) ' || echo "  none of xe / i915 / intel_vpu is loaded"

hdr "Groups (the service runs as $(id -un) with render + video)"
echo "your groups: $(id -nG)"
getent group render video

hdr "Intel GPU / NPU user-space drivers installed"
dpkg -l 2>/dev/null | awk '/^ii/ {print $2"  "$3}' | grep -iE 'intel-opencl|libze|level-zero|intel-npu|intel-fw-npu|libigc|intel-igc|intel-gmmlib|intel-graphics' \
  || echo "  NONE found: install the Intel compute runtime (GPU) and the Intel NPU driver"
command -v clinfo >/dev/null && { echo; echo "clinfo -l:"; clinfo -l 2>&1 | head -20; } || echo "(clinfo not installed: sudo apt install clinfo)"

hdr "Kernel messages for GPU / NPU (needs sudo)"
sudo -n dmesg 2>/dev/null | grep -iE 'intel_vpu|\bxe\b|i915|firmware' | tail -20 || echo "  run with sudo to see: sudo dmesg | grep -iE 'intel_vpu|xe|i915|firmware' | tail -20"

hdr "OpenVINO as the service sees it ($PY)"
if [[ -x "$PY" ]]; then
  # Run from a real file with a __main__ guard: on Python 3.14 OpenVINO starts a multiprocessing
  # forkserver, which re-imports the main script and crashes when the script came from stdin.
  PYTMP="$(mktemp --suffix=.py)"; trap 'rm -f "$PYTMP"' EXIT
  cat > "$PYTMP" <<'PYEOF'
def main():
    import importlib.metadata as md
    for p in ("openvino", "optimum-intel", "transformers"):
        try: print(f"{p:20s} {md.version(p)}")
        except Exception: print(f"{p:20s} NOT INSTALLED")
    import openvino as ov
    core = ov.Core()
    print("available_devices:", core.available_devices)
    for d in core.available_devices:
        try: print(f"  {d}: {core.get_property(d, 'FULL_DEVICE_NAME')}")
        except Exception as e: print(f"  {d}: {e}")
    for want in ("GPU", "NPU"):
        if want not in core.available_devices:
            print(f"[!] OpenVINO cannot see the {want}: this is a driver/permission problem, not a model problem.")
    if "GPU" in core.available_devices:
        try: print("GPU memory (GB):", round(core.get_property("GPU", "GPU_DEVICE_TOTAL_MEM_SIZE") / 1024**3, 1))
        except Exception as e: print("GPU memory: n/a", e)


if __name__ == "__main__":
    main()
PYEOF
  (cd /tmp && ZE_INIT_ALL_DRIVER_TYPES_ENABLE=1 "$PY" "$PYTMP")
else
  echo "[!] $PY not found (set OPENVINO_PYTHON in .env or run ./scripts/install.sh)"
fi

hdr "llama.cpp (chat engine)"
LBIN="$(env_get LLAMA_SERVER_BIN /opt/k13/llama.cpp/build/bin/llama-server)"
if [[ -x "$LBIN" ]]; then
  echo "binary: $LBIN   build: $(cat /opt/k13/llama.cpp/K13_BUILD 2>/dev/null || echo '?')"
  echo "built with: $(grep -hoE '^GGML_(VULKAN|SYCL):BOOL=[A-Z]+' /opt/k13/llama.cpp/build/CMakeCache.txt 2>/dev/null | tr '\n' ' ')"
  echo "devices llama.cpp sees:"; "$LBIN" --list-devices 2>&1 | tail -n 6
else
  echo "[!] llama-server not found at $LBIN: run ./scripts/install-llama.sh"
fi
command -v vulkaninfo >/dev/null && { echo; echo "vulkaninfo --summary:"; vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|driverName|apiVersion' | head; } \
  || echo "(vulkaninfo not installed: sudo apt install vulkan-tools)"

hdr "What the running server reports (/healthz)"
curl -fs --max-time 20 "http://127.0.0.1:${OV_PORT}/healthz" | python3 -c '
import sys, json
d = json.load(sys.stdin)
for k in ("status", "current_model", "llm_pipeline", "llm_device_name", "llm_gpu_layers", "llm_gpu_buffers_mib", "llm_max_context", "llm_hardware", "embed_hardware", "available_devices", "llm_fallback_reason", "embed_fallback_reason", "llm_error", "embed_error"):
    print(f"{k:22s} {d.get(k)}")
print("llama-server device lines:")
for l in d.get("llm_device_log") or []: print("   ", l)' 2>/dev/null || echo "server not responding (still loading?)"

hdr "Recent k13-openvino log lines about devices"
journalctl -u k13-openvino.service -b --no-pager 2>/dev/null \
  | grep -iE 'available devices|compil|failed|fallback|error|offloaded|using device|\[llama\] Ready' | tail -25 \
  || echo "  run: journalctl -u k13-openvino -b | tail -100"
