#!/usr/bin/env bash
# ==============================================================================
# Adds a "K13 AI Hub" entry to the Ubuntu Desktop app grid that opens the portal
# in your default browser. Per-user, no sudo.
# Usage: ./scripts/desktop-launcher.sh [--remove]
# ==============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"

APPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
FILE="$APPS_DIR/k13-ai-hub.desktop"

if [[ "${1:-}" == "--remove" ]]; then
  rm -f "$FILE"; ok "Removed $FILE"; exit 0
fi
[[ $# -eq 0 ]] || die "Unknown option: $1 (use --remove to delete the launcher)"
command -v xdg-open >/dev/null || die "xdg-open not found: this looks like a machine without a desktop session."

PORT="$(env_get WEB_PORT 8501)"
mkdir -p "$APPS_DIR"
cat > "$FILE" <<DESKTOP
[Desktop Entry]
Type=Application
Name=K13 AI Hub
Comment=Open the K13 RAG portal (Streamlit) in your browser
Exec=xdg-open http://localhost:${PORT}
Icon=applications-science
Terminal=false
Categories=Utility;Network;
DESKTOP
chmod 644 "$FILE"
command -v update-desktop-database >/dev/null && update-desktop-database "$APPS_DIR" 2>/dev/null || true
ok "Launcher installed: search for \"K13 AI Hub\" in the app grid (opens http://localhost:${PORT})."
