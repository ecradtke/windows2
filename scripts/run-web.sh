#!/usr/bin/env bash
# systemd ExecStart for k13-web: Streamlit portal
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
load_k13_env
PY="$BASE_DIR/.venv/bin/python"
[[ -x "$PY" ]] || die "Project venv missing (run scripts/install.sh)"
export QDRANT_URL="$(env_get QDRANT_URL "http://127.0.0.1:${QDRANT_PORT}")"
export OLLAMA_HOST="$(env_get OPENVINO_URL "http://127.0.0.1:${OV_PORT}")"
export QDRANT_COLLECTION="$(env_get QDRANT_COLLECTION rss_articles)"
export DEFAULT_MODEL="$(env_get DEFAULT_MODEL OpenVINO/gemma-4-E4B-it-int4-ov)"
export TOP_K_MAX="$(env_get TOP_K_MAX 100)" RAG_CONTEXT_TOKEN_BUDGET="$(env_get RAG_CONTEXT_TOKEN_BUDGET 32000)" \
       RAG_CONTEXT_TOKEN_MAX="$(env_get RAG_CONTEXT_TOKEN_MAX 128000)"
# Services page controls (web/pages/services.py): on/off, and an optional PIN
export SERVICE_CONTROLS="$(env_get SERVICE_CONTROLS on)" SERVICE_CONTROLS_PIN="$(env_get SERVICE_CONTROLS_PIN "")"
export QUERY_STATS_LOG="$(env_get QUERY_STATS_LOG "${K13_DATA_DIR:-/var/lib/k13}/query_stats.jsonl")"
# Fewer malloc arenas = less memory left reserved after big requests
export MALLOC_ARENA_MAX=2
# web/.streamlit/config.toml pins the dark theme; --theme.base repeats it in case that file is missing
cd "$BASE_DIR/web"
exec "$PY" -m streamlit run app.py --server.port "$(env_get WEB_PORT 8501)" --server.address "$(env_get WEB_HOST 0.0.0.0)" \
     --server.headless true --browser.gatherUsageStats false --theme.base dark
