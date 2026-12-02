# System Architecture & Platform Guidelines: K13 AI Hub on Ubuntu Desktop (llama.cpp chat + OpenVINO NPU embeddings)

## Platform directive
This deployment runs **natively on Ubuntu Desktop** (it also runs on Ubuntu Server) with **systemd**. There are **no containers**:
never suggest Docker, Compose or `host.docker.internal`. Inference is split by device: **llama.cpp (`llama-server`, GGUF) runs the chat
model on the Intel Arc GPU**, and **OpenVINO runs the embedding model on the Intel NPU**. No Ollama. Use bash, systemd and Linux paths.

## Services (systemd units run as the installing user)
| Unit | Role | Default address |
|---|---|---|
| `k13-openvino.service` | `openvino/server.py` (FastAPI), the one AI API: embeddings (`bge`) with OpenVINO on the NPU (CPU fallback), and chat forwarded to a `llama-server` child process (`openvino/llama_chat.py`, internal `127.0.0.1:LLAMA_PORT`, default 8081). Ollama endpoints (`/api/chat`, `/api/generate`, `/api/embeddings`, `/api/embed`, `/api/count_tokens`, `/api/tags`, switch endpoints, `/healthz`) and OpenAI `/v1/embeddings` | `127.0.0.1:11434` |
| `k13-qdrant.service` | native Qdrant in `/opt/k13/qdrant`, data in `K13_DATA_DIR/qdrant` | `:6333` |
| `k13-web.service` | Streamlit portal `web/app.py` | `:8501` |
| `k13-rss-sync.timer` | runs `rss/sync_freshrss.py` every 5 minutes (FreshRSS -> Postgres -> Qdrant) | - |

External: FreshRSS API and PostgreSQL (`fetch42`, `freshrss`) on the NAS; backups go to `DROPIT_DIR`.

## Hardware topology
- **Intel NPU** (`/dev/accel/accel0`): embeddings, `BAAI/bge-base-en-v1.5` (768 dims, the default at every start and install), static shape `(1, 512)`, OpenVINO.
- **Intel Arc GPU** (`/dev/dri`): chat, llama.cpp Vulkan build (`scripts/install-llama.sh`, `/opt/k13/llama.cpp`; `--backend sycl` optional),
  default `Qwen/Qwen3-8B-GGUF:Q4_K_M`. Model ids are `<hf-repo>:<quant>`; GGUFs go to `LLAMA_MODELS_DIR` (`/var/lib/k13/gguf`).
- Per-model context caps: `CHAT_MODELS` in `openvino/llama_chat.py` (llama-server `--ctx-size`), reported as `llm_max_context`. The portal's
  Prompt Token Allowance slider (default 32K) is the only prompt-size setting; no `.env` knobs for it.
- **Intel CPU**: fallback. A chat model not fully offloaded to the GPU is rolled back unless `SWITCH_ALLOW_CPU=on`.

## Layout
`openvino/` AI server (embeddings + llama.cpp supervisor, `chat_probe.py`) - `web/` portal - `rss/` sync - `systemd/` unit templates (`@USER@`, `@REPO@`) -
`scripts/` installer, control, backup scripts - `docs/` guides. Config is a single `.env` parsed (never sourced) by `scripts/_lib.sh`;
the `scripts/run-*.sh` wrappers that systemd launches read it, so a service restart picks up edits.

## Rules for agents
1. **Chat = llama.cpp on the GPU, embeddings = OpenVINO on the NPU.** Keep one API on port 11434; do not add Ollama or containers.
2. **Embedding dimension must match the Qdrant collection** (768 for the default `bge-base-en-v1.5`, 384 for `bge-small-en-v1.5`).
3. **Never put secrets in git.** Credentials live only in `.env`. In `.env`: comments on their own line, no inline `# ...`; quote values with spaces.
4. systemd units are templates in `systemd/`; `scripts/install.sh --units-only` renders them. Services start via `scripts/run-*.sh`.
5. Qdrant URL/hosts: the portal reads `QDRANT_URL`, the sync reads `QDRANT_HOST`/`QDRANT_PORT` (derived in `run-rss-sync.sh`); the portal and sync reach the AI server at `127.0.0.1:OV_PORT`.
6. One persona: "Analytical Unbiased" (`SYSTEM_PROMPT` in `web/app.py`).
