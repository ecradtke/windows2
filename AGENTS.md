# System Architecture & Platform Guidelines: K13 AI Hub on Windows (llama.cpp chat + OpenVINO NPU embeddings)

## Platform directive
This deployment runs **natively on Windows 11 / 10** as background processes supervised by `scripts/k13win.py` and scheduled by **Windows Task
Scheduler**. There are **no containers and no WSL**: never suggest Docker, Compose, WSL or `host.docker.internal`. Inference is split by device:
**llama.cpp (`llama-server.exe`, GGUF) runs the chat model on the Intel Arc GPU**, and **OpenVINO runs the embedding model on the Intel NPU**.
No Ollama. Use Python for logic, PowerShell (5.1-compatible) or `.cmd` only for installer glue, and Windows paths (`pathlib`, `%LOCALAPPDATA%`).
This is the Windows port of `ecradtke/ubuntu2`; keep the Python under `openvino/`, `web/`, `rss/`, `brief/` portable between the two.

## Services (run as the logged-on user, hidden; `scripts\k13ctl` controls them)
| Service | Role | Default address |
|---|---|---|
| `openvino` | `openvino/server.py` (FastAPI), the one AI API: embeddings (`bge`) with OpenVINO on the NPU (CPU fallback), and chat forwarded to a `llama-server.exe` child process (`openvino/llama_chat.py`, internal `127.0.0.1:LLAMA_PORT`, default 8081). Ollama endpoints (`/api/chat`, `/api/generate`, `/api/embeddings`, `/api/embed`, `/api/count_tokens`, `/api/tags`, switch endpoints, `/healthz`) and OpenAI `/v1/embeddings` | `127.0.0.1:11434` |
| `qdrant` | native `qdrant.exe` in `K13_HOME\qdrant`, data in `K13_DATA_DIR\qdrant` | `:6333` |
| `web` | Streamlit portal `web/app.py` | `:8501` |
| `rss` | `rss/sync_freshrss.py`, run every 5 minutes by the **K13 RSS Sync** task (FreshRSS -> Postgres -> Qdrant) | - |

Task Scheduler tasks: **K13 AI Hub** (at logon: `k13ctl start all`), **K13 RSS Sync** (every 5 min: `k13ctl sync`), optional **K13 Backup** /
**K13 Postgres Backup**. Each service runs under a `k13ctl.py _supervise <svc>` process that restarts it on failure and appends its output to
`logs\<svc>.log`; state (pids, restarts, last exit) is in `K13_DATA_DIR\run\<svc>.json`.
External: FreshRSS API and PostgreSQL (`fetch42`, `freshrss`) on the NAS; backups go to `DROPIT_DIR`.

## Hardware topology
- **Intel NPU** ("Intel AI Boost", Intel NPU driver): embeddings, `BAAI/bge-base-en-v1.5` (768 dims, the default at every start and install), static shape `(1, 512)`, OpenVINO.
- **Intel Arc GPU** (Intel graphics driver, Vulkan): chat, official llama.cpp Windows Vulkan build (`scripts\install-llama.ps1`, `K13_HOME\llama.cpp`; `-Backend sycl` optional),
  default `Qwen/Qwen3-8B-GGUF:Q4_K_M`. Model ids are `<hf-repo>:<quant>`; GGUFs go to `LLAMA_MODELS_DIR` (`K13_DATA_DIR\gguf`).
- Per-model context caps: `CHAT_MODELS` in `openvino/llama_chat.py` (llama-server `--ctx-size`), reported as `llm_max_context`. The portal's
  Prompt Token Allowance slider (default 32K) is the only prompt-size setting; no `.env` knobs for it.
- **Intel CPU**: fallback. A chat model not fully offloaded to the GPU is rolled back unless `SWITCH_ALLOW_CPU=on`.
- Default folders: `K13_HOME` = `%LOCALAPPDATA%\K13`, `K13_DATA_DIR` = `K13_HOME\data` (both overridable in `.env`).

## Layout
`openvino/` AI server (embeddings + llama.cpp supervisor, `chat_probe.py`, `mem_report.py`) - `web/` portal (`k13_services.py` drives the Services page through
`scripts/k13win.py`) - `rss/` sync - `brief/` daily brief - `reports/` nightly batch reports (`reports.json` list, `run_reports.py`, task **K13 Reports** at 00:00, local files + Firestore `eve42`) - `scripts/` installer (`install.ps1`), service layer (`k13win.py`, `k13ctl.py`), backups (Python),
helpers (`_lib.ps1`) - `docs/` guides. Config is a single `.env` parsed (never executed) by `scripts/k13win.py` and `scripts/_lib.ps1`; every
service start re-reads it, so a restart picks up edits.

## Rules for agents
1. **Chat = llama.cpp on the GPU, embeddings = OpenVINO on the NPU.** Keep one API on port 11434; do not add Ollama, containers or WSL.
2. **Embedding dimension must match the Qdrant collection** (768 for the default `bge-base-en-v1.5`, 384 for `bge-small-en-v1.5`).
3. **Never put secrets in git.** Credentials live only in `.env`. In `.env`: comments on their own line, no inline `# ...`; quote values with spaces.
4. Service commands and environments live in `build()` in `scripts/k13win.py` (the Windows `run-*.sh`). Scheduled tasks are registered by `scripts/install.ps1` (`-TasksOnly`).
5. Qdrant URL/hosts: the portal reads `QDRANT_URL`, the sync reads `QDRANT_HOST`/`QDRANT_PORT` (set in `build()`); the portal and sync reach the AI server at `127.0.0.1:OV_PORT`.
6. One persona: "Analytical Unbiased" (`SYSTEM_PROMPT` in `web/app.py`).
7. Windows specifics: no `/proc`, `os.fork`, signals or `malloc_trim`; use `psutil`, `subprocess` with `CREATE_NO_WINDOW` for hidden children, and `pathlib`. PowerShell scripts must run in Windows PowerShell 5.1.
