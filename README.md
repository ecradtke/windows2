# K13 AI Hub - Windows Edition (llama.cpp chat + OpenVINO NPU embeddings, no containers)

A locally hosted RAG platform for your news feeds on Intel hardware, running as plain **background processes on Windows 11 / 10**
(no Docker, no WSL). It is the Windows port of [ubuntu2](https://github.com/ecradtke/ubuntu2): the Python code is the same, systemd is
replaced by a small Python service manager (`scripts/k13ctl.py`) plus Windows Task Scheduler.
The AI work is split by device: **llama.cpp** runs the chat model (GGUF) on the Intel Arc GPU, **OpenVINO** runs the embeddings on the Intel NPU.

```
 browser ──► web (Streamlit :8501) ──┬──► openvino (AI server :11434) ──┬── OpenVINO: embeddings on the NPU
                                     │                                 └── llama-server.exe (:8081, child): chat on the Arc GPU
                                     └──► qdrant   (qdrant.exe :6333)        vector database

 Task Scheduler "K13 RSS Sync" (every 5 min): FreshRSS (NAS) ──► PostgreSQL (NAS) ──► embeddings ──► Qdrant
```

| Piece | What it is | Port |
|---|---|---|
| `openvino` | `openvino/server.py`: Ollama-style API. Chat via llama.cpp `llama-server.exe` (Vulkan, GGUF, GPU) which it starts and supervises; `bge` embeddings via OpenVINO (NPU, CPU fallback) | 11434 (this PC only by default) |
| `qdrant` | native `qdrant.exe` downloaded by the installer | 6333 / 6334 |
| `web` | Streamlit portal with tabs: **Intelligence RAG** (chat, search, filters, context token slider), **Model Switcher**, **Daily Brief**, **k13ctl Services** (status, logs, start/stop/restart) and **Config (.env)** | 8501 |
| `rss` | one-shot sync run by the **K13 RSS Sync** scheduled task every 5 minutes | - |

## Quick start

Prerequisites: latest Intel Arc graphics + NPU drivers, `winget install Python.Python.3.12`, `winget install Git.Git`.

```powershell
git clone https://github.com/ecradtke/windows2 C:\fetch42
cd C:\fetch42
scripts\install.cmd            # first run creates .env and stops: edit it, then run again
notepad .env
scripts\install.cmd
scripts\k13ctl logs openvino   # first start downloads and compiles the models
scripts\k13ctl status
scripts\install.cmd -WithShare -WithBackups -WithLauncher -OpenFirewall   # optional extras
```

Full guide (prerequisites, GPU/NPU notes, models, troubleshooting): [docs/install_windows.md](docs/install_windows.md).

## Scripts (`scripts\`)

Each `.ps1` has a `.cmd` twin that runs it without changing PowerShell's execution policy.

| Script | Purpose |
|---|---|
| `install.cmd` / `install.ps1` | Idempotent installer: Python envs, Qdrant, llama.cpp, Task Scheduler tasks, start services |
| `install-llama.cmd` | Download (or upgrade) the official llama.cpp Windows build: Vulkan by default, `-Backend sycl` for oneAPI |
| `k13ctl.cmd` / `k13ctl.py` | `status`, `start/stop/restart <svc>`, `logs <svc>`, `sync`, `timer on/off`, `test`, `mem`, `probe`, `brief`, `reports`, `backup` |
| `start-llama.cmd` / `start-llama.ps1` | Stop all services (`k13ctl stop all`), free port 8080 and run llama-server with `Qwen/Qwen3-8B-GGUF:Q4_K_M` (alias `local-llm`, 16k context) for OpenClaw at `http://<this PC's LAN IP>:8080/v1`. Listens on `0.0.0.0` and opens TCP 8080 on Private networks (run elevated once); `-BindHost 127.0.0.1` keeps it local |
| `k13win.py` | The service layer: builds each service's command and environment from `.env`, supervises it, keeps logs in `logs\` |
| `update.cmd` | `git pull`, refresh packages and tasks, restart services |
| `backup_k13.py`, `backup_postgres.py`, `install-backups.cmd` | Project + Qdrant and PostgreSQL backups to `DROPIT_DIR`, scheduled nightly |
| `install-reports.cmd` | Schedules the nightly batch reports (`reports\reports.json`) at 00:00: local files + Firestore |
| `diagnose-gpu.cmd` | Read-only report on why models run on the CPU instead of the Intel GPU / NPU (drivers, devices, server errors) |
| `desktop-launcher.cmd` | Adds a "K13 AI Hub" Start menu + desktop shortcut that opens the portal |
| `setup-share.cmd` | Shares the `dropit` backup folder over SMB to your LAN |
| `uninstall.cmd` | Stop the services and remove the scheduled tasks (data kept) |
| `_lib.ps1` | Shared helpers for the PowerShell scripts (`.env` parsing, paths, downloads, task registration) |

## Portal layout and Services page

- The portal's dark navy theme is pinned in `web/.streamlit/config.toml` and `web/k13_theme.py`.
- The tabs in the top bar switch between **Intelligence RAG** (`/`), **Model Switcher** (`/models`), **Daily Brief** (`/brief`), **k13ctl Services** (`/services`) and **Config (.env)** (`/config`).
- **Prompt Token Allowance** (RAG sidebar): the one and only setting for prompt size: the total token budget for the whole prompt (system prompt + question + retrieved excerpts), default 32K, up to 128K. Excerpts are sent whole, most relevant first, until the allowance is full. The active model's context window (prompt + `MAX_NEW_TOKENS`) is the only other limit.
- **Model Switcher > Downloaded Models on This Computer** lists every model on disk (GGUF folder, `EXTRA_MODEL_DIRS`, Hugging Face and llama.cpp caches, OpenVINO IR folder), custom ones included, with size, type, quantization and which is active, and switches to any runnable one.
- **Per-model context caps** live in `CHAT_MODELS` in `openvino/llama_chat.py`. llama-server is started with that `--ctx-size` and a q8_0 KV cache; a size that does not fit fails the model switch (rolled back) instead of producing garbage. Check each model on your PC with `scripts\k13ctl probe`.
- **Daily Brief** runs `brief/brief.py` as a dry run and shows the saved briefs. It never posts to Facebook; use `scripts\k13ctl brief --post` for that.
- **Config (.env)** is read-only and masks passwords, tokens and PINs.
- The **Services** page shows a card per K13 service (state, uptime, memory, Qdrant/OpenVINO health) with start/stop/restart, the service logs with a live mode, and a smoke test (same checks as `k13ctl test`). Everything runs as your user, so no admin rule is needed; the portal can only control the services it lists, and it can restart itself but not stop itself.
- Anyone who can open the portal can use the buttons. If the portal is reachable from your LAN, set `SERVICE_CONTROLS_PIN` in `.env`, or `SERVICE_CONTROLS=off` to show status and logs only.

## Notes
- Settings live only in `.env` (gitignored; the installer makes it readable only by you). Quote values with spaces.
- Services start when you log on (Task Scheduler **K13 AI Hub**) and run hidden in the background; `scripts\k13ctl stop all` stops them.
- A chat model that llama.cpp cannot put entirely on the GPU is rolled back (set `SWITCH_ALLOW_CPU=on` to allow it). 8B Q4_K_M models (~5 GB) plus a 32K q8_0 KV cache fit in 16 GB of shared memory.
- Developer rules for AI assistants: [AGENTS.md](AGENTS.md).
