# K13 AI Hub - Ubuntu Desktop Edition (llama.cpp chat + OpenVINO NPU embeddings, no containers)

A locally hosted RAG platform on Intel hardware, running as plain **systemd services** on Ubuntu Desktop (Ubuntu Server works too).
The AI work is split by device: **llama.cpp** runs the chat model (GGUF) on the Intel Arc GPU, **OpenVINO** runs the embeddings on the Intel NPU.

```
 browser ──► k13-web (Streamlit :8501) ──┬──► k13-openvino (AI server :11434) ──┬── OpenVINO: embeddings on the NPU
                                         │                                     └── llama-server (:8081, child): chat on the Arc GPU
                                         └──► k13-qdrant   (Qdrant :6333)             vector database

 k13-rss-sync.timer (every 5 min): FreshRSS (NAS) ──► PostgreSQL (NAS) ──► embeddings ──► Qdrant
```

| Piece | What it is | Port |
|---|---|---|
| `k13-openvino` | `openvino/server.py`: Ollama-style API. Chat via llama.cpp `llama-server` (Vulkan, GGUF, GPU) which it starts and supervises; `bge` embeddings via OpenVINO (NPU, CPU fallback) | 11434 (this server only by default) |
| `k13-qdrant` | native Qdrant binary installed by the installer | 6333 / 6334 |
| `k13-web` | Streamlit portal with tabs: **Intelligence RAG** (chat, search, filters, context token slider), **Model Switcher**, **Daily Brief**, **k13ctl Services** (status, logs, start/stop/restart) and **Config (.env)** | 8501 |
| `k13-rss-sync` | one-shot sync run by a timer every 5 minutes | - |

## Quick start

```bash
sudo mkdir -p /opt/fetch42 && sudo chown $USER:$USER /opt/fetch42
git clone https://github.com/ecradtke/ubuntu2 /opt/fetch42 && cd /opt/fetch42
./scripts/install.sh          # first run creates .env and stops: edit it, then run again
nano .env
./scripts/install.sh
./scripts/k13ctl.sh logs openvino     # first start downloads and compiles the models
./scripts/k13ctl.sh status
./scripts/install.sh --with-share --with-backups   # optional: network share + nightly backups (04:00 / 04:15)
./scripts/desktop-launcher.sh                       # optional: app menu icon that opens the portal
```

Full guide (prerequisites, GPU/NPU notes, models, troubleshooting): [docs/install_ubuntu.md](docs/install_ubuntu.md).

## Scripts (`scripts/`)

| Script | Purpose |
|---|---|
| `install.sh` | Idempotent installer: packages, folders, Python envs, llama.cpp, Qdrant, systemd units |
| `install-llama.sh` | Build (or upgrade) llama.cpp's `llama-server` for the Arc iGPU: Vulkan by default, `--backend sycl` for oneAPI |
| `chat-probe.sh` | Ask the active chat model for a planted fact at several prompt sizes (also `k13ctl.sh probe`) |
| `update.sh` | `git pull`, refresh packages and units, restart services |
| `k13ctl.sh` | `status`, `start/stop/restart <svc>`, `logs <svc>`, `test`, `probe` |
| `backup_k13.sh`, `backup_postgres.sh`, `install-cron.sh` | Project + Qdrant and PostgreSQL backups to `DROPIT_DIR`, scheduled by cron |
| `diagnose-gpu.sh` | Read-only report on why models run on the CPU instead of the Intel GPU / NPU (drivers, groups, OpenVINO devices, server errors) |
| `desktop-launcher.sh` | Adds a "K13 AI Hub" icon to the Ubuntu Desktop app grid that opens the portal |
| `setup-share.sh` | Creates the `dropit` folder and shares it over SMB (Samba) to your LAN |
| `uninstall.sh` | Remove the services (data kept) |
| `run-*.sh`, `_lib.sh` | What systemd actually launches; read settings from `.env` |

## Portal layout and Services page

- The portal's dark navy theme is pinned in `web/.streamlit/config.toml` and `web/k13_theme.py`, so it looks the same in every browser, whatever the browser's or OS's light/dark setting is.
- The tabs in the top bar switch between **Intelligence RAG** (`/`), **Model Switcher** (`/models`), **Daily Brief** (`/brief`), **k13ctl Services** (`/services`) and **Config (.env)** (`/config`). The pill on the right shows the devices the LLM and embeddings are running on.
- **Prompt Token Allowance** (RAG sidebar): the one and only setting for prompt size. It is the total token budget for the whole prompt sent to the model (system prompt for the persona + your question + the retrieved excerpts), default 32K, up to 128K, with 8K/16K/32K/64K/128K presets. There are no `.env` settings for it and the AI server does not cut prompts. Excerpts are sent whole (their full stored length, up to 3000 characters), most relevant first, until the allowance is full. The next excerpt is cut to the room left (if at least 600 characters fit) and the less relevant ones are left out. As a last resort a very long question has its middle shortened. The only other limit is the active model's context window: prompt + answer (`MAX_NEW_TOKENS`) must fit in it (about 30.6K for the 32K-context models such as Qwen3 8B). Large budgets make the first word slower and use more GPU memory. The per-answer "Query statistics" show the breakdown.
- **Per-model context caps** live in `CHAT_MODELS` in `openvino/llama_chat.py` (32K for Qwen3 8B, Gemma 4 E4B and Phi-4 Mini; 16K for models not listed). llama-server is started with that `--ctx-size` and a q8_0 KV cache, `/healthz` reports it as `llm_max_context`, and the portal fits the prompt to it. Because llama-server reserves the KV cache at load time, a size that does not fit fails the model switch (rolled back) instead of producing garbage. The OpenVINO-era limits (Phi 4K, Gemma 24.6K) were OpenVINO problems; check each model on your box with `./scripts/k13ctl.sh probe`.
- **Exact token counts** come from llama-server itself (`/apply-template` + `/tokenize` with the GGUF's own chat template and tokenizer), so the slider's numbers match what the model sees.
- **Daily Brief** runs `brief/brief.py` as a dry run and shows the saved briefs. It never posts to Facebook; use `./scripts/run-brief.sh --post` for that.
- **Config (.env)** is read-only and masks passwords, tokens and PINs.
- The Services page shows a card per K13 unit (state, uptime, memory, Qdrant/OpenVINO health) with start/stop/restart, a journal log panel with a live mode, and a smoke test (same checks as `k13ctl.sh test`).
- The buttons only work for the K13 units: `install.sh` (also `--units-only` and `update.sh`) installs `/etc/sudoers.d/k13-services`, which allows exactly `systemctl --no-block {start|stop|restart} <k13 unit>` and nothing else, and adds your user to `systemd-journal` so the page can read logs. The portal can restart itself but not stop itself.
- Anyone who can open the portal can use the buttons. If the portal is reachable from your LAN, set `SERVICE_CONTROLS_PIN` in `.env`, or `SERVICE_CONTROLS=off` to show status and logs only.

## Notes
- Settings live only in `.env` (gitignored, chmod 600). Quote values with spaces. Re-run `install.sh --units-only` after changing the project path or user.
- A chat model that llama.cpp cannot put entirely on the GPU is rolled back (set `SWITCH_ALLOW_CPU=on` to allow it). 8B Q4_K_M models (~5 GB) plus a 32K q8_0 KV cache fit in the 16 GB of shared memory.
- Developer rules for AI assistants: [AGENTS.md](AGENTS.md).
