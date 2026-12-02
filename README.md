# K13 AI Hub - Ubuntu Desktop Edition (native OpenVINO, no containers)

A locally hosted RAG platform on Intel hardware, running as plain **systemd services** on Ubuntu Desktop (Ubuntu Server works too).
**OpenVINO does all the AI work**: the chat LLM runs on the Intel GPU and the embeddings on the Intel NPU.

```
 browser ──► k13-web (Streamlit :8501) ──┬──► k13-openvino (OpenVINO server :11434)   LLM on GPU + embeddings on NPU
                                         └──► k13-qdrant   (Qdrant :6333)             vector database

 k13-rss-sync.timer (every 5 min): FreshRSS (NAS) ──► PostgreSQL (NAS) ──► embeddings ──► Qdrant
```

| Piece | What it is | Port |
|---|---|---|
| `k13-openvino` | `openvino/server.py`: Ollama- and OpenAI-compatible API, LLM via `openvino_genai` (GPU), `bge` embeddings (NPU, CPU fallback) | 11434 (this server only by default) |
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
| `install.sh` | Idempotent installer: packages, folders, Python envs, Qdrant, systemd units |
| `update.sh` | `git pull`, refresh packages and units, restart services |
| `k13ctl.sh` | `status`, `start/stop/restart <svc>`, `logs <svc>`, `test` |
| `backup_k13.sh`, `backup_postgres.sh`, `install-cron.sh` | Project + Qdrant and PostgreSQL backups to `DROPIT_DIR`, scheduled by cron |
| `diagnose-gpu.sh` | Read-only report on why models run on the CPU instead of the Intel GPU / NPU (drivers, groups, OpenVINO devices, server errors) |
| `desktop-launcher.sh` | Adds a "K13 AI Hub" icon to the Ubuntu Desktop app grid that opens the portal |
| `setup-share.sh` | Creates the `dropit` folder and shares it over SMB (Samba) to your LAN |
| `uninstall.sh` | Remove the services (data kept) |
| `run-*.sh`, `_lib.sh` | What systemd actually launches; read settings from `.env` |

## Portal layout and Services page

- The portal's dark navy theme is pinned in `web/.streamlit/config.toml` and `web/k13_theme.py`, so it looks the same in every browser, whatever the browser's or OS's light/dark setting is.
- The tabs in the top bar switch between **Intelligence RAG** (`/`), **Model Switcher** (`/models`), **Daily Brief** (`/brief`), **k13ctl Services** (`/services`) and **Config (.env)** (`/config`). The pill on the right shows the devices the LLM and embeddings are running on.
- **Prompt Token Allowance** (RAG sidebar): the one and only setting for prompt size. It is the total token budget for the whole prompt sent to the model (system prompt for the persona + your question + the retrieved excerpts), default 32K, up to 128K, with 8K/16K/32K/64K/128K presets. There are no `.env` settings for it and the OpenVINO server does not cut prompts. Excerpts are sent whole (their full stored length, up to 3000 characters), most relevant first, until the allowance is full. The next excerpt is cut to the room left (if at least 600 characters fit) and the less relevant ones are left out. As a last resort a very long question has its middle shortened. The only other limit is the active model's context window: prompt + answer (`MAX_NEW_TOKENS`) must fit in it (for example about 29.7K for 32k-context models such as Qwen3 8B). Large budgets make the first word slower and use more GPU memory. The per-answer "Query statistics" show the breakdown.
- **Phi models (Phi-4 Mini, Phi-3.5 Mini)** are limited to 4,096 tokens (prompt + answer). Their 128k long-context mode (LongRoPE) gives garbage on OpenVINO past 4096 tokens, on GPU and CPU (tested with `./scripts/llm-probe.sh`). `/healthz` reports `llm_max_context: 4096`, the portal fits the prompt to it, and the server caps the answer so it never crosses it. Use Qwen or Gemma for large RAG prompts.
- **Gemma 4 E4B** is limited to 24,576 tokens (prompt + answer, ~21K of prompt): it answered correctly at 24.6K on the K13, and at 32K it ran out of memory (garbage answers). The limit is `MEASURED_MAX_CONTEXT` in `openvino/server.py`.
- **`./scripts/llm-probe.sh [model-folder] ["setting" ...]`** stops the server and asks a model a short, a ~3.3K and a ~6.3K-token question under several GPU/CPU settings, to see which give sane answers.
- **Daily Brief** runs `brief/brief.py` as a dry run and shows the saved briefs. It never posts to Facebook; use `./scripts/run-brief.sh --post` for that.
- **Config (.env)** is read-only and masks passwords, tokens and PINs.
- The Services page shows a card per K13 unit (state, uptime, memory, Qdrant/OpenVINO health) with start/stop/restart, a journal log panel with a live mode, and a smoke test (same checks as `k13ctl.sh test`).
- The buttons only work for the K13 units: `install.sh` (also `--units-only` and `update.sh`) installs `/etc/sudoers.d/k13-services`, which allows exactly `systemctl --no-block {start|stop|restart} <k13 unit>` and nothing else, and adds your user to `systemd-journal` so the page can read logs. The portal can restart itself but not stop itself.
- Anyone who can open the portal can use the buttons. If the portal is reachable from your LAN, set `SERVICE_CONTROLS_PIN` in `.env`, or `SERVICE_CONTROLS=off` to show status and logs only.

## Notes
- Settings live only in `.env` (gitignored, chmod 600). Quote values with spaces. Re-run `install.sh --units-only` after changing the project path or user.
- The GPU runtime on Lunar Lake reports about 6.8 GB usable, so **Qwen3-8B int4 is the largest LLM that fits** on the GPU. A switch to a model that only fits on the CPU is rolled back (set `SWITCH_ALLOW_CPU=on` to allow it).
- Developer rules for AI assistants: [AGENTS.md](AGENTS.md).
