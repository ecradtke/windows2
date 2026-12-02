# K13 AI Stack - Install Guide (Ubuntu Desktop, native OpenVINO)

You already have **OpenVINO** installed on this machine. This guide wires everything else around it. There are no containers and no llama.cpp:
one OpenVINO server runs the chat LLM on the GPU and the embeddings on the NPU.

## 0. Check what you have
```bash
ls -l /dev/accel /dev/dri                                  # NPU (accel0) and GPU (renderD128)
python3 -c "import openvino as ov; print(ov.Core().available_devices)"      # expect ['CPU','GPU','NPU']
python3 -c "import openvino_genai; print('genai ok')"                       # needed for the LLM
```
- If OpenVINO lives in a venv, note that Python's path (for example `/home/e/ov/bin/python`): it goes in `.env` as `OPENVINO_PYTHON`.
  That Python also needs `openvino-genai`, `fastapi`, `uvicorn`, `transformers`, `optimum-intel`, `torch`, `huggingface-hub` (the installer tells you what is missing).
- If OpenVINO came from an archive that needs `source .../setupvars.sh`, put that script's path in `OPENVINO_SETUPVARS`.
- Your user must be in the `render` and `video` groups (the installer adds them; the services get them automatically).

## 1. Get the project
```bash
sudo mkdir -p /opt/fetch42 && sudo chown $USER:$USER /opt/fetch42
git clone https://github.com/ecradtke/ubuntu2 /opt/fetch42
cd /opt/fetch42
```
A private repo asks for a username and a **personal access token** (fine-grained, `Contents: Read-only`) as the password.

## 2. Configure and install
```bash
./scripts/install.sh        # first run creates .env and stops
nano .env
./scripts/install.sh        # second run installs everything
```
Set at least:

| Setting | Meaning |
|---|---|
| `OPENVINO_PYTHON` / `OPENVINO_SETUPVARS` | only if OpenVINO is not in this project's own venv (blank = the installer creates `.venv-openvino`) |
| `DEFAULT_MODEL` | OpenVINO LLM repo on Hugging Face (default `OpenVINO/gemma-4-E4B-it-int4-ov`, Gemma 4 E4B int4; needs OpenVINO 2026.4 or newer) |
| `EMBED_MODEL` | `BAAI/bge-base-en-v1.5` (768 dims) is the default and `install.sh` resets it on every run (`--keep-embed-model` to opt out). If the dimension changes, the RSS sync recreates the Qdrant collection and re-embeds everything from Postgres automatically |
| `FRESHRSS_*`, `PG_*` | your NAS FreshRSS and PostgreSQL logins |
| `HF_TOKEN` | Hugging Face token (model downloads) |
| `DROPIT_DIR` | backup folder (default `/srv/dropit`) |

What the installer does: installs OS packages, creates `/var/lib/k13/{openvino,qdrant}` and `/opt/k13/qdrant`, builds `.venv` (portal + RSS sync) and,
if needed, `.venv-openvino`, downloads the latest native **Qdrant** and its dashboard, installs the systemd units and starts everything.
It is safe to run again at any time.

**Python version note (Ubuntu 26.04):** the stock Python may be newer than what the OpenVINO/torch wheels support. If pip prints "no matching
distribution", set `OPENVINO_PYTHON` to the interpreter where OpenVINO already works and run
`$OPENVINO_PYTHON -m pip install -r openvino/requirements.txt` for whatever is missing.

## 3. First start and models
The first start of `k13-openvino` downloads the LLM (about 6.5 GB for Gemma 4 E4B) and exports and compiles the embedding model for the NPU. It can take
10 to 20 minutes:
```bash
./scripts/k13ctl.sh logs openvino        # Ctrl+C to leave; the service keeps running
./scripts/k13ctl.sh status               # LLM and embeddings should show GPU and NPU
./scripts/k13ctl.sh test                 # one embedding + one chat reply
```
- **Portal:** `http://localhost:8501` on this computer (`http://<this-computer-ip>:8501` from others on your LAN) - **Qdrant dashboard:** `http://localhost:6333/dashboard`
- **Switch the LLM** on the portal's **Model Switcher** tab (it downloads the model if needed). If a model does not fit on the GPU the switch is rolled back and the previous
  model stays loaded. On this hardware the GPU runtime caps at about **6.8 GB**, so Qwen3-8B int4 is the largest that fits. Smaller models: Phi-4 Mini, Llama 3.2 3B, Qwen3 4B.
- **Check the GPU's limit yourself:**
  ```bash
  python3 -c "import openvino as ov; print(round(ov.Core().get_property('GPU','GPU_DEVICE_TOTAL_MEM_SIZE')/1024**3,1),'GB')"
  ```
- The RSS sync first runs 2 minutes after boot, then every 5 minutes: `./scripts/k13ctl.sh logs rss`.

## 4. Backups and the network share
`install.sh` installs the backup scripts but does **not** schedule them or create a share unless you ask. One command does both:
```bash
./scripts/install.sh --with-share --with-backups
```
Or step by step:
```bash
./scripts/setup-share.sh                   # creates /srv/dropit and shares it over SMB (asks for a share password once)
./scripts/backup_k13.sh --keep 14          # test: project + Qdrant snapshot -> DROPIT_DIR
./scripts/backup_postgres.sh --keep 14     # test: fetch42 + freshrss databases
./scripts/install-cron.sh                  # daily 04:00 and 04:15; --time / --keep / --remove
```
- **The share:** only your user can sign in, only from your own LAN (auto-detected; override with `--subnet 192.168.4.0/24`), SMB2+ only, no guests.
  Open `\\<server-ip>\dropit` on Windows or `smb://<server-ip>/dropit` on a Mac. The password is separate from your Linux login: `sudo smbpasswd e` changes it.
  Remove the share any time with `./scripts/setup-share.sh --remove` (files are kept).
- **If `/srv/dropit` is a mounted NAS share** the script stops: unmount it and remove its `/etc/fstab` line first.
- **Backups live on this computer's disk**, so also copy them elsewhere now and then.
- Downloaded models and the vector data folder are not in the project backup (models re-download; Qdrant is covered by its snapshot).

## 4b. Ubuntu Desktop notes
- **Sleep stops everything.** By default Ubuntu Desktop suspends after a while on battery or when idle, and the services (and the 5-minute RSS sync) pause with it.
  If this computer should act like an always-on server, turn off automatic suspend in **Settings > Power**, or block sleep entirely:
  ```bash
  sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target     # undo with: sudo systemctl unmask ...
  ```
- **App menu icon:** `./scripts/desktop-launcher.sh` (or `./scripts/install.sh --with-launcher`) adds a "K13 AI Hub" entry to the app grid that opens
  `http://localhost:8501` in your browser. Remove it with `./scripts/desktop-launcher.sh --remove`.
- **Who can reach the portal:** `WEB_HOST=0.0.0.0` (the default) lets other devices on your LAN open it. Set `WEB_HOST=127.0.0.1` in `.env` to keep it on this computer only,
  then `./scripts/k13ctl.sh restart web`.
- The services start at boot, before anyone logs in, exactly as on a server. You do not need to stay logged in for them to keep running.

## 5. Everyday commands
| Task | Command |
|---|---|
| Status / test | `./scripts/k13ctl.sh status` / `test` |
| Restart one service | `./scripts/k13ctl.sh restart openvino` (`qdrant`, `openvino`, `web`, `rss`, `all`) |
| Logs | `./scripts/k13ctl.sh logs openvino` (or `journalctl -fu k13-openvino`) |
| After editing `.env` | `./scripts/k13ctl.sh restart all` |
| Update code | `./scripts/update.sh` |
| Upgrade Qdrant | `./scripts/install.sh --upgrade-qdrant` |
| Remove services (data kept) | `./scripts/uninstall.sh` |

## 6. Troubleshooting
- **Gemma 4 fails to load (unsupported architecture / unknown model type):** it needs OpenVINO 2026.4+. Upgrade with `$OPENVINO_PYTHON -m pip install -U -r openvino/requirements.txt`, or set `DEFAULT_MODEL=OpenVINO/gemma-3-4b-it-int4-ov` in `.env`.
- **`k13-openvino` keeps restarting:** read `./scripts/k13ctl.sh logs openvino`. Missing Python packages -> `$OPENVINO_PYTHON -m pip install -r openvino/requirements.txt`.
- **LLM on CPU instead of GPU / NPU embeddings on CPU:** run `./scripts/diagnose-gpu.sh` first: it shows the drivers, groups, what OpenVINO can see and the exact GPU/NPU compile error (`llm_fallback_reason` / `embed_fallback_reason`). Otherwise check `ls -l /dev/dri /dev/accel` (group `render`), that the Intel GPU/NPU drivers are installed, and the compile error in the logs.
- **"Switch failed ... did not fit on the Intel GPU":** the model is too big for the ~6.8 GB GPU budget; the previous model was restored. Choose a smaller one.
- **Answer stops with "peer closed connection" and the OpenVINO service restarts:** the prompt was too long for GPU memory.
  Lower the Prompt Token Allowance slider in the portal and ask again.
- **Phi-4 Mini / Phi-3.5 Mini answers are garbage (`0-0-10-0w-...`, `and and and`):** their long-context mode does not work on
  OpenVINO, so they are limited to 4,096 tokens. `curl -s localhost:11434/healthz` should show `"llm_max_context": 4096`
  with Phi loaded. `./scripts/llm-probe.sh` tests any model at short and long prompt sizes.
- **Portal says inference server unreachable:** the OpenVINO service may still be loading models; check `k13ctl.sh status`.
- **RSS sync fails to connect to PostgreSQL:** wrong `PG_HOST`/`PG_PORT` in `.env`, or the NAS firewall. Test: `nc -zv $PG_HOST $PG_PORT`.
- **`.env` edits ignored:** services read `.env` at start: `./scripts/k13ctl.sh restart all`.
- **Time wrong / apt "not valid yet":** `sudo timedatectl set-ntp true`.
- **`apt update` fails on a third-party repo:** disable that source in `/etc/apt/sources.list.d/`; the installer continues anyway.
- **Memory keeps growing after using the portal:** the bottom of the Intelligence RAG sidebar shows how much the portal and the OpenVINO server use.
  *Clear Chat History* drops this tab's answers and excerpts; *Reload models* (Model Switcher tab) drops the LLM's KV cache (it grows with long RAG prompts).
  Measure from a terminal (run it before and after using the portal):
  ```bash
  ps -eo rss,args | awk '/streamlit run|openvino\/server.py/ && !/awk/ {printf "%7.0f MB  %s\n", $1/1024, ($0 ~ /streamlit/ ? "portal" : "openvino-server")}'
  ```
