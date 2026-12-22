# K13 AI Stack - Install Guide (Windows 11 / 10: llama.cpp chat + OpenVINO NPU embeddings)

No containers, no WSL. The work is split by device:
- **Chat:** llama.cpp's `llama-server.exe` (official Vulkan build, GGUF models) on the Intel Arc GPU. `scripts\install-llama.cmd` downloads it.
- **Embeddings:** OpenVINO (`bge-base-en-v1.5`) on the Intel NPU ("Intel AI Boost").

Both sit behind one API on port 11434 (the **openvino** service, `openvino/server.py`), which starts and supervises `llama-server` on
127.0.0.1:8081. The portal, the RSS sync and the brief script only talk to port 11434.

## How it runs on Windows (instead of systemd)
| Ubuntu | Windows |
|---|---|
| systemd units `k13-*.service` | background processes started by `scripts\k13ctl` (each with a small supervisor that restarts it if it crashes) |
| `systemctl start/stop/restart` | `scripts\k13ctl start/stop/restart <svc>` |
| `journalctl -u k13-openvino` | `scripts\k13ctl logs openvino` (files in `logs\`) |
| boot start (`WantedBy=multi-user.target`) | Task Scheduler task **K13 AI Hub**, at logon: `k13ctl start all` |
| `k13-rss-sync.timer` (every 5 min) | Task Scheduler task **K13 RSS Sync**, every 5 min: `k13ctl sync` |
| cron backups | Task Scheduler tasks **K13 Backup** / **K13 Postgres Backup** (`scripts\install-backups.cmd`) |
| `/var/lib/k13`, `/opt/k13` | `%LOCALAPPDATA%\K13\data`, `%LOCALAPPDATA%\K13` (`K13_DATA_DIR`, `K13_HOME` in `.env`) |
| `sudoers` rule for the portal's buttons | not needed: everything runs as your own user |
| Samba share | `scripts\setup-share.cmd` (a normal Windows share) |
| `.desktop` launcher | `scripts\desktop-launcher.cmd` (Start menu + desktop shortcut) |

Everything runs as **you**, hidden (no console windows), and starts when you **log on**. Nothing needs admin rights except the optional
network share and firewall rules.

## 0. Prerequisites
1. **Intel drivers:** the latest Intel Arc graphics driver (includes Vulkan) and the Intel NPU driver, from
   <https://www.intel.com/content/www/us/en/download-center/home.html> (or Windows Update). Reboot afterwards.
   In Device Manager you should see the GPU under *Display adapters* and **Intel(R) AI Boost** under *Neural processors*.
2. **Python 3.12** (3.11 and 3.13 work too; OpenVINO has no wheels for 3.14 yet):
   ```powershell
   winget install Python.Python.3.12
   ```
3. **Git:** `winget install Git.Git`
4. Optional, for the PostgreSQL backup only: the PostgreSQL client tools (`winget install PostgreSQL.PostgreSQL.17`, or set `PG_DUMP` in `.env`).

Open a **new** terminal after installing so `py` and `git` are on the PATH.

## 1. Get the project
```powershell
git clone https://github.com/ecradtke/windows2 C:\fetch42
cd C:\fetch42
```
A private repo asks you to sign in to GitHub (Git Credential Manager opens a browser window).
Any folder works (spaces in the path are fine); `C:\fetch42` keeps commands short.

## 2. Configure and install
```powershell
scripts\install.cmd        # first run creates .env and stops
notepad .env
scripts\install.cmd        # second run installs everything
```
(`install.cmd` runs `install.ps1` with `-ExecutionPolicy Bypass`, so you do not have to change PowerShell's execution policy.)

Set at least:

| Setting | Meaning |
|---|---|
| `FRESHRSS_*`, `PG_*` | your NAS FreshRSS and PostgreSQL logins |
| `HF_TOKEN` | Hugging Face token (model downloads) |
| `CHAT_MODEL` | GGUF chat model as `<hf-repo>:<quant>` (default `Qwen/Qwen3-8B-GGUF:Q4_K_M`). Others on the Model Switcher tab |
| `EMBED_MODEL` | `BAAI/bge-base-en-v1.5` (768 dims) is the default and the installer resets it on every run (`-KeepEmbedModel` to opt out) |
| `DROPIT_DIR` | backup folder (default `C:\dropit`; a NAS path like `\\192.168.4.22\dropit` works too) |
| `K13_HOME`, `K13_DATA_DIR` | where programs and data go (blank = `%LOCALAPPDATA%\K13` and `%LOCALAPPDATA%\K13\data`) |
| `OPENVINO_PYTHON` / `OPENVINO_SETUPVARS` | only if OpenVINO is not in this project's own venv (blank = the installer creates `.venv-openvino`) |

What the installer does: finds Python, creates `.venv` (portal, RSS sync, k13ctl) and `.venv-openvino` (OpenVINO, PyTorch CPU, transformers:
a few GB), downloads the latest **Qdrant** for Windows and its dashboard into `%LOCALAPPDATA%\K13\qdrant`, downloads **llama.cpp** (Vulkan build)
into `%LOCALAPPDATA%\K13\llama.cpp`, registers the Task Scheduler tasks and starts everything. Run it again any time.

Installer options: `-TasksOnly`, `-UpgradeQdrant`, `-SkipQdrant`, `-SkipLlama`, `-KeepEmbedModel`, `-WithShare`, `-WithBackups`, `-WithLauncher`,
`-OpenFirewall`, `-Python <path>`. Example: `scripts\install.cmd -WithBackups -WithLauncher -OpenFirewall`.

**llama.cpp on its own:** `scripts\install-llama.cmd` installs the newest release; `-Ref b6500` picks a release, `-Backend sycl` uses Intel's
oneAPI build instead of Vulkan, `-Backend cpu` the plain CPU build. Run it again any time to upgrade.

## 3. First start and models
The first start of the AI server exports and compiles the embedding model for the NPU and downloads the chat model (about 5 GB for Qwen3 8B
Q4_K_M) into `%LOCALAPPDATA%\K13\data\gguf`. It can take 10 to 20 minutes:
```powershell
scripts\k13ctl logs openvino        # Ctrl+C to leave; the service keeps running
scripts\k13ctl status               # chat: llama.cpp Vulkan on GPU, embeddings on NPU
scripts\k13ctl test                 # one embedding + one chat reply (with tokens/s)
scripts\k13ctl probe                # chat answers at 2K-30K token prompts (checks the model's context cap)
```
- **Portal:** `http://localhost:8501` - **Qdrant dashboard:** `http://localhost:6333/dashboard`
- **Switch the chat model** on the portal's **Model Switcher** tab (it downloads the GGUF if needed). A model that does not fit in memory fails at
  load time and the previous model is restored. Per-model context caps live in `CHAT_MODELS` in `openvino/llama_chat.py`.
- **Downloaded models** (Model Switcher tab, `GET /api/local-models`): lists every model on disk with type, size, quantization, context
  and path: the GGUF folder (`LLAMA_MODELS_DIR`), your own folders in `EXTRA_MODEL_DIRS` (`;`-separated), the Hugging Face cache, the
  llama.cpp cache and the OpenVINO IR folder. Drop a `.gguf` into `%LOCALAPPDATA%\K13\data\gguf`, press *Rescan folders*, and switch to it
  (unlisted models run with up to a 16K context).
- The RSS sync runs every 5 minutes: `scripts\k13ctl logs rss`.

## 4. Backups and the network share
```powershell
scripts\setup-share.cmd                                  # shares C:\dropit as \\<this PC>\dropit (admin prompt once)
.venv\Scripts\python.exe scripts\backup_k13.py --keep 14 # test: project + Qdrant snapshot -> DROPIT_DIR
.venv\Scripts\python.exe scripts\backup_postgres.py --keep 14   # test: fetch42 + freshrss databases
scripts\install-backups.cmd                              # daily 04:00 and 04:15; -Time 03:30 / -Keep 30 / -Remove
```
Or all at once: `scripts\install.cmd -WithShare -WithBackups`.
- **The share:** only your account can connect, only from your LAN (auto-detected; override with `-Subnet 192.168.4.0/24`). Sign in from other
  machines with your Windows account. Your network must be set to **Private** in Windows settings. Remove it with `scripts\setup-share.cmd -Remove`.
- **Backing up to the NAS instead:** set `DROPIT_DIR=\\192.168.4.22\dropit`, open that path in Explorer once and tick *Remember my credentials*,
  and skip `setup-share`.
- Backups are `.tar.gz` files: open them with 7-Zip or `tar -xzf file.tar.gz` (tar ships with Windows 10/11).
- Backup output goes to `logs\backup_k13.log` and `logs\backup_postgres.log` when run by Task Scheduler.

## 4b. Windows notes
- **Services run while you are logged on.** They start at logon and keep running when the screen locks. After a reboot they start when you log in
  (turn on automatic sign-in if this PC should act like an always-on server).
- **Sleep stops everything.** Settings > System > Power > Screen and sleep: set *When plugged in, put my device to sleep after* to **Never**.
- **Who can reach the portal:** `WEB_HOST=0.0.0.0` (the default) listens on your LAN, but Windows Firewall blocks it until you allow it:
  `scripts\install.cmd -OpenFirewall` (Private networks only). Set `WEB_HOST=127.0.0.1` in `.env` to keep it on this PC, then
  `scripts\k13ctl restart web`. If a "Windows Defender Firewall has blocked some features" box appears for Python or Qdrant, *Private networks* only is right.
- **Start menu / desktop icon:** `scripts\desktop-launcher.cmd` (remove with `-Remove`).
- **Antivirus:** first runs of `llama-server.exe` and `qdrant.exe` can be slow while Defender scans them. Excluding `%LOCALAPPDATA%\K13` speeds up
  model loads (optional).

## 5. Everyday commands
| Task | Command |
|---|---|
| Status / test | `scripts\k13ctl status` / `test` |
| Restart one service | `scripts\k13ctl restart openvino` (`qdrant`, `openvino`, `web`, `rss`, `all`) |
| Logs | `scripts\k13ctl logs openvino` (or open `logs\openvino.log`) |
| Sync RSS now | `scripts\k13ctl sync` (skipped if a sync is already running on this or another PC) |
| Pause / resume the 5-minute sync | `scripts\k13ctl timer off` / `on` |
| After editing `.env` | `scripts\k13ctl restart all` |
| Update code | `scripts\update.cmd` |
| Upgrade Qdrant | `scripts\install.cmd -UpgradeQdrant` |
| Upgrade llama.cpp | `scripts\install-llama.cmd` |
| Daily brief | `scripts\k13ctl brief` (dry run) / `scripts\k13ctl brief --post` |
| Nightly reports | `scripts\k13ctl reports --dry-run` / `scripts\k13ctl reports` (schedule: `scripts\install-reports.cmd`) |
| Memory per process | `scripts\k13ctl mem` |
| Remove services (data kept) | `scripts\uninstall.cmd` |

## 6. Troubleshooting
- **"llama-server not found":** run `scripts\install-llama.cmd`, then `scripts\k13ctl restart openvino`.
- **A model fails to load (`unknown model architecture`):** llama.cpp is older than the model. Upgrade with `scripts\install-llama.cmd`.
- **Chat runs on the CPU (`llm_hardware: CPU` or `GPU+CPU`):** update the Intel Arc driver, then run `scripts\diagnose-gpu.cmd`: it shows the
  drivers, the devices llama.cpp and OpenVINO see, and the `offloaded N/M layers` log line.
- **Embeddings on the CPU instead of the NPU:** Device Manager must list *Intel(R) AI Boost* under *Neural processors* with no warning sign.
  Install/update the Intel NPU driver and reboot; `scripts\diagnose-gpu.cmd` shows what OpenVINO can see.
- **A service shows `failed`:** `scripts\k13ctl logs <svc>`. The supervisor restarts a crashed service after 10 s and gives up after 5 quick
  failures in a row; fix the error and `scripts\k13ctl start <svc>`.
- **Missing Python packages:** `.venv-openvino\Scripts\python.exe -m pip install -r openvino\requirements.txt`.
- **"Switch failed ... exited while loading" (`ErrorOutOfDeviceMemory`):** the model plus its KV cache did not fit; the previous model was
  restored. Pick a smaller model, or lower that model's entry in `CHAT_MODELS`.
- **RSS sync fails to connect to PostgreSQL:** wrong `PG_HOST`/`PG_PORT`, or the NAS firewall. Test: `Test-NetConnection 192.168.4.22 -Port 5433`.
- **`.env` edits ignored:** services read `.env` at start: `scripts\k13ctl restart all`.
- **Tasks missing / not running:** `scripts\install.cmd -TasksOnly`, then check them in Task Scheduler (`taskschd.msc`).
- **"running scripts is disabled on this system":** use the `.cmd` wrappers, or `powershell -ExecutionPolicy Bypass -File scripts\<name>.ps1`.
- **Memory keeps growing:** `scripts\k13ctl mem` before and after using the portal; *Reload models* (Model Switcher tab) restarts llama-server.
