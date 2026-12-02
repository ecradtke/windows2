<#
.SYNOPSIS
  K13 AI Stack - installer for Windows 11 / 10 (native processes, no containers, no WSL).

.DESCRIPTION
  Full install: .env, folders, Python environments, Qdrant, llama.cpp, Task Scheduler tasks, start services.
  Safe to run repeatedly. Run it as your normal user (no admin needed, except for -OpenFirewall and -WithShare).
  From a Command Prompt:   scripts\install.cmd [options]
  From PowerShell:         powershell -ExecutionPolicy Bypass -File scripts\install.ps1 [options]

.PARAMETER TasksOnly       Only (re)register the Task Scheduler tasks (the Ubuntu --units-only).
.PARAMETER UpgradeQdrant   Download the latest Qdrant even if one is installed.
.PARAMETER SkipQdrant      Do not install Qdrant (you provide your own on port 6333).
.PARAMETER SkipLlama       Do not install llama.cpp (run scripts\install-llama.ps1 yourself).
.PARAMETER KeepEmbedModel  Do not reset EMBED_MODEL in .env to BGE Base (BAAI/bge-base-en-v1.5).
.PARAMETER WithShare       Also share the dropit backup folder on the network (asks for admin rights).
.PARAMETER WithBackups     Also schedule the nightly backups (04:00 project+Qdrant, 04:15 PostgreSQL).
.PARAMETER WithLauncher    Also add a "K13 AI Hub" Start menu + desktop shortcut that opens the portal.
.PARAMETER OpenFirewall    Allow the portal (8501) and Qdrant (6333) through Windows Firewall from your LAN (asks for admin rights).
.PARAMETER Python          Python to build the environments with (default: py -3.12, then 3.11, 3.13, then python).
#>
[CmdletBinding()]
param(
    [switch]$TasksOnly, [switch]$UpgradeQdrant, [switch]$SkipQdrant, [switch]$SkipLlama, [switch]$KeepEmbedModel,
    [switch]$WithShare, [switch]$WithBackups, [switch]$WithLauncher, [switch]$OpenFirewall, [string]$Python = ''
)
. "$PSScriptRoot\_lib.ps1"

if ($env:OS -ne 'Windows_NT') { Stop-WithError 'This installer is for Windows.' }

# ---- 1. .env ------------------------------------------------------------------
if (-not (Test-Path -LiteralPath $EnvFile)) {
    Copy-Item (Join-Path $BaseDir '.env.example') $EnvFile
    Write-Ok "Created $EnvFile from .env.example"
    Write-Host "    Edit it now (notepad `"$EnvFile`"): FreshRSS + PostgreSQL logins, NAS address, HF_TOKEN."
    Write-Host '    Then run scripts\install.cmd again.'
    exit 0
}
# Only you can read .env (it holds passwords): the Windows version of chmod 600
& icacls.exe $EnvFile /inheritance:r /grant:r "$($env:USERNAME):F" /grant:r 'SYSTEM:F' | Out-Null

function Register-K13Tasks {
    Write-Log 'Registering Task Scheduler tasks...'
    $ctl = '"' + (Join-Path $PSScriptRoot 'k13ctl.py') + '"'
    $logon = New-ScheduledTaskTrigger -AtLogOn -User ([Security.Principal.WindowsIdentity]::GetCurrent().Name)
    Register-K13Task -Name 'K13 AI Hub' -Description 'Starts the K13 services (Qdrant, AI server, web portal) when you log on.' `
        -Trigger $logon -Arguments "$ctl start all" -TimeLimit (New-TimeSpan -Minutes 10)
    # Every 5 minutes, forever (no RepetitionDuration = indefinitely on Windows 10/11)
    $every5 = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(2) -RepetitionInterval (New-TimeSpan -Minutes 5)
    Register-K13Task -Name 'K13 RSS Sync' -Description 'K13: FreshRSS -> PostgreSQL -> embeddings -> Qdrant, every 5 minutes.' `
        -Trigger $every5 -Arguments "$ctl sync" -TimeLimit (New-TimeSpan -Hours 1)
    Write-Ok "Tasks registered: 'K13 AI Hub' (at logon), 'K13 RSS Sync' (every 5 min). See them in Task Scheduler (taskschd.msc)."
}

if ($TasksOnly) { Register-K13Tasks; exit 0 }

# The embedding model defaults to BGE Base (768 dims) on every install; -KeepEmbedModel opts out.
if (-not $KeepEmbedModel) {
    $cur = Get-EnvValue 'EMBED_MODEL'
    if ($cur -ne 'BAAI/bge-base-en-v1.5') {
        Set-EnvValue 'EMBED_MODEL' 'BAAI/bge-base-en-v1.5'
        Write-Ok "EMBED_MODEL set to BAAI/bge-base-en-v1.5 in .env (was: $(if ($cur) { $cur } else { 'unset' })). The RSS sync re-indexes Qdrant if the vector size changed."
    }
}
if (Select-String -LiteralPath $EnvFile -Pattern '^(FRESHRSS_USER|PG_PASS|FRESHRSS_API_PASS)=.*your_' -Quiet) {
    Write-Warn '.env still has placeholder FreshRSS/PostgreSQL values: the RSS sync will fail until you set them.'
}
$P = Get-K13Paths

# ---- 2. Python ----------------------------------------------------------------
function Find-Python {
    $ErrorActionPreference = 'Continue'   # a missing version writes to stderr, which 5.1 would turn into an error
    if ($Python) { return ,@($Python) }
    if (Get-Command py.exe -ErrorAction SilentlyContinue) {
        foreach ($v in '3.12', '3.11', '3.13') {
            & py.exe "-$v" -c 'import sys' 2>$null
            if ($LASTEXITCODE -eq 0) { return ,@('py.exe', "-$v") }
        }
    }
    $cmd = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source -notlike '*WindowsApps*') { return ,@($cmd.Source) }
    return $null
}
$pyCmd = Find-Python
if (-not $pyCmd) {
    Stop-WithError 'Python 3.11-3.13 not found. Install it with:  winget install Python.Python.3.12   (then open a new terminal and run this again)'
}
$pyExe = $pyCmd[0]; $pyArgs = @($pyCmd | Select-Object -Skip 1)
# (no double quotes inside -c code: Windows PowerShell 5.1 strips them from native-command arguments)
$ver = & $pyExe @pyArgs -c 'import sys; print(sys.version_info[0], sys.version_info[1], sep=chr(46))'
Write-Ok "Using Python $ver ($($pyCmd -join ' '))"
if ([version]$ver -lt [version]'3.10' -or [version]$ver -ge [version]'3.14') {
    Write-Warn "OpenVINO publishes wheels for Python 3.10-3.13; $ver may not work. Use -Python to pick another one."
}

# ---- 2b. Microsoft Visual C++ runtime (PyTorch and OpenVINO need it; without it `import torch` fails with WinError 1114/126)
$vc = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64' -ErrorAction SilentlyContinue
if ($vc -and $vc.Installed -eq 1) { Write-Ok "Visual C++ runtime $($vc.Version) present." }
elseif (Get-Command winget.exe -ErrorAction SilentlyContinue) {
    Write-Log 'Installing the Microsoft Visual C++ Redistributable (needed by PyTorch/OpenVINO; may show an admin prompt)...'
    & winget.exe install --id Microsoft.VCRedist.2015+.x64 -e --silent --accept-package-agreements --accept-source-agreements | Out-Host
} else {
    Write-Warn 'Microsoft Visual C++ Redistributable missing: install it from https://aka.ms/vs/17/release/vc_redist.x64.exe, then rerun.'
}

# ---- 3. Folders ---------------------------------------------------------------
Write-Log 'Creating folders...'
foreach ($d in $P.Home, $P.Data, $P.OvModels, $P.Gguf, $P.Storage, $P.Snapshots, $P.QdrantDir, (Join-Path $P.Data 'run'), (Join-Path $BaseDir 'logs')) {
    New-Item -ItemType Directory -Force -Path $d | Out-Null
}

# ---- 4. Python environments -----------------------------------------------------
Write-Log 'Creating the web/RSS Python environment (.venv)...'
if (-not (Test-Path $P.VenvPy)) { & $pyExe @pyArgs -m venv (Join-Path $BaseDir '.venv') }
& $P.VenvPy -m pip install -q --upgrade pip
& $P.VenvPy -m pip install -q -r (Join-Path $BaseDir 'web\requirements.txt')
if ($LASTEXITCODE -ne 0) { Stop-WithError 'pip could not install web\requirements.txt (see the error above).' }

if (Get-EnvValue 'OPENVINO_PYTHON') {
    Write-Log "Using your OpenVINO Python: $($P.OvPy)"
} else {
    if (-not (Test-Path $P.OvPy)) {
        Write-Log 'Creating .venv-openvino (OpenVINO, PyTorch CPU, transformers: a few GB, takes a while)...'
        & $pyExe @pyArgs -m venv (Join-Path $BaseDir '.venv-openvino')
    }
    & $P.OvPy -m pip install -q --upgrade pip
    & $P.OvPy -m pip install -q -r (Join-Path $BaseDir 'openvino\requirements.txt')
    if ($LASTEXITCODE -ne 0) { Write-Warn 'pip could not install every OpenVINO server package. Set OPENVINO_PYTHON in .env to a Python that has them, then rerun.' }
}
$missing = & $P.OvPy -c "import importlib.util as u; print(' '.join(m for m in ('openvino','fastapi','uvicorn','transformers','numpy','torch','huggingface_hub','requests','psutil') if u.find_spec(m) is None))"
if (-not $missing) { Write-Ok 'OpenVINO Python has everything the server needs.' }
else { Write-Warn "OpenVINO Python is missing: $missing  ->  `"$($P.OvPy)`" -m pip install -r openvino\requirements.txt" }

# ---- 5. Qdrant (native Windows binary) --------------------------------------------
function Install-Qdrant {
    Write-Log 'Finding the latest Qdrant release...'
    $rel = Get-GitHubReleaseAssets 'qdrant/qdrant'
    $url = $rel.Urls | Where-Object { $_ -match 'x86_64-pc-windows-msvc\.zip$' } | Select-Object -First 1
    if (-not $url) { Stop-WithError ('No Windows build in the latest Qdrant release. Download qdrant-x86_64-pc-windows-msvc.zip from github.com/qdrant/qdrant/releases and put qdrant.exe in ' + $P.QdrantDir) }
    $tmp = Join-Path $env:TEMP ("k13-qdrant-" + [guid]::NewGuid())
    New-Item -ItemType Directory -Path $tmp | Out-Null
    try {
        Write-Log "Downloading $url"
        Get-Download $url "$tmp\qdrant.zip"
        Expand-Archive -LiteralPath "$tmp\qdrant.zip" -DestinationPath "$tmp\q" -Force
        $exe = Get-ChildItem -Path "$tmp\q" -Recurse -Filter 'qdrant.exe' | Select-Object -First 1
        if (-not $exe) { Stop-WithError 'qdrant.exe was not in the downloaded archive.' }
        Invoke-K13Ctl stop qdrant | Out-Null       # the running exe is locked
        Copy-Item $exe.FullName $P.QdrantExe -Force
        try {
            $ui = (Get-GitHubReleaseAssets 'qdrant/qdrant-web-ui').Urls | Where-Object { $_ -match 'dist-qdrant\.zip$' } | Select-Object -First 1
            Get-Download $ui "$tmp\ui.zip"
            Expand-Archive -LiteralPath "$tmp\ui.zip" -DestinationPath "$tmp\ui" -Force
            $dist = Get-ChildItem -Path "$tmp\ui" -Directory -Filter 'dist' -Recurse | Select-Object -First 1
            $src = if ($dist) { $dist.FullName } else { "$tmp\ui" }
            $static = Join-Path $P.QdrantDir 'static'
            if (Test-Path $static) { Remove-Item -Recurse -Force $static }
            Copy-Item -Recurse $src $static
            Write-Ok 'Qdrant dashboard installed.'
        } catch { Write-Warn 'Could not install the Qdrant web dashboard (the database itself works without it).' }
        Write-Ok "Qdrant $($rel.Tag) installed: $($P.QdrantExe)"
    } finally { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue }
}
if ($SkipQdrant) { Write-Log 'Skipping Qdrant install.' }
elseif ($UpgradeQdrant -or -not (Test-Path $P.QdrantExe)) { Install-Qdrant }
else { Write-Ok 'Qdrant already installed (use -UpgradeQdrant to update).' }

# ---- 5b. llama.cpp (chat engine on the Intel Arc GPU) ------------------------------
if ($SkipLlama) { Write-Log 'Skipping llama.cpp.' }
elseif (Test-Path $P.LlamaBin) { Write-Ok "llama.cpp already installed ($($P.LlamaBin)). Upgrade with: scripts\install-llama.cmd" }
else {
    try { & "$PSScriptRoot\install-llama.ps1" -NoRestart } catch { Write-Host $_ -ForegroundColor Red; $global:LASTEXITCODE = 1 }
    if ($LASTEXITCODE -ne 0) { Write-Warn 'llama.cpp install failed; chat will not work until scripts\install-llama.cmd succeeds.' }
}
if (-not (Get-EnvValue 'CHAT_MODEL')) { Set-EnvValue 'CHAT_MODEL' 'Qwen/Qwen3-8B-GGUF:Q4_K_M' 'Chat model for llama.cpp (GGUF, <hf-repo>:<quant>)' }

# ---- 6. Task Scheduler + start ------------------------------------------------------
Register-K13Tasks
Write-Log 'Starting services...'
foreach ($s in 'qdrant', 'openvino', 'web') { Invoke-K13Ctl restart $s }
Invoke-K13Ctl timer on | Out-Null

if ($OpenFirewall) {
    $ports = "$($P.WebPort),$($P.QdrantPort)"
    Write-Log "Opening TCP $ports in Windows Firewall for private networks (admin prompt)..."
    $cmd = "New-NetFirewallRule -DisplayName 'K13 AI Hub (portal + Qdrant)' -Direction Inbound -Protocol TCP -LocalPort $ports -Profile Private -Action Allow | Out-Null"
    Start-Process powershell.exe -Verb RunAs -Wait -ArgumentList '-NoProfile', '-Command', "Remove-NetFirewallRule -DisplayName 'K13 AI Hub (portal + Qdrant)' -ErrorAction SilentlyContinue; $cmd"
}

# ---- 7. Verify -------------------------------------------------------------------------
Write-Log 'Waiting for services (the first start downloads the embedding model and the ~5 GB chat model and can take 10+ minutes; this check only waits ~2 min)...'
function Test-Url ([string]$u) { try { Invoke-WebRequest -Uri $u -UseBasicParsing -TimeoutSec 3 | Out-Null; 'up' } catch { 'down' } }
for ($i = 1; $i -le 30; $i++) {
    $q = Test-Url "http://127.0.0.1:$($P.QdrantPort)/healthz"
    $o = Test-Url "http://127.0.0.1:$($P.OvPort)/healthz"
    if ($q -eq 'up' -and $o -eq 'up') { break }
    Write-Host "    qdrant: $q  openvino: $o  ($i/30)"; Start-Sleep -Seconds 4
}
if ($WithShare)    { & "$PSScriptRoot\setup-share.ps1";       if (-not $?) { Write-Warn 'Share setup failed; run scripts\setup-share.ps1 again.' } }
if ($WithLauncher) { & "$PSScriptRoot\desktop-launcher.ps1";  if (-not $?) { Write-Warn 'Launcher setup failed; run scripts\desktop-launcher.ps1 again.' } }
if ($WithBackups)  { & "$PSScriptRoot\install-backups.ps1";   if (-not $?) { Write-Warn 'Backup scheduling failed; run scripts\install-backups.ps1 again.' } }

$lan = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.PrefixOrigin -in 'Dhcp', 'Manual' -and $_.IPAddress -notlike '169.254*' } | Select-Object -First 1).IPAddress
Write-Host ''
Write-Ok 'Install finished. Next steps:'
Write-Host '  - Status:        scripts\k13ctl status'
Write-Host '  - Watch models:  scripts\k13ctl logs openvino   (first start downloads the LLM and embedding model)'
Write-Host "  - Web portal:    http://localhost:$($P.WebPort)$(if ($lan) { "   (from your LAN: http://${lan}:$($P.WebPort), needs -OpenFirewall)" })"
if (-not $WithShare)    { Write-Host '  - Network share: scripts\setup-share.ps1        (shares the backup folder over SMB)' }
if (-not $WithLauncher) { Write-Host '  - Shortcut:      scripts\desktop-launcher.ps1   (Start menu + desktop icon that opens the portal)' }
if (-not $WithBackups)  { Write-Host '  - Backups:       scripts\install-backups.ps1    (nightly 04:00 / 04:15)' }
Write-Host '  Services start by themselves each time you log on (Task Scheduler: K13 AI Hub).'
