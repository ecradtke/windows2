# Shared helpers, dot-sourced by the other PowerShell scripts:  . "$PSScriptRoot\_lib.ps1"
# The .env file is PARSED, never executed, so values with spaces or $ cannot run code.
# Works in Windows PowerShell 5.1 and PowerShell 7.

$ErrorActionPreference = 'Stop'
$BaseDir = Split-Path -Parent $PSScriptRoot
$EnvFile = if ($env:K13_ENV_FILE) { $env:K13_ENV_FILE } else { Join-Path $BaseDir '.env' }
$Utf8NoBom = New-Object System.Text.UTF8Encoding $false

function Write-Log  ([string]$m) { Write-Host "[*] $m" }
function Write-Ok   ([string]$m) { Write-Host "[+] $m" -ForegroundColor Green }
function Write-Warn ([string]$m) { Write-Host "[!] $m" -ForegroundColor Yellow }
function Stop-WithError ([string]$m) { Write-Host "[!] ERROR: $m" -ForegroundColor Red; exit 1 }

# Value of KEY from .env, then the environment, then the default. Blank counts as unset; %VARS% are expanded.
function Get-EnvValue ([string]$Key, [string]$Default = '') {
    $v = ''
    if (Test-Path -LiteralPath $EnvFile) {
        foreach ($line in [System.IO.File]::ReadAllLines($EnvFile)) {
            $t = $line.Trim()
            if ($t -match "^$([regex]::Escape($Key))\s*=(.*)$") { $v = $Matches[1].Trim() }
        }
        if ($v.Length -ge 2 -and ($v[0] -eq '"' -or $v[0] -eq "'") -and $v[-1] -eq $v[0]) { $v = $v.Substring(1, $v.Length - 2) }
    }
    if (-not $v) { $v = [Environment]::GetEnvironmentVariable($Key) }
    if (-not $v) { $v = $Default }
    if ($v) { $v = [Environment]::ExpandEnvironmentVariables($v) }
    return $v
}

# Set KEY=VALUE in .env (replaces the last existing line for KEY, or appends it). Writes UTF-8 without BOM.
function Set-EnvValue ([string]$Key, [string]$Value, [string]$Comment = '') {
    $lines = New-Object System.Collections.Generic.List[string]
    if (Test-Path -LiteralPath $EnvFile) { $lines.AddRange([string[]][System.IO.File]::ReadAllLines($EnvFile)) }
    $idx = -1
    for ($i = 0; $i -lt $lines.Count; $i++) { if ($lines[$i].Trim() -match "^$([regex]::Escape($Key))\s*=") { $idx = $i } }
    if ($Value -match '\s') { $Value = '"' + $Value + '"' }
    if ($idx -ge 0) { $lines[$idx] = "$Key=$Value" }
    else {
        $lines.Add('')
        if ($Comment) { $lines.Add("# $Comment") }
        $lines.Add("$Key=$Value")
    }
    [System.IO.File]::WriteAllLines($EnvFile, $lines, $Utf8NoBom)
}

# The same folder defaults as scripts\k13win.py
function Get-K13Paths {
    $home13 = Get-EnvValue 'K13_HOME' (Join-Path $env:LOCALAPPDATA 'K13')
    $data = Get-EnvValue 'K13_DATA_DIR' (Join-Path $home13 'data')
    $qdir = Get-EnvValue 'QDRANT_DIR' (Join-Path $home13 'qdrant')
    [pscustomobject]@{
        Home       = $home13
        Data       = $data
        OvModels   = Get-EnvValue 'OV_MODELS_DIR' (Join-Path $data 'openvino')
        Gguf       = Get-EnvValue 'LLAMA_MODELS_DIR' (Join-Path $data 'gguf')
        QdrantDir  = $qdir
        QdrantExe  = Join-Path $qdir 'qdrant.exe'
        Storage    = Get-EnvValue 'QDRANT_STORAGE_DIR' (Join-Path $data 'qdrant\storage')
        Snapshots  = Get-EnvValue 'QDRANT_SNAPSHOTS_DIR' (Join-Path $data 'qdrant\snapshots')
        LlamaDir   = Join-Path $home13 'llama.cpp'
        LlamaBin   = Get-EnvValue 'LLAMA_SERVER_BIN' (Join-Path $home13 'llama.cpp\llama-server.exe')
        VenvPy     = Join-Path $BaseDir '.venv\Scripts\python.exe'
        VenvPyw    = Join-Path $BaseDir '.venv\Scripts\pythonw.exe'
        OvPy       = $(if (Get-EnvValue 'OPENVINO_PYTHON') { Get-EnvValue 'OPENVINO_PYTHON' } else { Join-Path $BaseDir '.venv-openvino\Scripts\python.exe' })
        OvPort     = Get-EnvValue 'OV_PORT' '11434'
        QdrantPort = Get-EnvValue 'QDRANT_PORT' '6333'
        WebPort    = Get-EnvValue 'WEB_PORT' '8501'
    }
}

# Run scripts\k13ctl.py with the project venv
function Invoke-K13Ctl {
    $py = Join-Path $BaseDir '.venv\Scripts\python.exe'
    & $py (Join-Path $PSScriptRoot 'k13ctl.py') @args
}

function Test-IsAdmin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    return (New-Object Security.Principal.WindowsPrincipal $id).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

# Download a file with progress off (Invoke-WebRequest is very slow in 5.1 with the progress bar on)
function Get-Download ([string]$Url, [string]$OutFile) {
    $old = $ProgressPreference; $ProgressPreference = 'SilentlyContinue'
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $Url -OutFile $OutFile -UseBasicParsing -Headers @{ 'User-Agent' = 'k13-installer' }
    } finally { $ProgressPreference = $old }
}

# Asset URLs of a GitHub release ("latest" or a tag)
function Get-GitHubReleaseAssets ([string]$Repo, [string]$Tag = 'latest') {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    $url = if ($Tag -eq 'latest') { "https://api.github.com/repos/$Repo/releases/latest" } else { "https://api.github.com/repos/$Repo/releases/tags/$Tag" }
    $rel = Invoke-RestMethod -Uri $url -UseBasicParsing -Headers @{ 'User-Agent' = 'k13-installer' }
    return [pscustomobject]@{ Tag = $rel.tag_name; Urls = @($rel.assets | ForEach-Object { $_.browser_download_url }) }
}

# A scheduled task that runs as you, only while you are logged on, with no window
function Register-K13Task ([string]$Name, [string]$Description, $Trigger, [string]$Arguments, [TimeSpan]$TimeLimit) {
    $p = Get-K13Paths
    $action = New-ScheduledTaskAction -Execute $p.VenvPyw -Argument $Arguments -WorkingDirectory $BaseDir
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
        -MultipleInstances IgnoreNew -ExecutionTimeLimit $TimeLimit
    Register-ScheduledTask -TaskName $Name -Description $Description -Action $action -Trigger $Trigger `
        -Principal $principal -Settings $settings -Force | Out-Null
}

# Installed Microsoft Visual C++ 2015-2022 x64 runtime as [version], or $null
function Get-VCRuntimeVersion {
    $vc = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64' -ErrorAction SilentlyContinue
    if (-not $vc -or $vc.Installed -ne 1) { return $null }
    return [version]"$($vc.Major).$($vc.Minor).$($vc.Bld)"
}

# Make sure the VC++ runtime is 14.40 or newer (llama.cpp and PyTorch need it). Downloads Microsoft's official
# installer (https://aka.ms/vs/17/release/vc_redist.x64.exe) and runs it quietly; Windows asks for admin rights.
function Update-VCRuntime ([switch]$Force) {
    $have = Get-VCRuntimeVersion
    if ($have -and $have -ge [version]'14.40' -and -not $Force) { Write-Ok "Visual C++ runtime $have is new enough."; return }
    Write-Log "Visual C++ runtime $(if ($have) { $have } else { 'missing' }) is too old for llama.cpp and PyTorch (need 14.40+). Installing the latest (admin prompt)..."
    $exe = Join-Path $env:TEMP 'vc_redist.x64.exe'
    Get-Download 'https://aka.ms/vs/17/release/vc_redist.x64.exe' $exe
    $p = Start-Process -FilePath $exe -ArgumentList '/install', '/quiet', '/norestart' -Verb RunAs -Wait -PassThru
    Remove-Item $exe -ErrorAction SilentlyContinue
    # 0 = done, 1638 = a newer version is already installed, 3010 = done, reboot needed
    if ($p.ExitCode -in 0, 1638, 3010) { Write-Ok "Visual C++ runtime now $(Get-VCRuntimeVersion)$(if ($p.ExitCode -eq 3010) { ' (restart Windows to finish)' })." }
    else { Write-Warn "vc_redist.x64.exe exited with $($p.ExitCode). Install it by hand: https://aka.ms/vs/17/release/vc_redist.x64.exe" }
}
