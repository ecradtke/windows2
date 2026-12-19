<#
.SYNOPSIS
  Stop all K13 services, free port 8080, and run llama-server with Qwen3 8B (Q4_K_M) for OpenClaw.
  Usage: powershell -ExecutionPolicy Bypass -File scripts\start-llama.ps1 [-Port 8080] [-Context 16384] [-BindHost 0.0.0.0]
  Runs in the foreground (Ctrl+C stops it). OpenAI-compatible API: http://<this PC's LAN IP>:<Port>/v1, model "local-llm".
  By default it listens on all interfaces (0.0.0.0) so OpenClaw on another PC can reach it, and it adds a Windows
  firewall rule for the port on the Private network profile only (needs an elevated prompt the first time).
  Use -BindHost 127.0.0.1 to keep it local to this PC.
#>
[CmdletBinding()]
param(
    [string]$BindHost = '0.0.0.0',
    [int]$Port = 8080,
    [int]$Context = 16384,
    [string]$Model = 'Qwen/Qwen3-8B-GGUF:Q4_K_M',
    [string]$Alias = 'local-llm'
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot

# 1. Stop every K13 service (the AI server and its llama-server child, the portal).
Write-Host '[*] Stopping all K13 services...'
& (Join-Path $PSScriptRoot 'k13ctl.cmd') stop all
if ($LASTEXITCODE -ne 0) { Write-Warning "k13ctl stop all exited with $LASTEXITCODE (continuing)" }

# 2. Free the port: kill whatever still listens on it.
$pids = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
          Select-Object -ExpandProperty OwningProcess -Unique | Where-Object { $_ -gt 0 })
foreach ($p in $pids) {
    $proc = Get-Process -Id $p -ErrorAction SilentlyContinue
    Write-Host "[*] Port $Port is held by $($proc.ProcessName) (pid $p): stopping it"
    Stop-Process -Id $p -Force -ErrorAction SilentlyContinue
}
for ($i = 0; $i -lt 20 -and (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue); $i++) {
    Start-Sleep -Milliseconds 500
}
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    throw "Port $Port is still in use. Check: Get-NetTCPConnection -LocalPort $Port"
}

# 3. Find llama-server.exe: LLAMA_SERVER_BIN in .env, else the install-llama.ps1 default.
$bin = $null
$envFile = Join-Path $repo '.env'
if (Test-Path $envFile) {
    $line = Select-String -LiteralPath $envFile -Pattern '^\s*LLAMA_SERVER_BIN\s*=\s*(.+?)\s*$' | Select-Object -First 1
    if ($line) { $bin = $line.Matches[0].Groups[1].Value.Trim('"') }
}
if (-not $bin -or -not (Test-Path $bin)) { $bin = Join-Path $env:LOCALAPPDATA 'K13\llama.cpp\llama-server.exe' }
if (-not (Test-Path $bin)) { throw "llama-server.exe not found. Install it with scripts\install-llama.cmd" }

# 4. Reachable from the LAN: allow the port through the Windows firewall on Private networks only.
$lanIps = @()
if ($BindHost -ne '127.0.0.1' -and $BindHost -ne 'localhost') {
    $ruleName = "K13 llama-server (TCP $Port)"
    if (-not (Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue)) {
        $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
            [Security.Principal.WindowsBuiltInRole]::Administrator)
        if ($isAdmin) {
            New-NetFirewallRule -DisplayName $ruleName -Direction Inbound -Action Allow -Protocol TCP `
                -LocalPort $Port -Profile Private | Out-Null
            Write-Host "[+] Firewall: allowed inbound TCP $Port on Private networks ('$ruleName')"
        } else {
            Write-Warning ("No firewall rule for TCP $Port yet, so other PCs may be blocked. Run this script once from an " +
                "elevated (Run as administrator) PowerShell, or run there: New-NetFirewallRule -DisplayName '$ruleName' " +
                "-Direction Inbound -Action Allow -Protocol TCP -LocalPort $Port -Profile Private")
        }
    }
    $publicNets = @(Get-NetConnectionProfile -ErrorAction SilentlyContinue | Where-Object NetworkCategory -eq 'Public')
    foreach ($n in $publicNets) {
        Write-Warning ("Network '$($n.InterfaceAlias)' is set to Public, where the rule does not apply. Make it Private: " +
            "Settings > Network & internet > (the connection) > Private network.")
    }
    $lanIps = @(Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' } |
        Select-Object -ExpandProperty IPAddress)
}

# 5. Run it. The first run downloads the model (~5 GB) into the llama.cpp cache.
$llamaArgs = @('-hf', $Model, '--host', $BindHost, '--port', $Port, '--jinja',
          '-c', $Context, '-ngl', '99', '--alias', $Alias)
Write-Host "[+] Starting $bin $($llamaArgs -join ' ')"
if ($lanIps) {
    foreach ($ip in $lanIps) { Write-Host "    API for OpenClaw: http://${ip}:$Port/v1  model: $Alias" }
} else {
    Write-Host "    API: http://127.0.0.1:$Port/v1  model: $Alias"
}
Write-Host '    (Ctrl+C to stop)'
& $bin @llamaArgs
exit $LASTEXITCODE

