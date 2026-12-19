<#
.SYNOPSIS
  Stop all K13 services, free port 8080, and run llama-server with Qwen3 8B (Q4_K_M) for OpenClaw.
  Usage: powershell -ExecutionPolicy Bypass -File scripts\start-llama.ps1 [-Port 8080] [-Context 16384]
  Runs in the foreground (Ctrl+C stops it). OpenAI-compatible API: http://127.0.0.1:<Port>/v1, model "local-llm".
#>
[CmdletBinding()]
param(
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

# 4. Run it. The first run downloads the model (~5 GB) into the llama.cpp cache.
$llamaArgs = @('-hf', $Model, '--host', '127.0.0.1', '--port', $Port, '--jinja',
          '-c', $Context, '-ngl', '99', '--alias', $Alias)
Write-Host "[+] Starting $bin $($llamaArgs -join ' ')"
Write-Host "    API: http://127.0.0.1:$Port/v1  model: $Alias   (Ctrl+C to stop)"
& $bin @llamaArgs
exit $LASTEXITCODE

