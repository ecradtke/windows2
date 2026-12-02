<#
.SYNOPSIS
  Install (or upgrade) llama.cpp's llama-server for the Intel Arc iGPU: the chat engine of the K13 server.

.DESCRIPTION
  Downloads an official prebuilt Windows release of llama.cpp from github.com/ggml-org/llama.cpp (no compiler
  needed) into %LOCALAPPDATA%\K13\llama.cpp (K13_HOME\llama.cpp), sets LLAMA_SERVER_BIN in .env and restarts the
  AI server. Safe to run again to upgrade.

.PARAMETER Backend   vulkan (default: works with the normal Intel Arc driver), sycl (Intel oneAPI build, can be
                     faster at prompt processing) or cpu.
.PARAMETER Ref       llama.cpp release tag to install, e.g. b6500 (default: the newest release).
.PARAMETER NoRestart Do not restart the AI server afterwards.
#>
[CmdletBinding()]
param([ValidateSet('vulkan', 'sycl', 'cpu')][string]$Backend = 'vulkan', [string]$Ref = 'latest', [switch]$NoRestart)
. "$PSScriptRoot\_lib.ps1"
$P = Get-K13Paths

$pattern = "bin-win-$Backend-x64\.zip$"
if ($Ref -eq 'latest') {
    # llama.cpp now publishes its b#### builds (the ones with the Windows zips) as GitHub *pre-releases*, and its
    # versioned releases (v1.1.0, ...) carry no binaries. GitHub's "latest release" skips pre-releases, so look
    # through the newest releases, pre-releases included, and take the first that has the zip we need.
    Write-Log "Finding the newest llama.cpp release with a win-$Backend-x64 build..."
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    $rels = Invoke-RestMethod -Uri 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=30' -UseBasicParsing `
        -Headers @{ 'User-Agent' = 'k13-installer' }
    $rel = $null; $url = $null
    foreach ($r in $rels) {
        if ($r.draft) { continue }
        $hit = @($r.assets | ForEach-Object { $_.browser_download_url } | Where-Object { $_ -match $pattern }) | Select-Object -First 1
        if ($hit) { $rel = [pscustomobject]@{ Tag = $r.tag_name }; $url = $hit; break }
    }
    if (-not $url) { Stop-WithError "None of the 30 newest llama.cpp releases has a win-$Backend-x64 build. Pick one with -Ref b#### from github.com/ggml-org/llama.cpp/releases." }
} else {
    Write-Log "Finding llama.cpp release '$Ref'..."
    $rel = Get-GitHubReleaseAssets 'ggml-org/llama.cpp' $Ref
    $url = $rel.Urls | Where-Object { $_ -match $pattern } | Select-Object -First 1
    if (-not $url) { Stop-WithError "Release $($rel.Tag) has no win-$Backend-x64 build. Try another -Ref, or see github.com/ggml-org/llama.cpp/releases." }
}
Write-Ok "Using llama.cpp $($rel.Tag)"

$tmp = Join-Path $env:TEMP ("k13-llama-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $tmp | Out-Null
try {
    Write-Log "Downloading $url"
    Get-Download $url "$tmp\llama.zip"
    Expand-Archive -LiteralPath "$tmp\llama.zip" -DestinationPath "$tmp\x" -Force
    $exe = Get-ChildItem -Path "$tmp\x" -Recurse -Filter 'llama-server.exe' | Select-Object -First 1
    if (-not $exe) { Stop-WithError 'llama-server.exe was not in the downloaded archive.' }

    # The running server holds the DLLs open: stop the AI server first
    if (Test-Path $P.VenvPy) { Invoke-K13Ctl stop openvino | Out-Null }
    if (Test-Path $P.LlamaDir) { Remove-Item -Recurse -Force $P.LlamaDir }
    New-Item -ItemType Directory -Force -Path $P.LlamaDir | Out-Null
    Copy-Item -Path (Join-Path $exe.DirectoryName '*') -Destination $P.LlamaDir -Recurse -Force
    Set-Content -LiteralPath (Join-Path $P.LlamaDir 'K13_BUILD') -Value "$Backend $($rel.Tag)" -Encoding ASCII
} finally { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue }

$bin = Join-Path $P.LlamaDir 'llama-server.exe'
Write-Ok "Installed llama-server $($rel.Tag) ($Backend) -> $bin"
if (Test-Path -LiteralPath $EnvFile) {
    Set-EnvValue 'LLAMA_SERVER_BIN' $bin 'llama.cpp chat engine (scripts\install-llama.ps1)'
    Write-Ok "LLAMA_SERVER_BIN=$bin in .env"
}

Write-Log 'Devices llama.cpp can use:'
$ErrorActionPreference = 'Continue'
& $bin --list-devices 2>&1 | Select-Object -Last 8 | ForEach-Object { "    $_" }
if ($Backend -eq 'vulkan' -and -not ((& $bin --list-devices 2>&1 | Out-String) -match 'Vulkan\d+:')) {
    Write-Warn 'llama.cpp sees no Vulkan GPU. Update the Intel Arc graphics driver (intel.com/content/www/us/en/download-center) and reboot.'
}
if (-not $NoRestart -and (Test-Path $P.VenvPy)) {
    Write-Log 'Starting the AI server (it starts llama-server)...'
    Invoke-K13Ctl start openvino
}
Write-Ok 'llama.cpp is ready. The first start downloads the chat model (Qwen3 8B Q4_K_M, ~5 GB): scripts\k13ctl logs openvino'
exit 0
