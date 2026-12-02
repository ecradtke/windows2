<#
.SYNOPSIS
  Diagnose why the LLM / embeddings run on the CPU instead of the Intel GPU / NPU.
  Read-only: it changes nothing. Paste the whole output when asking for help.
  Usage: scripts\diagnose-gpu.cmd
#>
. "$PSScriptRoot\_lib.ps1"
$ErrorActionPreference = 'Continue'
$P = Get-K13Paths
function Hdr ([string]$t) { Write-Host "`n===== $t =====" }

Hdr 'System'
$os = Get-CimInstance Win32_OperatingSystem
Write-Host "OS: $($os.Caption) $($os.Version) (build $($os.BuildNumber))"
Write-Host "CPU: $((Get-CimInstance Win32_Processor | Select-Object -First 1).Name)"
Write-Host "RAM: $([math]::Round($os.TotalVisibleMemorySize / 1MB, 1)) GB total, $([math]::Round($os.FreePhysicalMemory / 1MB, 1)) GB free"

$vc = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64' -ErrorAction SilentlyContinue
Write-Host "Visual C++ runtime: $(if ($vc -and $vc.Installed -eq 1) { $vc.Version } else { 'MISSING (winget install Microsoft.VCRedist.2015+.x64)' })"

Hdr 'GPU and NPU devices and their drivers'
Get-CimInstance Win32_VideoController | ForEach-Object { Write-Host "GPU: $($_.Name)   driver $($_.DriverVersion) ($($_.DriverDate))   status $($_.Status)" }
$npu = Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue | Where-Object { $_.FriendlyName -match 'NPU|AI Boost|Neural' }
if ($npu) {
    foreach ($d in $npu) {
        $ver = (Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName 'DEVPKEY_Device_DriverVersion' -ErrorAction SilentlyContinue).Data
        Write-Host "NPU: $($d.FriendlyName)   driver $ver   status $($d.Status)"
    }
} else {
    Write-Host '[!] No NPU device found. Install the Intel NPU driver (intel.com: "Intel NPU Driver - Windows") and reboot.'
}
Write-Host 'Intel drivers: https://www.intel.com/content/www/us/en/download-center/home.html (Arc graphics + NPU)'

Hdr "OpenVINO as the AI server sees it ($($P.OvPy))"
if (Test-Path $P.OvPy) {
    $code = @'
def main():
    import importlib.metadata as md
    for p in ("openvino", "optimum-intel", "transformers"):
        try: print(f"{p:20s} {md.version(p)}")
        except Exception: print(f"{p:20s} NOT INSTALLED")
    import openvino as ov
    core = ov.Core()
    print("available_devices:", core.available_devices)
    for d in core.available_devices:
        try: print(f"  {d}: {core.get_property(d, 'FULL_DEVICE_NAME')}")
        except Exception as e: print(f"  {d}: {e}")
    for want in ("GPU", "NPU"):
        if want not in core.available_devices:
            print(f"[!] OpenVINO cannot see the {want}: this is a driver problem, not a model problem.")


if __name__ == "__main__":
    main()
'@
    $tmp = Join-Path $env:TEMP "k13-diag-$([guid]::NewGuid()).py"
    [IO.File]::WriteAllText($tmp, $code)
    Push-Location $env:TEMP
    $env:ZE_INIT_ALL_DRIVER_TYPES_ENABLE = '1'
    & $P.OvPy $tmp 2>&1 | ForEach-Object { "$_" }
    Pop-Location
    Remove-Item $tmp -ErrorAction SilentlyContinue
} else {
    Write-Host "[!] $($P.OvPy) not found (set OPENVINO_PYTHON in .env or run scripts\install.cmd)"
}

Hdr 'llama.cpp (chat engine)'
if (Test-Path $P.LlamaBin) {
    $build = Get-Content -LiteralPath (Join-Path (Split-Path $P.LlamaBin) 'K13_BUILD') -ErrorAction SilentlyContinue
    Write-Host "binary: $($P.LlamaBin)   build: $(if ($build) { $build } else { '?' })"
    Write-Host 'version:'
    & $P.LlamaBin --version 2>&1 | Select-Object -Last 3 | ForEach-Object { "    $_" }
    Write-Host "    (exit code $LASTEXITCODE)"
    Write-Host 'devices llama.cpp sees:'
    & $P.LlamaBin --list-devices 2>&1 | Select-Object -Last 8 | ForEach-Object { "    $_" }
    $rc = $LASTEXITCODE
    Write-Host ("    (exit code {0}{1})" -f $rc, $(if ($rc -eq -1073741819) { ' = 0xC0000005 crash: update the Intel Arc graphics driver, or try scripts\install-llama.cmd -Backend cpu to confirm' } else { '' }))
    $llog = Join-Path $BaseDir 'logs\llama-server.log'
    if (Test-Path $llog) { Write-Host "last lines of $($llog):"; Get-Content $llog -Tail 15 | ForEach-Object { "    $_" } }
} else {
    Write-Host "[!] llama-server not found at $($P.LlamaBin): run scripts\install-llama.cmd"
}
$vk = Get-Command vulkaninfo.exe -ErrorAction SilentlyContinue
if ($vk) { & vulkaninfo.exe --summary 2>$null | Select-String 'deviceName|driverName|apiVersion' | Select-Object -First 8 | ForEach-Object { "    $_" } }

Hdr 'What the running server reports (/healthz)'
try {
    $d = Invoke-RestMethod -Uri "http://127.0.0.1:$($P.OvPort)/healthz" -TimeoutSec 20
    foreach ($k in 'status', 'current_model', 'llm_pipeline', 'llm_device_name', 'llm_gpu_layers', 'llm_gpu_buffers_mib', 'llm_max_context',
                   'llm_hardware', 'embed_hardware', 'available_devices', 'llm_fallback_reason', 'embed_fallback_reason', 'llm_error', 'embed_error') {
        Write-Host ("{0,-22} {1}" -f $k, ($d.$k | ConvertTo-Json -Compress -Depth 3))
    }
    Write-Host 'llama-server device lines:'
    $d.llm_device_log | ForEach-Object { "    $_" }
} catch { Write-Host 'server not responding (still loading? scripts\k13ctl logs openvino)' }

Hdr 'Recent AI server log lines about devices (logs\openvino.log)'
$log = Join-Path $BaseDir 'logs\openvino.log'
if (Test-Path $log) {
    Get-Content $log -Tail 4000 | Select-String -Pattern 'available devices|compil|failed|fallback|error|offloaded|using device|\[llama\] Ready' |
        Select-Object -Last 25 | ForEach-Object { "$_" }
} else { Write-Host "  no log yet: $log" }
