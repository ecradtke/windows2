<#
.SYNOPSIS
  Add a "K13 AI Hub" shortcut to the Start menu and the desktop that opens the portal in your default browser.
  Per-user, no admin.  Usage: scripts\desktop-launcher.ps1 [-Remove]
#>
[CmdletBinding()]
param([switch]$Remove)
. "$PSScriptRoot\_lib.ps1"

$targets = @(
    (Join-Path ([Environment]::GetFolderPath('Programs')) 'K13 AI Hub.url'),
    (Join-Path ([Environment]::GetFolderPath('Desktop')) 'K13 AI Hub.url')
)
if ($Remove) {
    $targets | ForEach-Object { Remove-Item -LiteralPath $_ -ErrorAction SilentlyContinue }
    Write-Ok 'Shortcuts removed.'
    exit 0
}
$port = Get-EnvValue 'WEB_PORT' '8501'
$icon = Join-Path $env:SystemRoot 'System32\imageres.dll'
$body = "[InternetShortcut]`r`nURL=http://localhost:$port/`r`nIconFile=$icon`r`nIconIndex=1`r`n"
foreach ($t in $targets) { [IO.File]::WriteAllText($t, $body, [Text.Encoding]::ASCII) }
Write-Ok "Shortcut installed: search for `"K13 AI Hub`" in the Start menu, or use the desktop icon (opens http://localhost:$port)."
