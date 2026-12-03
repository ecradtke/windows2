<#
.SYNOPSIS
  Stop the K13 services and remove their scheduled tasks and shortcuts. Your data (models, Qdrant, .env) is kept.
#>
. "$PSScriptRoot\_lib.ps1"
$a = Read-Host 'Stop all K13 services and remove the K13 scheduled tasks? Data stays. [y/N]'
if ($a -notmatch '^[yY]') { exit 0 }
if (Test-Path (Join-Path $BaseDir '.venv\Scripts\python.exe')) { Invoke-K13Ctl stop all }
foreach ($n in 'K13 AI Hub', 'K13 RSS Sync', 'K13 Backup', 'K13 Postgres Backup', 'K13 Reports') {
    Unregister-ScheduledTask -TaskName $n -Confirm:$false -ErrorAction SilentlyContinue
}
& "$PSScriptRoot\desktop-launcher.ps1" -Remove | Out-Null
$P = Get-K13Paths
Write-Ok "Removed. Data is still in $($P.Data) and programs in $($P.Home) (delete them by hand if you want them gone)."
Write-Host '    The network share and firewall rules, if you made them: scripts\setup-share.ps1 -Remove; Remove-NetFirewallRule -DisplayName "K13 AI Hub (portal + Qdrant)"'
