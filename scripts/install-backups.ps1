<#
.SYNOPSIS
  Schedule the nightly K13 backups with Task Scheduler (the Ubuntu install-cron.sh).

.PARAMETER Time    Daily time for the project/Qdrant backup, HH:mm (default 04:00); PostgreSQL runs 15 minutes later.
.PARAMETER Keep    Backups to retain per type (default 14).
.PARAMETER Remove  Remove the K13 backup tasks.

  Tasks run as you, only while you are logged on (so they can reach the NAS share with your saved login).
  Logs: logs\backup_k13.log, logs\backup_postgres.log. Test now: scripts\k13ctl backup k13
#>
[CmdletBinding()]
param([ValidatePattern('^([01]\d|2[0-3]):[0-5]\d$')][string]$Time = '04:00', [int]$Keep = 14, [switch]$Remove)
. "$PSScriptRoot\_lib.ps1"

$names = 'K13 Backup', 'K13 Postgres Backup'
if ($Remove) {
    foreach ($n in $names) { Unregister-ScheduledTask -TaskName $n -Confirm:$false -ErrorAction SilentlyContinue }
    Write-Ok 'K13 backup tasks removed.'
    exit 0
}
$P = Get-K13Paths
if (-not (Test-Path $P.VenvPyw)) { Stop-WithError 'Project venv missing: run scripts\install.cmd first.' }
New-Item -ItemType Directory -Force -Path (Join-Path $BaseDir 'logs') | Out-Null
$t1 = [datetime]::ParseExact($Time, 'HH:mm', $null)
$t2 = $t1.AddMinutes(15)
$ctl = '"' + (Join-Path $PSScriptRoot 'k13ctl.py') + '"'
Register-K13Task -Name 'K13 Backup' -Description 'K13: project folder + Qdrant snapshot to DROPIT_DIR.' `
    -Trigger (New-ScheduledTaskTrigger -Daily -At $t1) -Arguments "$ctl backup k13 --keep $Keep" -TimeLimit (New-TimeSpan -Hours 3)
Register-K13Task -Name 'K13 Postgres Backup' -Description 'K13: pg_dump of the NAS databases to DROPIT_DIR.' `
    -Trigger (New-ScheduledTaskTrigger -Daily -At $t2) -Arguments "$ctl backup postgres --keep $Keep" -TimeLimit (New-TimeSpan -Hours 3)
Write-Ok ("Installed (daily at {0:HH:mm} project+Qdrant, {1:HH:mm} PostgreSQL, keep {2})." -f $t1, $t2, $Keep)
Write-Host "Logs: $BaseDir\logs\   |  Test now: scripts\k13ctl backup k13"
