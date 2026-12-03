<#
.SYNOPSIS
  Schedule the nightly batch reports (reports\reports.json) with Task Scheduler.

.PARAMETER Time    Daily start time, HH:mm (default 00:00, so "yesterday" is the day that just ended).
.PARAMETER Remove  Remove the K13 Reports task.

  The task runs as you, only while you are logged on (like the other K13 tasks), and starts as soon as
  possible if the PC was asleep or off at midnight. The AI server must be running (K13 AI Hub task).
  Log: logs\reports.log. Local copies: K13_DATA_DIR\reports\<date>\. Test now: scripts\k13ctl reports --dry-run
#>
[CmdletBinding()]
param([ValidatePattern('^([01]\d|2[0-3]):[0-5]\d$')][string]$Time = '00:00', [switch]$Remove)
. "$PSScriptRoot\_lib.ps1"

$name = 'K13 Reports'
if ($Remove) {
    Unregister-ScheduledTask -TaskName $name -Confirm:$false -ErrorAction SilentlyContinue
    Write-Ok "$name task removed."
    exit 0
}
$P = Get-K13Paths
if (-not (Test-Path $P.VenvPyw)) { Stop-WithError 'Project venv missing: run scripts\install.cmd first.' }
New-Item -ItemType Directory -Force -Path (Join-Path $BaseDir 'logs') | Out-Null

Write-Log 'Installing the report packages into .venv (google-cloud-firestore)...'
& $P.VenvPy -m pip install -q -r (Join-Path $BaseDir 'web\requirements.txt')
if ($LASTEXITCODE -ne 0) { Stop-WithError 'pip could not install web\requirements.txt (see the error above).' }

$t = [datetime]::ParseExact($Time, 'HH:mm', $null)
$ctl = '"' + (Join-Path $PSScriptRoot 'k13ctl.py') + '"'
Register-K13Task -Name $name -Description 'K13: nightly batch reports (reports\reports.json) -> local files + Firestore.' `
    -Trigger (New-ScheduledTaskTrigger -Daily -At $t) -Arguments "$ctl reports" -TimeLimit (New-TimeSpan -Hours 3)
Write-Ok ("Installed: '{0}' daily at {1:HH:mm}." -f $name, $t)
Write-Host "Log: $BaseDir\logs\reports.log  |  Test now: scripts\k13ctl reports --dry-run"
if (-not (Get-Command gcloud -ErrorAction SilentlyContinue)) {
    Write-Warn 'gcloud not found on PATH. Firestore needs Application Default Credentials: gcloud auth application-default login'
}
