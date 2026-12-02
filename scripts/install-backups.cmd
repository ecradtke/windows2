@echo off
rem Runs scripts\install-backups.ps1 without changing the PowerShell execution policy (options are passed through)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install-backups.ps1" %*
exit /b %ERRORLEVEL%
