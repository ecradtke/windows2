@echo off
rem Runs scripts\install-reports.ps1 without changing the PowerShell execution policy (options are passed through)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install-reports.ps1" %*
exit /b %ERRORLEVEL%
