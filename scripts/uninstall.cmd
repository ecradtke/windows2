@echo off
rem Runs scripts\uninstall.ps1 without changing the PowerShell execution policy (options are passed through)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0uninstall.ps1" %*
exit /b %ERRORLEVEL%
