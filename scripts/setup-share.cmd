@echo off
rem Runs scripts\setup-share.ps1 without changing the PowerShell execution policy (options are passed through)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup-share.ps1" %*
exit /b %ERRORLEVEL%
