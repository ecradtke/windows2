@echo off
rem Runs scripts\update.ps1 without changing the PowerShell execution policy (options are passed through)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0update.ps1" %*
exit /b %ERRORLEVEL%
