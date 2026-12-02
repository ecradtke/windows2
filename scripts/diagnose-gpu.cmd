@echo off
rem Runs scripts\diagnose-gpu.ps1 without changing the PowerShell execution policy (options are passed through)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0diagnose-gpu.ps1" %*
exit /b %ERRORLEVEL%
