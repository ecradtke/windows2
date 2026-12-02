@echo off
rem Runs scripts\desktop-launcher.ps1 without changing the PowerShell execution policy (options are passed through)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0desktop-launcher.ps1" %*
exit /b %ERRORLEVEL%
