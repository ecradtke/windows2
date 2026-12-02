@echo off
rem Runs scripts\update-vcredist.ps1 without changing the PowerShell execution policy
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0update-vcredist.ps1" %*
exit /b %ERRORLEVEL%
