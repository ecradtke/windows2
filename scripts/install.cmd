@echo off
rem Runs scripts\install.ps1 without changing the PowerShell execution policy. Passes your options through,
rem e.g.  scripts\install.cmd -WithBackups -WithLauncher
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
exit /b %ERRORLEVEL%
