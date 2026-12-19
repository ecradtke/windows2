@echo off
rem Runs scripts\start-llama.ps1 (stop all K13 services, run llama-server with Qwen3 8B on port 8080), e.g.  scripts\start-llama.cmd -Port 8081
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-llama.ps1" %*
exit /b %ERRORLEVEL%
