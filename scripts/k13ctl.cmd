@echo off
rem K13 service control. Usage: scripts\k13ctl status | start|stop|restart <svc|all> | logs <svc> | test | mem | probe | sync | brief
setlocal
set "PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [!] Project venv missing: run  powershell -ExecutionPolicy Bypass -File "%~dp0install.ps1"
  exit /b 1
)
"%PY%" "%~dp0k13ctl.py" %*
exit /b %ERRORLEVEL%
