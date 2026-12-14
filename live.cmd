@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    call setup_live.cmd || exit /b 1
)
".venv\Scripts\python.exe" -X utf8 live_vision.py %*
exit /b %errorlevel%
