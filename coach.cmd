@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Please run setup_live.cmd once to install dependencies.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 strategy_app.py --coach %*
exit /b %errorlevel%
