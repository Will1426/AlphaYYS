@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\pythonw.exe" (
    echo Please run setup_live.cmd once to install dependencies.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -X utf8 "%~dp0strategy_app.py" %*
popd
