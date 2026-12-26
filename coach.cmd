@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "RUNTIME=%VIRTUAL_ENV%\Scripts\pythonw.exe"
if not defined VIRTUAL_ENV set "RUNTIME=%~dp0..\alpha-build\Scripts\pythonw.exe"
if exist ".venv\Scripts\pythonw.exe" set "RUNTIME=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%RUNTIME%" (
    echo See BUILD.md to create or activate a Python 3.12 environment.
    popd
    pause
    exit /b 1
)
start "" "%RUNTIME%" -B -X utf8 "%~dp0alpha_desktop.py" --coach %*
popd
