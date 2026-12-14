@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv || exit /b 1
)
".venv\Scripts\python.exe" -X utf8 init_public.py --deps %* || exit /b 1
echo Ready. Open app.cmd.
popd
