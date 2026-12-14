@echo off
setlocal
pushd "%~dp0" || exit /b 1
".venv\Scripts\python.exe" -B -X utf8 "ask_me_server.py" --port 8766 --open
set "reviewExit=%errorlevel%"
if not "%reviewExit%"=="0" pause
popd
exit /b %reviewExit%
