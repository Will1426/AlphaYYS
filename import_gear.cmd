@echo off
setlocal
pushd "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -X utf8 inventory_wizard.py --choose %*
) else (
    py -3.12 -X utf8 inventory_wizard.py --choose %*
)
if errorlevel 1 (pause & exit /b 1)
pause
exit /b 0
