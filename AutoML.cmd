@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONPATH="
set "HARNESS_PROJECT_ROOT=%CD%"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\setup.ps1" -Studio
if errorlevel 1 goto finished
".venv\Scripts\python.exe" -X utf8 -m harness.studio
:finished
set "result=%errorlevel%"
popd
if not "%result%"=="0" (
    echo AutoML stopped. Check the message above and run AutoML.cmd again.
    pause
)
exit /b %result%
