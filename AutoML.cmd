@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo 실행 환경이 없습니다. 운영자에게 초기 설치를 요청하세요.
    pause
    popd
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 "scripts\start_automl.py"
set "result=%errorlevel%"
popd
echo.
echo 아무 키나 누르면 창이 닫힙니다.
pause >nul
exit /b %result%
