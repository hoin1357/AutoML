@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" (
    set "python=.venv\Scripts\python.exe"
) else (
    set "python=py -3"
)
echo 현황판을 엽니다. 이 창을 열어 두면 지침과 프로그램 변경도 자동 반영됩니다.
echo 소스 확인을 종료하려면 이 창을 닫으세요. 진행 중인 실험에는 영향이 없습니다.
start "" "docs\dashboard.html"
%python% -B -X utf8 "src\harness\_dashboard_sources.py" --watch
if errorlevel 1 (
    echo 소스 자동 갱신에 실패했습니다. Python 3.11 이상을 확인하세요.
    pause
)
popd
