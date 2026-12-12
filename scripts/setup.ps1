[CmdletBinding()]
param([switch]$Studio)

$ErrorActionPreference = 'Stop'
$projectDirectory = Split-Path -Parent $PSScriptRoot
$venv = '.venv\Scripts\python.exe'

function Find-AutoMLPython {
    # The Windows Store app alias can open a store page just by probing it.
    $ErrorActionPreference = 'Continue'
    $check = 'import sys; sys.exit(sys.version_info[:2] != (3, 11) or sys.maxsize < 2**32)'
    $candidates = @(
        "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
        "$env:ProgramFiles\Python311\python.exe"
    )
    if (Get-Command py.exe -CommandType Application -ErrorAction SilentlyContinue) {
        $candidates += (& py.exe -3.11 -I -c 'import sys; print(sys.executable)' 2>$null)
    }
    if (Get-Command uv.exe -CommandType Application -ErrorAction SilentlyContinue) {
        $candidates += (& uv.exe python find --no-python-downloads 3.11 2>$null)
    }
    foreach ($exe in (Get-Command python.exe -All -CommandType Application -ErrorAction SilentlyContinue)) {
        if ($exe.Source -notlike '*\Microsoft\WindowsApps\*') { $candidates += $exe.Source }
    }
    foreach ($exe in $candidates) {
        if ($exe -and (Test-Path -LiteralPath $exe -PathType Leaf)) {
            & $exe -I -c $check 2>$null
            if ($LASTEXITCODE -eq 0) { return $exe }
        }
    }
}

Push-Location -LiteralPath $projectDirectory
try {
    if ($Studio) { Write-Host 'AutoML을 준비합니다. 브라우저가 열린 뒤에도 연구가 끝날 때까지 이 창을 열어 두세요.' }
    if (-not (Test-Path -LiteralPath $venv -PathType Leaf)) {
        $python = Find-AutoMLPython
        $uv = Get-Command uv.exe -CommandType Application -ErrorAction SilentlyContinue
        $winget = Get-Command winget.exe -CommandType Application -ErrorAction SilentlyContinue
        if (-not $python -and $Studio -and ($uv -or $winget)) {
            $installer = if ($uv) { 'uv' } else { 'winget' }
            $answer = Read-Host "Python 3.11 64비트가 필요합니다. $installer 도구로 현재 사용자에게 설치할까요? [Y/N]"
            if ($answer -in 'y','yes','예') {
                if ($uv) { & uv.exe python install 3.11 }
                else { & winget.exe install --exact --id Python.Python.3.11 --scope user --source winget }
                if ($LASTEXITCODE -eq 0) { $python = Find-AutoMLPython }
            }
        }
        if (-not $python) {
            throw 'https://www.python.org/downloads/windows/ 에서 Python 3.11 64비트를 설치한 뒤 다시 시작하세요.'
        }
        Write-Host 'AutoML 전용 Python 환경을 만듭니다.'
        & $python -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw '설치 폴더의 쓰기 권한과 디스크 여유 공간을 확인하세요.' }
    }

    # Editable installs depend on the checkout path as well as its dependency list.
    $marker = '.venv\studio-install.txt'
    $signature = $projectDirectory + ' ' + (Get-Content -LiteralPath pyproject.toml -Encoding UTF8 -Raw).Trim()
    if ($Studio -and (Test-Path -LiteralPath $marker) -and
        (Get-Content -LiteralPath $marker -Encoding UTF8 -Raw).Trim() -eq $signature) {
        & $venv -I -c 'import sys, importlib.util as util; sys.exit(any(not util.find_spec(m) for m in sys.argv[1:]))' harness fastapi uvicorn python_multipart psutil openai openpyxl sklearn
        if ($LASTEXITCODE -eq 0) { return }
    }
    $extras = if ($Studio) { '.[api,research,model-lab,studio]' } else { '.[dev,api,research,model-lab,studio]' }
    Write-Host '필요한 패키지를 설치합니다. 처음에는 다운로드에 몇 분 걸릴 수 있습니다.'
    & $venv -I -m pip install --disable-pip-version-check -e $extras
    if ($LASTEXITCODE -ne 0) { throw '패키지 설치에 실패했습니다. 인터넷 연결과 디스크 여유 공간을 확인하세요.' }
    & $venv -I -m harness doctor
    if ($LASTEXITCODE -ne 0) { throw 'AutoML 환경 검사에 실패했습니다. 위 오류를 확인하세요.' }
    Set-Content -LiteralPath $marker -Value $signature -Encoding UTF8
}
catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
finally {
    Pop-Location
}
