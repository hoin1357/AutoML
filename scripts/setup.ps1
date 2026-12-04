
$ErrorActionPreference = 'Stop'
$projectDirectory = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $projectDirectory
try {
    if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
        py -3.11 -m venv .venv
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    & '.venv/Scripts/python.exe' -m pip install -e '.[dev,api,research,model-lab]'
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & '.venv/Scripts/python.exe' -m harness doctor
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
