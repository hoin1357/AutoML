
[CmdletBinding()]
param(
    [string]$Python
)

$ErrorActionPreference = 'Stop'
$projectDirectory = Split-Path -Parent $PSScriptRoot
if ($env:OS -ne 'Windows_NT') {
    throw 'This smoke test requires native Windows and Win32 Job Objects.'
}
if (-not $Python) {
    $Python = Join-Path $projectDirectory '.venv/Scripts/python.exe'
}
if (-not (Get-Command $Python -ErrorAction SilentlyContinue)) {
    throw 'Python was not found. Run .\scripts\setup.ps1 or pass -Python <python.exe>.'
}
# Resolve before changing directories so relative caller paths also work.
$Python = (Get-Command $Python -ErrorAction Stop).Source

function Invoke-SmokePython {
    param([string[]]$Arguments)
    Write-Host ("`n> python " + ($Arguments -join ' '))
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Smoke command failed (exit $LASTEXITCODE): python $($Arguments -join ' ')"
    }
}

$smokeEnvironment = @{
    HARNESS_KITCHEN_BACKEND = 'windows_guarded'
    PYTHONUTF8 = '1'
    OPENBLAS_NUM_THREADS = '1'
    OMP_NUM_THREADS = '1'
    MKL_NUM_THREADS = '1'
    NUMEXPR_NUM_THREADS = '1'
}
$previousEnvironment = @{}
$timer = [System.Diagnostics.Stopwatch]::StartNew()
Push-Location -LiteralPath $projectDirectory
try {
    foreach ($name in $smokeEnvironment.Keys) {
        $previousEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        [Environment]::SetEnvironmentVariable($name, $smokeEnvironment[$name], 'Process')
    }
    Invoke-SmokePython -Arguments @('-m', 'harness', 'doctor')
    Invoke-SmokePython -Arguments @('-m', 'harness', 'prompts', 'validate')
    Invoke-SmokePython -Arguments @('-c', 'from mlkit import ModularPipeline; import mlkit; print(mlkit.__file__)')
    foreach ($command in @('run-pipeline', 'ontology', 'model-lab', 'customer-report')) {
        Invoke-SmokePython -Arguments @('-m', 'harness', $command, '--help')
    }
    foreach ($command in @('export-linkml', 'validate-linkml', 'enrich', 'explore-search')) {
        Invoke-SmokePython -Arguments @('-m', 'harness', 'ontology', $command, '--help')
    }
    foreach ($command in @('raw-profile', 'consultation-summary', 'prepare-data', 'build-package', 'build-contract', 'design-splits', 'design-run', 'referee-evaluate', 'customer-assess')) {
        Invoke-SmokePython -Arguments @('-m', 'harness', 'model-lab', $command, '--help')
    }
    Invoke-SmokePython -Arguments @(
        '-m', 'pytest', '-q',
        'tests/local/test_windows_runtime.py',
        'tests/local/test_design_controller.py',
        'tests/local/test_linkml_ontology_tools.py',
        'tests/local/test_ontology_search_eda.py',
        'tests/local/test_step3_ontology_cli.py',
        'tests/local/test_model_lab_onboard.py',
        'tests/local/test_design_package.py',
        'tests/local/test_split_designer.py',
        'tests/local/test_search_workspace.py',
        'tests/local/test_step4_optional_referee_gates.py',
        'tests/local/test_step5_run_pipeline.py',
        'tests/local/test_customer_report_export.py::test_design_report_uses_selected_bundle_and_separate_checks',
        '--durations=10'
    )
    Write-Host ("`nWindows smoke passed in {0:N1}s." -f $timer.Elapsed.TotalSeconds)
} finally {
    foreach ($name in $previousEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($name, $previousEnvironment[$name], 'Process')
    }
    $timer.Stop()
    Pop-Location
}
