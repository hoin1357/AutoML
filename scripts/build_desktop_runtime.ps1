[CmdletBinding()]
param([string]$Destination = (Join-Path $env:LOCALAPPDATA 'AutoMLBuild\runtime'))

$ErrorActionPreference = 'Stop'
if (-not [Environment]::Is64BitProcess -or $env:OS -ne 'Windows_NT') {
    throw 'Use 64-bit PowerShell on Windows.'
}
$Destination = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
if (Test-Path -LiteralPath $Destination) {
    if (-not (Test-Path -LiteralPath $Destination -PathType Container) -or
        (Get-ChildItem -LiteralPath $Destination -Force | Select-Object -First 1)) {
        throw 'Choose a new or empty runtime directory.'
    }
}

# Package the redistributable C++ and OpenMP DLLs beside Python for native ML wheels.
$vswhere = Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -all -products '*' -property installationPath |
    Where-Object { Test-Path -LiteralPath "$_\VC\Redist\MSVC" } | Select-Object -First 1
if (-not $vs) { throw 'Install Visual Studio Build Tools with the x64 C++ workload.' }
$redist = Get-ChildItem -LiteralPath "$vs\VC\Redist\MSVC" -Directory |
    Where-Object { Test-Path -LiteralPath "$($_.FullName)\x64\Microsoft.VC143.CRT" } |
    Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
if (-not $redist) { throw 'Microsoft VC143 x64 redistributable files were not found.' }

$parent = Split-Path -Parent $Destination
$stage = Join-Path $parent ('.python-build-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $stage -Force | Out-Null
try {
    uv python install 3.11.14 --install-dir $stage --no-bin --no-registry
    if ($LASTEXITCODE) { throw 'Python installation failed.' }
    $python = Join-Path $stage 'cpython-3.11.14-windows-x86_64-none'
    $packages = Join-Path $python 'Lib\site-packages'
    uv pip install --python "$python\python.exe" --target $packages --link-mode copy --quiet -r "$PSScriptRoot\desktop-requirements.txt"
    if ($LASTEXITCODE) { throw 'Python package installation failed.' }
    foreach ($part in 'CRT', 'OpenMP') {
        $directory = Join-Path $redist.FullName "x64\Microsoft.VC143.$part"
        Get-ChildItem -LiteralPath $directory -File -Filter '*.dll' |
            Copy-Item -Destination $python -Force
    }
    # .pth entries are relative to site-packages, even under python -I.
    Set-Content -LiteralPath "$packages\automl.pth" -Value '../../../src' -Encoding ascii
    # Console script wrappers and bytecode embed build-machine paths. Keep wheel licenses.
    robocopy.exe $python $Destination /E /XJ /R:1 /W:1 /NFL /NDL /NJH /NJS /NP /XD "$python\Scripts" "$packages\bin" __pycache__ /XF *.pyc *.pyo direct_url.json
    if ($LASTEXITCODE -ge 8) { throw 'Runtime assembly failed.' }
    & "$Destination\python.exe" -I -B -X utf8 -c 'import tkinter, fastapi, duckdb, pyarrow, xgboost, sklearn, lightgbm, catboost, openpyxl; print(tkinter.TclVersion, duckdb.__version__, xgboost.__version__)'
    if ($LASTEXITCODE) { throw 'Runtime import check failed.' }
    Write-Host "Desktop Python ready at $Destination"
}
finally {
    $resolved = (Resolve-Path -LiteralPath $stage).Path
    if ($resolved -eq $stage -and (Split-Path -Parent $resolved) -eq $parent) {
        Remove-Item -LiteralPath $resolved -Recurse -Force
    }
}
