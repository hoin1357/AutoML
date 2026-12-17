#Requires -Version 7.0
[CmdletBinding()]
param(
    [string]$BuildRoot = (Join-Path $env:LOCALAPPDATA 'AutoMLBuild'),
    [string]$MakeNsis,
    [switch]$SkipBuild
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$BuildRoot = [IO.Path]::GetFullPath($BuildRoot)
$version = '4.0.0-beta.5'
$setup = Join-Path $BuildRoot "AutoML-Studio-$version-windows-x64-setup.exe"
# Keep older caches intact. The same interpreter name is not a runtime lock.
$inputs = 'desktop-requirements.txt','build_desktop_runtime.ps1' | ForEach-Object {
    (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot $_) -Algorithm SHA256).Hash
}
$runtimeKey = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData(
    [Text.Encoding]::UTF8.GetBytes(($inputs -join ':'))))
$runtimeRoot = Join-Path $BuildRoot ('py-' + $runtimeKey.Substring(0,16))
$runtime = Join-Path $runtimeRoot 'runtime'
$stamp = Join-Path $runtimeRoot 'runtime.sha256'
$binary = Join-Path $BuildRoot 'target\release\AutoML-Studio.exe'
if (-not $MakeNsis) {
    $MakeNsis = Join-Path $BuildRoot 'nsis-3.13\makensis.exe'
    if (-not (Test-Path -LiteralPath $MakeNsis)) {
        $MakeNsis = (Get-Command makensis.exe -CommandType Application).Source
    }
}

if (-not $SkipBuild) {
    Push-Location -LiteralPath $root
    try {
        npm.cmd ci --prefix web
        if ($LASTEXITCODE) { throw 'npm ci failed' }
        npm.cmd run build --prefix web
        if ($LASTEXITCODE) { throw 'Studio web build failed' }
        $savedFlags = $env:CARGO_ENCODED_RUSTFLAGS
        try {
            # Rust panic locations can otherwise embed the builder's Windows profile.
            $flags = $savedFlags ?? ($env:RUSTFLAGS -replace '\s+', [char]31)
            $env:CARGO_ENCODED_RUSTFLAGS = (@($flags, "--remap-path-prefix=$HOME=/build") -ne '') -join [char]31
            cargo build --manifest-path desktop/Cargo.toml --release --locked --features tauri/custom-protocol --target-dir (Join-Path $BuildRoot 'target')
            if ($LASTEXITCODE) { throw 'Studio desktop build failed' }
        } finally {
            $env:CARGO_ENCODED_RUSTFLAGS = $savedFlags
        }
        if (-not (Test-Path -LiteralPath $runtime)) {
            & "$PSScriptRoot\build_desktop_runtime.ps1" -Destination $runtime
            Set-Content -LiteralPath $stamp -Value $runtimeKey -Encoding ascii
        }
    } finally {
        Pop-Location
    }
}

if (-not (Test-Path -LiteralPath $stamp -PathType Leaf) -or
    (Get-Content -LiteralPath $stamp -Raw).Trim() -cne $runtimeKey -or
    -not (Test-Path -LiteralPath "$runtime\python.exe" -PathType Leaf)) {
    throw 'Desktop runtime is incomplete or stale. Run a full build in an empty -BuildRoot.'
}

$binaryText = [Text.Encoding]::UTF8.GetString([IO.File]::ReadAllBytes($binary))
if ($binaryText.Contains($HOME, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'The desktop binary contains a local profile path. Rebuild from a neutral directory.'
}

# Compile the exact list of installed paths into the uninstaller. Never recursively
# remove an install directory that could also contain user files or projects.
$files = [Collections.Generic.SortedDictionary[string,string]]::new([StringComparer]::OrdinalIgnoreCase)
$folders = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
$files.Add('AutoML-Studio.exe', $binary)
foreach ($path in @('pyproject.toml', 'README.md', 'web\public\index.html', 'web\public\app.js',
                    'web\public\app.css', 'benchmarks\studio_example.csv')) {
    $files.Add($path, (Join-Path $root $path))
}
foreach ($dir in 'src\harness', 'src\mlkit', 'prompts', 'schemas', 'runtime') {
    $base = if ($dir -eq 'runtime') { $runtimeRoot } else { $root }
    foreach ($item in Get-ChildItem -LiteralPath (Join-Path $base $dir) -Recurse -Force -File) {
        $path = [IO.Path]::GetRelativePath($base, $item.FullName)
        if ($path -match '\\(__pycache__|[^\\]+\.egg-info)\\|\.py[co]$') { continue }
        if ($dir -like 'src\*' -and $item.Extension -ne '.py') { continue }
        if ($dir -in 'prompts','schemas' -and $item.Extension -notin '.json','.md') { continue }
        if ($item.LinkType -or $item.Name -in '.env','auth.json','kaggle.json','.netrc') {
            throw "Unexpected release file: $path"
        }
        $files.Add($path, $item.FullName)
    }
}
foreach ($path in 'runtime\python.exe','src\harness\studio.py','src\mlkit\__init__.py','prompts\manifest.json') {
    if (-not $files.ContainsKey($path)) { throw "Missing release file: $path" }
}
$install = [Collections.Generic.List[string]]::new()
$remove = [Collections.Generic.List[string]]::new()
$lastDir = '-'
$bytes = 0L
foreach ($entry in $files.GetEnumerator()) {
    $bytes += [IO.FileInfo]::new($entry.Value).Length
    $relative = $entry.Key.Replace('$','$$')
    $folder = [IO.Path]::GetDirectoryName($relative)
    if ($folder -cne $lastDir) {
        $install.Add('SetOutPath "$INSTDIR\' + $folder + '"')
        $lastDir = $folder
        while ($folder -and $folders.Add($folder)) {
            $folder = [IO.Path]::GetDirectoryName($folder)
        }
    }
    $install.Add('File "' + $entry.Value.Replace('$','$$') + '"')
    $remove.Add('Delete "$INSTDIR\' + $relative + '"')
}
foreach ($folder in $folders | Sort-Object Length -Descending) {
    $remove.Add('RMDir "$INSTDIR\' + $folder + '"')
}
$install | Set-Content -LiteralPath "$BuildRoot\install-files.nsh" -Encoding utf8BOM
$remove | Set-Content -LiteralPath "$BuildRoot\remove-files.nsh" -Encoding utf8BOM
Write-Host "Packaging $($files.Count) files ($([Math]::Ceiling($bytes / 1MB)) MiB)"
# Refuse an in-place overlay when this file set could leave stale modules behind.
$payload = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData(
    [Text.Encoding]::UTF8.GetBytes(($files.Keys -join "|"))))
$defines = @("/DPAYLOAD=$payload", "/DVERSION=$version", "/DOUTPUT=$setup", "/DBUILD=$BuildRoot",
             "/DAPP_ICON=$root\desktop\icons\icon.ico", "/DSIZE_KB=$([Math]::Ceiling($bytes / 1KB))")
& $MakeNsis /NOCD /V2 /INPUTCHARSET UTF8 @defines "$PSScriptRoot\desktop-installer.nsi"
if ($LASTEXITCODE) { throw 'NSIS build failed' }
$output = Get-Item -LiteralPath $setup
if ($output.Length -lt 100KB -or $output.Length -ge 2GB -or $output.VersionInfo.ProductVersion -ne $version) {
    throw 'Unexpected installer size or product version'
}
$output | Select-Object FullName,Length,@{Name='SHA256'; Expression={(Get-FileHash -LiteralPath $_.FullName).Hash}}
