param(
    [string]$UcrtBin = 'D:\msys64\ucrt64\bin',
    [string]$WindowsMLDir,
    [string]$OutputDirectory,
    [ValidateRange(1, 64)][int]$Parallel = 8
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$install = Join-Path $root 'external\opentrack\build\install'
if (!$OutputDirectory) { $OutputDirectory = Join-Path $root 'dist' }
$OutputDirectory = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
if (!$WindowsMLDir) {
    $WindowsMLDir = Join-Path $root 'deps\winml'
    if (!(Test-Path -LiteralPath $WindowsMLDir)) {
        $WindowsMLDir = Join-Path $root 'deps\Microsoft.Windows.AI.MachineLearning.2.5.96'
    }
}
$WindowsMLDir = (Resolve-Path -LiteralPath $WindowsMLDir).Path
$UcrtBin = (Resolve-Path -LiteralPath $UcrtBin).Path
$ucrt = Split-Path -Parent $UcrtBin

& (Join-Path $PSScriptRoot 'build-opentrack.ps1') -UcrtBin $UcrtBin -WindowsMLDir $WindowsMLDir -Parallel $Parallel -PortableBuild

$name = 'OpenTrack-NeuralTrack-Windows-x64'
$destination = Join-Path $OutputDirectory "$name.zip"
$scratch = Join-Path (Join-Path $root '.cache') ("opentrack-package-" + [guid]::NewGuid().ToString('N'))
$stage = Join-Path $scratch $name
New-Item -ItemType Directory -Force "$stage\ini", "$stage\licenses" | Out-Null
try {
    foreach ($file in @('opentrack.exe', 'opentrack-winml-compile.exe', 'onnxruntime.dll',
                        'Microsoft.Windows.AI.MachineLearning.dll', 'portable.txt', 'doc', 'i18n', 'modules', 'platforms')) {
        Copy-Item -LiteralPath (Join-Path $install $file) -Destination $stage -Recurse
    }
    Get-ChildItem -LiteralPath $install -File -Filter 'opentrack-*.dll' |
        Copy-Item -Destination $stage
    # Keep shared runtime DLLs beside the executable so both it and the loaded plugins can resolve them.
    Get-ChildItem -LiteralPath "$stage\modules" -File -Filter 'libopencv_*.dll' |
        Move-Item -Destination $stage

    @(
        '[modules]',
        'tracker-dll=neuralnet',
        '',
        '[opentrack-ui]',
        'use-system-tray=true',
        '',
        '[neuralnet-tracker]',
        'force-resolution=5',
        'force-fps=1',
        'camera-auto-exposure=true',
        'internal-filter-enabled=false'
    ) | Set-Content -LiteralPath "$stage\ini\default.ini" -Encoding ASCII

    $objdump = Join-Path $UcrtBin 'objdump.exe'
    $queue = [System.Collections.Generic.Queue[string]]::new()
    $seen = @{}
    Get-ChildItem -LiteralPath $stage -Recurse -File |
        Where-Object Extension -In @('.exe', '.dll') | ForEach-Object {
            $seen[$_.Name] = $true
            $queue.Enqueue($_.FullName)
        }
    while ($queue.Count) {
        $parent = $queue.Dequeue()
        $records = & $objdump -p $parent
        if ($LASTEXITCODE -ne 0) { throw "Cannot inspect PE imports in $parent" }
        foreach ($record in $records) {
            if ($record -notmatch '^\s*DLL Name:\s*(.+\.dll)\s*$') { continue }
            $dll = $Matches[1]
            if ($seen.ContainsKey($dll)) { continue }
            $seen[$dll] = $true
            $dependency = @((Join-Path $install $dll), (Join-Path $UcrtBin $dll)) |
                Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
            if ($dependency) {
                $target = Join-Path $stage $dll
                Copy-Item -LiteralPath $dependency -Destination $target
                $queue.Enqueue($target)
            } elseif ($dll -notmatch '^(api|ext)-ms-win-' -and
                      !(Test-Path -LiteralPath (Join-Path "$env:SystemRoot\System32" $dll))) {
                throw "Missing dependency $dll, required by $parent"
            }
        }
    }

    Copy-Item -LiteralPath "$WindowsMLDir\license.txt" -Destination "$stage\licenses\WindowsML-license.txt"
    Copy-Item -LiteralPath "$WindowsMLDir\ThirdPartyNotices.txt" -Destination "$stage\licenses\WindowsML-ThirdPartyNotices.txt"
    foreach ($pkg in @('gcc', 'libgcc', 'qt6-base', 'opencv5')) {
        $notice = Join-Path $ucrt "share\licenses\$pkg"
        if (Test-Path -LiteralPath $notice) { Copy-Item -LiteralPath $notice -Destination "$stage\licenses" -Recurse }
    }
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'OPENTRACK.md') -Destination "$stage\README.md"

    New-Item -ItemType Directory -Force $OutputDirectory | Out-Null
    $zip = Join-Path $scratch "$name.zip"
    Compress-Archive -LiteralPath $stage -DestinationPath $zip
    if ([IO.File]::Exists($destination)) {
        [IO.File]::Replace($zip, $destination, [NullString]::Value)
    } else {
        [IO.File]::Move($zip, $destination)
    }
    Write-Output "Portable OpenTrack ZIP: $destination"
} finally {
    Remove-Item -LiteralPath $scratch -Recurse -Force
}
