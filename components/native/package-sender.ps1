param(
    [string]$UcrtBin = 'D:\msys64\ucrt64\bin',
    [string]$WindowsMLDir,
    [string]$OutputDirectory,
    [ValidateRange(1, 64)][int]$Parallel = 8
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$source = Join-Path $root 'external\opentrack'
$build = Join-Path $source 'build'
$install = Join-Path $build 'install'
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
$name = 'NeuralTrack-UDP-Windows-x64'
$zipPath = Join-Path $OutputDirectory "$name.zip"

& (Join-Path $PSScriptRoot 'build-opentrack.ps1') -UcrtBin $UcrtBin -WindowsMLDir $WindowsMLDir `
    -Parallel $Parallel -PortableBuild

$scratch = Join-Path (Join-Path $root '.cache') ("sender-" + [guid]::NewGuid().ToString('N'))
$stage = Join-Path $scratch $name
New-Item -ItemType Directory -Force $stage, "$stage\modules", "$stage\platforms", "$stage\ini", "$stage\licenses" | Out-Null
try {
    $env:PATH = "$UcrtBin;$env:PATH"
    $windres = Join-Path $UcrtBin 'windres.exe'
    $resObj = Join-Path $scratch 'sender.res.o'
    & $windres --include-dir $PSScriptRoot (Join-Path $PSScriptRoot 'sender.rc') -O coff -o $resObj
    if ($LASTEXITCODE -ne 0) { throw 'Sender resource build failed.' }

    $gcc = Join-Path $UcrtBin 'g++.exe'
    $qt = Join-Path $ucrt 'include\qt6'
    & $gcc -std=c++20 -O2 -Wall -Wextra -Werror -mwindows `
        "-I$source" "-I$build" "-I$qt" "-I$qt/QtCore" "-I$qt/QtGui" "-I$qt/QtWidgets" "-I$qt/QtNetwork" `
        (Join-Path $PSScriptRoot 'sender.cpp') $resObj "-L$build/api" "-L$build/compat" `
        -lopentrack-api -lopentrack-compat -lws2_32 -lQt6Widgets -lQt6Gui -lQt6Network -lQt6Core -o "$stage\NeuralTrack-UDP.exe"
    if ($LASTEXITCODE -ne 0) { throw 'Sender build failed.' }

    foreach ($file in @('opentrack-winml-compile.exe', 'onnxruntime.dll', 'Microsoft.Windows.AI.MachineLearning.dll',
                         'portable.txt', 'modules\opentrack-tracker-neuralnet.dll',
                         'modules\opentrack-video-opencv.dll', 'platforms\qwindows.dll')) {
        Copy-Item -LiteralPath (Join-Path $install $file) -Destination (Join-Path $stage $file)
    }
    Copy-Item -LiteralPath "$install\modules\models" -Destination "$stage\modules" -Recurse
    @(
        '[neuralnet-tracker]',
        'force-resolution=5',
        'force-fps=1',
        'camera-auto-exposure=true',
        'internal-filter-enabled=false'
    ) | Set-Content -LiteralPath "$stage\ini\default.ini" -Encoding ASCII

    # Walk direct PE imports, including the camera/tracker/Qt plugins which
    # are loaded by path rather than imported by the main executable.
    $objdump = Join-Path $UcrtBin 'objdump.exe'
    $queue = [System.Collections.Generic.Queue[string]]::new()
    Get-ChildItem -LiteralPath $stage -Recurse -File |
        Where-Object Extension -In @('.exe', '.dll') | ForEach-Object { $queue.Enqueue($_.FullName) }
    $seen = @{}
    while ($queue.Count) {
        $parent = $queue.Dequeue()
        $records = & $objdump -p $parent
        if ($LASTEXITCODE -ne 0) { throw "Cannot inspect PE imports in $parent" }
        foreach ($record in $records) {
            if ($record -notmatch '^\s*DLL Name:\s*(.+\.dll)\s*$') { continue }
            $dll = $Matches[1]
            if ($seen.ContainsKey($dll)) { continue }
            $seen[$dll] = $true
            $target = Join-Path $stage $dll
            if (Test-Path -LiteralPath $target) { continue }
            $dependency = @((Join-Path $install $dll), (Join-Path $UcrtBin $dll)) |
                Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
            if ($dependency) {
                Copy-Item -LiteralPath $dependency -Destination $target
                $queue.Enqueue($target)
            } elseif ($dll -notmatch '^(api|ext)-ms-win-' -and
                      !(Test-Path -LiteralPath (Join-Path "$env:SystemRoot\System32" $dll))) {
                throw "Missing dependency $dll, required by $parent"
            }
        }
    }

    Copy-Item -LiteralPath "$install\doc\OPENTRACK-LICENSING.txt", "$install\doc\3rdparty-notices" `
        -Destination "$stage\licenses" -Recurse
    Copy-Item -LiteralPath "$WindowsMLDir\license.txt" -Destination "$stage\licenses\WindowsML-license.txt"
    Copy-Item -LiteralPath "$WindowsMLDir\ThirdPartyNotices.txt" -Destination "$stage\licenses\WindowsML-ThirdPartyNotices.txt"
    foreach ($pkg in @('gcc', 'libgcc', 'qt6-base', 'opencv5')) {
        $notice = Join-Path $ucrt "share\licenses\$pkg"
        if (Test-Path -LiteralPath $notice) { Copy-Item -LiteralPath $notice -Destination "$stage\licenses" -Recurse }
    }
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'SENDER.md') -Destination "$stage\README.md"
    New-Item -ItemType Directory -Force $OutputDirectory | Out-Null
    $zip = Join-Path $scratch "$name.zip"
    Compress-Archive -LiteralPath $stage -DestinationPath $zip
    if ([IO.File]::Exists($zipPath)) {
        [IO.File]::Replace($zip, $zipPath, [NullString]::Value)
    } else {
        [IO.File]::Move($zip, $zipPath)
    }
    Write-Output "Portable ZIP: $zipPath"
} finally {
    if (Test-Path -LiteralPath $scratch) { Remove-Item -LiteralPath $scratch -Recurse -Force }
}
