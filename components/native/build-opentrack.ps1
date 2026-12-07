param(
    [string]$UcrtBin = 'D:\msys64\ucrt64\bin',
    [string]$WindowsMLDir,
    [ValidateRange(1, 64)][int]$Parallel = 8,
    [switch]$PortableBuild
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$source = Join-Path $root 'external\opentrack'
$build = Join-Path $source 'build'
$install = Join-Path $build 'install'
$patch = Join-Path $PSScriptRoot 'opentrack-winml.patch'
$revision = 'd01c3a2ea356ddde44b100014b7cc4df36b856df'

if (!$WindowsMLDir) {
    $WindowsMLDir = Join-Path $root 'deps\winml'
    if (!(Test-Path -LiteralPath $WindowsMLDir)) {
        $WindowsMLDir = Join-Path $root 'deps\Microsoft.Windows.AI.MachineLearning.2.5.96'
    }
}
$WindowsMLDir = (Resolve-Path -LiteralPath $WindowsMLDir).Path

$env:PATH = "$UcrtBin;$env:PATH"
$env:TEMP = Join-Path $root '.cache\tmp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path $root '.cache\pip'
New-Item -ItemType Directory -Force $env:TEMP, $env:PIP_CACHE_DIR | Out-Null

$head = git -C $source rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $head -ne $revision) {
    throw "Expected OpenTrack revision $revision in $source"
}

git -C $source apply --reverse --check --quiet $patch
if ($LASTEXITCODE -ne 0) {
    git -C $source apply --check $patch
    if ($LASTEXITCODE -ne 0) { throw 'OpenTrack patch does not apply cleanly. No changes were made.' }
    git -C $source apply $patch
    if ($LASTEXITCODE -ne 0) { throw 'Could not apply the OpenTrack patch.' }
}

$cmake = Join-Path $UcrtBin 'cmake.exe'
$releaseFlags = @()
if ($PortableBuild) {
    # Upstream supplies -march=native on the first GNU configure.
    $releaseFlags = @('-D__otr_compile_flags_set:INTERNAL=TRUE',
        '-DCMAKE_C_FLAGS=-Wall -Wextra -Wpedantic', '-DCMAKE_CXX_FLAGS=-Wall -Wextra -Wpedantic',
        '-DCMAKE_C_FLAGS_RELEASE=-O3 -march=x86-64', '-DCMAKE_CXX_FLAGS_RELEASE=-O3 -march=x86-64')
}
# PowerShell 5.1 turns redirected native stderr into error records even on
# exit 0. CMake also uses stderr for ordinary status messages.
$ErrorActionPreference = 'Continue'
& $cmake -B $build -S $source -G Ninja `
    '-DCMAKE_BUILD_TYPE=Release' `
    "-DCMAKE_C_COMPILER=$UcrtBin/gcc.exe" `
    "-DCMAKE_CXX_COMPILER=$UcrtBin/g++.exe" `
    "-DCMAKE_INSTALL_PREFIX=$install" `
    '-DOPENTRACK_USE_WINDOWS_ML=ON' `
    '-DOPENTRACK_UPDATE_TRANSLATIONS=OFF' `
    "-DWindowsML_DIR=$WindowsMLDir" @releaseFlags
if ($LASTEXITCODE -ne 0) { throw 'OpenTrack configure failed.' }

& $cmake --build $build --parallel $Parallel
if ($LASTEXITCODE -ne 0) { throw 'OpenTrack build failed.' }
& $cmake --install $build
if ($LASTEXITCODE -ne 0) { throw 'OpenTrack install failed.' }
$ErrorActionPreference = 'Stop'

$required = @(
    'opentrack.exe', 'opentrack-winml-compile.exe', 'onnxruntime.dll', 'Microsoft.Windows.AI.MachineLearning.dll',
    'modules\opentrack-tracker-neuralnet.dll', 'modules\models\head-localizer.onnx',
    'modules\models\head-pose-0.5-small.onnx', 'modules\models\head-pose-0.5-big.onnx',
    'modules\models\head-pose-0.2-small.onnx', 'modules\models\head-pose-0.2-big.onnx'
)
foreach ($item in $required) {
    if (!(Test-Path -LiteralPath (Join-Path $install $item) -PathType Leaf)) {
        throw "Install missing $item"
    }
}
Write-Output "OpenTrack installed in $install"
