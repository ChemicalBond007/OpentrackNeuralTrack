param(
    [string]$UcrtBin = 'D:\msys64\ucrt64\bin',
    [switch]$Test,
    [switch]$DesktopTest,
    [switch]$Run
)

$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$build = Join-Path $root '.cache\freetrack-sim'
$env:TEMP = Join-Path $root '.cache\tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $env:TEMP -ErrorAction Stop | Out-Null
$env:PATH = "$UcrtBin;$env:PATH"
$cmake = Join-Path $UcrtBin 'cmake.exe'

& $cmake -S $PSScriptRoot -B $build -G Ninja '-DCMAKE_BUILD_TYPE=Release' "-DCMAKE_CXX_COMPILER=$UcrtBin/g++.exe"
if ($LASTEXITCODE -ne 0) { throw 'Simulator configure failed.' }
& $cmake --build $build --parallel 8
if ($LASTEXITCODE -ne 0) { throw 'Simulator build failed.' }
if ($Test) {
    & (Join-Path $UcrtBin 'ctest.exe') --test-dir $build --output-on-failure
    if ($LASTEXITCODE -ne 0) { throw 'Simulator tests failed.' }
}
if ($DesktopTest) {
    $desktop = Join-Path $build 'freetrack-sim-ui-tests.exe'
    if (!(Test-Path -LiteralPath $desktop)) { throw 'The desktop test requires Qt 6 Test.' }
    & $desktop
    if ($LASTEXITCODE -ne 0) { throw 'Simulator desktop test failed.' }
}
if ($Run) {
    $sim = Start-Process -FilePath (Join-Path $build 'freetrack-sim.exe') -Wait -PassThru -ErrorAction Stop
    if ($sim.ExitCode -ne 0) { throw "Simulator exited with code $($sim.ExitCode)." }
}
