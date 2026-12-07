param(
    [string]$UcrtBin = 'D:\msys64\ucrt64\bin',
    [string]$OutputDirectory
)

$ErrorActionPreference = 'Stop'
$UcrtBin = (Resolve-Path -LiteralPath $UcrtBin).Path
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$output = if ($OutputDirectory) {
    $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
} else {
    Join-Path $root 'dist\FreeTrack-Studio-Windows-x64'
}
& (Join-Path $PSScriptRoot 'build-and-run.ps1') -UcrtBin $UcrtBin

$exe = Join-Path $root '.cache\freetrack-sim\freetrack-sim.exe'
$qtpaths = Join-Path $UcrtBin 'qtpaths6.exe'
$plugins = & $qtpaths --query QT_INSTALL_PLUGINS
if ($LASTEXITCODE -ne 0 -or !$plugins) { throw 'Could not locate Qt plugins.' }
$platform = Join-Path $plugins 'platforms\qwindows.dll'
$objdump = Join-Path $UcrtBin 'objdump.exe'

# Follow PE imports from both the executable and the dynamically loaded Qt
# platform plugin, including MSYS2 dependencies that Qt's deploy tool may miss.
$pending = New-Object 'System.Collections.Generic.Queue[string]'
$libraries = @{}
$pending.Enqueue($exe)
$pending.Enqueue($platform)
while ($pending.Count) {
    $path = $pending.Dequeue()
    $imports = & $objdump -p $path | Select-String '^\s*DLL Name:\s*(\S+)\s*$'
    if ($LASTEXITCODE -ne 0) { throw "Could not inspect imports of $path." }
    foreach ($import in $imports) {
        $name = $import.Matches[0].Groups[1].Value
        if ($libraries.ContainsKey($name)) { continue }
        if ($name -match '^(api|ext)-ms-win-' -or
            (Test-Path -LiteralPath (Join-Path $env:SystemRoot "System32\$name"))) { continue }
        $dependency = Join-Path $UcrtBin $name
        if (!(Test-Path -LiteralPath $dependency -PathType Leaf)) { throw "Missing dependency: $name (imported by $path)." }
        $libraries[$name] = $dependency
        $pending.Enqueue($dependency)
    }
}

New-Item -ItemType Directory -Force (Join-Path $output 'platforms') | Out-Null
Copy-Item -LiteralPath $exe -Destination (Join-Path $output 'FreeTrack-Studio.exe') -Force
Copy-Item -LiteralPath $platform -Destination (Join-Path $output 'platforms') -Force
foreach ($library in $libraries.Values) {
    Copy-Item -LiteralPath $library -Destination $output -Force
}
Set-Content -LiteralPath (Join-Path $output 'qt.conf') -Encoding Ascii -Value '[Paths]', 'Prefix=.', 'Plugins=.'
Write-Output "Double-click: $(Join-Path $output 'FreeTrack-Studio.exe')"
