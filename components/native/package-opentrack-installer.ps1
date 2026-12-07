param(
    [Parameter(Mandatory=$true)][string]$InnoCompiler,
    [string]$SourceArchive,
    [string]$Profile,
    [string]$CompiledModel
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$dist = Join-Path $root 'dist'
$name = 'OpenTrack-NeuralTrack-Windows-x64'
$setup = 'OpenTrack-NeuralTrack-Setup-Windows-x64.exe'
if (!$SourceArchive) { $SourceArchive = Join-Path $dist "$name.zip" }
if (!$Profile) { $Profile = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'opentrack-2.3\WT.ini' }
$InnoCompiler = (Resolve-Path -LiteralPath $InnoCompiler).Path
$profileInfo = Get-Item -LiteralPath $Profile
if ($profileInfo.Extension -ne '.ini' -or $profileInfo.Name -match '^[Dd]efault\.ini$') {
    throw 'Provide a named OpenTrack profile .ini other than default.ini.'
}

$stage = Join-Path (Join-Path $root '.cache') ("installer-" + [guid]::NewGuid().ToString('N'))
try {
    Expand-Archive -LiteralPath $SourceArchive -DestinationPath $stage
    $app = Join-Path $stage $name
    if (!(Test-Path -LiteralPath "$app\opentrack.exe")) { throw 'Missing integrated OpenTrack in the source ZIP.' }

    $data = [IO.File]::ReadAllText($profileInfo.FullName)
    $modulePattern = '(?m)^tracker-dll=(?:udp|neuralnet)(?=\r?$)'
    if ([regex]::Matches($data, $modulePattern).Count -ne 1) { throw 'The source profile must select UDP or NeuralNet Tracker.' }
    $data = $data -replace $modulePattern,'tracker-dll=neuralnet'
    $newline = [Environment]::NewLine
    $model = 'head-pose-0.5-small.onnx'
    $settings = [ordered]@{
        'posenet-file' = $model
        'execution-provider' = 'auto_npu'
        'internal-filter-enabled' = 'false'
    }
    $section = [regex]::new('(?m)^\[neuralnet-tracker\](?=\r?$)')
    if (!$section.IsMatch($data)) { $data = $data.TrimEnd() + $newline + $newline + '[neuralnet-tracker]' + $newline }
    foreach ($key in $settings.Keys) {
        $pattern = '(?m)^' + [regex]::Escape($key) + '=[^\r\n]*'
        $line = "$key=$($settings[$key])"
        if ($data -match $pattern) { $data = $data -replace $pattern,$line }
        else { $data = $section.Replace($data, '[neuralnet-tracker]' + $newline + $line, 1) }
    }
    [IO.File]::WriteAllText((Join-Path "$app\ini" $profileInfo.Name), $data, [Text.UTF8Encoding]::new($false))
    Set-Content -LiteralPath "$app\globals.ini" -Encoding ascii -Value @('[General]', "settings-filename=$($profileInfo.Name)")
    Set-Content -LiteralPath "$app\neuraltrack-install.marker" -Encoding ascii -Value 'OpenTrack NeuralTrack installed edition'

    # Keep the default pose estimator and required localizer. The full ZIP retains optional models.
    Get-ChildItem -LiteralPath "$app\modules\models" -File -Filter 'head-pose-*.onnx' |
        Where-Object Name -ne $model | Remove-Item

    if ($CompiledModel) {
        $artifact = Get-Item -LiteralPath $CompiledModel
        if ($artifact.Name -notmatch '^[a-f0-9]{64}\.compiled\.onnx$') { throw 'Provide the original keyed compiled model filename.' }
        New-Item -ItemType Directory -Force "$app\npu-cache" | Out-Null
        Copy-Item -LiteralPath $artifact.FullName -Destination "$app\npu-cache"
    }

    & $InnoCompiler "/DPayloadDir=$app" "/DOutputPath=$stage" (Join-Path $PSScriptRoot 'opentrack-installer.iss')
    if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed: $LASTEXITCODE" }
    $built = Join-Path $stage $setup
    $target = Join-Path $dist $setup
    if ([IO.File]::Exists($target)) { [IO.File]::Replace($built, $target, [NullString]::Value) }
    else { [IO.File]::Move($built, $target) }
    Get-Item -LiteralPath $target | Select-Object FullName, Length
} finally {
    if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
}
