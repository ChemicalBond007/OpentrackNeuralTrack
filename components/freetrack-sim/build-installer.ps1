param(
    [string]$UcrtBin = 'D:\msys64\ucrt64\bin',
    [string]$MakeNsis
)

$ErrorActionPreference = 'Stop'
$UcrtBin = (Resolve-Path -LiteralPath $UcrtBin).Path
if (!$MakeNsis) { $MakeNsis = Join-Path $UcrtBin 'makensis.exe' }
$MakeNsis = (Resolve-Path -LiteralPath $MakeNsis).Path
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$output = Join-Path $root 'dist\FreeTrack-Studio-Setup-Windows-x64.exe'
$stage = Join-Path $root ('.cache\tmp\freetrack-installer-' + [guid]::NewGuid())
$payload = Join-Path $stage 'payload'
$setup = Join-Path $stage (Split-Path -Leaf $output)
$uninstall = Join-Path $stage 'uninstall-payload.nsh'
$env:PATH = "$UcrtBin;$env:PATH"

try {
    & (Join-Path $PSScriptRoot 'package.ps1') -UcrtBin $UcrtBin -OutputDirectory $payload
    $app = Join-Path $payload 'FreeTrack-Studio.exe'
    & (Join-Path $UcrtBin 'strip.exe') --strip-unneeded $app
    if ($LASTEXITCODE -ne 0) { throw 'Could not strip the staged executable.' }

    # Delete only files owned by the installer; keep anything the user added.
    $entries = Get-ChildItem -LiteralPath $payload -Recurse -File | Sort-Object FullName
    $commands = foreach ($entry in $entries) {
        if ($entry.FullName -eq $app) { continue }
        'Delete "$INSTDIR\{0}"' -f $entry.FullName.Substring($payload.Length + 1)
    }
    $commands += Get-ChildItem -LiteralPath $payload -Recurse -Directory |
        Sort-Object { $_.FullName.Length } -Descending |
        ForEach-Object { 'RMDir "$INSTDIR\{0}"' -f $_.FullName.Substring($payload.Length + 1) }
    Set-Content -LiteralPath $uninstall -Encoding Ascii -Value $commands

    & $MakeNsis "/DInstallerFile=$setup" "/DPayloadDir=$payload" "/DUninstallPayload=$uninstall" (Join-Path $PSScriptRoot 'installer.nsi')
    if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath $setup -PathType Leaf)) {
        throw 'AMD64 installer build failed. Use an NSIS compiler with amd64-unicode support.'
    }
    New-Item -ItemType Directory -Force (Split-Path -Parent $output) | Out-Null
    Move-Item -LiteralPath $setup -Destination $output -Force
    Write-Output "Installer: $output ($((Get-Item -LiteralPath $output).Length) bytes)"
} finally {
    if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
}
