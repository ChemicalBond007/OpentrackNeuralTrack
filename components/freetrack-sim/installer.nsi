Target amd64-unicode
!include "x64.nsh"

Name "FreeTrack Studio"
OutFile "${InstallerFile}"
Icon "assets\freetrack-studio.ico"
InstallDir "$LOCALAPPDATA\Programs\FreeTrack Studio"
RequestExecutionLevel user
SetCompressor /SOLID lzma
SetCompressorDictSize 64

!define UninstallKey "Software\Microsoft\Windows\CurrentVersion\Uninstall\FreeTrackStudio"

Page instfiles
UninstPage uninstConfirm
UninstPage instfiles

Function .onInit
    ${IfNot} ${IsNativeAMD64}
        MessageBox MB_OK|MB_ICONSTOP "FreeTrack Studio requires an AMD64 (x64) Windows PC." /SD IDOK
        SetErrorLevel 1
        Quit
    ${EndIf}
    SetRegView 64
    SetShellVarContext current
FunctionEnd

Function un.onInit
    SetRegView 64
    SetShellVarContext current
FunctionEnd

Section "FreeTrack Studio"
    SetOutPath "$INSTDIR"
    File /r "${PayloadDir}\*"
    WriteUninstaller "$INSTDIR\Uninstall.exe"
    CreateShortcut "$SMPROGRAMS\FreeTrack Studio.lnk" "$INSTDIR\FreeTrack-Studio.exe"
    WriteRegStr HKCU "${UninstallKey}" "DisplayName" "FreeTrack Studio"
    WriteRegStr HKCU "${UninstallKey}" "DisplayIcon" "$INSTDIR\FreeTrack-Studio.exe"
    WriteRegStr HKCU "${UninstallKey}" "InstallLocation" "$INSTDIR"
    WriteRegStr HKCU "${UninstallKey}" "UninstallString" '$\"$INSTDIR\Uninstall.exe$\"'
    WriteRegDWORD HKCU "${UninstallKey}" "NoModify" 1
    WriteRegDWORD HKCU "${UninstallKey}" "NoRepair" 1
SectionEnd

Section "Uninstall"
    Delete "$INSTDIR\FreeTrack-Studio.exe"
    IfFileExists "$INSTDIR\FreeTrack-Studio.exe" 0 +4
        MessageBox MB_OK|MB_ICONSTOP "Close FreeTrack Studio before uninstalling." /SD IDOK
        SetErrorLevel 1
        Abort
    !include "${UninstallPayload}"
    Delete "$INSTDIR\Uninstall.exe"
    Delete "$SMPROGRAMS\FreeTrack Studio.lnk"
    DeleteRegKey HKCU "${UninstallKey}"
    RMDir "$INSTDIR"
SectionEnd
