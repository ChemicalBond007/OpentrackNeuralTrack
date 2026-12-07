#ifndef PayloadDir
  #error PayloadDir must be supplied by package-opentrack-installer.ps1
#endif
#ifndef OutputPath
  #error OutputPath must be supplied by package-opentrack-installer.ps1
#endif

[Setup]
AppId={{8977AA18-D43F-4F0F-B891-E5B8C842F9D6}
AppName=OpenTrack NeuralTrack
AppVersion=1.0
DefaultDirName={localappdata}\Programs\OpenTrack NeuralTrack
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64os
ArchitecturesInstallIn64BitMode=x64os
OutputDir={#OutputPath}
OutputBaseFilename=OpenTrack-NeuralTrack-Setup-Windows-x64
Compression=lzma2/ultra64
SolidCompression=yes
LZMANumBlockThreads=1
InternalCompressLevel=ultra64
UninstallDisplayIcon={app}\opentrack.exe
CloseApplications=yes
RestartApplications=no
WizardStyle=modern

[Files]
Source: "{#PayloadDir}\*"; DestDir: "{app}"; Excludes: "ini\*,globals.ini"; Flags: ignoreversion recursesubdirs createallsubdirs
; The portable build writes profiles and global settings next to the executable.
Source: "{#PayloadDir}\ini\*.ini"; DestDir: "{app}\ini"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#PayloadDir}\globals.ini"; DestDir: "{app}"; Flags: onlyifdoesntexist uninsneveruninstall

[Icons]
Name: "{userprograms}\OpenTrack NeuralTrack"; Filename: "{app}\opentrack.exe"; WorkingDir: "{app}"

[Run]
Filename: "{app}\opentrack.exe"; Description: "Launch OpenTrack NeuralTrack"; Flags: nowait postinstall skipifsilent

[Code]
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  InstallDir: String;
begin
  InstallDir := ExpandConstant('{app}');
  if FileExists(InstallDir + '\opentrack.exe') and
     not FileExists(InstallDir + '\neuraltrack-install.marker') then
    Result := 'This folder already contains another OpenTrack installation. Choose a different folder.'
  else
    Result := '';
end;
