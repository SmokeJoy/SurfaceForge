; SurfaceForge Studio Windows Beta Candidate — Inno Setup 6 Template (per-user install)
#define MyAppName "SurfaceForge Studio"
#define MyAppVersion "0.7.1b1"
#define MyAppPublisher "NoLimits3D"
#define MyAppURL "https://github.com/SmokeJoy/SurfaceForge"
#define MyAppExeName "SurfaceForgeStudio.exe"

[Setup]
AppId={{8D6E4A7C-9E3A-4C6B-A79D-0F11E90B0701}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
DefaultDirName={localappdata}\Programs\SurfaceForgeStudio
DefaultGroupName=SurfaceForge Studio
AllowNoIcons=yes
PrivilegesRequired=lowest
OutputDir=..\dist\installer
OutputBaseFilename=SurfaceForgeStudio-0.7.1b1-win64-setup
SetupIconFile=..\desktop\assets\surfaceforge_icon.ico
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Languages]
Name: "italian"; MessagesFile: "compiler:Languages\Italian.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\SurfaceForgeStudio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"
Name: "{group}\Disinstalla {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
