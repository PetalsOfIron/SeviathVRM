; SPDX-License-Identifier: GPL-3.0-or-later
; The installer of SeviathVRM for Windows (Inno Setup, free). It installs the program only: the AI tools are large and have their own licences, so
; they are not inside it; the program downloads them when you press a button (File, Downloads). Build it with `installer\build.cmd`.

#define AppName "SeviathVRM"
#define AppVersion "0.1.0"
#define AppExe "seviathvrm.exe"

[Setup]
AppId={{B7A4D2E1-3C95-4F60-8E12-7A9D5C0B6F38}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=SeviathVRM
AppPublisherURL=https://github.com/PetalsOfIron/seviathvrm
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
UninstallDisplayIcon={app}\{#AppExe}
OutputDir=..\target\installer
OutputBaseFilename=SeviathVRM-Setup-{#AppVersion}
SetupIconFile=..\assets\seviath.ico
LicenseFile=..\COPYING
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
WizardStyle=modern
DisableProgramGroupPage=yes

[Tasks]
Name: "desktopicon"; Description: "A shortcut on the desktop"; GroupDescription: "Shortcuts:"; Flags: unchecked

[Files]
Source: "..\target\release\{#AppExe}"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\COPYING"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\docs\virtual-camera.md"; DestDir: "{app}\docs"; Flags: ignoreversion
Source: "..\animations\*.sevanim"; DestDir: "{app}\animations"; Flags: ignoreversion skipifsourcedoesntexist

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "Start {#AppName}"; Flags: nowait postinstall skipifsilent
