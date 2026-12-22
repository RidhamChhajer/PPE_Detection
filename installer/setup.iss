#ifndef ReleaseVersion
  #error ReleaseVersion must be provided by the build script
#endif
#ifndef PayloadDir
  #error PayloadDir must be provided by the build script
#endif
#ifndef BuildOutput
  #error BuildOutput must be provided by the build script
#endif

[Setup]
AppId={{CB5C76B3-E499-46FF-8FFC-5A6A3EC92DB2}
AppName=PPE Detection System
AppVersion={#ReleaseVersion}
AppPublisher=Bekaert PPE Monitoring Project
DefaultDirName={autopf}\PPE Detection
DefaultGroupName=PPE Detection
OutputDir={#BuildOutput}
OutputBaseFilename=PPE_Detection_Setup
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
PrivilegesRequired=admin
WizardStyle=modern
Compression=lzma2
SolidCompression=yes
CloseApplications=yes
SetupLogging=yes
UninstallDisplayIcon={app}\PPE Detection.exe

[Tasks]
Name: desktopicon; Description: "Create a desktop shortcut"; Flags: checkedonce
Name: autostart; Description: "Start the application when I sign in"; Flags: unchecked

[Dirs]
Name: "{commonappdata}\PPE Detection"; Permissions: users-modify; Flags: uninsneveruninstall

[Files]
Source: "{#PayloadDir}\PPE Detection.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#PayloadDir}\release\*"; DestDir: "{app}\releases\{#ReleaseVersion}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\PPE Detection"; Filename: "{app}\PPE Detection.exe"
Name: "{autodesktop}\PPE Detection"; Filename: "{app}\PPE Detection.exe"; Tasks: desktopicon
Name: "{commonstartup}\PPE Detection"; Filename: "{app}\PPE Detection.exe"; Tasks: autostart

[UninstallDelete]
Type: filesandordirs; Name: "{app}\releases"
Type: files; Name: "{app}\active-release.json"

[Run]
Filename: "{app}\PPE Detection.exe"; Description: "Open PPE Detection"; Flags: postinstall nowait skipifsilent runasoriginaluser

[Code]
function ServiceClosed(): Boolean;
var
  ResultCode: Integer;
begin
  Result := Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
    '-NoProfile -NonInteractive -Command "if (Get-NetTCPConnection -LocalPort 8876 -State Listen -ErrorAction SilentlyContinue) { exit 1 }; exit 0"',
    '', SW_HIDE, ewWaitUntilTerminated, ResultCode) and (ResultCode = 0);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  if not ServiceClosed() then
    Result := 'Exit PPE Detection and close its local service before continuing.';
end;

function InitializeUninstall(): Boolean;
begin
  Result := ServiceClosed();
  if not Result then
    MsgBox('Exit PPE Detection before uninstalling. Factory data will be preserved.', mbInformation, MB_OK);
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  ReleaseDir: String;
  DataDir: String;
  ResultCode: Integer;
begin
  if CurStep = ssPostInstall then begin
    ReleaseDir := ExpandConstant('{app}\releases\{#ReleaseVersion}');
    DataDir := ExpandConstant('{commonappdata}\PPE Detection');
    WizardForm.StatusLabel.Caption := 'Installing and verifying the private AI runtime. This may take several minutes...';
    if not ExecAndLogOutput(ReleaseDir + '\runtime\python.exe', '"' + ReleaseDir + '\bootstrap.py" --data "' + DataDir + '"', ReleaseDir, SW_HIDE, ewWaitUntilTerminated, ResultCode, nil) then
      RaiseException('Could not run the private runtime setup. Previous release was not changed.');
    if ResultCode <> 0 then
      RaiseException('The runtime setup did not complete. Check the setup window or log and retry. Previous release was not changed.');
  end;
end;
