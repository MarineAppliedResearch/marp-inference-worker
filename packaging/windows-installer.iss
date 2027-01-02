#ifndef PayloadDir
  #error PayloadDir is required
#endif
#ifndef OutputDir
  #error OutputDir is required
#endif
#ifndef WorkerVersion
  #error WorkerVersion is required
#endif
#ifndef WorkerRevision
  #error WorkerRevision is required
#endif
#ifndef CoordinatorUrl
  #error CoordinatorUrl is required
#endif
; EnrollmentCode is optional: without one the worker joins the server openly (2026-12-24).

[Setup]
AppId={{C46A4328-55A7-46B1-A277-5FC4DC63BC91}
AppName=MARP Inference Worker
AppVersion={#WorkerVersion}
DefaultDirName={localappdata}\MARP\Worker
DefaultGroupName=MARP Inference Worker
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutputDir}
OutputBaseFilename=marp-inference-worker-{#WorkerVersion}-windows-x64-setup
Compression=lzma2/ultra64
SolidCompression=yes
Uninstallable=yes

; What to do when Smart App Control blocks setup, whose files carry no paid signature.
#define HowToUnblock "1. Open Windows Security.%n2. Choose App & browser control, then Smart App Control settings.%n3. Choose Off, then run this installer again.%n%nThis turns the protection off for every program, not just MARP. Some computers cannot turn it back on without resetting Windows"

[Messages]
; Shown when Windows refuses setup's own program, before any of [Code] can run. Setup
; adds the full stop, then Windows' reason and error number.
LdrCannotExecTemp=Windows blocked the MARP worker. This is usually Smart App Control, which blocks programs it does not recognize.%n%nTo install the worker:%n{#HowToUnblock}

[Files]
Source: "{#PayloadDir}\*"; DestDir: "{tmp}\marp-worker-payload"; Flags: deleteafterinstall recursesubdirs createallsubdirs

[Icons]
Name: "{group}\MARP Worker"; Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File ""{app}\launcher.ps1"" -Screen window"
Name: "{group}\MARP Worker (fullscreen)"; Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File ""{app}\launcher.ps1"" -Screen fullscreen"
Name: "{group}\Finish current MARP work, then pause"; Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File ""{app}\launcher.ps1"" -Control finish"
Name: "{group}\Stop MARP work now, then pause"; Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File ""{app}\launcher.ps1"" -Control stop"
Name: "{group}\Resume MARP work"; Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File ""{app}\launcher.ps1"" -Control resume"
Name: "{userstartup}\MARP Inference Worker"; Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File ""{app}\launcher.ps1"" -Screen window"

[Run]
Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File ""{app}\launcher.ps1"" -Screen window"; Description: "Start the MARP worker"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}"

[Code]
var
  ServerPage: TInputQueryWizardPage;

{ The address an existing install already works for, so an update keeps it. }
function ExistingServer(): String;
var
  Text: AnsiString;
  S: String;
  At: Integer;
begin
  Result := '';
  if not LoadStringFromFile(ExpandConstant('{localappdata}\MARP\Worker\config.json'), Text) then
    Exit;
  S := String(Text);
  At := Pos('"coordinator_url"', S);
  if At = 0 then
    Exit;
  S := Copy(S, At + Length('"coordinator_url"'), Length(S));
  At := Pos('"', S);
  if At = 0 then
    Exit;
  S := Copy(S, At + 1, Length(S));
  At := Pos('"', S);
  if At > 0 then
    Result := Copy(S, 1, At - 1);
end;

{ What to do about Smart App Control when it is on, or nothing. It can let setup start and
  then block a file setup installs, and the log names only the file. }
function SmartAppControlHelp(): String;
var
  State: Cardinal;
begin
  Result := '';
  if RegQueryDWordValue(HKLM, 'SYSTEM\CurrentControlSet\Control\CI\Policy',
      'VerifiedAndReputablePolicyState', State) and (State = 1) then
  begin
    Result := '{#HowToUnblock}';
    StringChangeEx(Result, '%n', #13#10, True);
    Result := #13#10#13#10 + 'Smart App Control is on and may have blocked it. To turn it off:' + #13#10 + Result + '.';
  end;
end;

{ The server page: /SERVER= first, then the existing install's, then the build's default. }
procedure InitializeWizard;
var
  Initial: String;
begin
  ServerPage := CreateInputQueryPage(wpWelcome, 'MARP server',
    'Which MARP server should this computer work for?',
    'Leave this as it is unless you were given a different address. You can change it later from the worker''s tray icon.');
  ServerPage.Add('Server address:', False);
  Initial := ExistingServer();
  if Initial = '' then
    Initial := '{#CoordinatorUrl}';
  ServerPage.Values[0] := ExpandConstant('{param:SERVER|}');
  if ServerPage.Values[0] = '' then
    ServerPage.Values[0] := Initial;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  Typed: String;
begin
  Result := True;
  if CurPageID = ServerPage.ID then
  begin
    Typed := Lowercase(Trim(ServerPage.Values[0]));
    if (Pos('http://', Typed) <> 1) and (Pos('https://', Typed) <> 1) then
    begin
      MsgBox('The server address must start with https:// (or http://), for example https://host:3001.', mbError, MB_OK);
      Result := False;
    end;
  end;
end;

function GetCoordinatorUrl(Param: String): String;
begin
  Result := Trim(ServerPage.Values[0]);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
#ifdef EnrollmentCode
  SaveStringToFile(ExpandConstant('{tmp}\marp-worker-activation.txt'), '{#EnrollmentCode}', False);
#endif
  Result := '';
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  ResultCode: Integer;
  Parameters: String;
  Before: String;
  BackCode: Integer;
begin
  if CurStep <> ssPostInstall then
    Exit;

  Parameters := ExpandConstant(
    '-NoProfile -ExecutionPolicy Bypass -File "{tmp}\marp-worker-payload\bootstrap-windows.ps1" ' +
    '-PayloadRoot "{tmp}\marp-worker-payload" -InstallRoot "{app}" ' +
    '-CoordinatorUrl "{code:GetCoordinatorUrl}"'
#ifdef EnrollmentCode
    + ' -ActivationCodeFile "{tmp}\marp-worker-activation.txt"'
#endif
    );
  WizardForm.StatusLabel.Caption := 'Downloading and preparing the MARP worker. This can take several minutes...';
  SaveStringToFile(ExpandConstant('{app}\setup.log'),
    'Starting MARP worker bootstrap.' + #13#10, False);

  if not Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'), Parameters,
      '', SW_SHOW, ewWaitUntilTerminated, ResultCode) then
    RaiseException('MARP Worker Setup {#WorkerVersion} ({#WorkerRevision}) could not start its setup process.');

  if ResultCode <> 0 then
  begin
    SaveStringToFile(ExpandConstant('{app}\setup.log'),
      'Bootstrap process exited with code ' + IntToStr(ResultCode) + '.' + #13#10, True);
    { Setup stopped the worker that was here. Put it back before the message below, which
      waits for somebody to read it. Run from here because a setup window that is closed
      cannot do it itself. }
    WizardForm.StatusLabel.Caption := 'Setup did not finish. Starting the worker that was here before...';
    Before := '';
    if Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'), ExpandConstant(
        '-NoProfile -ExecutionPolicy Bypass -File "{tmp}\marp-worker-payload\bootstrap-windows.ps1" ' +
        '-PayloadRoot "{tmp}\marp-worker-payload" -InstallRoot "{app}" -GoBack'),
        '', SW_HIDE, ewWaitUntilTerminated, BackCode) and (BackCode = 0) then
      Before := 'The worker that was already on this computer has been started again.' + #13#10;
    MsgBox('MARP Worker Setup {#WorkerVersion} ({#WorkerRevision}) failed.' + #13#10 +
      Before + 'Error details are saved in:' + #13#10 +
      ExpandConstant('{app}\setup.log') + SmartAppControlHelp(), mbError, MB_OK);
    RaiseException('MARP Worker Setup {#WorkerVersion} ({#WorkerRevision}) failed.');
  end;
end;
