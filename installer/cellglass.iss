; Per-user installer for CellScope. Build with Inno Setup 6:
;   iscc /DAppVersion=1.0.0 /DSourceDir=C:\path\to\staged\files installer\cellglass.iss
; SourceDir must contain CellScope.exe, Credits.txt and README.md
; (THIRD_PARTY_LICENSES.html is included when present).

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\dist\CellScope"
#endif

[Setup]
; Keep AppId fixed across releases so upgrades replace the old install.
AppId={{6935D263-3136-4C26-9E48-316A5CE1807F}
AppName=CellScope
AppVersion={#AppVersion}
AppVerName=CellScope {#AppVersion}
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\CellScope
DisableDirPage=yes
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
ChangesAssociations=yes
UninstallDisplayName=CellScope
UninstallDisplayIcon={app}\CellScope.exe
OutputDir=..\dist
OutputBaseFilename=CellScope-setup-x64
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Files]
Source: "{#SourceDir}\CellScope.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\Credits.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\THIRD_PARTY_LICENSES.html"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist

[Icons]
Name: "{autoprograms}\CellScope"; Filename: "{app}\CellScope.exe"

[Registry]
; .h5ad: register a ProgID and list it under OpenWithProgids. The default
; handler for .h5ad is left alone, so CellScope shows up in "Open with"
; without replacing whatever the user already picked.
Root: HKCU; Subkey: "Software\Classes\CellScope.h5ad"; ValueType: string; ValueName: ""; ValueData: "AnnData file"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\CellScope.h5ad\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: """{app}\CellScope.exe"",0"
Root: HKCU; Subkey: "Software\Classes\CellScope.h5ad\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\CellScope.exe"" ""%1"""
Root: HKCU; Subkey: "Software\Classes\.h5ad\OpenWithProgids"; ValueType: none; ValueName: "CellScope.h5ad"; Flags: uninsdeletevalue uninsdeletekeyifempty
Root: HKCU; Subkey: "Software\Classes\.h5ad"; Flags: uninsdeletekeyifempty

; .zarr stores are folders, so they get a folder verb limited by AppliesTo
; (Advanced Query Syntax, ~> means "ends with") to names ending in .zarr.
Root: HKCU; Subkey: "Software\Classes\Directory\shell\CellScope"; ValueType: string; ValueName: ""; ValueData: "Open with CellScope"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\Directory\shell\CellScope"; ValueType: string; ValueName: "Icon"; ValueData: """{app}\CellScope.exe"",0"
Root: HKCU; Subkey: "Software\Classes\Directory\shell\CellScope"; ValueType: string; ValueName: "AppliesTo"; ValueData: "System.ItemName:~>"".zarr"""
Root: HKCU; Subkey: "Software\Classes\Directory\shell\CellScope\command"; ValueType: string; ValueName: ""; ValueData: """{app}\CellScope.exe"" ""%1"""
