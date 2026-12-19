# CellScope installers

## Windows

`cellglass.iss` is an Inno Setup 6 script that builds an optional per-user installer, `CellScope-setup-x64.exe`, next to the portable zip. It needs no admin rights and installs to `%LOCALAPPDATA%\Programs\CellScope`.

The installer adds a Start menu shortcut, an Apps & features entry with an uninstaller, "Open with" support for `.h5ad` files and an "Open with CellScope" item on folders whose name ends in `.zarr`. Both pass the path to `CellScope.exe` as its first argument.

## Building locally

Stage the three release files in one folder, then run:

```
iscc /DAppVersion=1.0.0 /DSourceDir=C:\path\to\stage installer\cellglass.iss
```

`SourceDir` defaults to `dist\CellScope` (what the release workflow's Package step creates) and the output goes to `dist\` unless you pass `/O<folder>`. `THIRD_PARTY_LICENSES.html` is installed if it exists in `SourceDir`.

Keep `AppId` in the script unchanged between releases. Inno Setup uses it to recognise an existing install and upgrade it in place.

## Registry keys

Everything is written under `HKCU\Software\Classes` and removed on uninstall:

- `CellScope.h5ad` ProgID with `shell\open\command` = `"...\CellScope.exe" "%1"`.
- `.h5ad\OpenWithProgids\CellScope.h5ad`. The default handler for `.h5ad` is not changed, so another app the user picked stays the default. CellScope appears under "Open with".
- `Directory\shell\CellScope` with `AppliesTo` = `System.ItemName:~>".zarr"`. In Advanced Query Syntax `~>` means "ends with", so the verb only shows on folders named `*.zarr`. If a future Windows build ignores `AppliesTo`, the item would show on every folder. That is a cosmetic problem only.

On Windows 11 the folder verb sits under "Show more options" in the right-click menu. Putting it in the new top-level menu needs a packaged (MSIX) app with a shell extension, which is out of scope here.

## User data

Uninstalling removes only the files in the install folder and the keys above. Downloaded datasets under `%LOCALAPPDATA%\arshamg\CellScope` are kept. Users who want them gone can delete that folder by hand.

## Release workflow step

Add this after the Package step in `.github/workflows/release.yml`. Inno Setup 6 is preinstalled on GitHub's Windows runners; the fallback path covers runners where `iscc` is not on PATH.

```yaml
      - name: Build installer
        shell: pwsh
        run: |
          $version = "${{ github.ref_name }}".TrimStart("v")
          $iscc = (Get-Command iscc -ErrorAction SilentlyContinue).Source
          if (-not $iscc) { $iscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe" }
          & $iscc /Q "/DAppVersion=$version" "/DSourceDir=$PWD\dist\CellScope" "/O$PWD\dist" installer\cellglass.iss
          if ($LASTEXITCODE -ne 0) { throw "iscc failed with exit code $LASTEXITCODE" }
          $hash = (Get-FileHash dist/CellScope-setup-x64.exe -Algorithm SHA256).Hash.ToLower()
          "$hash  CellScope-setup-x64.exe" | Out-File -Encoding ascii -NoNewline dist/CellScope-setup-x64.exe.sha256
```

Then add the two files to the `gh release create` line:

```yaml
        run: gh release create "${{ github.ref_name }}" dist/CellScope-windows-x64.zip dist/CellScope-windows-x64.zip.sha256 dist/CellScope-setup-x64.exe dist/CellScope-setup-x64.exe.sha256 --title "CellScope ${{ github.ref_name }} for Windows" --generate-notes
```

The installer is unsigned, like the exe, so SmartScreen will warn on first run.

## Linux x86-64

Use Ubuntu 22.04 with Python 3.10 or newer and the [Linux build prerequisites](../README.md#linux). From the project root run

~~~sh
cargo build --locked --release --bin cellglass
cargo install cargo-about --version 0.9.3 --locked --features cli
cargo about generate --locked --target x86_64-unknown-linux-gnu about.hbs -o target/linux-licenses.html
python3 installer/package_linux.py target/release/cellglass target/linux-licenses.html
cd dist
sha256sum -c CellScope-linux-amd64.deb.sha256
sudo apt install ./CellScope-linux-amd64.deb
cellscope
~~~

The package installs the program, desktop launcher, icon, bundled data credits and third-party licenses. Use `sudo apt remove cellscope` to uninstall. Downloaded atlases remain in the user data directory.
