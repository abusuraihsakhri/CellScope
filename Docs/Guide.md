# CellScope for Windows and Linux

## Install

Linux users can install the x86-64 package with `sudo apt install ./CellScope-linux-amd64.deb`, then launch CellScope from the application menu or run `cellscope`. See the [Linux build instructions](../README.md#linux) for a source checkout.

### Windows

For a source checkout, follow [Build from source](#build-from-source). For a packaged build, extract the portable ZIP and run `CellScope.exe`. The heart atlas, the dataset catalog and the credits are built into the executable.

Each release also has a `.sha256` file. To check the download in PowerShell:

~~~powershell
(Get-FileHash .\CellScope-windows-x64.zip -Algorithm SHA256).Hash
~~~

Compare the result with the hash in the `.sha256` file.

Windows SmartScreen may warn the first time you run it because the executable is not code-signed. Choose **More info → Run anyway** if you trust the source.

CellScope needs a GPU with DirectX 12 or Vulkan support. It was tested on Windows 11 with an NVIDIA RTX 3060 Laptop GPU.

## First minute

1. Launch CellScope. The adult heart preview opens offline with all 486,134 cells. Click a legend entry to focus a cell type. Double-click the plot to reset the view.
2. Press **Ctrl+D** to pin the current coloring beside the next one, then **Ctrl+F** and type a gene such as **TTN**. Press Enter to color the map by it.
3. Press **Ctrl+B** to open the catalog of 52 public datasets. **Map** shows the preview size and downloads coordinates and annotations. **Open map** reopens a saved preview. **Download** fetches the full H5AD file, which can be several gigabytes.

The catalog shows transfer progress above the dataset list. **Pause** keeps complete 8 MiB blocks of a full download. **Resume** verifies the saved blocks before requesting the rest. A preview can be cancelled and started again. Closing the catalog leaves the transfer running. Reopen it with **Ctrl+B** to check progress.

4. When a dataset has at least three PCA components, choose the PCA 3D layout. Drag to rotate and hold Ctrl while dragging to pan.

![The heart atlas colored by TTN expression](heart-ttn.png)

## Open your own data

Drop a local AnnData `.h5ad` file or `.zarr` folder onto the window, or press **Ctrl+O**. You can also pass a path on the command line or use **Open with** in File Explorer:

~~~powershell
.\CellScope.exe C:\data\atlas.h5ad
~~~

CellScope reads the file in place. Keep it available and unchanged while it is open.

- Saved coordinates in `obsm` are used as maps. UMAP is preferred, then t-SNE, PCA and spatial coordinates.
- Dense, CSR and CSC expression matrices are read on demand.
- Shift-drag draws a rectangle selection and Alt-drag draws a lasso. Selections survive map changes.
- **Ctrl+Shift+E** saves the selected rows as CSV. **Ctrl+Shift+S** saves the plot as a PNG.

## Keyboard and mouse

| Shortcut | Action |
|---|---|
| Ctrl+O | Open a file |
| Ctrl+N | Open a new window |
| Ctrl+B | Browse the dataset catalog |
| Ctrl+1 / Ctrl+2 | Show or hide the library / inspector |
| Ctrl+I | Dataset details and source links |
| Ctrl+F | Find a gene |
| Ctrl+G | Show or hide the linked gene panel |
| Ctrl+D | Pin the current coloring for side-by-side comparison |
| Ctrl+L | Show or hide group labels |
| Ctrl+0 / double-click | Fit the map |
| Ctrl+Shift+0 | Fit the selection |
| Mouse wheel | Zoom around the pointer |
| Drag | Pan (rotate in 3D) |
| Ctrl+drag | Pan in 3D |
| Shift+drag / Alt+drag | Rectangle / lasso selection |
| Ctrl+Z / Ctrl+Shift+Z | Undo / redo selection |
| Ctrl+Shift+I | Invert selection |
| Ctrl+K | Clear selection |
| Ctrl+Shift+S | Save plot as PNG |
| Ctrl+Shift+E | Export selected cells as CSV |
| Esc | Close a dialog, then clear the focus, then clear the selection |

![PCA 3D view of the heart atlas](heart-pca3d.png)

## Where files are stored

| What | Folder |
|---|---|
| Downloaded datasets | `%LOCALAPPDATA%\arshamg\Cellglass\data\Atlases` |
| Optional gene index | `%LOCALAPPDATA%\arshamg\Cellglass\cache\Columns` |
| Recent files | `%APPDATA%\arshamg\Cellglass\config\recents.json` |

Files you open stay on your machine. There is no analytics or upload. The app contacts the publisher only when you ask for a download. Downloads check the server's byte ranges and ETag, and full downloads can be paused and resumed.

## Build from source

On Windows, install [Rust](https://rustup.rs) (stable, 1.88 or later) and the Visual Studio C++ build tools with a Windows 10/11 SDK. The SDK provides `rc.exe`, which `build.rs` uses to embed the app icon. Without it the build still works but the executable has no icon.

~~~powershell
cargo build --release
.\target\release\cellglass.exe
~~~

Run the tests and lints:

~~~powershell
cargo test --release
cargo clippy --all-targets --release
~~~

Benchmarks are described in [WINDOWS_PERFORMANCE.md](../benchmarks/WINDOWS_PERFORMANCE.md).

## Making a release

Push a tag that matches the version in `Cargo.toml`:

~~~powershell
git tag v1.0.0
git push origin v1.0.0
~~~

The local build keeps the original Cargo binary name. The release workflow builds `CellScope.exe`, zips it with the credits, writes a SHA-256 file and publishes a GitHub release. The download button on the Pages site always points at the latest release, so it needs no update.
