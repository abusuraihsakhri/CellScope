# CellScope for Windows and Linux

Explore single-cell RNA sequencing data on Windows or Linux. Open a local H5AD file or Zarr folder, switch between annotations and gene expression, and export selected cells as CSV or a plot as PNG.

[Project site](https://abusuraihsakhri.github.io/CellScope/) · [Releases](https://github.com/abusuraihsakhri/CellScope/releases) · [User guide](Docs/Guide.md) · [Benchmark report](benchmarks/WINDOWS_PERFORMANCE.md) · [Data credits](Resources/Credits.txt)

![CellScope displaying the adult human heart UMAP, cell types and counts](Docs/cellscope-workspace.png)

## Downloads

[Windows x64 installer](https://github.com/abusuraihsakhri/CellScope/releases/latest/download/CellScope-setup-x64.exe) · [Portable x64](https://github.com/abusuraihsakhri/CellScope/releases/latest/download/CellScope-windows-x64.zip) · [Portable ARM64](https://github.com/abusuraihsakhri/CellScope/releases/latest/download/CellScope-windows-arm64.zip) · [Linux amd64 installer](https://github.com/abusuraihsakhri/CellScope/releases/latest/download/CellScope-linux-amd64.deb)

## Installation

Windows packages use an x64 installer or portable x64 and ARM64 ZIP files. For Linux x86-64, use the Debian package on Debian 12 or Ubuntu 22.04 and newer. Check [Releases](https://github.com/abusuraihsakhri/CellScope/releases) for available builds.

~~~sh
sudo apt install ./CellScope-linux-amd64.deb
cellscope
~~~

## Build from source

### Windows

Use Windows 11, a DirectX 12 or Vulkan GPU, [stable Rust](https://rustup.rs/), Visual Studio C++ Build Tools and a Windows SDK. From the repository root run

```powershell
cargo build --release --locked --bin cellglass
.\target\release\cellglass.exe
```

The Cargo target retains its original name. Packaged Windows builds use `CellScope.exe`.

### Linux

Install stable Rust, a Vulkan-capable driver, and an X11 or Wayland desktop. On Ubuntu or Debian run

~~~sh
sudo apt install build-essential pkg-config libssl-dev libxkbcommon-dev libxkbcommon-x11-0 libwayland-dev libvulkan1 libx11-xcb1 libxcursor1 libxi6 libxrandr2
cargo build --release --locked --bin cellglass
./target/release/cellglass
~~~

See the [packaging guide](installer/README.md) for installer builds. The Linux desktop uses text labels when Windows icon fonts are unavailable.

## Explore the heart atlas

1. Start with the bundled preview of 486,134 cells and nuclei. It includes 24 genes. The preview opens offline.
2. Press **Ctrl+D** to keep the cell-type map visible. Press **Ctrl+F**, search for **TTN** and select it to compare expression with cell types.
3. Hold **Shift** and drag for a rectangle or **Alt** and drag for a lasso. Press **Ctrl+0** to fit the map.
4. Open **Catalog** with **Ctrl+B** to browse 52 public datasets. **Map** fetches a smaller preview. **Download** retrieves the full H5AD file. **Resume** continues from the last saved block.

Local files stay on your computer. The catalog retrieves public data from CZ CELLxGENE. This viewer is intended for research and exploration.

## Benchmark comparison

The Windows columns show recorded medians in milliseconds from the [baseline](benchmarks/windows-measurements-baseline.json) and [optimized](benchmarks/windows-measurements.json) builds on a Ryzen 7 6800HS laptop with an RTX 3060 and 16 GiB RAM. These measurements predate the CellScope UI update. Lower times are better. Linux results have not been measured.

| Operation on 10 million points | Windows baseline | Windows optimized | Mac reference |
|---|---:|---:|---:|
| Lasso, 256 edges | 136.710 | 9.108 | 4.25 |
| Nearest point | 12.237 | 1.933 | 0.607 |
| Rectangle selection | 18.354 | 2.666 | 0.835 |
| Repeated frame, 1920 × 1440 | 5.711 | 1.453 | 1.09 |

The [original Cellglass report](https://github.com/arshamg/cellglass/blob/2581c408c0b3da45ec09e572ef5c5b996718e5d0/Docs/Performance.md) used an M4 Max with 36 GiB unified memory and Metal. Hardware and timing boundaries differ. The Windows first frame at this scale took 90.046 ms in the baseline and 297.493 ms in the optimized build. Each first-frame value is a single observation.

See the [full report](benchmarks/WINDOWS_PERFORMANCE.md) for timing distributions, caveats and reproduction commands.

## Origin and attribution

CellScope is a Rust port of [Cellglass for Mac](https://github.com/arshamg/cellglass) by arshamg. The heart preview adapts [Litviňuková et al., Nature (2020)](https://doi.org/10.1038/s41586-020-2797-4) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [credits and transformations](Resources/Credits.txt).
