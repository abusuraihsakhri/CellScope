# CellScope for Windows — Benchmarks & Optimization Progression

Measured on **2026-12-19** using [`cellglass-bench`](../src/bin/cellglass-bench.rs) (`--release`) and `Cellglass.exe --bench-startup`.

## Hardware & Environment

| Spec | Windows Test Machine | macOS reference ([upstream `Performance.md`](https://github.com/arshamg/cellglass/blob/2581c408c0b3da45ec09e572ef5c5b996718e5d0/Docs/Performance.md)) |
|---|---|---|
| CPU | AMD Ryzen 7 6800HS (8C / 16T) | Apple M4 Max (14C) |
| RAM | 16 GiB DDR5 (15.2 GiB visible) | 36 GiB unified memory |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU (Vulkan & DX12) | Apple M4 Max GPU (Metal) |
| OS | Windows 11 Pro (`10.0.26300`) | macOS 15.7.4 |

> **Methodology note:** macOS numbers are from a different machine, OS, graphics API (Metal vs. Vulkan/DX12), and memory architecture (unified vs. discrete PCIe VRAM). Windows `Heart.h5ad` map load includes `var` feature names inside `initial()`, whereas Mac's reader excludes them.

---

## Windows baseline and optimized build

These historical measurements predate the CellScope interface update. The Windows comparison uses median times from the two saved JSON files below. The rendering rows use the Vulkan frame times, including CPU submission. GPU timestamps measure a shorter interval. The Mac column is a separate published reference. Different hardware and workloads prevent attributing differences to the software alone.

First-frame cost also matters. At 10 million points the recorded first frame took 90.046 ms in the baseline and 297.493 ms in the optimized build. These are single observations. The repeated-frame medians below exclude that setup cost.

| Benchmark | Baseline | After Stage 1–4 | Total Speedup | Mac M4 Max Ref |
|---|---:|---:|---:|---:|
| **Lasso (10M pts, 256-edge)** | 136.710 ms | **9.108 ms** *(AVX2)* | **15.0× faster** | 4.25 ms *(NEON)* |
| **Pick nearest (10M pts)** | 12.237 ms | **1.933 ms** *(AVX2)* | **6.3× faster** | 0.607 ms *(NEON)* |
| **Rect select (1M pts)** | 1.855 ms | **0.101 ms** *(AVX2)* | **18.4× faster** | 0.122 ms |
| **Rect select (486k Heart)** | 0.904 ms | **0.099 ms** *(AVX2)* | **9.1× faster** | 0.087 ms |
| **Rect select (100k pts)** | 0.212 ms | **0.059 ms** *(AVX2)* | **3.6× faster** | 0.028 ms |
| **Rect select (10M pts)** | 18.354 ms | **2.666 ms** *(AVX2)* | **6.9× faster** | 0.835 ms |
| **Search (32,383 genes, 300q)** | 0.389 ms | **0.335 ms** | **1.16× faster** | 0.434 ms |
| **10M GPU frame (`1920×1440`)** | 5.711 ms | **1.453 ms** *(gpu_ts: **1.076 ms**)* | **3.93× frame** | 1.09 ms *(gpu: 0.905 ms)* |
| **10M pan force rebuild (`1744×1384`)** | 3.926 ms | **1.209 ms** *(Morton)* | **3.25× faster** | 1.04 ms |
| **2.28M GPU frame (`1920×1440`)** | 1.742 ms | **0.612 ms** *(gpu_ts: **0.445 ms**)* | **2.85× frame** | — |
| **1M GPU frame (`1920×1440`)** | 1.001 ms | **0.598 ms** *(gpu_ts: **0.324 ms**)* | **1.67× frame** | 0.391 ms *(gpu: 0.274 ms)* |
| **Zarr v2 1M map load** | 37.686 ms | **23.997 ms** *(zero-copy)* | **1.57× faster** | 5.25 ms |
| **Zarr v2 Heart 486k map load** | 23.711 ms | **16.527 ms** *(zero-copy)* | **1.43× faster** | 4.65 ms |
| **Heart H5AD embedded map load** | 21.852 ms | **19.993 ms** *(`zlib-rs`)* | **1.09× faster** | 2.05 ms *(excl. `var`)* |
| **Heart H5AD first gene (`TTN`)** | 8.283 ms | **7.559 ms** *(`zlib-rs`)* | **1.10× faster** | 1.20 ms |
| **Heart 8-gene heatmap summary** | 52.120 ms | **48.359 ms** *(`zlib-rs`)* | **1.08× faster** | — |
| **Cold startup → first frame** | 805.391 ms | **771.313 ms** *(lazy `var`)* | **1.04× faster** | 490.35 ms *(AnnZarro: 4,783 ms)* |

---

## What Changed at Each Stage

1. **Stage 1 — I/O & Reader Optimizations:**
   - Enabled pure-Rust runtime-SIMD **`zlib-rs`** in `flate2` (unified across `hdf5-pure-filter`, Zarr, previews, and column cache; zero C/CMake dependencies).
   - Eliminated double allocation and byte-by-byte parsing in `ZarrStore::read_numeric_into` via `bytemuck::cast_slice_mut`, plus direct `Mmap` shard slicing without `.to_vec()`.
   - Added `Reader::initial_fast()` + background `FeaturesReady` loading so frame 1 renders before reading `var` strings.
2. **Stage 2 — Real-World Verification:**
   - **Zarr v3** (`sharding_indexed` + `crc32c` + corruption rejection + `vlen-utf8` + Blosc1 LZ4/byte-shuffle) test passing.
   - **25/25 pixel-exact compute-grid cache cases** matching fresh rebuilds byte-for-byte.
   - Live **CZ CELLxGENE Heart Cell Atlas · Neuronal** (`3,961 × 32,330` real CSR gzip `.h5ad` + `.zarr` map preview + `CGCOL001` column cache bit-for-bit verification) passed end-to-end in **3.91 s**.
3. **Stage 3 — Runtime AVX2 SIMD Kernels:**
   - Chunked local counters across `select_rect`, `select_polygon`, `filter_values`, `merge_selection` (eliminating per-point atomic contention).
   - `#[target_feature(enable = "avx2")]` with runtime `is_x86_feature_detected!("avx2")` fallback: unshuffled 4-pair `select_rect`, 4-pair quick-reject `pick_point`, and `FourEdges` 4-wide SIMD Y-banded polygon crossing.
4. **Stage 4 — GPU Backend & Spatial Locality:**
   - Benchmarked **Vulkan vs. DX12** with hardware `TIMESTAMP_QUERY` on RTX 3060 Laptop GPU:
     - **Vulkan** consistently won on 1M–10M compute-grid frames and continuous panning (`10M Morton`: Vulkan `1.049–1.453 ms` vs DX12 `1.389–1.757 ms`; `10M pan`: `0.468` vs `0.543 ms`).
   - Added **O(N) 4,096-bucket 2D Morton counting sort** once per map ≥ 750k points in `CellGpuState` / `place_cells` (preserving exact original cell IDs via `g_orig[tid]`), cutting `10M` GPU timestamp time from **`5.232 ms` → `1.076 ms` (4.86× faster!)**.
   - Reverted an earlier `atomicLoad` guard before `atomicMax` after measurements showed it regressed Ampere Vulkan by 16–30%.
5. **Stage 5 — UI Polish & PE Icon:**
   - Embedded multi-size Windows PE `.ico` resource (`16/32/48/64/128`) directly into `Cellglass.exe` via `build.rs` + `rc.exe`.
   - Loaded native **Segoe UI** & **Consolas** fonts with fallback.
   - Added floating bottom-right **zoom pill** (`−  100%  +  ⤢`), proportional **abundance bars** behind legend rows, and **`obsp` neighbor-matrix row coloring** inside the linked cell profile panel (`Ctrl+G`).

---

## Continuous Panning (`1744×1384`, 120 4-px steps, Vulkan + Morton)

| Cells | Grid Reuses | Pan Median (ms) | Pan p95 (ms) | Force Rebuild (ms) | Reuse Speedup |
|---:|---:|---:|---:|---:|---:|
| 1,000,000 | 118 / 120 | **0.338** | 0.621 | 0.449 | **1.33×** |
| 2,282,447 | 118 / 120 | **0.381** | 0.643 | 0.560 | **1.47×** |
| 10,000,000 | 118 / 120 | **0.468** | 0.736 | 1.209 | **2.58×** |

---

## Raw Artifacts & Reproduce

- Baseline JSON: [`windows-measurements-baseline.json`](windows-measurements-baseline.json)
- Final JSON: [`windows-measurements.json`](windows-measurements.json)
- Re-run:
  ```powershell
  cargo test --release
  cargo build --release --bins
  .\target\release\cellglass-bench.exe target\new-measurements.json
  ```
