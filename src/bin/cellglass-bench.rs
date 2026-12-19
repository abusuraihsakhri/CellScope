use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::task::{Context, Poll, Waker};
use std::time::Instant;

use cellglass::atlas::{AxisSource, Camera, Coloring, Embedding, PlotStyle, Reader};
use cellglass::kernels::{
    Bounds, FeatureLookup, bounds_2d, pick_point, select_polygon, select_rect,
};
use cellglass::renderer::{CellGpuState, SceneData};
use eframe::egui_wgpu::wgpu;
use serde_json::{Value, json};

fn block_on<F: std::future::Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

fn stats(samples: &mut [f64]) -> Value {
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    let median = if n == 0 {
        0.0
    } else if n % 2 == 1 {
        samples[n / 2]
    } else {
        (samples[n / 2 - 1] + samples[n / 2]) * 0.5
    };
    let p95 = if n == 0 {
        0.0
    } else {
        let idx = ((n as f64 - 1.0) * 0.95).round() as usize;
        samples[idx.min(n - 1)]
    };
    let min = samples.first().copied().unwrap_or(0.0);
    let max = samples.last().copied().unwrap_or(0.0);
    json!({
        "n": n,
        "median_ms": round3(median),
        "p95_ms": round3(p95),
        "min_ms": round3(min),
        "max_ms": round3(max),
    })
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn make_synthetic(id_base: u64, n: usize, groups: usize) -> (Embedding, Coloring) {
    let mut xy = Vec::with_capacity(n * 2);
    let mut vals = Vec::with_capacity(n);
    // Deterministic fast xorshift PRNG for clustered Gaussian-like blobs.
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15 ^ n as u64;
    let mut next_u = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state as f64) / (u64::MAX as f64)
    };
    let centers: Vec<(f32, f32)> = (0..groups)
        .map(|g| {
            let a = (g as f32) * std::f32::consts::TAU / (groups as f32);
            (a.cos() * 6.0, a.sin() * 6.0)
        })
        .collect();
    for i in 0..n {
        let g = i % groups;
        let (cx, cy) = centers[g];
        let dx = (next_u() + next_u() - 1.0) as f32 * 2.5;
        let dy = (next_u() + next_u() - 1.0) as f32 * 2.5;
        xy.push(cx + dx);
        xy.push(cy + dy);
        vals.push(g as f32);
    }
    let bounds = bounds_2d(&xy);
    let map = Embedding {
        id: id_base,
        key: format!("synth_{n}"),
        axes: (0, 1),
        xy: Arc::new(xy),
        bounds,
        depth: None,
        scatter: None,
    };
    let labels: Vec<String> = (0..groups).map(|g| format!("Cluster {g}")).collect();
    let color = Coloring::categorical(id_base + 1, "cell_type".into(), vals, labels, &map);
    (map, color)
}

fn make_256_lasso(cx: f32, cy: f32, radius: f32) -> (Vec<[f32; 2]>, Bounds) {
    let verts = 256usize;
    let mut poly = Vec::with_capacity(verts);
    let mut b = Bounds { x0: f32::INFINITY, y0: f32::INFINITY, x1: f32::NEG_INFINITY, y1: f32::NEG_INFINITY };
    for i in 0..verts {
        let a = (i as f32) * std::f32::consts::TAU / (verts as f32);
        let r = radius * (0.8 + 0.2 * (a * 5.0).sin());
        let x = cx + a.cos() * r;
        let y = cy + a.sin() * r;
        b.x0 = b.x0.min(x);
        b.y0 = b.y0.min(y);
        b.x1 = b.x1.max(x);
        b.y1 = b.y1.max(y);
        poly.push([x, y]);
    }
    (poly, b)
}

fn write_zarr_v2_fixture(dir: &Path, xy: &[f32], codes: &[i32], labels: &[String]) {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir.join("obsm/X_umap")).unwrap();
    fs::create_dir_all(dir.join("obs/cell_type/codes")).unwrap();
    fs::create_dir_all(dir.join("obs/cell_type/categories")).unwrap();
    fs::write(dir.join(".zgroup"), r#"{"zarr_format":2}"#).unwrap();
    fs::write(dir.join("obsm/.zgroup"), r#"{"zarr_format":2}"#).unwrap();
    fs::write(dir.join("obs/.zgroup"), r#"{"zarr_format":2}"#).unwrap();
    fs::write(dir.join("obs/cell_type/.zgroup"), r#"{"zarr_format":2}"#).unwrap();

    let n = codes.len();
    let chunk_rows = 262_144.min(n).max(1);
    fs::write(
        dir.join("obsm/X_umap/.zarray"),
        format!(
            r#"{{"zarr_format":2,"shape":[{n},2],"chunks":[{chunk_rows},2],"dtype":"<f4","compressor":null,"fill_value":0,"order":"C","filters":null}}"#
        ),
    )
    .unwrap();
    let mut ci = 0usize;
    for chunk in xy.chunks(chunk_rows * 2) {
        let mut buf = vec![0u8; chunk_rows * 2 * 4];
        for (k, &v) in chunk.iter().enumerate() {
            buf[k * 4..k * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        fs::write(dir.join(format!("obsm/X_umap/{ci}.0")), buf).unwrap();
        ci += 1;
    }

    fs::write(
        dir.join("obs/cell_type/codes/.zarray"),
        format!(
            r#"{{"zarr_format":2,"shape":[{n}],"chunks":[{chunk_rows}],"dtype":"<i4","compressor":null,"fill_value":0,"order":"C","filters":null}}"#
        ),
    )
    .unwrap();
    ci = 0;
    for chunk in codes.chunks(chunk_rows) {
        let mut buf = vec![0u8; chunk_rows * 4];
        for (k, &v) in chunk.iter().enumerate() {
            buf[k * 4..k * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        fs::write(dir.join(format!("obs/cell_type/codes/{ci}")), buf).unwrap();
        ci += 1;
    }

    let span = labels.iter().map(|s| s.len()).max().unwrap_or(1).max(1);
    fs::write(
        dir.join("obs/cell_type/categories/.zarray"),
        format!(
            r#"{{"zarr_format":2,"shape":[{}],"chunks":[{}],"dtype":"|S{span}","compressor":null,"fill_value":0,"order":"C","filters":null}}"#,
            labels.len(),
            labels.len()
        ),
    )
    .unwrap();
    let mut blob = vec![0u8; labels.len() * span];
    for (i, s) in labels.iter().enumerate() {
        let b = s.as_bytes();
        blob[i * span..i * span + b.len()].copy_from_slice(b);
    }
    fs::write(dir.join("obs/cell_type/categories/0"), blob).unwrap();
}

fn sort_by_spatial_grid(map: &Embedding, color: &Coloring) -> (Embedding, Coloring) {
    let n = map.cells();
    let b = map.bounds;
    let sx = 64.0 / b.width();
    let sy = 64.0 / b.height();
    let mut order: Vec<(u32, u32)> = Vec::with_capacity(n);
    for i in 0..n {
        let x = ((map.xy[i * 2] - b.x0) * sx).clamp(0.0, 63.0) as u32;
        let y = ((map.xy[i * 2 + 1] - b.y0) * sy).clamp(0.0, 63.0) as u32;
        // 2D Morton code (6-bit x, 6-bit y = 4096 spatial tiles)
        let mut mx = x;
        mx = (mx | (mx << 4)) & 0x0f0f;
        mx = (mx | (mx << 2)) & 0x3333;
        mx = (mx | (mx << 1)) & 0x5555;
        let mut my = y;
        my = (my | (my << 4)) & 0x0f0f;
        my = (my | (my << 2)) & 0x3333;
        my = (my | (my << 1)) & 0x5555;
        order.push((mx | (my << 1), i as u32));
    }
    order.sort_unstable_by_key(|p| p.0);
    let mut xy = Vec::with_capacity(n * 2);
    let mut vals = Vec::with_capacity(n);
    for (_, i) in order {
        let idx = i as usize;
        xy.push(map.xy[idx * 2]);
        xy.push(map.xy[idx * 2 + 1]);
        vals.push(color.values[idx]);
    }
    let smap = Embedding {
        id: map.id + 10_000,
        key: format!("{}_morton", map.key),
        axes: map.axes,
        xy: Arc::new(xy),
        bounds: b,
        depth: None,
        scatter: None,
    };
    let scol = Coloring {
        id: color.id + 10_000,
        values: Arc::new(vals),
        ..color.clone()
    };
    (smap, scol)
}

fn bench_gpu_adapter(
    label: &str,
    backends: wgpu::Backends,
    power: wgpu::PowerPreference,
    heart_loaded: &cellglass::atlas::LoadedDataset,
    heart_ttn: &Coloring,
    heart_pca3d: &Embedding,
    scales: &[(usize, Embedding, Coloring)],
    morton_10m: &(Embedding, Coloring),
) -> Value {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let Ok(adapter) = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: power,
        force_fallback_adapter: false,
        compatible_surface: None,
    })) else {
        return json!({ "label": label, "available": false });
    };
    let info = adapter.get_info();
    let supports_ts = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY)
        && adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
    let req_features = if supports_ts {
        wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
    } else {
        wgpu::Features::empty()
    };
    let Ok((device, queue)) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: req_features,
        ..Default::default()
    })) else {
        return json!({ "label": label, "available": false });
    };
    let ts_resources = if supports_ts {
        let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("bench_ts"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        });
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench_ts_resolve"),
            size: 16,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench_ts_read"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Some((qs, resolve, read))
    } else {
        None
    };
    let gpu = CellGpuState::new(&device, wgpu::TextureFormat::Bgra8Unorm);

    println!("  [GPU: {label}] {} ({:?}, {:?}, timestamps={supports_ts})", info.name, info.backend, info.device_type);

    // 1. Heart UMAP (1920x1440, 40 zoom/pan samples)
    let mut heart_scene = SceneData {
        slot: 0,
        map: heart_loaded.map.clone(),
        color: heart_loaded.color.clone(),
        mask: None,
        mask_id: 0,
        focus: -1,
        style: PlotStyle::default(),
        camera: Camera::default(),
    };
    let t_first = Instant::now();
    gpu.render_bench_frame(&device, &queue, &heart_scene, 1920, 1440, 2.0);
    let heart_first_ms = t_first.elapsed().as_secs_f64() * 1000.0;

    let mut heart_samples = Vec::with_capacity(40);
    for i in 0..40 {
        heart_scene.camera.zoom = 1.0 + (i as f32) * 0.012;
        heart_scene.camera.offset = [(i as f32) * 0.01, -(i as f32) * 0.008];
        let t = Instant::now();
        gpu.render_bench_frame(&device, &queue, &heart_scene, 1920, 1440, 2.0);
        heart_samples.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    // 2. Heart TTN 2-pass
    let mut ttn_scene = SceneData {
        slot: 1,
        color: heart_ttn.clone(),
        ..heart_scene.clone()
    };
    gpu.render_bench_frame(&device, &queue, &ttn_scene, 1920, 1440, 2.0);
    let mut ttn_samples = Vec::with_capacity(40);
    for i in 0..40 {
        ttn_scene.camera.zoom = 1.0 + (i as f32) * 0.012;
        let t = Instant::now();
        gpu.render_bench_frame(&device, &queue, &ttn_scene, 1920, 1440, 2.0);
        ttn_samples.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    // 3. Heart PCA 3D depth-tested
    let mut pca_scene = SceneData {
        slot: 2,
        map: heart_pca3d.clone(),
        color: heart_loaded.color.clone(),
        camera: Camera { yaw: 0.4, pitch: 0.3, ..Camera::default() },
        ..heart_scene.clone()
    };
    gpu.render_bench_frame(&device, &queue, &pca_scene, 1920, 1440, 2.0);
    let mut pca_samples = Vec::with_capacity(40);
    for i in 0..40 {
        pca_scene.camera.yaw = 0.4 + (i as f32) * 0.04;
        let t = Instant::now();
        gpu.render_bench_frame(&device, &queue, &pca_scene, 1920, 1440, 2.0);
        pca_samples.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    // 4. Synthetic scale suite (100k, 1M, 2.28M, 10M) — 1920x1440 zoom-invalidated + 1744x1384 continuous pan
    let mut scale_results = Vec::new();
    for (idx, (n, map, color)) in scales.iter().enumerate() {
        let slot = 10 + idx;
        let mut scene = SceneData {
            slot,
            map: map.clone(),
            color: color.clone(),
            mask: None,
            mask_id: 0,
            focus: -1,
            style: PlotStyle::default(),
            camera: Camera::default(),
        };
        let t_up = Instant::now();
        gpu.render_bench_frame(&device, &queue, &scene, 1920, 1440, 2.0);
        let first_ms = t_up.elapsed().as_secs_f64() * 1000.0;

        let mut zoom_samples = Vec::with_capacity(40);
        for i in 0..40 {
            scene.camera.zoom = 1.0 + (i as f32) * 0.01;
            let t = Instant::now();
            gpu.render_bench_frame(&device, &queue, &scene, 1920, 1440, 2.0);
            zoom_samples.push(t.elapsed().as_secs_f64() * 1000.0);
        }

        // Continuous panning (1744x1384, 120 4px horizontal steps, matching GridTiming.swift)
        let mut pan_result = Value::Null;
        if *n >= 750_000 {
            scene.camera = Camera::default();
            let k = scene.camera.scale(&scene.map, 1744.0, 1384.0);
            let step_world = 4.0 / k;
            // Warm up grid
            gpu.render_bench_frame(&device, &queue, &scene, 1744, 1384, 2.0);
            let mut reuses = 0usize;
            let mut pan_samples = Vec::with_capacity(120);
            let mut rebuild_samples = Vec::with_capacity(120);
            for i in 1..=120 {
                // Force rebuild control (offset subpixel phase, then back).
                scene.camera.offset = [(i as f32) * step_world + 0.5 / k, 0.0];
                gpu.render_bench_frame(&device, &queue, &scene, 1744, 1384, 2.0);

                // Rebuild from scratch at exact integer step
                scene.camera.offset = [(i as f32) * step_world, 0.0];
                let t_reb = Instant::now();
                gpu.render_bench_frame(&device, &queue, &scene, 1744, 1384, 2.0);
                rebuild_samples.push(t_reb.elapsed().as_secs_f64() * 1000.0);
            }
            // Fresh sequential pan measuring actual grid reuse!
            scene.camera.offset = [0.0, 0.0];
            gpu.render_bench_frame(&device, &queue, &scene, 1744, 1384, 2.0);
            for i in 1..=120 {
                scene.camera.offset = [(i as f32) * step_world, 0.0];
                let t_pan = Instant::now();
                let (used_grid, reused) = gpu.render_bench_frame(&device, &queue, &scene, 1744, 1384, 2.0);
                pan_samples.push(t_pan.elapsed().as_secs_f64() * 1000.0);
                if used_grid && reused {
                    reuses += 1;
                }
            }
            pan_result = json!({
                "reuses_of_120": reuses,
                "pan": stats(&mut pan_samples),
                "force_rebuild": stats(&mut rebuild_samples),
            });
        }

        let zoom_stats = stats(&mut zoom_samples);
        let mut gpu_ts_samples = Vec::new();
        if let Some((ref qs, ref res, ref rd)) = ts_resources {
            for i in 0..20 {
                scene.camera.zoom = 1.0 + (i as f32) * 0.015;
                if let (_, Some(ms)) = gpu.render_bench_frame_ts(&device, &queue, &scene, 1920, 1440, 2.0, Some((qs, res, rd))) {
                    gpu_ts_samples.push(ms);
                }
            }
        }
        let gpu_ts_json = if gpu_ts_samples.is_empty() { Value::Null } else { stats(&mut gpu_ts_samples) };
        println!(
            "    {n:>10} cells | first={first_ms:.2}ms | frame_med={}ms | gpu_ts={} | pan={}",
            zoom_stats["median_ms"],
            gpu_ts_json.get("median_ms").map(|v| format!("{v}ms")).unwrap_or_else(|| "n/a".into()),
            pan_result.get("pan").and_then(|v| v.get("median_ms")).map(|v| format!("{v}ms (reuse {}/120)", pan_result["reuses_of_120"])).unwrap_or_else(|| "n/a".into())
        );

        scale_results.push(json!({
            "cells": n,
            "first_frame_ms": round3(first_ms),
            "frame_1920x1440": zoom_stats,
            "gpu_timestamp_1920x1440": gpu_ts_json,
            "continuous_pan_1744x1384": pan_result,
        }));
    }

    // Compare Morton-sorted 10M rebuild time on this backend!
    let mut m_scene = SceneData {
        slot: 88,
        map: morton_10m.0.clone(),
        color: morton_10m.1.clone(),
        mask: None,
        mask_id: 0,
        focus: -1,
        style: PlotStyle::default(),
        camera: Camera::default(),
    };
    gpu.render_bench_frame(&device, &queue, &m_scene, 1920, 1440, 2.0);
    let mut m_samples = Vec::with_capacity(40);
    for i in 0..40 {
        m_scene.camera.zoom = 1.0 + (i as f32) * 0.01;
        let t = Instant::now();
        gpu.render_bench_frame(&device, &queue, &m_scene, 1920, 1440, 2.0);
        m_samples.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let m_stats = stats(&mut m_samples);
    println!("    10M Morton | frame_med={}ms", m_stats["median_ms"]);

    json!({
        "label": label,
        "available": true,
        "adapter_name": info.name,
        "backend": format!("{:?}", info.backend),
        "device_type": format!("{:?}", info.device_type),
        "timestamps_supported": supports_ts,
        "heart_umap_first_ms": round3(heart_first_ms),
        "heart_umap_1920x1440": stats(&mut heart_samples),
        "heart_ttn_2pass_1920x1440": stats(&mut ttn_samples),
        "heart_pca3d_1920x1440": stats(&mut pca_samples),
        "morton_10m_1920x1440": m_stats,
        "scales": scale_results,
    })
}

fn main() {
    let out_path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("benchmarks/windows-measurements.json"));
    if let Some(parent) = out_path.parent() {
        let _ = fs::create_dir_all(parent);
    }

    println!("=== Cellglass Windows Benchmark Suite ===");
    let cancel = AtomicBool::new(false);

    // 1. Reader benchmarks: embedded Heart.h5ad (7 trials after 1 warm-up)
    println!("[1/5] Heart.h5ad reader benchmarks (embedded & disk streaming)...");
    {
        let mut r = Reader::open_builtin().unwrap();
        let _ = r.initial().unwrap();
    }
    let mut emb_map_ms = Vec::new();
    let mut emb_first_gene_ms = Vec::new();
    let mut emb_repeat_gene_ms = Vec::new();
    let mut emb_pca3d_ms = Vec::new();
    let mut emb_heat_ms = Vec::new();
    let mut emb_scatter_ms = Vec::new();

    for _ in 0..7 {
        let t0 = Instant::now();
        let mut r = Reader::open_builtin().unwrap();
        let loaded = r.initial().unwrap();
        emb_map_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let ttn_id = loaded.lookup.matches("TTN")[0];
        let t1 = Instant::now();
        let _ = r.expression(&[ttn_id], &loaded.manifest.matrix, &cancel, &|_| {}).unwrap();
        emb_first_gene_ms.push(t1.elapsed().as_secs_f64() * 1000.0);

        let t2 = Instant::now();
        let _ = r.expression(&[ttn_id], &loaded.manifest.matrix, &cancel, &|_| {}).unwrap();
        emb_repeat_gene_ms.push(t2.elapsed().as_secs_f64() * 1000.0);

        let t3 = Instant::now();
        let _ = r.embedding("X_pca", (0, 1), false, Some(2)).unwrap();
        emb_pca3d_ms.push(t3.elapsed().as_secs_f64() * 1000.0);

        let top8: Vec<_> = loaded.features.iter().take(8).cloned().collect();
        let t4 = Instant::now();
        let _ = r.summarize_heatmap(&top8, &loaded.manifest.matrix, &loaded.color, None, &cancel).unwrap();
        emb_heat_ms.push(t4.elapsed().as_secs_f64() * 1000.0);

        let t5 = Instant::now();
        let _ = r.scatter(AxisSource::Row, AxisSource::Gene(ttn_id), &loaded.manifest.matrix).unwrap();
        emb_scatter_ms.push(t5.elapsed().as_secs_f64() * 1000.0);
    }

    // Disk-backed Heart.h5ad via open_streaming
    let heart_file = Path::new("Resources/Heart.h5ad");
    let mut disk_map_ms = Vec::new();
    let mut disk_first_gene_ms = Vec::new();
    let mut disk_repeat_gene_ms = Vec::new();
    if heart_file.is_file() {
        let mut r = Reader::open_path(heart_file).unwrap();
        let loaded = r.initial().unwrap();
        let ttn_id = loaded.lookup.matches("TTN")[0];
        let _ = r.expression(&[ttn_id], &loaded.manifest.matrix, &cancel, &|_| {}).unwrap();
        for _ in 0..7 {
            let t0 = Instant::now();
            let mut r = Reader::open_path(heart_file).unwrap();
            let loaded = r.initial().unwrap();
            disk_map_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

            let ttn_id = loaded.lookup.matches("TTN")[0];
            let t1 = Instant::now();
            let _ = r.expression(&[ttn_id], &loaded.manifest.matrix, &cancel, &|_| {}).unwrap();
            disk_first_gene_ms.push(t1.elapsed().as_secs_f64() * 1000.0);

            let t2 = Instant::now();
            let _ = r.expression(&[ttn_id], &loaded.manifest.matrix, &cancel, &|_| {}).unwrap();
            disk_repeat_gene_ms.push(t2.elapsed().as_secs_f64() * 1000.0);
        }
    }

    let mut heart_reader = Reader::open_builtin().unwrap();
    let heart_loaded = heart_reader.initial().unwrap();
    let ttn_id = heart_loaded.lookup.matches("TTN")[0];
    let heart_ttn = heart_reader.expression(&[ttn_id], &heart_loaded.manifest.matrix, &cancel, &|_| {}).unwrap().pop().unwrap();
    let heart_pca3d = heart_reader.embedding("X_pca", (0, 1), false, Some(2)).unwrap();

    // 2. Zarr v2 synthetic fixture benchmarks (Heart 486k & 1M)
    println!("[2/5] Zarr v2 reader benchmarks...");
    let fix_dir = PathBuf::from("target/bench_fixtures");
    let heart_zarr = fix_dir.join("heart_v2.zarr");
    let heart_codes: Vec<i32> = heart_loaded.color.values.iter().map(|&v| v as i32).collect();
    let heart_labels: Vec<String> = heart_loaded.color.groups.iter().map(|g| g.name.clone()).collect();
    write_zarr_v2_fixture(&heart_zarr, &heart_loaded.map.xy, &heart_codes, &heart_labels);
    let mut zarr_heart_ms = Vec::new();
    for _ in 0..7 {
        let t = Instant::now();
        let mut r = Reader::open_path(&heart_zarr).unwrap();
        let _ = r.initial().unwrap();
        zarr_heart_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    let (m100k, c100k) = make_synthetic(100, 100_000, 16);
    let (m1m, c1m) = make_synthetic(200, 1_000_000, 16);
    let (m2m, c2m) = make_synthetic(300, 2_282_447, 16);
    let (m10m, c10m) = make_synthetic(400, 10_000_000, 16);

    let synth_1m_zarr = fix_dir.join("synth_1m_v2.zarr");
    let codes_1m: Vec<i32> = c1m.values.iter().map(|&v| v as i32).collect();
    let labels_1m: Vec<String> = c1m.groups.iter().map(|g| g.name.clone()).collect();
    write_zarr_v2_fixture(&synth_1m_zarr, &m1m.xy, &codes_1m, &labels_1m);
    let mut zarr_1m_ms = Vec::new();
    for _ in 0..7 {
        let t = Instant::now();
        let mut r = Reader::open_path(&synth_1m_zarr).unwrap();
        let _ = r.initial().unwrap();
        zarr_1m_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    // 3. Selection & search kernels (matching Harness.swift & GeometryCheck.c)
    println!("[3/5] Selection & search kernel benchmarks...");
    let mut rect_results = Vec::new();
    for (label, map, col) in [
        ("100k", &m100k, &c100k),
        ("486k_heart", &heart_loaded.map, &heart_loaded.color),
        ("1M", &m1m, &c1m),
        ("10M", &m10m, &c10m),
    ] {
        let b = Bounds {
            x0: map.bounds.x0 + map.bounds.width() * 0.25,
            y0: map.bounds.y0 + map.bounds.height() * 0.25,
            x1: map.bounds.x0 + map.bounds.width() * 0.75,
            y1: map.bounds.y0 + map.bounds.height() * 0.75,
        };
        let mut mask = vec![0u8; map.cells()];
        let mut samples = Vec::new();
        for _ in 0..10 {
            let t = Instant::now();
            let _ = select_rect(&map.xy, b, &col.values, -1, &mut mask);
            samples.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        rect_results.push(json!({ "dataset": label, "cells": map.cells(), "rect": stats(&mut samples) }));
    }

    let (lasso_poly, lasso_box) = make_256_lasso(0.0, 0.0, 5.5);
    let mut lasso_mask = vec![0u8; m10m.cells()];
    let mut lasso_10m_ms = Vec::new();
    for _ in 0..7 {
        let t = Instant::now();
        let _ = select_polygon(&m10m.xy, &lasso_poly, lasso_box, &c10m.values, -1, &mut lasso_mask);
        lasso_10m_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    let mut pick_10m_ms = Vec::new();
    for i in 0..10 {
        let x = (i as f32 - 5.0) * 0.5;
        let t = Instant::now();
        let _ = pick_point(&m10m.xy, x, 0.0, 0.25, &c10m.values, -1, None);
        pick_10m_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    // Feature search over 32,383 synthetic names/IDs (300 queries)
    let synth_feats: Vec<(String, String)> = (0..32_383)
        .map(|i| {
            let sym = if i == 1234 {
                "TTN".to_string()
            } else {
                format!("GENE{:05X}", i)
            };
            (sym, format!("ENSG{:011}", i))
        })
        .collect();
    let big_lookup = FeatureLookup::new(&synth_feats);
    let queries = ["TTN", "ENSG000000", "GENE0A", "GENE0123", "ZZZNONE", "00012", "MYH", "GENE00"];
    let mut search_ms = Vec::new();
    for q_idx in 0..300 {
        let q = queries[q_idx % queries.len()];
        let t = Instant::now();
        let _ = big_lookup.matches(q);
        search_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    // 4. GPU benchmarks: Vulkan vs DX12 + hardware timestamp queries + Morton 10M spatial cache locality!
    println!("[4/5] GPU rendering benchmarks (Vulkan vs DX12 + Morton 10M)...");
    let t_sort = Instant::now();
    let morton_10m = sort_by_spatial_grid(&m10m, &c10m);
    let morton_sort_ms = round3(t_sort.elapsed().as_secs_f64() * 1000.0);
    println!("    Morton sort 10M CPU time: {morton_sort_ms}ms");
    let scales = vec![
        (100_000, m100k, c100k),
        (1_000_000, m1m, c1m),
        (2_282_447, m2m, c2m),
        (10_000_000, m10m, c10m),
    ];
    let gpu_vulkan = bench_gpu_adapter(
        "vulkan_high_perf",
        wgpu::Backends::VULKAN,
        wgpu::PowerPreference::HighPerformance,
        &heart_loaded,
        &heart_ttn,
        &heart_pca3d,
        &scales,
        &morton_10m,
    );
    let gpu_dx12 = bench_gpu_adapter(
        "dx12_high_perf",
        wgpu::Backends::DX12,
        wgpu::PowerPreference::HighPerformance,
        &heart_loaded,
        &heart_ttn,
        &heart_pca3d,
        &scales,
        &morton_10m,
    );

    // 5. Cold startup timing via CellScope --bench-startup (5 trials)
    println!("[5/5] Cold startup benchmark (CellScope, 5 trials)...");
    let exe_candidates = [
        std::env::current_exe().expect("benchmark path").with_file_name(
            format!("cellglass{}", std::env::consts::EXE_SUFFIX),
        ),
        PathBuf::from("CellScope.exe"),
    ];
    let mut startup_ms = Vec::new();
    let mut startup_adapter = Value::Null;
    if let Some(exe) = exe_candidates.iter().find(|p| p.is_file()) {
        let tmp_json = std::env::temp_dir().join("cellglass_startup_bench.json");
        for _ in 0..5 {
            let _ = fs::remove_file(&tmp_json);
            let status = std::process::Command::new(exe.canonicalize().expect("viewer path"))
                .current_dir(std::env::temp_dir())
                .arg("--bench-startup")
                .arg(&tmp_json)
                .status();
            if status.is_ok_and(|s| s.success())
                && let Ok(bytes) = fs::read(&tmp_json)
                && let Ok(v) = serde_json::from_slice::<Value>(&bytes)
            {
                if let Some(ms) = v.get("main_to_first_frame_ms").and_then(|x| x.as_f64()) {
                    startup_ms.push(ms);
                }
                if startup_adapter.is_null() {
                    startup_adapter = v.get("adapter").cloned().unwrap_or(Value::Null);
                }
            }
        }
        let _ = fs::remove_file(&tmp_json);
    }

    let report = json!({
        "suite": "cellglass-win-bench",
        "readers": {
            "heart_embedded_h5ad": {
                "cells": 486_134,
                "map_load": stats(&mut emb_map_ms),
                "first_gene_ttn": stats(&mut emb_first_gene_ms),
                "repeat_gene_cached": stats(&mut emb_repeat_gene_ms),
                "pca_3d": stats(&mut emb_pca3d_ms),
                "heatmap_8_genes": stats(&mut emb_heat_ms),
                "custom_scatter_row_vs_ttn": stats(&mut emb_scatter_ms),
            },
            "heart_disk_streaming_h5ad": {
                "cells": 486_134,
                "map_load": stats(&mut disk_map_ms),
                "first_gene_ttn": stats(&mut disk_first_gene_ms),
                "repeat_gene_cached": stats(&mut disk_repeat_gene_ms),
            },
            "heart_zarr_v2": {
                "cells": 486_134,
                "map_load": stats(&mut zarr_heart_ms),
            },
            "synth_1m_zarr_v2": {
                "cells": 1_000_000,
                "map_load": stats(&mut zarr_1m_ms),
            }
        },
        "selection_and_search": {
            "rectangle": rect_results,
            "lasso_256_edge_10m": stats(&mut lasso_10m_ms),
            "pick_point_10m": stats(&mut pick_10m_ms),
            "search_32383_features_300q": stats(&mut search_ms),
        },
        "gpu": {
            "morton_sort_10m_ms": morton_sort_ms,
            "vulkan": gpu_vulkan,
            "dx12": gpu_dx12,
        },
        "cold_startup": {
            "exe_main_to_first_frame": stats(&mut startup_ms),
            "adapter": startup_adapter,
        },
    });

    let serialized = serde_json::to_string_pretty(&report).unwrap();
    fs::write(&out_path, &serialized).unwrap();
    println!("\nSaved benchmark results to {}", out_path.display());
    println!("{serialized}");
}
