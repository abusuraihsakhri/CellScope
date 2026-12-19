use std::fs;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use flate2::Compression;
use flate2::write::{GzEncoder, ZlibEncoder};
use std::io::Write;

use crate::atlas::{AxisSource, Camera, PlotStyle, Reader};
use crate::csv_export;
use crate::kernels::{
    Bounds, CHUNK_LIMIT, FeatureLookup, decompress_codec, filter_values, merge_selection,
    pick_point, select_polygon, select_rect,
};
use crate::library::{Catalog, is_allowed_https_url};
use crate::renderer::{CellGpuState, SceneData};
use crate::storage::Storage;
use crate::zarr_store::ZarrStore;

#[test]
fn heart_h5ad_loads_and_reads_ttn() {
    let mut r = Reader::open_builtin().expect("Heart.h5ad should open via hdf5-pure");
    let loaded = r.initial().expect("initial() should load UMAP + cell_type + genes");

    assert_eq!(loaded.manifest.count, 486_134, "Heart atlas cell count mismatch");
    assert_eq!(loaded.manifest.feature_count, 24, "Heart atlas preview gene count mismatch");
    assert!(loaded.manifest.maps.iter().any(|m| m.key == "X_umap"));
    assert!(loaded.manifest.maps.iter().any(|m| m.key == "X_pca" && m.dimensions >= 3));
    assert!(loaded.map.bounds.x0.is_finite() && loaded.map.bounds.x1 > loaded.map.bounds.x0);
    assert!(loaded.color.is_categorical(), "initial coloring should be categorical");
    let total_grouped: usize = loaded.color.groups.iter().map(|g| g.count).sum();
    assert_eq!(total_grouped, 486_134, "all cells should be accounted for across groups");

    // Search for TTN
    let hits = loaded.lookup.matches("TTN");
    assert!(!hits.is_empty(), "TTN should exist in bundled Heart.h5ad");
    let ttn_id = hits[0];
    let ttn_feat = &loaded.features[ttn_id];
    assert!(ttn_feat.label().eq_ignore_ascii_case("TTN"), "top hit for TTN should be TTN, got {}", ttn_feat.label());

    // Read TTN expression across 486,134 cells
    let cancel = AtomicBool::new(false);
    let expr = r
        .expression(&[ttn_id], &loaded.manifest.matrix, &cancel, &|_| {})
        .expect("reading TTN expression should succeed");
    assert_eq!(expr.len(), 1);
    assert_eq!(expr[0].values.len(), 486_134);
    let nonzero = expr[0].values.iter().filter(|&&v| v > 0.0).count();
    assert!(nonzero > 10_000, "TTN should have substantial cardiomyocyte expression, got {nonzero} nonzero cells");
    assert!(expr[0].high > 0.0);

    // 3D PCA embedding
    let pca3d = r.embedding("X_pca", (0, 1), false, Some(2)).expect("PCA 3D should load");
    assert!(pca3d.depth.is_some());
    assert_eq!(pca3d.cells(), 486_134);

    // Heatmap summary
    let heat = r
        .summarize_heatmap(std::slice::from_ref(ttn_feat), &loaded.manifest.matrix, &loaded.color, None, &cancel)
        .expect("heatmap summary should succeed");
    assert_eq!(heat.len(), 1);
    assert!(heat[0].span > 0.0);

    // Custom scatter (row vs TTN)
    let sc = r
        .scatter(AxisSource::Row, AxisSource::Gene(ttn_id), &loaded.manifest.matrix)
        .expect("custom scatter should work");
    assert_eq!(sc.cells(), 486_134);
}

#[test]
fn selection_and_search_kernels_work() {
    let xy = vec![
        0.0f32, 0.0,
        1.0, 0.0,
        1.0, 1.0,
        0.0, 1.0,
        5.0, 5.0,
    ];
    let vals = vec![0.0f32, 0.0, 1.0, 1.0, 2.0];
    let mut mask = vec![0u8; 5];

    let count = select_rect(&xy, Bounds { x0: -0.1, y0: -0.1, x1: 1.1, y1: 1.1 }, &vals, -1, &mut mask);
    assert_eq!(count, 4);
    assert_eq!(mask, vec![1, 1, 1, 1, 0]);

    let mut poly_mask = vec![0u8; 5];
    let tri = [[ -0.1f32, -0.1], [2.0, -0.1], [-0.1, 2.0]];
    let pcount = select_polygon(&xy, &tri, Bounds { x0: -0.1, y0: -0.1, x1: 2.0, y1: 2.0 }, &vals, -1, &mut poly_mask);
    assert_eq!(pcount, 3);
    assert_eq!(poly_mask, vec![1, 1, 0, 1, 0]);

    // Verify banded 256-edge polygon matches brute-force scalar ray cast byte for byte.
    let mut big_poly = Vec::with_capacity(64);
    let mut pb = Bounds { x0: f32::INFINITY, y0: f32::INFINITY, x1: f32::NEG_INFINITY, y1: f32::NEG_INFINITY };
    for i in 0..64 {
        let a = (i as f32) * std::f32::consts::TAU / 64.0;
        let rad = 2.0 + 0.7 * (a * 5.0).sin();
        let x = a.cos() * rad;
        let y = a.sin() * rad;
        pb.x0 = pb.x0.min(x);
        pb.y0 = pb.y0.min(y);
        pb.x1 = pb.x1.max(x);
        pb.y1 = pb.y1.max(y);
        big_poly.push([x, y]);
    }
    let test_xy: Vec<f32> = (-25..25).flat_map(|ix| (-25..25).flat_map(move |iy| [ix as f32 * 0.12, iy as f32 * 0.12])).collect();
    let test_vals = vec![0.0f32; test_xy.len() / 2];
    let mut banded = vec![0u8; test_vals.len()];
    let bcount = select_polygon(&test_xy, &big_poly, pb, &test_vals, -1, &mut banded);
    let mut scalar = vec![0u8; test_vals.len()];
    let mut scount = 0usize;
    for i in 0..test_vals.len() {
        let (x, y) = (test_xy[i * 2], test_xy[i * 2 + 1]);
        let mut inside = false;
        let mut j = big_poly.len() - 1;
        for k in 0..big_poly.len() {
            let (xi, yi) = (big_poly[k][0], big_poly[k][1]);
            let (xj, yj) = (big_poly[j][0], big_poly[j][1]);
            if ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi) {
                inside = !inside;
            }
            j = k;
        }
        scalar[i] = inside as u8;
        scount += inside as usize;
    }
    assert_eq!(bcount, scount);
    assert_eq!(banded, scalar, "banded polygon mask must match scalar ray cast exactly");

    let mut filt = vec![0u8; 5];
    assert_eq!(filter_values(&vals, 1.0, 2.0, None, &mut filt), 3);
    assert_eq!(filt, vec![0, 0, 1, 1, 1]);

    // Intersect filter with rect mask
    assert_eq!(merge_selection(&mut filt, &mask, 2), 2);
    assert_eq!(filt, vec![0, 0, 1, 1, 0]);

    assert_eq!(pick_point(&xy, 0.95, 0.05, 0.2, &vals, -1, None), Some(1));
    assert_eq!(pick_point(&xy, 99.0, 99.0, 0.2, &vals, -1, None), None);

    // Verify AVX2 rect & pick handle NaN and exact boundary points identically.
    let nan_xy = vec![
        f32::NAN, 0.0,
        0.0, f32::NAN,
        0.5, 0.5,
        1.0, 1.0,
        -0.5, 0.5,
        0.2, 0.2,
    ];
    let nan_vals = vec![0.0f32; 6];
    let mut nan_mask = vec![0u8; 6];
    let nc = select_rect(&nan_xy, Bounds { x0: 0.0, y0: 0.0, x1: 1.0, y1: 1.0 }, &nan_vals, -1, &mut nan_mask);
    assert_eq!(nc, 3);
    assert_eq!(nan_mask, vec![0, 0, 1, 1, 0, 1]);
    assert_eq!(pick_point(&nan_xy, 0.21, 0.19, 0.2, &nan_vals, -1, None), Some(5));

    let lookup = FeatureLookup::new(&[
        ("MYH6".into(), "ENSG00000197616".into()),
        ("TTN".into(), "ENSG00000155657".into()),
        ("TNNT2".into(), "ENSG00000118194".into()),
    ]);
    assert_eq!(lookup.matches("ttn"), vec![1]);
    assert_eq!(lookup.matches("tnn"), vec![2]);
    assert_eq!(lookup.matches("ENSG00000197616"), vec![0]);
}

#[test]
fn csv_formula_injection_is_neutralized() {
    assert_eq!(csv_export::quote_csv("=cmd|' /C calc'!A0"), "\"'=cmd|' /C calc'!A0\"");
    assert_eq!(csv_export::quote_csv("+SUM(A1:A2)"), "\"'+SUM(A1:A2)\"");
    assert_eq!(csv_export::quote_csv("@RISK"), "\"'@RISK\"");
    assert_eq!(csv_export::quote_csv("-1+1"), "\"'-1+1\"");
    assert_eq!(csv_export::quote_csv("Cardiomyocyte"), "\"Cardiomyocyte\"");
    assert_eq!(csv_export::quote_csv("a\"b"), "\"a\"\"b\"");
}

#[test]
fn codec_decompression_and_bomb_guard() {
    let payload = b"Cellglass pure Rust codec roundtrip test!";
    let mut zenc = ZlibEncoder::new(Vec::new(), Compression::default());
    zenc.write_all(payload).unwrap();
    let zbytes = zenc.finish().unwrap();
    assert_eq!(decompress_codec("zlib", &zbytes, Some(payload.len())).unwrap(), payload);

    let mut genc = GzEncoder::new(Vec::new(), Compression::default());
    genc.write_all(payload).unwrap();
    let gbytes = genc.finish().unwrap();
    assert_eq!(decompress_codec("gzip", &gbytes, Some(payload.len())).unwrap(), payload);

    // Reject bomb exceeding expected limit
    let big = vec![0u8; 4096];
    let mut zbig = ZlibEncoder::new(Vec::new(), Compression::default());
    zbig.write_all(&big).unwrap();
    let zbig_bytes = zbig.finish().unwrap();
    assert!(decompress_codec("zlib", &zbig_bytes, Some(16)).is_err());
    assert!(decompress_codec("zlib", &zbig_bytes, Some(CHUNK_LIMIT)).unwrap().len() == 4096);
}

#[test]
fn zarr_v2_read_and_path_traversal_guard() {
    let dir = std::env::temp_dir().join(format!("cellglass_zarr_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("obsm/X_umap")).unwrap();
    fs::create_dir_all(dir.join("obs/label")).unwrap();
    fs::write(dir.join(".zgroup"), r#"{"zarr_format":2}"#).unwrap();
    fs::write(dir.join("obsm/.zgroup"), r#"{"zarr_format":2}"#).unwrap();
    fs::write(dir.join("obs/.zgroup"), r#"{"zarr_format":2}"#).unwrap();
    fs::write(
        dir.join("obsm/X_umap/.zarray"),
        r#"{"zarr_format":2,"shape":[3,2],"chunks":[3,2],"dtype":"<f4","compressor":null,"fill_value":0,"order":"C","filters":null}"#,
    )
    .unwrap();
    let coords: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let bytes: Vec<u8> = coords.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(dir.join("obsm/X_umap/0.0"), bytes).unwrap();
    fs::write(
        dir.join("obs/label/.zarray"),
        r#"{"zarr_format":2,"shape":[3],"chunks":[3],"dtype":"|S4","compressor":null,"fill_value":0,"order":"C","filters":null}"#,
    )
    .unwrap();
    fs::write(dir.join("obs/label/0"), b"CM\0\0FB\0\0EC\0\0").unwrap();

    let store = ZarrStore::open(&dir).expect("Zarr v2 should open");
    assert_eq!(store.read_f32("obsm/X_umap", 0, 3, 0, 2).unwrap(), coords);
    assert_eq!(store.strings("obs/label", 0, 3).unwrap(), vec!["CM", "FB", "EC"]);
    assert!(store.shape("../Windows").is_err(), "path traversal must be blocked");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn catalog_and_url_security_checks() {
    let entries = Catalog::entries();
    assert_eq!(entries.len(), 52, "Catalog should contain all 52 public datasets");
    assert!(is_allowed_https_url("https://datasets.cellxgene.cziscience.com/abc.h5ad"));
    assert!(!is_allowed_https_url("http://datasets.cellxgene.cziscience.com/abc.h5ad"));
    assert!(!is_allowed_https_url("https://evil.example.com/abc.h5ad"));
    for e in entries {
        let plan = e.preview().expect("every catalog entry should have a preview plan");
        plan.validate(e).expect("every preview plan should validate cleanly");
    }
}

#[test]
fn gpu_shader_compiles_and_renders_heart_atlas() {
    let mut r = Reader::open_builtin().unwrap();
    let loaded = r.initial().unwrap();
    let instance = eframe::egui_wgpu::wgpu::Instance::default();
    let adapter = match pollster_block(instance.request_adapter(&Default::default())) {
        Ok(a) => a,
        Err(_) => return, // Skip only on headless machines with zero GPU/WARP adapter.
    };
    let (device, queue) = pollster_block(adapter.request_device(&Default::default())).expect("device");
    let gpu = CellGpuState::new(&device, eframe::egui_wgpu::wgpu::TextureFormat::Rgba8Unorm);

    // 1. Render Heart UMAP (cell_type)
    let out_umap = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/verify_heart_umap.png");
    let scene_umap = SceneData {
        slot: 0,
        map: loaded.map.clone(),
        color: loaded.color.clone(),
        mask: None,
        mask_id: 0,
        focus: -1,
        style: PlotStyle::default(),
        camera: Camera::default(),
    };
    gpu.render_png(&device, &queue, &scene_umap, 960, 720, 1.0, &out_umap).expect("UMAP PNG render");
    let img = image::open(&out_umap).expect("open UMAP png").to_rgba8();
    assert_eq!(img.dimensions(), (960, 720));
    let bg = img.get_pixel(0, 0);
    let non_bg = img.pixels().filter(|p| p != &bg).count();
    assert!(non_bg > 20_000, "UMAP render should draw substantial cell pixels, got {non_bg}");

    // 2. Render Heart TTN expression
    let ttn_id = loaded.lookup.matches("TTN")[0];
    let ttn = r.expression(&[ttn_id], &loaded.manifest.matrix, &AtomicBool::new(false), &|_| {}).unwrap().pop().unwrap();
    let out_ttn = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/verify_heart_ttn.png");
    let scene_ttn = SceneData {
        slot: 0,
        map: loaded.map.clone(),
        color: ttn,
        mask: None,
        mask_id: 0,
        focus: -1,
        style: PlotStyle::default(),
        camera: Camera::default(),
    };
    gpu.render_png(&device, &queue, &scene_ttn, 960, 720, 1.0, &out_ttn).expect("TTN PNG render");
    assert!(out_ttn.exists());

    // 3. Render 3D PCA
    let pca3d = r.embedding("X_pca", (0, 1), false, Some(2)).unwrap();
    let out_pca = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/verify_heart_pca3d.png");
    let scene_pca = SceneData {
        slot: 0,
        map: pca3d,
        color: loaded.color.clone(),
        mask: None,
        mask_id: 0,
        focus: -1,
        style: PlotStyle::default(),
        camera: Camera { yaw: 0.5, pitch: 0.35, ..Camera::default() },
    };
    gpu.render_png(&device, &queue, &scene_pca, 960, 720, 1.0, &out_pca).expect("PCA 3D PNG render");
    assert!(out_pca.exists());

    // 4. Test 750k+ compute-grid shader path (place_cells + shade_cells)
    let big_n = 800_000usize;
    let mut big_xy = Vec::with_capacity(big_n * 2);
    let mut big_val = Vec::with_capacity(big_n);
    for i in 0..big_n {
        let a = (i as f32) * 0.017;
        let rad = ((i % 1000) as f32) / 1000.0;
        big_xy.push(a.cos() * rad);
        big_xy.push(a.sin() * rad);
        big_val.push((i % 5) as f32);
    }
    let big_map = crate::atlas::Embedding {
        id: 9001,
        key: "big".into(),
        axes: (0, 1),
        xy: std::sync::Arc::new(big_xy),
        bounds: Bounds { x0: -1.0, y0: -1.0, x1: 1.0, y1: 1.0 },
        depth: None,
        scatter: None,
    };
    let big_color = crate::atlas::Coloring::categorical(9002, "g".into(), big_val, (0..5).map(|i| format!("G{i}")).collect(), &big_map);
    let out_grid = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/verify_grid_800k.png");
    let scene_grid = SceneData {
        slot: 0,
        map: big_map,
        color: big_color,
        mask: None,
        mask_id: 0,
        focus: -1,
        style: PlotStyle::default(),
        camera: Camera::default(),
    };
    gpu.render_png(&device, &queue, &scene_grid, 960, 720, 1.0, &out_grid).expect("800k grid PNG render");
    let gimg = image::open(&out_grid).unwrap().to_rgba8();
    let gbg = gimg.get_pixel(0, 0);
    let gnon_bg = gimg.pixels().filter(|p| p != &gbg).count();
    assert!(gnon_bg > 50_000, "800k compute grid should render densely, got {gnon_bg}");
}

fn pollster_block<F: std::future::Future>(fut: F) -> F::Output {
    use std::task::{Context, Poll, Waker};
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

#[test]
fn zarr_v3_sharded_crc32c_and_blosc_bitshuffle_verify() {
    let dir = std::env::temp_dir().join(format!("cellglass_zarr3_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("obsm/X_umap/c/0")).unwrap();
    fs::create_dir_all(dir.join("obs/vlen_lbl/c")).unwrap();
    fs::create_dir_all(dir.join("obs/blosc_val")).unwrap();
    fs::write(dir.join("zarr.json"), r#"{"zarr_format":3,"node_type":"group","attributes":{}}"#).unwrap();
    fs::write(dir.join("obsm/zarr.json"), r#"{"zarr_format":3,"node_type":"group","attributes":{}}"#).unwrap();
    fs::write(dir.join("obs/zarr.json"), r#"{"zarr_format":3,"node_type":"group","attributes":{}}"#).unwrap();

    // 1. Sharded indexed Zarr v3 array (4x2 f32, shard=[4,2], inner chunk=[2,2], crc32c on inner + index)
    fs::write(
        dir.join("obsm/X_umap/zarr.json"),
        r#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4, 2],
            "data_type": "float32",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [4, 2] } },
            "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
            "fill_value": 0.0,
            "codecs": [{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [2, 2],
                    "codecs": [
                        { "name": "bytes", "configuration": { "endian": "little" } },
                        { "name": "crc32c" }
                    ],
                    "index_codecs": [
                        { "name": "bytes", "configuration": { "endian": "little" } },
                        { "name": "crc32c" }
                    ],
                    "index_location": "end"
                }
            }]
        }"#,
    )
    .unwrap();
    let chunk0: [f32; 4] = [1.0, -2.0, 3.5, 4.25];
    let chunk1: [f32; 4] = [5.0, f32::NAN, 7.0, 8.75];
    let mut c0_bytes: Vec<u8> = chunk0.iter().flat_map(|v| v.to_le_bytes()).collect();
    c0_bytes.extend_from_slice(&crc32c::crc32c(&c0_bytes).to_le_bytes());
    let mut c1_bytes: Vec<u8> = chunk1.iter().flat_map(|v| v.to_le_bytes()).collect();
    c1_bytes.extend_from_slice(&crc32c::crc32c(&c1_bytes).to_le_bytes());
    let mut shard = Vec::new();
    let off0 = 0u64;
    let len0 = c0_bytes.len() as u64;
    shard.extend_from_slice(&c0_bytes);
    let off1 = shard.len() as u64;
    let len1 = c1_bytes.len() as u64;
    shard.extend_from_slice(&c1_bytes);
    let mut index = Vec::new();
    index.extend_from_slice(&off0.to_le_bytes());
    index.extend_from_slice(&len0.to_le_bytes());
    index.extend_from_slice(&off1.to_le_bytes());
    index.extend_from_slice(&len1.to_le_bytes());
    let idx_crc = crc32c::crc32c(&index);
    shard.extend_from_slice(&index);
    shard.extend_from_slice(&idx_crc.to_le_bytes());
    fs::write(dir.join("obsm/X_umap/c/0/0"), &shard).unwrap();

    // 2. Zarr v3 vlen-utf8 string vector
    fs::write(
        dir.join("obs/vlen_lbl/zarr.json"),
        r#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [3],
            "data_type": "string",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [3] } },
            "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
            "fill_value": "",
            "codecs": [{ "name": "vlen-utf8" }]
        }"#,
    )
    .unwrap();
    let mut vlen = Vec::new();
    vlen.extend_from_slice(&3u32.to_le_bytes());
    for s in ["Atrial", "Ventricular", "Fibroblast"] {
        vlen.extend_from_slice(&(s.len() as u32).to_le_bytes());
        vlen.extend_from_slice(s.as_bytes());
    }
    fs::write(dir.join("obs/vlen_lbl/c/0"), &vlen).unwrap();

    // 3. Blosc1 LZ4 + byte-shuffle vector (Zarr v2 node inside same store to test Blosc decoder directly)
    let raw_floats: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let raw_bytes: Vec<u8> = raw_floats.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut shuffled = vec![0u8; raw_bytes.len()];
    for j in 0..4 {
        for i in 0..8 {
            shuffled[j * 8 + i] = raw_bytes[i * 4 + j];
        }
    }
    let comp = lz4_flex::block::compress(&shuffled);
    let bstart = 20u32;
    let cbytes = bstart + 4 + comp.len() as u32;
    let mut blosc = vec![0u8; cbytes as usize];
    blosc[0] = 2; // version
    blosc[1] = 1; // lz4 version
    blosc[2] = 0x01 | (1 << 5); // byte shuffle + LZ4
    blosc[3] = 4; // typesize
    blosc[4..8].copy_from_slice(&(raw_bytes.len() as u32).to_le_bytes());
    blosc[8..12].copy_from_slice(&(raw_bytes.len() as u32).to_le_bytes());
    blosc[12..16].copy_from_slice(&cbytes.to_le_bytes());
    blosc[16..20].copy_from_slice(&bstart.to_le_bytes());
    blosc[20..24].copy_from_slice(&(comp.len() as i32).to_le_bytes());
    blosc[24..].copy_from_slice(&comp);
    let decoded = decompress_codec("blosc", &blosc, Some(raw_bytes.len())).expect("Blosc LZ4+shuffle decode");
    assert_eq!(decoded, raw_bytes);

    // Test reading Zarr v3 store
    let store = ZarrStore::open(&dir).expect("Zarr v3 store should open");
    let xy = store.read_f32("obsm/X_umap", 0, 4, 0, 2).expect("sharded v3 read_f32");
    assert_eq!(xy[0], 1.0);
    assert_eq!(xy[1], -2.0);
    assert_eq!(xy[2], 3.5);
    assert_eq!(xy[3], 4.25);
    assert_eq!(xy[4], 5.0);
    assert!(xy[5].is_nan());
    assert_eq!(xy[6], 7.0);
    assert_eq!(xy[7], 8.75);
    assert_eq!(
        store.strings("obs/vlen_lbl", 0, 3).unwrap(),
        vec!["Atrial", "Ventricular", "Fibroblast"]
    );

    // Corrupt a byte in the shard and verify CRC32C rejection!
    drop(store);
    let mut bad = shard.clone();
    bad[0] ^= 0xFF;
    fs::write(dir.join("obsm/X_umap/c/0/0"), &bad).unwrap();
    let bad_store = ZarrStore::open(&dir).unwrap();
    assert!(bad_store.read_f32("obsm/X_umap", 0, 4, 0, 2).is_err(), "corrupted CRC32C must fail");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn grid_cache_25_case_pixel_exact_match() {
    let instance = eframe::egui_wgpu::wgpu::Instance::default();
    let adapter = match pollster_block(instance.request_adapter(&Default::default())) {
        Ok(a) => a,
        Err(_) => return,
    };
    let (device, queue) = pollster_block(adapter.request_device(&Default::default())).expect("device");
    let gpu = CellGpuState::new(&device, eframe::egui_wgpu::wgpu::TextureFormat::Bgra8Unorm);

    // 760k points triggers the atomic compute-grid path; include NaNs and overlapping priorities!
    let n = 760_000usize;
    let mut xy = Vec::with_capacity(n * 2);
    let mut vals = Vec::with_capacity(n);
    let mut mask = vec![0u8; n];
    for i in 0..n {
        if i % 97 == 0 {
            xy.push(f32::NAN);
            xy.push(0.0);
        } else {
            let a = (i as f32) * 0.013;
            let rad = ((i % 700) as f32) / 700.0;
            xy.push(a.cos() * rad);
            xy.push(a.sin() * rad);
        }
        vals.push((i % 6) as f32);
    }
    for (i, m) in mask.iter_mut().enumerate() {
        if i % 5 == 0 {
            *m = 1;
        }
    }
    let map = crate::atlas::Embedding {
        id: 50_001,
        key: "grid_verify".into(),
        axes: (0, 1),
        xy: std::sync::Arc::new(xy),
        bounds: Bounds { x0: -1.0, y0: -1.0, x1: 1.0, y1: 1.0 },
        depth: None,
        scatter: None,
    };
    let color_cat = crate::atlas::Coloring::categorical(
        50_002,
        "group".into(),
        vals.clone(),
        (0..6).map(|i| format!("G{i}")).collect(),
        &map,
    );
    let color_cont = crate::atlas::Coloring::continuous(50_003, "gene".into(), vals, Some(0));
    let mask_arc = std::sync::Arc::new(mask);
    let (w, h) = (640u32, 480u32);
    let base_scene = SceneData {
        slot: 70,
        map: map.clone(),
        color: color_cat.clone(),
        mask: None,
        mask_id: 0,
        focus: -1,
        style: PlotStyle::default(),
        camera: Camera::default(),
    };
    let k = base_scene.camera.scale(&map, w as f32, h as f32);
    let px = |dx: f32, dy: f32| [dx / k, -dy / k];

    // 25 cases: integer pans (positive & boundary crossing), zoom, focus, mask, isolate, light, scheme, log, gene foreground.
    let cases: Vec<(SceneData, bool)> = vec![
        // Warm cache baseline (rebuild)
        (SceneData { camera: Camera { offset: px(0.0, 0.0), ..Camera::default() }, ..base_scene.clone() }, false),
        // Integer pan reuses (1..10)
        (SceneData { camera: Camera { offset: px(4.0, 0.0), ..Camera::default() }, ..base_scene.clone() }, true),
        (SceneData { camera: Camera { offset: px(8.0, 0.0), ..Camera::default() }, ..base_scene.clone() }, true),
        (SceneData { camera: Camera { offset: px(16.0, 12.0), ..Camera::default() }, ..base_scene.clone() }, true),
        (SceneData { camera: Camera { offset: px(32.0, 24.0), ..Camera::default() }, ..base_scene.clone() }, true),
        (SceneData { camera: Camera { offset: px(48.0, 36.0), ..Camera::default() }, ..base_scene.clone() }, true),
        (SceneData { camera: Camera { offset: px(60.0, 50.0), ..Camera::default() }, ..base_scene.clone() }, true),
        (SceneData { camera: Camera { offset: px(1.0, 1.0), ..Camera::default() }, ..base_scene.clone() }, true),
        (SceneData { camera: Camera { offset: px(25.0, 3.0), ..Camera::default() }, ..base_scene.clone() }, true),
        (SceneData { camera: Camera { offset: px(55.0, 45.0), ..Camera::default() }, ..base_scene.clone() }, true),
        // Light mode toggle (same grid priority — should reuse!)
        (SceneData { style: PlotStyle { light: true, ..PlotStyle::default() }, camera: Camera { offset: px(55.0, 45.0), ..Camera::default() }, ..base_scene.clone() }, true),
        // Cross pad boundary (forces rebuild)
        (SceneData { camera: Camera { offset: px(150.0, 0.0), ..Camera::default() }, ..base_scene.clone() }, false),
        // Back inside new grid (reuse)
        (SceneData { camera: Camera { offset: px(158.0, 4.0), ..Camera::default() }, ..base_scene.clone() }, true),
        // Focus group 2 (forces rebuild)
        (SceneData { focus: 2, camera: Camera { offset: px(158.0, 4.0), ..Camera::default() }, ..base_scene.clone() }, false),
        (SceneData { focus: 2, camera: Camera { offset: px(162.0, 8.0), ..Camera::default() }, ..base_scene.clone() }, true),
        // Isolate mode (forces rebuild)
        (SceneData { focus: 2, style: PlotStyle { hide_others: true, ..PlotStyle::default() }, camera: Camera { offset: px(162.0, 8.0), ..Camera::default() }, ..base_scene.clone() }, false),
        (SceneData { focus: 2, style: PlotStyle { hide_others: true, ..PlotStyle::default() }, camera: Camera { offset: px(170.0, 10.0), ..Camera::default() }, ..base_scene.clone() }, true),
        // Selection mask (forces rebuild)
        (SceneData { mask: Some(mask_arc.clone()), mask_id: 1, camera: Camera { offset: px(170.0, 10.0), ..Camera::default() }, ..base_scene.clone() }, false),
        (SceneData { mask: Some(mask_arc.clone()), mask_id: 1, camera: Camera { offset: px(174.0, 14.0), ..Camera::default() }, ..base_scene.clone() }, true),
        // Continuous gene foreground (forces rebuild)
        (SceneData { color: color_cont.clone(), camera: Camera { offset: px(174.0, 14.0), ..Camera::default() }, ..base_scene.clone() }, false),
        (SceneData { color: color_cont.clone(), camera: Camera { offset: px(178.0, 18.0), ..Camera::default() }, ..base_scene.clone() }, true),
        // Color scheme + log toggle (same priority — should reuse!)
        (SceneData { color: color_cont.clone(), style: PlotStyle { scheme: 1, logarithmic: true, ..PlotStyle::default() }, camera: Camera { offset: px(178.0, 18.0), ..Camera::default() }, ..base_scene.clone() }, true),
        // Zoom change (forces rebuild)
        (SceneData { color: color_cont.clone(), camera: Camera { zoom: 1.5, offset: px(0.0, 0.0), ..Camera::default() }, ..base_scene.clone() }, false),
        // Negative focus with mask
        (SceneData { color: color_cont.clone(), mask: Some(mask_arc.clone()), mask_id: 2, camera: Camera { zoom: 1.5, offset: px(0.0, 0.0), ..Camera::default() }, ..base_scene.clone() }, false),
        // Subpixel shift invalidates grid
        (SceneData { color: color_cont.clone(), mask: Some(mask_arc), mask_id: 2, camera: Camera { zoom: 1.5, offset: [0.5 / (k * 1.5), 0.0], ..Camera::default() }, ..base_scene.clone() }, false),
    ];
    assert_eq!(cases.len(), 25);

    for (idx, (scene, expect_reuse)) in cases.into_iter().enumerate() {
        let (used, reused, cached_px) = gpu.render_to_bytes(&device, &queue, &scene, w, h, 1.0);
        assert!(used, "case {idx} should use compute grid");
        assert_eq!(reused, expect_reuse, "case {idx} reuse mismatch");

        // Render the exact same scene into a clean uncached slot and verify byte-for-byte equality!
        let fresh_scene = SceneData { slot: 71 + idx, ..scene };
        let (_, fresh_reused, fresh_px) = gpu.render_to_bytes(&device, &queue, &fresh_scene, w, h, 1.0);
        assert!(!fresh_reused, "fresh slot must not reuse");
        assert_eq!(cached_px, fresh_px, "case {idx} cached grid pixels differ from fresh rebuild!");
    }
}

#[test]
#[ignore]
fn real_cz_cellxgene_neuronal_csr_preview_and_column_cache() {
    let cancel = AtomicBool::new(false);
    let entry = Catalog::entries()
        .iter()
        .find(|e| e.name == "Neuronal" && e.series == "Heart Cell Atlas")
        .expect("Heart Neuronal entry exists")
        .clone();

    // 1. Download lightweight Zarr v2 map preview via HTTPS + ETag + Content-Range + zlib verification
    let preview_path = crate::library::download_preview(&entry, &cancel, &|_| {})
        .expect("real CZ CELLxGENE map preview download should succeed");
    let mut pr = Reader::open_path(&preview_path).expect("preview Zarr should open");
    let ploaded = pr.initial().expect("preview Zarr initial() should succeed");
    assert_eq!(ploaded.manifest.count, entry.cells);
    assert!(ploaded.manifest.is_map_preview);

    // 2. Download real 23 MB CSR gzip H5AD (3,961 cells x 32,330 genes) via multipart MD5 verification
    let h5ad_path = crate::library::download_full(&entry, &cancel, &|_| {})
        .expect("real CZ CELLxGENE Neuronal H5AD download should succeed");
    let mut hr = Reader::open_path(&h5ad_path).expect("real CSR H5AD should open streaming");
    let hloaded = hr.initial().expect("real CSR H5AD initial() should succeed");
    assert_eq!(hloaded.manifest.count, 3_961);
    assert_eq!(hloaded.manifest.feature_count, 32_330);
    assert!(hloaded.manifest.maps.iter().any(|m| m.key == "X_umap"));

    // Read a real gene (e.g. index 0 and search TTN) from raw CSR matrix
    let gene_id = hloaded.lookup.matches("TTN").first().copied().unwrap_or(0);
    let raw_col = hr
        .expression(&[gene_id], &hloaded.manifest.matrix, &cancel, &|_| {})
        .expect("raw CSR gene read should succeed")
        .pop()
        .unwrap();
    assert_eq!(raw_col.values.len(), 3_961);

    // Build optional Column Cache (CGCOL001) and verify exact float-for-float match!
    hr.build_index(&hloaded.manifest.matrix, &cancel, &|_| {})
        .expect("building column cache on real CSR H5AD should succeed");
    let mut hr2 = Reader::open_path(&h5ad_path).unwrap();
    let idx_col = hr2
        .expression(&[gene_id], &hloaded.manifest.matrix, &cancel, &|_| {})
        .expect("indexed gene read should succeed")
        .pop()
        .unwrap();
    assert_eq!(raw_col.values, idx_col.values, "column cache must match raw CSR bit-for-bit");
    let _ = hr2.remove_index(&hloaded.manifest.matrix);
    println!(
        "PASS real CZ CELLxGENE Neuronal: {} cells x {} genes, preview + CSR H5AD + CGCOL001 verified!",
        hloaded.manifest.count, hloaded.manifest.feature_count
    );
}

/// Fixed-seed xorshift so failures reproduce exactly.
fn rng_f32(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 40) as f32 / (1u64 << 24) as f32
}

/// Random points in [-1, 1]², with NaNs and exact rectangle-edge values mixed in.
fn kernel_points(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    let mut xy = Vec::with_capacity(n * 2);
    for i in 0..n {
        let (x, y) = match i % 101 {
            0 => (f32::NAN, 0.0),
            1 => (0.0, f32::NAN),
            2 => (-0.25, 0.1), // on the left edge of the test rectangle
            3 => (0.1, 0.5),   // on the top edge
            _ => (rng_f32(&mut s) * 2.0 - 1.0, rng_f32(&mut s) * 2.0 - 1.0),
        };
        xy.push(x);
        xy.push(y);
    }
    xy
}

#[test]
fn simd_kernels_match_scalar_paths() {
    // Sizes cross the 65,536-point chunk boundary and are not multiples of 8.
    for (n, seed) in [(7usize, 1u64), (1_003, 2), (65_536, 3), (200_013, 4)] {
        let xy = kernel_points(n, seed);
        // All points share class 3, so `focus = 3` selects the same points as `focus = -1`
        // but forces the scalar loop instead of the AVX2 chunk.
        let vals = vec![3.0f32; n];

        let b = Bounds { x0: -0.25, y0: -0.4, x1: 0.6, y1: 0.5 };
        let mut simd = vec![0u8; n];
        let mut scalar = vec![0u8; n];
        let c_simd = select_rect(&xy, b, &vals, -1, &mut simd);
        let c_scalar = select_rect(&xy, b, &vals, 3, &mut scalar);
        let reference: Vec<u8> = (0..n)
            .map(|i| {
                let (x, y) = (xy[i * 2], xy[i * 2 + 1]);
                (x >= b.x0 && x <= b.x1 && y >= b.y0 && y <= b.y1) as u8
            })
            .collect();
        assert_eq!(simd, reference, "select_rect AVX2 path, n={n}");
        assert_eq!(scalar, reference, "select_rect scalar path, n={n}");
        let expected = reference.iter().filter(|&&m| m != 0).count();
        assert_eq!((c_simd, c_scalar), (expected, expected), "select_rect count, n={n}");

        let mut s = seed ^ 0x9E37_79B9;
        for _ in 0..50 {
            let (x, y) = (rng_f32(&mut s) * 2.2 - 1.1, rng_f32(&mut s) * 2.2 - 1.1);
            let r = 0.002 + rng_f32(&mut s) * 0.05;
            assert_eq!(
                pick_point(&xy, x, y, r, &vals, -1, None),
                pick_point(&xy, x, y, r, &vals, 3, None),
                "pick_point at ({x}, {y}) r={r}, n={n}"
            );
        }

        // A concave polygon with enough edges to use the banded SIMD path.
        let poly: Vec<[f32; 2]> = (0..64)
            .map(|k| {
                let a = k as f32 / 64.0 * std::f32::consts::TAU;
                let r = if k % 2 == 0 { 0.9 } else { 0.45 };
                [a.cos() * r, a.sin() * r]
            })
            .collect();
        let pb = Bounds { x0: -0.9, y0: -0.9, x1: 0.9, y1: 0.9 };
        let mut poly_mask = vec![0u8; n];
        let pc = select_polygon(&xy, &poly, pb, &vals, -1, &mut poly_mask);
        let poly_ref: Vec<u8> = (0..n)
            .map(|i| {
                let (x, y) = (xy[i * 2], xy[i * 2 + 1]);
                if !(x >= pb.x0 && x <= pb.x1 && y >= pb.y0 && y <= pb.y1) {
                    return 0;
                }
                let mut inside = false;
                let mut j = poly.len() - 1;
                for k in 0..poly.len() {
                    let ([xi, yi], [xj, yj]) = (poly[k], poly[j]);
                    if (yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi {
                        inside = !inside;
                    }
                    j = k;
                }
                inside as u8
            })
            .collect();
        let mismatches = (0..n).filter(|&i| poly_mask[i] != poly_ref[i]).count();
        assert_eq!(mismatches, 0, "select_polygon differs from even-odd reference at {mismatches} of {n} points");
        assert_eq!(pc, poly_ref.iter().filter(|&&m| m != 0).count());
    }
}

#[test]
fn application_theme_switches_both_ways() {
    let ctx = eframe::egui::Context::default();
    for light in [false, true, false] {
        let ink = crate::theme::apply_visuals(&ctx, light);
        let style = ctx.global_style();
        let v = &style.visuals;
        assert_eq!(v.dark_mode, !light);
        assert_eq!(v.panel_fill, ink.panel);
        assert_eq!(v.window_fill, ink.rail);
        assert_eq!(v.override_text_color, Some(ink.text));
        assert_eq!(ink.text.r() < ink.panel.r(), light);
    }
}
