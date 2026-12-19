use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use directories::ProjectDirs;
use md5::{Digest, Md5};
use serde::Deserialize;
use serde_json::json;

use crate::kernels::{decompress_codec, unpack_column};
use crate::storage::{GlassError, NumberFormat};
use crate::theme::{Ink, format_bytes};

pub const CATALOG_JSON: &str = include_str!("../Resources/Catalog.json");
pub const PREVIEWS_JSON: &str = include_str!("../Resources/Previews.json");
pub const CREDITS_TXT: &str = include_str!("../Resources/Credits.txt");
const ALLOWED_HOST: &str = "datasets.cellxgene.cziscience.com";
const MULTIPART_BLOCK: usize = 8 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Collection {
    Heart,
    Lung,
    Tabula,
    Retina,
}

impl Collection {
    pub const ALL: [Collection; 4] = [Self::Heart, Self::Lung, Self::Tabula, Self::Retina];
    pub fn name(self) -> &'static str {
        match self {
            Self::Heart => "Heart Cell Atlas",
            Self::Lung => "Human Lung Cell Atlas",
            Self::Tabula => "Tabula Sapiens",
            Self::Retina => "Human Retina Atlas",
        }
    }
    pub fn subtitle(self) -> &'static str {
        match self {
            Self::Heart => "Litviňuková et al. · Nature, 2020",
            Self::Lung => "Human Cell Atlas · Nature Medicine, 2023",
            Self::Tabula => "Tabula Sapiens Consortium · Science, 2022",
            Self::Retina => "Adult retina · Cell Genomics, 2023",
        }
    }
    pub fn tint(self) -> eframe::egui::Color32 {
        match self {
            Self::Heart => Ink::HEART,
            Self::Lung => Ink::LUNG,
            Self::Tabula => Ink::TABULA,
            Self::Retina => Ink::RETINA,
        }
    }
    pub fn from_series(s: &str) -> Self {
        match s {
            "Heart Cell Atlas" => Self::Heart,
            "Human Lung Cell Atlas" => Self::Lung,
            "Human Retina Atlas" => Self::Retina,
            _ => Self::Tabula,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Entry {
    pub id: String,
    pub name: String,
    pub series: String,
    pub cells: usize,
    pub features: usize,
    pub bytes: u64,
    pub url: String,
    pub page: String,
    pub doi: String,
}

impl Entry {
    pub fn source(&self) -> Collection {
        Collection::from_series(&self.series)
    }
    pub fn size_label(&self) -> String {
        format_bytes(self.bytes)
    }
    pub fn full_title(&self) -> String {
        format!("{} · {}", self.series, self.name)
    }
    pub fn slug(&self) -> &str {
        self.url
            .rsplit('/')
            .next()
            .unwrap_or(&self.id)
            .strip_suffix(".h5ad")
            .unwrap_or(&self.id)
    }
    pub fn destination(&self) -> PathBuf {
        Catalog::atlases_dir().join(format!("{}.h5ad", self.slug()))
    }
    pub fn partial_path(&self) -> PathBuf {
        Catalog::atlases_dir().join(format!("{}.h5ad.partial", self.slug()))
    }
    pub fn preview_dir(&self) -> PathBuf {
        Catalog::atlases_dir().join(format!("{}.zarr", self.slug()))
    }
    pub fn has_file(&self) -> bool {
        fs::metadata(self.destination())
            .map(|m| m.len() == self.bytes)
            .unwrap_or(false)
    }
    pub fn has_preview(&self) -> bool {
        self.preview_dir().join(".cellglass-ready").is_file()
    }
    pub fn retained_bytes(&self) -> u64 {
        fs::metadata(self.partial_path()).map(|m| m.len()).unwrap_or(0)
    }
    pub fn preview(&self) -> Option<&'static PreviewPlan> {
        Catalog::previews().get(&self.id)
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct ArraySpec {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub block: Vec<usize>,
    pub zlib: bool,
    pub tiles: Vec<Vec<usize>>,
    pub labels: Option<Vec<String>>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct PreviewPlan {
    pub id: String,
    pub url: String,
    pub etag: String,
    pub bytes: usize,
    pub ranges: Vec<Vec<u64>>,
    pub arrays: HashMap<String, ArraySpec>,
}

impl PreviewPlan {
    pub fn size_label(&self) -> String {
        format_bytes(self.bytes as u64)
    }

    pub fn validate(&self, entry: &Entry) -> Result<(), GlassError> {
        let ok_url = is_allowed_https_url(&entry.url) && entry.url == self.url;
        if !ok_url || entry.id != self.id || self.etag.is_empty() || self.ranges.is_empty() || self.bytes > 80 << 20 {
            return Err(GlassError::new("The catalog preview metadata is invalid."));
        }
        let mut end = 0u64;
        let mut sum = 0u64;
        for r in &self.ranges {
            if r.len() != 2 || r[0] < end || r[1] <= r[0] || r[1] > entry.bytes || r[1] - r[0] > 8 << 20 {
                return Err(GlassError::new("Invalid byte range in preview index."));
            }
            sum += r[1] - r[0];
            end = r[1];
        }
        if sum != self.bytes as u64 {
            return Err(GlassError::new("Preview range total mismatch."));
        }
        Ok(())
    }
}

pub fn is_allowed_https_url(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("https://") else {
        return false;
    };
    let host = rest.split('/').next().unwrap_or("");
    host == ALLOWED_HOST
}

pub struct Catalog;

impl Catalog {
    pub fn entries() -> &'static [Entry] {
        static ENTRIES: OnceLock<Vec<Entry>> = OnceLock::new();
        ENTRIES.get_or_init(|| serde_json::from_str(CATALOG_JSON).unwrap_or_default())
    }

    pub fn previews() -> &'static HashMap<String, PreviewPlan> {
        static PREVIEWS: OnceLock<HashMap<String, PreviewPlan>> = OnceLock::new();
        PREVIEWS.get_or_init(|| {
            let list: Vec<PreviewPlan> = serde_json::from_str(PREVIEWS_JSON).unwrap_or_default();
            list.into_iter().map(|p| (p.id.clone(), p)).collect()
        })
    }

    pub fn atlases_dir() -> PathBuf {
        ProjectDirs::from("com", "arshamg", "Cellglass")
            .map(|d| d.data_local_dir().join("Atlases"))
            .unwrap_or_else(|| PathBuf::from("Atlases"))
    }

    pub fn record_for_path(path: &Path) -> Option<&'static Entry> {
        let dir = Self::atlases_dir();
        if path.parent()? != dir {
            return None;
        }
        let stem = path.file_stem()?.to_str()?;
        Self::entries().iter().find(|e| e.slug() == stem)
    }
}

fn http_client() -> Result<reqwest::blocking::Client, GlassError> {
    reqwest::blocking::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(12))
        .timeout(std::time::Duration::from_secs(120))
        .redirect(reqwest::redirect::Policy::limited(5))
        .build()
        .map_err(|e| GlassError::new(format!("HTTP client error: {e}")))
}

// Report progress within each publisher block, but only commit complete blocks.
fn read_range(
    mut source: impl Read,
    expected: usize,
    cancel: &AtomicBool,
    cancelled: &str,
    report: impl Fn(usize),
) -> Result<Vec<u8>, GlassError> {
    let mut data = vec![0; expected];
    let mut filled = 0;
    let mut reported = 0;
    while filled < expected {
        if cancel.load(Ordering::Relaxed) {
            return Err(GlassError::new(cancelled));
        }
        let end = (filled + 65536).min(expected);
        let n = source.read(&mut data[filled..end])
            .map_err(|e| GlassError::new(format!("Transfer interrupted: {e}")))?;
        if n == 0 {
            return Err(GlassError::new("Incomplete range. Please retry."));
        }
        filled += n;
        if filled - reported >= 262144 || filled == expected {
            report(filled);
            reported = filled;
        }
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(GlassError::new(cancelled));
    }
    if source.read(&mut [0]).map_err(|e| GlassError::new(e.to_string()))? != 0 {
        return Err(GlassError::new("Unexpected data beyond requested range."));
    }
    Ok(data)
}

/// Download a lightweight compressed Zarr map preview directly from CZ CELLxGENE.
pub fn download_preview(
    entry: &Entry,
    cancel: &AtomicBool,
    progress: &dyn Fn(f64),
) -> Result<PathBuf, GlassError> {
    download_preview_in(entry, cancel, progress, &Catalog::atlases_dir())
}

fn download_preview_in(
    entry: &Entry, cancel: &AtomicBool, progress: &dyn Fn(f64), dir: &Path,
) -> Result<PathBuf, GlassError> {
    let plan = entry
        .preview()
        .ok_or_else(|| GlassError::new("No map preview is available for this dataset."))?;
    plan.validate(entry)?;
    let dest = dir.join(format!("{}.zarr", entry.slug()));
    if dest.join(".cellglass-ready").is_file() {
        return Ok(dest);
    }
    fs::create_dir_all(dir).map_err(|e| GlassError::new(e.to_string()))?;

    let client = http_client()?;
    let mut parts: Vec<Vec<u8>> = Vec::with_capacity(plan.ranges.len());
    let mut received = 0u64;

    for r in &plan.ranges {
        if cancel.load(Ordering::Relaxed) {
            return Err(GlassError::new("Cancelled"));
        }
        let header = format!("bytes={}-{}", r[0], r[1] - 1);
        let resp = client
            .get(&entry.url)
            .header("Range", &header)
            .header("If-Match", &plan.etag)
            .header("Accept-Encoding", "identity")
            .send()
            .map_err(|e| GlassError::new(format!("Network error: {e}")))?;
        if resp.status().as_u16() != 206 {
            return Err(GlassError::new(
                "The published file has changed or declined a range request.",
            ));
        }
        let expected_cr = format!("bytes {}-{}/{}", r[0], r[1] - 1, entry.bytes);
        if resp.headers().get("content-range").and_then(|v| v.to_str().ok()) != Some(expected_cr.as_str()) {
            return Err(GlassError::new("Server returned an unexpected byte range."));
        }
        if resp.headers().get("etag").and_then(|v| v.to_str().ok()) != Some(plan.etag.as_str()) {
            return Err(GlassError::new("Dataset version mismatch (ETag changed)."));
        }
        let expected_len = (r[1] - r[0]) as usize;
        let bytes = read_range(resp, expected_len, cancel, "Cancelled", |n| {
            progress(((received + n as u64) as f64 / plan.bytes as f64).min(0.95));
        })?;
        received += bytes.len() as u64;
        parts.push(bytes);
    }

    // Install into a staging Zarr v2 directory, then rename atomically.
    let stage = dir.join(format!(".preview-{}", entry.slug()));
    if stage.exists() {
        let _ = fs::remove_dir_all(&stage);
    }
    for grp in ["", "obsm", "obs"] {
        let gp = if grp.is_empty() { stage.clone() } else { stage.join(grp) };
        fs::create_dir_all(&gp).map_err(|e| GlassError::new(e.to_string()))?;
        fs::write(gp.join(".zgroup"), serde_json::to_vec(&json!({"zarr_format": 2})).unwrap())
            .map_err(|e| GlassError::new(e.to_string()))?;
    }
    fs::write(
        stage.join(".zattrs"),
        serde_json::to_vec(&json!({
            "cellglass_source": entry.url,
            "cellglass_etag": plan.etag,
            "map_only": true
        }))
        .unwrap(),
    )
    .map_err(|e| GlassError::new(e.to_string()))?;

    for (name, a) in &plan.arrays {
        let width = if a.shape.len() == 2 { a.shape[1] } else { 1 };
        let bwidth = if a.block.len() == 2 { a.block[1] } else { 1 };
        let elem_size: usize = a
            .dtype
            .chars()
            .last()
            .and_then(|c| c.to_digit(10))
            .map(|d| d as usize)
            .ok_or_else(|| GlassError::new("Invalid preview dtype."))?;
        let tile_bytes = a.block[0] * bwidth * elem_size;
        let out_bytes = a.shape[0] * width * elem_size;
        if out_bytes > 128 << 20 || tile_bytes > 64 << 20 {
            return Err(GlassError::new("Preview array exceeds safety limit."));
        }
        let mut out = vec![0u8; out_bytes];
        for t in &a.tiles {
            let offset = t[0] as u64;
            let len = t[1];
            let Some(ri) = plan.ranges.iter().position(|r| r[0] <= offset && offset + len as u64 <= r[1]) else {
                return Err(GlassError::new("Preview tile out of range."));
            };
            let start = (offset - plan.ranges[ri][0]) as usize;
            let slice = &parts[ri][start..start + len];
            let tmp = if a.zlib {
                decompress_codec("zlib", slice, Some(tile_bytes))?
            } else {
                slice.to_vec()
            };
            if tmp.len() != tile_bytes {
                return Err(GlassError::new("Decoded preview tile size mismatch."));
            }
            let row = t[2] * a.block[0];
            let col = if t.len() == 4 { t[3] * bwidth } else { 0 };
            let h = (a.shape[0] - row).min(a.block[0]);
            let w = (width - col).min(bwidth);
            if w == width && bwidth == width {
                let dst = (row * width + col) * elem_size;
                out[dst..dst + h * width * elem_size].copy_from_slice(&tmp[..h * width * elem_size]);
            } else if a.dtype == "<f4" && w == 1 {
                let dst = (row * width + col) * elem_size;
                unpack_column(&tmp, h, bwidth, 24, &mut out[dst..], width, NumberFormat::Float);
            } else {
                for y in 0..h {
                    let s = y * bwidth * elem_size;
                    let d = ((row + y) * width + col) * elem_size;
                    out[d..d + w * elem_size].copy_from_slice(&tmp[s..s + w * elem_size]);
                }
            }
        }
        let target = stage.join(name);
        fs::create_dir_all(&target).map_err(|e| GlassError::new(e.to_string()))?;
        let meta = json!({
            "zarr_format": 2,
            "shape": a.shape,
            "chunks": a.shape,
            "dtype": a.dtype,
            "compressor": null,
            "fill_value": 0,
            "order": "C",
            "filters": null
        });
        fs::write(target.join(".zarray"), serde_json::to_vec(&meta).unwrap())
            .map_err(|e| GlassError::new(e.to_string()))?;
        let chunk_name = if a.shape.len() == 2 { "0.0" } else { "0" };
        fs::write(target.join(chunk_name), &out).map_err(|e| GlassError::new(e.to_string()))?;

        if let Some(ref labels) = a.labels
            && let Some(field) = name.strip_suffix("codes")
        {
            let fdir = stage.join(field.trim_end_matches('/'));
            fs::create_dir_all(&fdir).map_err(|e| GlassError::new(e.to_string()))?;
            fs::write(fdir.join(".zgroup"), serde_json::to_vec(&json!({"zarr_format": 2})).unwrap())
                .map_err(|e| GlassError::new(e.to_string()))?;
            let span = labels.iter().map(|s| s.len()).max().unwrap_or(1).max(1);
            let mut blob = vec![0u8; labels.len() * span];
            for (i, s) in labels.iter().enumerate() {
                let b = s.as_bytes();
                blob[i * span..i * span + b.len()].copy_from_slice(b);
            }
            let cdir = fdir.join("categories");
            fs::create_dir_all(&cdir).map_err(|e| GlassError::new(e.to_string()))?;
            let cmeta = json!({
                "zarr_format": 2,
                "shape": [labels.len()],
                "chunks": [labels.len()],
                "dtype": format!("|S{span}"),
                "compressor": null,
                "fill_value": 0,
                "order": "C",
                "filters": null
            });
            fs::write(cdir.join(".zarray"), serde_json::to_vec(&cmeta).unwrap())
                .map_err(|e| GlassError::new(e.to_string()))?;
            fs::write(cdir.join("0"), &blob).map_err(|e| GlassError::new(e.to_string()))?;
        }
    }

    fs::write(stage.join(".cellglass-ready"), plan.etag.as_bytes()).map_err(|e| GlassError::new(e.to_string()))?;
    if cancel.load(Ordering::Relaxed) { return Err(GlassError::new("Cancelled")); }
    if dest.exists() {
        let _ = fs::remove_dir_all(&dest);
    }
    fs::rename(&stage, &dest).map_err(|e| GlassError::new(e.to_string()))?;
    progress(1.0);
    Ok(dest)
}

/// Resumable full H5AD download verified against the publisher's multipart S3 ETag.
pub fn download_full(
    entry: &Entry,
    cancel: &AtomicBool,
    progress: &dyn Fn(f64),
) -> Result<PathBuf, GlassError> {
    download_full_in(entry, cancel, progress, &Catalog::atlases_dir())
}

fn download_full_in(
    entry: &Entry, cancel: &AtomicBool, progress: &dyn Fn(f64), dir: &Path,
) -> Result<PathBuf, GlassError> {
    if !is_allowed_https_url(&entry.url) {
        return Err(GlassError::new("The catalog source URL is invalid."));
    }
    let plan = entry
        .preview()
        .ok_or_else(|| GlassError::new("Missing checksum metadata for this dataset."))?;
    let blocks = 1 + (entry.bytes as usize - 1) / MULTIPART_BLOCK;
    if !plan.etag.ends_with(&format!("-{blocks}\"")) {
        return Err(GlassError::new("Catalog ETag block count mismatch."));
    }
    fs::create_dir_all(dir).map_err(|e| GlassError::new(e.to_string()))?;
    let partial = dir.join(format!("{}.h5ad.partial", entry.slug()));
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&partial)
        .map_err(|e| GlassError::new(format!("Couldn't open download file: {e}")))?;

    let existing_len = file.metadata().map_err(|e| GlassError::new(e.to_string()))?.len();
    if existing_len > entry.bytes {
        return Err(GlassError::new("Partial file exceeds the expected size. Check the local file before retrying."));
    }
    let valid_blocks = if existing_len == entry.bytes {
        blocks
    } else {
        (existing_len as usize) / MULTIPART_BLOCK
    };

    let mut digest_list = Vec::with_capacity(blocks * 16);
    for i in 0..valid_blocks {
        if cancel.load(Ordering::Relaxed) {
            return Err(GlassError::new("Paused"));
        }
        let blen = MULTIPART_BLOCK.min(entry.bytes as usize - i * MULTIPART_BLOCK);
        let mut buf = vec![0u8; blen];
        file.read_exact(&mut buf).map_err(|e| GlassError::new(e.to_string()))?;
        if i == 0 && !buf.starts_with(b"\x89HDF\r\n\x1a\n") {
            return Err(GlassError::new("Partial file is corrupted (bad HDF5 header)."));
        }
        let sum = Md5::digest(&buf);
        digest_list.extend_from_slice(&sum);
        progress((((i + 1) * MULTIPART_BLOCK) as u64).min(entry.bytes) as f64 / entry.bytes as f64);
    }

    let resume_offset = (valid_blocks * MULTIPART_BLOCK) as u64;
    if existing_len > resume_offset && valid_blocks < blocks {
        file.set_len(resume_offset).map_err(|e| GlassError::new(e.to_string()))?;
    }
    file.seek(SeekFrom::Start(resume_offset)).map_err(|e| GlassError::new(e.to_string()))?;

    let client = http_client()?;
    for i in valid_blocks..blocks {
        if cancel.load(Ordering::Relaxed) {
            let _ = file.sync_all();
            return Err(GlassError::new("Paused"));
        }
        let start = (i * MULTIPART_BLOCK) as u64;
        let blen = MULTIPART_BLOCK.min(entry.bytes as usize - start as usize);
        let end = start + blen as u64 - 1;
        let resp = client
            .get(&entry.url)
            .header("Range", format!("bytes={start}-{end}"))
            .header("If-Match", &plan.etag)
            .header("Accept-Encoding", "identity")
            .send()
            .map_err(|e| GlassError::new(format!("Network error: {e}")))?;
        if resp.status().as_u16() != 206 {
            return Err(GlassError::new("Server declined range request or file changed."));
        }
        let expected = format!("bytes {start}-{end}/{}", entry.bytes);
        if resp.headers().get("content-range").and_then(|v| v.to_str().ok()) != Some(expected.as_str()) {
            return Err(GlassError::new("Server returned a different byte range."));
        }
        let bytes = read_range(resp, blen, cancel, "Paused", |n| {
            progress((start + n as u64) as f64 / entry.bytes as f64);
        })?;
        if i == 0 && !bytes.starts_with(b"\x89HDF\r\n\x1a\n") {
            return Err(GlassError::new("Downloaded file is not a valid HDF5 file."));
        }
        file.write_all(&bytes).map_err(|e| GlassError::new(e.to_string()))?;
        digest_list.extend_from_slice(&Md5::digest(&bytes));
        progress((((i + 1) * MULTIPART_BLOCK) as u64).min(entry.bytes) as f64 / entry.bytes as f64);
    }

    let final_hash = Md5::digest(&digest_list);
    let mut hex = String::with_capacity(32);
    for b in final_hash {
        use std::fmt::Write;
        let _ = write!(hex, "{b:02x}");
    }
    let computed_etag = format!("\"{hex}-{blocks}\"");
    if computed_etag != plan.etag {
        return Err(GlassError::new("Checksum verification failed. Discard the partial file and retry."));
    }
    file.sync_all().map_err(|e| GlassError::new(e.to_string()))?;
    drop(file);

    let dest = dir.join(format!("{}.h5ad", entry.slug()));
    if dest.exists() {
        let _ = fs::remove_file(&dest);
    }
    fs::rename(&partial, &dest).map_err(|e| GlassError::new(e.to_string()))?;
    Ok(dest)
}

#[cfg(test)]
mod transfer_tests {
    use super::*;

    #[test]
    fn range_progress_and_cancellation() {
        let cancel = AtomicBool::new(false);
        let data = vec![42; 600000];
        let result = read_range(&data[..], data.len(), &cancel, "Paused", |n| {
            assert!(n < data.len());
            cancel.store(true, Ordering::Relaxed);
        });
        assert_eq!(result.unwrap_err().0, "Paused");
        cancel.store(false, Ordering::Relaxed);
        assert!(read_range(&data[..], 20, &cancel, "Paused", |_| {}).is_err());
        assert!(read_range(&data[..], data.len()+1, &cancel, "Paused", |_| {}).is_err());
        assert_eq!(read_range(&data[..], data.len(), &cancel, "Paused", |_| {}).unwrap(), data);
    }

    #[test]
    #[ignore = "downloads the smallest public CELLxGENE preview"]
    fn live_catalog_preview() {
        let entry = Catalog::entries().iter().filter(|e| e.preview().is_some())
            .min_by_key(|e| e.preview().unwrap().bytes).unwrap();
        let dir = std::env::temp_dir().join(format!("cellscope-preview-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let result = download_preview_in(entry, &AtomicBool::new(false), &|_| {}, &dir);
        let ready = result.as_ref().is_ok_and(|p| p.join(".cellglass-ready").exists());
        fs::remove_dir_all(&dir).unwrap();
        assert!(ready, "{result:?}");
    }

    #[test]
    #[ignore = "live CELLxGENE download, pause, resume and checksum verification"]
    fn live_resume_full() {
        let entry = Catalog::entries().iter()
            .filter(|e| e.bytes > MULTIPART_BLOCK as u64 && e.bytes < 40_000_000)
            .min_by_key(|e| e.bytes).unwrap();
        let dir = std::env::temp_dir().join(format!("cellscope-resume-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let cancel = AtomicBool::new(false);
        let paused = download_full_in(entry, &cancel, &|p| {
            if p * entry.bytes as f64 > (MULTIPART_BLOCK + 100000) as f64 {
                cancel.store(true, Ordering::Relaxed);
            }
        }, &dir);
        let saved = fs::metadata(dir.join(format!("{}.h5ad.partial",entry.slug()))).map(|m| m.len());
        cancel.store(false, Ordering::Relaxed);
        let result = download_full_in(entry, &cancel, &|_| {}, &dir);
        let size = result.as_ref().ok().and_then(|p| fs::metadata(p).ok()).map(|m| m.len());
        fs::remove_dir_all(&dir).unwrap();
        eprintln!("{} ({} bytes): {paused:?}, {saved:?}, {result:?}",entry.name,entry.bytes);
        assert_eq!(paused.unwrap_err().0, "Paused");
        assert_eq!(saved.unwrap(), MULTIPART_BLOCK as u64);
        assert_eq!(size, Some(entry.bytes));
    }
}
