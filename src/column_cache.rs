use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use directories::ProjectDirs;
use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;

use crate::storage::{GlassError, Storage};
use crate::theme::format_bytes;

const MAGIC: &[u8; 8] = b"CGCOL001";
const BAND_ROWS: usize = 65_536;

/// Optional lossless on-disk column cache for fast gene switching on CSR H5AD layers.
#[derive(Clone, Debug)]
pub struct IndexPlan {
    pub matrix: String,
    pub path: PathBuf,
    pub rows: usize,
    pub cols: usize,
    pub estimated_bytes: u64,
}

impl IndexPlan {
    pub fn detect(store: &dyn Storage, source: &Path, matrix: &str, rows: usize, cols: usize) -> Option<Self> {
        if rows < 2_000 || cols == 0 {
            return None;
        }
        let kind = store
            .attribute("encoding-type", matrix)
            .or_else(|| store.attribute("h5sparse_format", matrix))
            .unwrap_or_default();
        if kind != "csr_matrix" && kind != "csr" {
            return None;
        }
        let nz = store.shape(&format!("{matrix}/data")).ok()?.rows as u64;
        let meta = fs::metadata(source).ok()?;
        let hash = simple_fnv(&format!("{}|{matrix}|{}|{}", source.display(), meta.len(), rows));
        let dir = cache_dir()?;
        let path = dir.join(format!("{hash:016x}.cgcol"));
        let estimated = nz.saturating_mul(8).max(4096);
        Some(Self {
            matrix: matrix.to_string(),
            path,
            rows,
            cols,
            estimated_bytes: estimated,
        })
    }

    pub fn is_present(&self) -> bool {
        self.path.is_file()
    }

    pub fn size_label(&self) -> String {
        fs::metadata(&self.path)
            .map(|m| format_bytes(m.len()))
            .unwrap_or_else(|_| format_bytes(self.estimated_bytes))
    }

    pub fn estimate_label(&self) -> String {
        format_bytes(self.estimated_bytes)
    }

    pub fn remove(&self) -> Result<(), GlassError> {
        if self.path.exists() {
            fs::remove_file(&self.path).map_err(|e| GlassError::new(format!("Couldn't remove index: {e}")))?;
        }
        Ok(())
    }
}

pub fn cache_dir() -> Option<PathBuf> {
    ProjectDirs::from("com", "arshamg", "Cellglass").map(|p| p.cache_dir().join("Columns"))
}

fn simple_fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Sparse column-band index file format:
/// Header: MAGIC (8) | rows:u64 | cols:u64 | nbands:u32 | band_rows:u32
/// Followed by per-band compressed sparse (row_delta, f32) records indexed by offset table.
pub struct ColumnIndex {
    plan: IndexPlan,
    band_offsets: Vec<u64>,
    band_lengths: Vec<u64>,
    nbands: usize,
}

impl ColumnIndex {
    pub fn build(
        plan: &IndexPlan,
        store: &dyn Storage,
        indptr: &[i64],
        cancel: &AtomicBool,
        progress: &dyn Fn(f64),
    ) -> Result<(), GlassError> {
        let dir = plan.path.parent().ok_or_else(|| GlassError::new("Invalid cache path."))?;
        fs::create_dir_all(dir).map_err(|e| GlassError::new(format!("Couldn't create cache folder: {e}")))?;
        let tmp = dir.join(format!(".tmp-{:x}.cgcol", simple_fnv(&plan.path.to_string_lossy())));
        let mut f = File::create(&tmp).map_err(|e| GlassError::new(format!("Couldn't create index file: {e}")))?;

        let nbands = plan.rows.div_ceil(BAND_ROWS);
        f.write_all(MAGIC).map_err(io_err)?;
        f.write_all(&(plan.rows as u64).to_le_bytes()).map_err(io_err)?;
        f.write_all(&(plan.cols as u64).to_le_bytes()).map_err(io_err)?;
        f.write_all(&(nbands as u32).to_le_bytes()).map_err(io_err)?;
        f.write_all(&(BAND_ROWS as u32).to_le_bytes()).map_err(io_err)?;

        let table_pos = f.stream_position().map_err(io_err)?;
        let zeros = vec![0u8; nbands * 16];
        f.write_all(&zeros).map_err(io_err)?;

        let mut offsets = vec![0u64; nbands];
        let mut lengths = vec![0u64; nbands];

        for b in 0..nbands {
            if cancel.load(Ordering::Relaxed) {
                let _ = fs::remove_file(&tmp);
                return Err(GlassError::new("Cancelled"));
            }
            let r0 = b * BAND_ROWS;
            let r1 = (r0 + BAND_ROWS).min(plan.rows);
            let s0 = indptr[r0] as usize;
            let s1 = indptr[r1] as usize;
            let count = s1 - s0;
            let mut cols_data: Vec<Vec<(u16, f32)>> = vec![Vec::new(); plan.cols];
            if count > 0 {
                let idx = store.read_i32(&format!("{}/indices", plan.matrix), s0, count)?;
                let vals = store.read_f32(&format!("{}/data", plan.matrix), s0, count, 0, 1)?;
                for r in r0..r1 {
                    let lo = (indptr[r] as usize) - s0;
                    let hi = (indptr[r + 1] as usize) - s0;
                    let local_row = (r - r0) as u16;
                    for k in lo..hi {
                        let col = idx[k];
                        let val = vals[k];
                        if col >= 0 && (col as usize) < plan.cols && val != 0.0 {
                            cols_data[col as usize].push((local_row, val));
                        }
                    }
                }
            }
            // Serialize per-column sparse slices compressed with zlib.
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
            for col_entries in &cols_data {
                enc.write_all(&(col_entries.len() as u32).to_le_bytes()).map_err(io_err)?;
                for &(lr, v) in col_entries {
                    enc.write_all(&lr.to_le_bytes()).map_err(io_err)?;
                    enc.write_all(&v.to_le_bytes()).map_err(io_err)?;
                }
            }
            let compressed = enc.finish().map_err(io_err)?;
            offsets[b] = f.stream_position().map_err(io_err)?;
            lengths[b] = compressed.len() as u64;
            f.write_all(&compressed).map_err(io_err)?;
            progress((b + 1) as f64 / nbands as f64);
        }

        f.seek(SeekFrom::Start(table_pos)).map_err(io_err)?;
        for b in 0..nbands {
            f.write_all(&offsets[b].to_le_bytes()).map_err(io_err)?;
            f.write_all(&lengths[b].to_le_bytes()).map_err(io_err)?;
        }
        f.sync_all().map_err(io_err)?;
        drop(f);
        if plan.path.exists() {
            let _ = fs::remove_file(&plan.path);
        }
        fs::rename(&tmp, &plan.path).map_err(io_err)?;
        Ok(())
    }

    pub fn open(plan: IndexPlan) -> Result<Self, GlassError> {
        let mut f = File::open(&plan.path).map_err(io_err)?;
        let mut header = [0u8; 32];
        f.read_exact(&mut header).map_err(io_err)?;
        if &header[..8] != MAGIC {
            return Err(GlassError::new("Corrupt column index header."));
        }
        let rows = u64::from_le_bytes(header[8..16].try_into().unwrap()) as usize;
        let cols = u64::from_le_bytes(header[16..24].try_into().unwrap()) as usize;
        let nbands = u32::from_le_bytes(header[24..28].try_into().unwrap()) as usize;
        if rows != plan.rows || cols != plan.cols || nbands == 0 {
            return Err(GlassError::new("Column index dimensions mismatch."));
        }
        let mut band_offsets = Vec::with_capacity(nbands);
        let mut band_lengths = Vec::with_capacity(nbands);
        let mut pair = [0u8; 16];
        for _ in 0..nbands {
            f.read_exact(&mut pair).map_err(io_err)?;
            band_offsets.push(u64::from_le_bytes(pair[..8].try_into().unwrap()));
            band_lengths.push(u64::from_le_bytes(pair[8..16].try_into().unwrap()));
        }
        Ok(Self { plan, band_offsets, band_lengths, nbands })
    }

    pub fn read_column(&self, col: usize) -> Result<Vec<f32>, GlassError> {
        let mut out = vec![0.0f32; self.plan.rows];
        let mut f = File::open(&self.plan.path).map_err(io_err)?;
        for b in 0..self.nbands {
            let r0 = b * BAND_ROWS;
            f.seek(SeekFrom::Start(self.band_offsets[b])).map_err(io_err)?;
            let mut compressed = vec![0u8; self.band_lengths[b] as usize];
            f.read_exact(&mut compressed).map_err(io_err)?;
            let mut dec = ZlibDecoder::new(compressed.as_slice());
            let mut raw = Vec::new();
            dec.read_to_end(&mut raw).map_err(io_err)?;
            let mut pos = 0usize;
            for c in 0..self.plan.cols {
                if pos + 4 > raw.len() {
                    return Err(GlassError::new("Corrupt column index band."));
                }
                let n = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                let span = n * 6;
                if pos + span > raw.len() {
                    return Err(GlassError::new("Truncated column index entry."));
                }
                if c == col {
                    for k in 0..n {
                        let e = pos + k * 6;
                        let lr = u16::from_le_bytes([raw[e], raw[e + 1]]) as usize;
                        let val = f32::from_le_bytes([raw[e + 2], raw[e + 3], raw[e + 4], raw[e + 5]]);
                        if r0 + lr < out.len() {
                            out[r0 + lr] = val;
                        }
                    }
                    break;
                }
                pos += span;
            }
        }
        Ok(out)
    }
}

fn io_err(e: std::io::Error) -> GlassError {
    GlassError::new(e.to_string())
}
