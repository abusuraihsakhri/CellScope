use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use memmap2::Mmap;
use rayon::prelude::*;
use serde_json::Value;

use crate::kernels::{CHUNK_LIMIT, decompress_codec, unpack_column};
use crate::storage::{GlassError, NumberFormat, Shape, Storage};

/// Raw chunk bytes, or `None` when the chunk is absent and takes the fill value.
type RawChunk = Option<Vec<u8>>;

fn malformed() -> GlassError {
    GlassError::new("A Zarr chunk or its metadata is invalid. Check that the entire folder was copied.")
}

fn unsupported() -> GlassError {
    GlassError::new("Unsupported Zarr encoding. Use AnnData with little-endian data and Blosc, zstd, gzip, zlib or no compression.")
}

#[derive(Clone, Debug)]
struct Node {
    attrs: serde_json::Map<String, Value>,
    shape: Shape,
    chunk: [usize; 2],
    shard: [usize; 2],
    sharded: bool,
    index_first: bool,
    index_crc: bool,
    sep: char,
    prefix: String,
    codec: String,
    crc: bool,
    /// "", "vlen", "S", or "U"
    kind: String,
    element_bytes: usize,
    native_kind: i32,
    fill: f64,
    bad_codec: bool,
}

impl Node {
    fn from_meta(
        attrs: serde_json::Map<String, Value>,
        meta: Option<&Value>,
        v3: bool,
        is_group: bool,
    ) -> Result<Self, GlassError> {
        let mut node = Node {
            attrs,
            shape: Shape::missing(),
            chunk: [1, 1],
            shard: [1, 1],
            sharded: false,
            index_first: false,
            index_crc: false,
            sep: '.',
            prefix: String::new(),
            codec: String::new(),
            crc: false,
            kind: String::new(),
            element_bytes: 0,
            native_kind: 0,
            fill: 0.0,
            bad_codec: false,
        };
        let Some(m) = meta else {
            if is_group {
                let d: Vec<usize> = node
                    .attrs
                    .get("shape")
                    .and_then(|v| v.as_array())
                    .map(|arr| arr.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
                    .unwrap_or_default();
                node.shape = Shape::group(d.first().copied().unwrap_or(0), d.get(1).copied().unwrap_or(0));
            }
            return Ok(node);
        };
        let Some(dims_val) = m.get("shape").and_then(|v| v.as_array()) else {
            if is_group {
                let d: Vec<usize> = node
                    .attrs
                    .get("shape")
                    .and_then(|v| v.as_array())
                    .map(|arr| arr.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
                    .unwrap_or_default();
                node.shape = Shape::group(d.first().copied().unwrap_or(0), d.get(1).copied().unwrap_or(0));
            }
            return Ok(node);
        };
        if !(1..=2).contains(&dims_val.len()) {
            return Err(malformed());
        }
        let dims: Vec<usize> = dims_val
            .iter()
            .map(|x| x.as_u64().filter(|&n| n < (1u64 << 48)).map(|n| n as usize))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(malformed)?;

        let mut blocks: Option<Vec<usize>>;
        let mut codecs: Vec<Value> = Vec::new();
        let dtype: String;

        if v3 {
            blocks = m
                .get("chunk_grid")
                .and_then(|v| v.get("configuration"))
                .and_then(|v| v.get("chunk_shape"))
                .and_then(|v| v.as_array())
                .and_then(|arr| arr.iter().map(|x| x.as_u64().map(|n| n as usize)).collect());
            let key_enc = m.get("chunk_key_encoding");
            let sep_str = key_enc
                .and_then(|v| v.get("configuration"))
                .and_then(|v| v.get("separator"))
                .and_then(|v| v.as_str())
                .unwrap_or("/");
            node.sep = sep_str.chars().next().unwrap_or('/');
            if sep_str.len() != 1 || (node.sep != '/' && node.sep != '.') {
                return Err(malformed());
            }
            if key_enc.and_then(|v| v.get("name")).and_then(|v| v.as_str()) != Some("v2") {
                node.prefix = format!("c{}", node.sep);
            }
            dtype = match m.get("data_type").and_then(|v| v.as_str()).unwrap_or("") {
                "float32" => "f4",
                "float64" => "f8",
                "float16" => "f2",
                "int8" => "i1",
                "int16" => "i2",
                "int32" => "i4",
                "int64" => "i8",
                "uint8" => "u1",
                "uint16" => "u2",
                "uint32" => "u4",
                "uint64" => "u8",
                "bool" => "b1",
                "string" => "O",
                _ => "",
            }
            .to_string();
            codecs = m
                .get("codecs")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            if codecs.first().and_then(|c| c.get("name")).and_then(|v| v.as_str()) == Some("sharding_indexed") {
                let spec = codecs[0].get("configuration").ok_or_else(malformed)?;
                let outer = blocks.clone().ok_or_else(malformed)?;
                let inner: Vec<usize> = spec
                    .get("chunk_shape")
                    .and_then(|v| v.as_array())
                    .and_then(|arr| arr.iter().map(|x| x.as_u64().map(|n| n as usize)).collect())
                    .ok_or_else(malformed)?;
                let inner_codecs = spec
                    .get("codecs")
                    .and_then(|v| v.as_array())
                    .cloned()
                    .ok_or_else(malformed)?;
                let idx_codecs = spec
                    .get("index_codecs")
                    .and_then(|v| v.as_array())
                    .ok_or_else(malformed)?;
                if outer.len() != dims.len() || outer.iter().any(|&v| v == 0 || v > i32::MAX as usize) {
                    return Err(malformed());
                }
                node.sharded = true;
                node.shard = if outer.len() == 1 { [outer[0], 1] } else { [outer[0], outer[1]] };
                node.index_first = spec.get("index_location").and_then(|v| v.as_str()) == Some("start");
                node.index_crc = idx_codecs.last().and_then(|c| c.get("name")).and_then(|v| v.as_str()) == Some("crc32c");
                let idx_first_ok = idx_codecs.first().and_then(|c| c.get("name")).and_then(|v| v.as_str()) == Some("bytes");
                let idx_big = idx_codecs
                    .first()
                    .and_then(|c| c.get("configuration"))
                    .and_then(|c| c.get("endian"))
                    .and_then(|v| v.as_str())
                    == Some("big");
                if !idx_first_ok || idx_codecs.len() != if node.index_crc { 2 } else { 1 } || idx_big {
                    node.bad_codec = true;
                }
                blocks = Some(inner);
                codecs = inner_codecs;
            }
        } else {
            let raw = m.get("dtype").and_then(|v| v.as_str()).unwrap_or("");
            if raw.starts_with('>')
                || (m.get("order").and_then(|v| v.as_str()) == Some("F") && dims.len() == 2)
            {
                node.bad_codec = true;
            }
            dtype = raw.trim_matches(|c| matches!(c, '<' | '|' | '=')).to_string();
            blocks = m
                .get("chunks")
                .and_then(|v| v.as_array())
                .and_then(|arr| arr.iter().map(|x| x.as_u64().map(|n| n as usize)).collect());
            let sep_str = m.get("dimension_separator").and_then(|v| v.as_str()).unwrap_or(".");
            node.sep = sep_str.chars().next().unwrap_or('.');
            if sep_str.len() != 1 || (node.sep != '/' && node.sep != '.') {
                return Err(malformed());
            }
            if let Some(filters) = m.get("filters").and_then(|v| v.as_array()) {
                codecs.extend(filters.iter().cloned());
            }
            if let Some(comp) = m.get("compressor")
                && !comp.is_null()
            {
                codecs.push(comp.clone());
            }
        }

        let b = blocks.ok_or_else(malformed)?;
        if b.len() != dims.len() || b.iter().any(|&v| v == 0 || v > CHUNK_LIMIT) {
            return Err(malformed());
        }
        node.chunk = if dims.len() == 1 { [b[0], 1] } else { [b[0], b[1]] };
        if !node.sharded {
            node.shard = node.chunk;
        }
        if !node.shard[0].is_multiple_of(node.chunk[0]) || !node.shard[1].is_multiple_of(node.chunk[1]) {
            return Err(malformed());
        }
        let sub_chunks = (node.shard[0] / node.chunk[0]).saturating_mul(node.shard[1] / node.chunk[1]);
        if sub_chunks > 8_000_000 {
            return Err(malformed());
        }

        for c in &codecs {
            let name = c
                .get("name")
                .or_else(|| c.get("id"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            match name {
                "bytes" => {
                    if c.get("configuration").and_then(|cfg| cfg.get("endian")).and_then(|v| v.as_str()) == Some("big") {
                        node.bad_codec = true;
                    }
                }
                "vlen-utf8" | "vlen-bytes" => node.kind = "vlen".to_string(),
                "crc32c" => node.crc = true,
                "zstd" | "blosc" | "gzip" | "zlib" => node.codec = name.to_string(),
                _ => node.bad_codec = true,
            }
        }

        if dtype == "O" {
            node.kind = "vlen".to_string();
            node.element_bytes = 4;
        } else if dtype.starts_with('S') || dtype.starts_with('U') {
            node.kind = dtype[..1].to_string();
            let chars: usize = dtype[1..].parse().map_err(|_| malformed())?;
            if !(1..=65_536).contains(&chars) {
                return Err(malformed());
            }
            node.element_bytes = chars * if node.kind == "S" { 1 } else { 4 };
        } else if let Ok(bytes) = dtype.get(1..).unwrap_or("").parse::<usize>()
            && matches!(bytes, 1 | 2 | 4 | 8)
        {
            node.element_bytes = bytes;
            node.native_kind = match dtype.as_bytes().first().copied() {
                Some(b'i') => bytes as i32,
                Some(b'u') | Some(b'b') => (10 + bytes) as i32,
                Some(b'f') => (20 + bytes) as i32,
                _ => 0,
            };
        } else {
            node.bad_codec = true;
        }

        if let Some(fv) = m.get("fill_value") {
            if let Some(f) = fv.as_f64() {
                node.fill = f;
            } else if fv.as_str() == Some("NaN") {
                node.fill = f64::NAN;
            }
        }

        node.shape = Shape {
            rows: dims[0],
            columns: if dims.len() == 2 { dims[1] } else { 1 },
            rank: dims.len() as i32,
            text: !node.kind.is_empty(),
        };
        Ok(node)
    }

    fn elem_count(&self) -> Result<usize, GlassError> {
        self.chunk[0].checked_mul(self.chunk[1]).ok_or_else(malformed)
    }
}

pub struct ZarrStore {
    root: PathBuf,
    nodes: Mutex<HashMap<String, Node>>,
    last_shard: Mutex<Option<(PathBuf, Arc<Mmap>)>>,
}

impl ZarrStore {
    pub fn open(path: &Path) -> Result<Self, GlassError> {
        let root = fs::canonicalize(path)
            .map_err(|_| GlassError::new("Select the root of an AnnData Zarr store."))?;
        let store = Self {
            root,
            nodes: Mutex::new(HashMap::new()),
            last_shard: Mutex::new(None),
        };
        if !store.shape("")?.is_group() {
            return Err(GlassError::new("Select the root of an AnnData Zarr store."));
        }
        Ok(store)
    }

    fn location(&self, path: &str) -> Result<PathBuf, GlassError> {
        if path.is_empty() {
            return Ok(self.root.clone());
        }
        if path.split(['/', '\\']).any(|seg| seg == ".." || seg.is_empty() || seg.contains(':')) {
            return Err(malformed());
        }
        let joined = self.root.join(path);
        // Resolve symlinks if target exists; otherwise validate parent prefix.
        let resolved = if joined.exists() {
            fs::canonicalize(&joined).map_err(|_| malformed())?
        } else {
            joined
        };
        if !resolved.starts_with(&self.root) {
            return Err(malformed());
        }
        Ok(resolved)
    }

    fn read_json(&self, path: &str) -> Result<Option<Value>, GlassError> {
        let p = self.location(path)?;
        if !p.is_file() {
            return Ok(None);
        }
        let meta = fs::metadata(&p).map_err(|_| malformed())?;
        if meta.len() > 64 << 20 {
            return Err(malformed());
        }
        let bytes = fs::read(&p).map_err(|_| malformed())?;
        let val: Value = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
        Ok(Some(val))
    }

    fn node(&self, path: &str) -> Result<Node, GlassError> {
        let clean = path.trim_matches('/');
        if let Some(n) = self.nodes.lock().unwrap().get(clean).cloned() {
            return Ok(n);
        }
        let base = if clean.is_empty() {
            String::new()
        } else {
            format!("{clean}/")
        };
        let node = if let Some(meta) = self.read_json(&format!("{base}zarr.json"))? {
            let attrs = meta
                .get("attributes")
                .and_then(|v| v.as_object())
                .cloned()
                .unwrap_or_default();
            let is_group = meta.get("node_type").and_then(|v| v.as_str()) == Some("group");
            Node::from_meta(attrs, Some(&meta), true, is_group)?
        } else {
            let attrs = self
                .read_json(&format!("{base}.zattrs"))?
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default();
            let meta = self.read_json(&format!("{base}.zarray"))?;
            let is_group = self.read_json(&format!("{base}.zgroup"))?.is_some();
            Node::from_meta(attrs, meta.as_ref(), false, is_group)?
        };
        self.nodes.lock().unwrap().insert(clean.to_string(), node.clone());
        Ok(node)
    }

    fn chunk_rel_path(node: &Node, row: usize, col: usize) -> String {
        if node.shape.rank == 2 {
            format!("{}{row}{}{col}", node.prefix, node.sep)
        } else {
            format!("{}{row}", node.prefix)
        }
    }

    fn load_shard(&self, path: &Path) -> Result<Option<Arc<Mmap>>, GlassError> {
        let mut cache = self.last_shard.lock().unwrap();
        if let Some((ref p, ref m)) = *cache
            && p == path
        {
            return Ok(Some(Arc::clone(m)));
        }
        let file = match File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(_) => return Err(malformed()),
        };
        let meta = file.metadata().map_err(|_| malformed())?;
        if meta.len() == 0 {
            return Ok(None);
        }
        let mmap = Arc::new(unsafe { Mmap::map(&file).map_err(|_| malformed())? });
        *cache = Some((path.to_path_buf(), Arc::clone(&mmap)));
        Ok(Some(mmap))
    }

    fn read_chunk_raw(&self, path: &str, node: &Node, r_idx: usize, c_idx: usize) -> Result<Option<Vec<u8>>, GlassError> {
        if node.bad_codec {
            return Err(unsupported());
        }
        let expected = if node.kind == "vlen" {
            None
        } else {
            let e = node.elem_count()?.checked_mul(node.element_bytes).ok_or_else(malformed)?;
            if e > CHUNK_LIMIT {
                return Err(malformed());
            }
            Some(e)
        };
        let decoded = if node.sharded {
            let sr = r_idx * node.chunk[0] / node.shard[0];
            let sc = c_idx * node.chunk[1] / node.shard[1];
            let shard_rel = format!("{path}/{}", Self::chunk_rel_path(node, sr, sc));
            let shard_path = self.location(&shard_rel)?;
            let Some(mmap) = self.load_shard(&shard_path)? else {
                return Ok(None);
            };
            let bytes: &[u8] = &mmap;
            let nr = node.shard[0] / node.chunk[0];
            let nc = node.shard[1] / node.chunk[1];
            let index_len = nr.checked_mul(nc).and_then(|x| x.checked_mul(16)).ok_or_else(malformed)?
                + if node.index_crc { 4 } else { 0 };
            if bytes.len() < index_len {
                return Err(malformed());
            }
            let idx_start = if node.index_first { 0 } else { bytes.len() - index_len };
            let idx_slice = &bytes[idx_start..idx_start + index_len];
            if node.index_crc {
                let stored = u32::from_le_bytes(idx_slice[index_len - 4..].try_into().unwrap());
                if crc32c::crc32c(&idx_slice[..index_len - 4]) != stored {
                    return Err(malformed());
                }
            }
            let lr = (r_idx * node.chunk[0] - sr * node.shard[0]) / node.chunk[0];
            let lc = (c_idx * node.chunk[1] - sc * node.shard[1]) / node.chunk[1];
            let entry_off = (lr * nc + lc) * 16;
            let off = u64::from_le_bytes(idx_slice[entry_off..entry_off + 8].try_into().unwrap());
            let len = u64::from_le_bytes(idx_slice[entry_off + 8..entry_off + 16].try_into().unwrap());
            if off == u64::MAX && len == u64::MAX {
                return Ok(None);
            }
            let end = off.checked_add(len).ok_or_else(malformed)?;
            if end as usize > bytes.len() || len as usize > CHUNK_LIMIT {
                return Err(malformed());
            }
            // Borrow directly from mmap without cloning raw compressed chunk bytes!
            let raw = &bytes[off as usize..end as usize];
            let payload = if node.crc {
                if raw.len() < 4 {
                    return Err(malformed());
                }
                let stored = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
                if crc32c::crc32c(&raw[..raw.len() - 4]) != stored {
                    return Err(malformed());
                }
                &raw[..raw.len() - 4]
            } else {
                raw
            };
            if node.codec.is_empty() || node.codec == "none" {
                payload.to_vec()
            } else {
                decompress_codec(&node.codec, payload, expected)?
            }
        } else {
            let rel = format!("{path}/{}", Self::chunk_rel_path(node, r_idx, c_idx));
            let file_path = self.location(&rel)?;
            let raw = match fs::read(&file_path) {
                Ok(b) => b,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                Err(_) => return Err(malformed()),
            };
            let payload = if node.crc {
                if raw.len() < 4 {
                    return Err(malformed());
                }
                let stored = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
                if crc32c::crc32c(&raw[..raw.len() - 4]) != stored {
                    return Err(malformed());
                }
                &raw[..raw.len() - 4]
            } else {
                raw.as_slice()
            };
            if node.codec.is_empty() || node.codec == "none" {
                if node.crc {
                    payload.to_vec()
                } else {
                    raw
                }
            } else {
                decompress_codec(&node.codec, payload, expected)?
            }
        };

        if let Some(exp) = expected
            && decoded.len() != exp
        {
            return Err(malformed());
        }
        Ok(Some(decoded))
    }

    fn read_numeric_into(
        &self,
        path: &str,
        start: usize,
        count: usize,
        column: usize,
        width: usize,
        format: NumberFormat,
        out: &mut [u8],
    ) -> Result<(), GlassError> {
        let clean = path.trim_matches('/');
        let node = self.node(clean)?;
        if node.bad_codec || node.native_kind == 0 || !node.kind.is_empty() {
            return Err(unsupported());
        }
        if start.saturating_add(count) > node.shape.rows || column.saturating_add(width) > node.shape.columns {
            return Err(malformed());
        }
        let elem_out = match format {
            NumberFormat::Float | NumberFormat::Int32 => 4,
            NumberFormat::Int64 => 8,
        };
        let total = count.checked_mul(width).and_then(|x| x.checked_mul(elem_out)).ok_or_else(malformed)?;
        if out.len() < total {
            return Err(malformed());
        }
        let out = &mut out[..total];

        if node.fill != 0.0 {
            match format {
                NumberFormat::Float => {
                    let b = (node.fill as f32).to_le_bytes();
                    for slot in out.chunks_exact_mut(4) {
                        slot.copy_from_slice(&b);
                    }
                }
                NumberFormat::Int32 => {
                    let b = (node.fill as i32).to_le_bytes();
                    for slot in out.chunks_exact_mut(4) {
                        slot.copy_from_slice(&b);
                    }
                }
                NumberFormat::Int64 => {
                    let b = (node.fill as i64).to_le_bytes();
                    for slot in out.chunks_exact_mut(8) {
                        slot.copy_from_slice(&b);
                    }
                }
            }
        }
        if count == 0 || width == 0 {
            return Ok(());
        }

        let cr0 = start / node.chunk[0];
        let cr1 = (start + count - 1) / node.chunk[0];
        let cc0 = column / node.chunk[1];
        let cc1 = (column + width - 1) / node.chunk[1];

        let tasks: Vec<(usize, usize)> = (cr0..=cr1)
            .flat_map(|r| (cc0..=cc1).map(move |c| (r, c)))
            .collect();

        let direct_copy = (node.native_kind == 24 && format == NumberFormat::Float)
            || (node.native_kind == 4 && format == NumberFormat::Int32)
            || (node.native_kind == 8 && format == NumberFormat::Int64);

        // Zero-copy fast path for uncompressed contiguous 1-chunk or multi-chunk reads directly into typed output slice.
        if direct_copy && !node.sharded && !node.crc && (node.codec.is_empty() || node.codec == "none") && width == node.chunk[1] && column == 0 {
            let decoded: Vec<Result<(usize, RawChunk), GlassError>> = (cr0..=cr1)
                .into_par_iter()
                .map(|r| Ok((r, self.read_chunk_raw(clean, &node, r, 0)?)))
                .collect();
            let row_bytes = width * elem_out;
            for item in decoded {
                let (r, Some(buf)) = item? else { continue };
                let r_start = start.max(r * node.chunk[0]);
                let r_end = (start + count).min((r + 1) * node.chunk[0]);
                let sr0 = r_start - r * node.chunk[0];
                let dr0 = r_start - start;
                let nbytes = (r_end - r_start) * row_bytes;
                let src_off = sr0 * row_bytes;
                let dst_off = dr0 * row_bytes;
                if src_off + nbytes > buf.len() || dst_off + nbytes > out.len() {
                    return Err(malformed());
                }
                out[dst_off..dst_off + nbytes].copy_from_slice(&buf[src_off..src_off + nbytes]);
            }
            return Ok(());
        }

        let decoded: Vec<Result<(usize, usize, RawChunk), GlassError>> = tasks
            .par_iter()
            .map(|&(r, c)| {
                let raw = self.read_chunk_raw(clean, &node, r, c)?;
                Ok((r, c, raw))
            })
            .collect();

        for item in decoded {
            let (r, c, Some(buf)) = item? else { continue };
            let r_start = start.max(r * node.chunk[0]);
            let r_end = (start + count).min((r + 1) * node.chunk[0]);
            let c_start = column.max(c * node.chunk[1]);
            let c_end = (column + width).min((c + 1) * node.chunk[1]);
            let c_len = c_end - c_start;
            let row_bytes = c_len * elem_out;
            if direct_copy && c_len == node.chunk[1] && width == node.chunk[1] {
                let sr0 = r_start - r * node.chunk[0];
                let dr0 = r_start - start;
                let total_bytes = (r_end - r_start) * row_bytes;
                let src_off = sr0 * node.chunk[1] * node.element_bytes;
                let dst_off = dr0 * width * elem_out;
                if src_off + total_bytes > buf.len() || dst_off + total_bytes > out.len() {
                    return Err(malformed());
                }
                out[dst_off..dst_off + total_bytes].copy_from_slice(&buf[src_off..src_off + total_bytes]);
                continue;
            }
            for row in r_start..r_end {
                let sr = row - r * node.chunk[0];
                let sc = c_start - c * node.chunk[1];
                let src_off = (sr * node.chunk[1] + sc) * node.element_bytes;
                let dr = row - start;
                let dc = c_start - column;
                let dst_off = (dr * width + dc) * elem_out;
                if direct_copy {
                    if src_off + row_bytes > buf.len() || dst_off + row_bytes > out.len() {
                        return Err(malformed());
                    }
                    out[dst_off..dst_off + row_bytes].copy_from_slice(&buf[src_off..src_off + row_bytes]);
                } else if !unpack_column(
                    &buf[src_off..],
                    c_len,
                    1,
                    node.native_kind,
                    &mut out[dst_off..],
                    1,
                    format,
                ) {
                    return Err(malformed());
                }
            }
        }
        Ok(())
    }
}

impl Storage for ZarrStore {
    fn keys(&self, path: &str) -> Result<Vec<String>, GlassError> {
        let p = self.location(path.trim_matches('/'))?;
        let Ok(entries) = fs::read_dir(p) else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if !name.starts_with('.') && name != "zarr.json" {
                out.push(name);
            }
        }
        out.sort();
        Ok(out)
    }

    fn shape(&self, path: &str) -> Result<Shape, GlassError> {
        Ok(self.node(path)?.shape)
    }

    fn attribute(&self, name: &str, path: &str) -> Option<String> {
        let node = self.node(path).ok()?;
        let val = node.attrs.get(name)?;
        match val {
            Value::String(s) => Some(s.clone()),
            Value::Number(n) => Some(n.to_string()),
            Value::Bool(b) => Some(b.to_string()),
            _ => None,
        }
    }

    fn strings(&self, path: &str, offset: usize, count: usize) -> Result<Vec<String>, GlassError> {
        let clean = path.trim_matches('/');
        let node = self.node(clean)?;
        if !node.shape.is_vector() || !node.shape.text || offset.saturating_add(count) > node.shape.rows {
            return Err(malformed());
        }
        let mut out = Vec::with_capacity(count);
        if count == 0 {
            return Ok(out);
        }
        let c0 = offset / node.chunk[0];
        let c1 = (offset + count - 1) / node.chunk[0];
        for ci in c0..=c1 {
            let raw = self.read_chunk_raw(clean, &node, ci, 0)?;
            let r_start = offset.max(ci * node.chunk[0]);
            let r_end = (offset + count).min((ci + 1) * node.chunk[0]);
            let Some(buf) = raw else {
                out.extend(std::iter::repeat_n(String::new(), r_end - r_start));
                continue;
            };
            match node.kind.as_str() {
                "S" => {
                    for row in r_start..r_end {
                        let lo = (row - ci * node.chunk[0]) * node.element_bytes;
                        let slice = &buf[lo..lo + node.element_bytes];
                        let trimmed = slice.split(|&b| b == 0).next().unwrap_or(slice);
                        out.push(String::from_utf8_lossy(trimmed).to_string());
                    }
                }
                "U" => {
                    let chars = node.element_bytes / 4;
                    for row in r_start..r_end {
                        let lo = (row - ci * node.chunk[0]) * node.element_bytes;
                        let mut s = String::with_capacity(chars);
                        for k in 0..chars {
                            let cp = u32::from_le_bytes(buf[lo + k * 4..lo + k * 4 + 4].try_into().unwrap());
                            if cp == 0 {
                                break;
                            }
                            if let Some(ch) = char::from_u32(cp) {
                                s.push(ch);
                            }
                        }
                        out.push(s);
                    }
                }
                "vlen" => {
                    if buf.len() < 4 {
                        return Err(malformed());
                    }
                    let n = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
                    let mut pos = 4usize;
                    let mut items = Vec::with_capacity(n);
                    for _ in 0..n {
                        if pos + 4 > buf.len() {
                            return Err(malformed());
                        }
                        let len = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
                        pos += 4;
                        if pos + len > buf.len() {
                            return Err(malformed());
                        }
                        items.push(String::from_utf8_lossy(&buf[pos..pos + len]).to_string());
                        pos += len;
                    }
                    for row in r_start..r_end {
                        let local = row - ci * node.chunk[0];
                        out.push(items.get(local).cloned().unwrap_or_default());
                    }
                }
                _ => return Err(unsupported()),
            }
        }
        Ok(out)
    }

    fn read_f32(&self, path: &str, start: usize, count: usize, column: usize, width: usize) -> Result<Vec<f32>, GlassError> {
        let len = count.checked_mul(width).ok_or_else(malformed)?;
        let mut out = vec![0.0f32; len];
        self.read_numeric_into(path, start, count, column, width, NumberFormat::Float, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    fn read_i64(&self, path: &str, start: usize, count: usize) -> Result<Vec<i64>, GlassError> {
        let mut out = vec![0i64; count];
        self.read_numeric_into(path, start, count, 0, 1, NumberFormat::Int64, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    fn read_i32(&self, path: &str, start: usize, count: usize) -> Result<Vec<i32>, GlassError> {
        let mut out = vec![0i32; count];
        self.read_numeric_into(path, start, count, 0, 1, NumberFormat::Int32, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }
}
