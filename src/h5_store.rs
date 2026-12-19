use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

use hdf5_pure::{AttrValue, DType, Dataset, File, ReadSeekSource};

use crate::storage::{GlassError, Shape, Storage};

pub struct H5Store {
    file: Arc<File>,
}

impl H5Store {
    pub fn open(path: &Path) -> Result<Self, GlassError> {
        // Use streaming so multi-GB H5AD files don't get loaded wholly into RAM.
        let file = File::open_streaming(path).map_err(|e| {
            GlassError::new(format!(
                "Couldn't read {}. Choose a complete H5AD file or AnnData Zarr folder. ({e})",
                path.file_name().and_then(|n| n.to_str()).unwrap_or("file")
            ))
        })?;
        Ok(Self { file: Arc::new(file) })
    }

    pub fn from_static(bytes: &'static [u8]) -> Result<Self, GlassError> {
        let src = ReadSeekSource::new(Cursor::new(bytes))
            .map_err(|e| GlassError::new(format!("Couldn't open built-in heart atlas: {e}")))?;
        let file = File::from_source(src)
            .map_err(|e| GlassError::new(format!("Couldn't read built-in heart atlas: {e}")))?;
        Ok(Self { file: Arc::new(file) })
    }

    fn normalize(path: &str) -> &str {
        path.trim_matches('/')
    }

    fn is_text_dtype(dt: &DType) -> bool {
        matches!(dt, DType::String | DType::VariableLengthString)
    }

    fn read_numeric_1d_f32(&self, ds: &Dataset, start: usize, count: usize) -> Result<Vec<f32>, GlassError> {
        let dt = ds.dtype().map_err(|e| GlassError::new(e.to_string()))?;
        let s = start as u64;
        let c = count as u64;
        let map_err = |e: hdf5_pure::Error| GlassError::new(e.to_string());
        Ok(match dt {
            DType::F32 => ds.read_f32_rows(s, c).map_err(map_err)?,
            DType::F64 => ds.read_f64_rows(s, c).map_err(map_err)?.into_iter().map(|v| v as f32).collect(),
            DType::I8 => ds.read_i8_rows(s, c).map_err(map_err)?.into_iter().map(|v| v as f32).collect(),
            DType::I16 => ds.read_i16_rows(s, c).map_err(map_err)?.into_iter().map(|v| v as f32).collect(),
            DType::I32 => ds.read_i32_rows(s, c).map_err(map_err)?.into_iter().map(|v| v as f32).collect(),
            DType::I64 => ds.read_i64_rows(s, c).map_err(map_err)?.into_iter().map(|v| v as f32).collect(),
            DType::U8 => ds.read_u8_rows(s, c).map_err(map_err)?.into_iter().map(|v| v as f32).collect(),
            DType::U16 => ds.read_u16_rows(s, c).map_err(map_err)?.into_iter().map(|v| v as f32).collect(),
            DType::U32 => ds.read_u32_rows(s, c).map_err(map_err)?.into_iter().map(|v| v as f32).collect(),
            DType::U64 => ds.read_u64_rows(s, c).map_err(map_err)?.into_iter().map(|v| v as f32).collect(),
            DType::Enum(_) => ds.read_i8_rows(s, c).map_err(map_err)?.into_iter().map(|v| v as f32).collect(),
            other => {
                // Fallback: try f32 conversion via read_f32_rows (handles bool/custom numeric)
                ds.read_f32_rows(s, c).map_err(|_| GlassError::new(format!("Unsupported numeric dtype: {other}")))?
            }
        })
    }
}

fn attr_to_string(v: &AttrValue) -> Option<String> {
    match v {
        AttrValue::String(s) | AttrValue::AsciiString(s) => Some(s.clone()),
        AttrValue::I8(n) => Some(n.to_string()),
        AttrValue::I16(n) => Some(n.to_string()),
        AttrValue::I32(n) => Some(n.to_string()),
        AttrValue::I64(n) => Some(n.to_string()),
        AttrValue::U8(n) => Some(n.to_string()),
        AttrValue::U16(n) => Some(n.to_string()),
        AttrValue::U32(n) => Some(n.to_string()),
        AttrValue::U64(n) => Some(n.to_string()),
        AttrValue::F32(n) => Some(n.to_string()),
        AttrValue::F64(n) => Some(n.to_string()),
        other => {
            // Handle non_exhaustive StringSized / AsciiStringSized / VarLenString cleanly via Debug if needed.
            let dbg = format!("{other:?}");
            if let Some(rest) = dbg.strip_prefix("StringSized { value: \"").or_else(|| dbg.strip_prefix("AsciiStringSized { value: \""))
                && let Some(end) = rest.find("\", width:") {
                    return Some(rest[..end].to_string());
                }
            if let Some(rest) = dbg.strip_prefix("VarLenString(\"").and_then(|s| s.strip_suffix("\")")) {
                return Some(rest.to_string());
            }
            if let Some(rest) = dbg.strip_prefix("VariableLengthString(\"").and_then(|s| s.strip_suffix("\")")) {
                return Some(rest.to_string());
            }
            None
        }
    }
}

impl Storage for H5Store {
    fn keys(&self, path: &str) -> Result<Vec<String>, GlassError> {
        let p = Self::normalize(path);
        let group = if p.is_empty() {
            self.file.root()
        } else {
            match self.file.group(p) {
                Ok(g) => g,
                Err(_) => return Ok(Vec::new()),
            }
        };
        let mut out = Vec::new();
        if let Ok(mut g) = group.groups() {
            out.append(&mut g);
        }
        if let Ok(mut d) = group.datasets() {
            out.append(&mut d);
        }
        out.sort();
        out.dedup();
        Ok(out)
    }

    fn shape(&self, path: &str) -> Result<Shape, GlassError> {
        let p = Self::normalize(path);
        if p.is_empty() {
            return Ok(Shape::group(0, 0));
        }
        if let Ok(ds) = self.file.dataset(p) {
            let dims = ds.shape().map_err(|e| GlassError::new(e.to_string()))?;
            let text = ds.dtype().map(|dt| Self::is_text_dtype(&dt)).unwrap_or(false);
            return Ok(match dims.as_slice() {
                [r] => Shape { rows: *r as usize, columns: 1, rank: 1, text },
                [r, c] => Shape { rows: *r as usize, columns: *c as usize, rank: 2, text },
                _ => Shape::missing(),
            });
        }
        if let Ok(grp) = self.file.group(p) {
            let mut rows = 0usize;
            let mut cols = 0usize;
            if let Ok(attrs) = grp.attrs()
                && let Some(AttrValue::I64Array(arr)) = attrs.get("shape")
            {
                if let Some(&r) = arr.first() {
                    rows = r.max(0) as usize;
                }
                if let Some(&c) = arr.get(1) {
                    cols = c.max(0) as usize;
                }
            }
            if rows == 0
                && let Ok(attrs) = grp.attrs()
                && let Some(AttrValue::U64Array(arr)) = attrs.get("shape")
            {
                if let Some(&r) = arr.first() {
                    rows = r as usize;
                }
                if let Some(&c) = arr.get(1) {
                    cols = c as usize;
                }
            }
            return Ok(Shape::group(rows, cols));
        }
        Ok(Shape::missing())
    }

    fn attribute(&self, name: &str, path: &str) -> Option<String> {
        let p = Self::normalize(path);
        let attrs = if p.is_empty() {
            self.file.root().attrs().ok()?
        } else if let Ok(ds) = self.file.dataset(p) {
            ds.attrs().ok()?
        } else if let Ok(grp) = self.file.group(p) {
            grp.attrs().ok()?
        } else {
            return None;
        };
        attr_to_string(attrs.get(name)?)
    }

    fn strings(&self, path: &str, offset: usize, count: usize) -> Result<Vec<String>, GlassError> {
        let p = Self::normalize(path);
        let ds = self.file.dataset(p).map_err(|e| GlassError::new(format!("Couldn't open {p}: {e}")))?;
        let dims = ds.shape().map_err(|e| GlassError::new(e.to_string()))?;
        let total = dims.first().copied().unwrap_or(0) as usize;
        if offset == 0 && count == total {
            ds.read_string().map_err(|e| GlassError::new(format!("Couldn't read text in {p}: {e}")))
        } else {
            ds.read_string_rows(offset as u64, count as u64)
                .map_err(|e| GlassError::new(format!("Couldn't read text in {p}: {e}")))
        }
    }

    fn read_f32(
        &self,
        path: &str,
        start: usize,
        count: usize,
        column: usize,
        width: usize,
    ) -> Result<Vec<f32>, GlassError> {
        let p = Self::normalize(path);
        let ds = self.file.dataset(p).map_err(|e| GlassError::new(format!("Couldn't open {p}: {e}")))?;
        let dims = ds.shape().map_err(|e| GlassError::new(e.to_string()))?;
        if dims.len() == 1 {
            return self.read_numeric_1d_f32(&ds, start, count);
        }
        if dims.len() == 2 {
            let dt = ds.dtype().map_err(|e| GlassError::new(e.to_string()))?;
            let start_idx = [start as u64, column as u64];
            let count_idx = [count as u64, width as u64];
            let map_err = |e: hdf5_pure::Error| GlassError::new(format!("Couldn't read {p}: {e}"));
            return Ok(match dt {
                DType::F32 => ds.read_f32_region(&start_idx, &count_idx).map_err(map_err)?,
                DType::F64 => ds.read_f64_region(&start_idx, &count_idx).map_err(map_err)?.into_iter().map(|v| v as f32).collect(),
                DType::I8 => ds.read_i8_region(&start_idx, &count_idx).map_err(map_err)?.into_iter().map(|v| v as f32).collect(),
                DType::I16 => ds.read_i16_region(&start_idx, &count_idx).map_err(map_err)?.into_iter().map(|v| v as f32).collect(),
                DType::I32 => ds.read_i32_region(&start_idx, &count_idx).map_err(map_err)?.into_iter().map(|v| v as f32).collect(),
                DType::I64 => ds.read_i64_region(&start_idx, &count_idx).map_err(map_err)?.into_iter().map(|v| v as f32).collect(),
                DType::U8 => ds.read_u8_region(&start_idx, &count_idx).map_err(map_err)?.into_iter().map(|v| v as f32).collect(),
                DType::U16 => ds.read_u16_region(&start_idx, &count_idx).map_err(map_err)?.into_iter().map(|v| v as f32).collect(),
                DType::U32 => ds.read_u32_region(&start_idx, &count_idx).map_err(map_err)?.into_iter().map(|v| v as f32).collect(),
                DType::U64 => ds.read_u64_region(&start_idx, &count_idx).map_err(map_err)?.into_iter().map(|v| v as f32).collect(),
                _ => ds.read_f32_region(&start_idx, &count_idx).map_err(map_err)?,
            });
        }
        Err(GlassError::new(format!("Unsupported rank for {p}")))
    }

    fn read_i64(&self, path: &str, start: usize, count: usize) -> Result<Vec<i64>, GlassError> {
        let p = Self::normalize(path);
        let ds = self.file.dataset(p).map_err(|e| GlassError::new(format!("Couldn't open {p}: {e}")))?;
        let dt = ds.dtype().map_err(|e| GlassError::new(e.to_string()))?;
        let s = start as u64;
        let c = count as u64;
        let map_err = |e: hdf5_pure::Error| GlassError::new(format!("Couldn't read {p}: {e}"));
        Ok(match dt {
            DType::I64 => ds.read_i64_rows(s, c).map_err(map_err)?,
            DType::I32 => ds.read_i32_rows(s, c).map_err(map_err)?.into_iter().map(|v| v as i64).collect(),
            DType::U64 => ds.read_u64_rows(s, c).map_err(map_err)?.into_iter().map(|v| v as i64).collect(),
            DType::U32 => ds.read_u32_rows(s, c).map_err(map_err)?.into_iter().map(|v| v as i64).collect(),
            _ => ds.read_i64_rows(s, c).map_err(map_err)?,
        })
    }

    fn read_i32(&self, path: &str, start: usize, count: usize) -> Result<Vec<i32>, GlassError> {
        let p = Self::normalize(path);
        let ds = self.file.dataset(p).map_err(|e| GlassError::new(format!("Couldn't open {p}: {e}")))?;
        let dt = ds.dtype().map_err(|e| GlassError::new(e.to_string()))?;
        let s = start as u64;
        let c = count as u64;
        let map_err = |e: hdf5_pure::Error| GlassError::new(format!("Couldn't read {p}: {e}"));
        Ok(match dt {
            DType::I32 => ds.read_i32_rows(s, c).map_err(map_err)?,
            DType::I64 => ds.read_i64_rows(s, c).map_err(map_err)?.into_iter().map(|v| v as i32).collect(),
            DType::U32 => ds.read_u32_rows(s, c).map_err(map_err)?.into_iter().map(|v| v as i32).collect(),
            DType::U16 => ds.read_u16_rows(s, c).map_err(map_err)?.into_iter().map(|v| v as i32).collect(),
            DType::I16 => ds.read_i16_rows(s, c).map_err(map_err)?.into_iter().map(|v| v as i32).collect(),
            _ => ds.read_i32_rows(s, c).map_err(map_err)?,
        })
    }
}
