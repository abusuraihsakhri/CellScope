use std::fmt;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct GlassError(pub String);

impl GlassError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

impl fmt::Display for GlassError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GlassError {}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shape {
    pub rows: usize,
    pub columns: usize,
    /// 0 = missing, -1 = group, 1 = vector, 2 = matrix
    pub rank: i32,
    pub text: bool,
}

impl Shape {
    pub fn missing() -> Self {
        Self { rows: 0, columns: 0, rank: 0, text: false }
    }
    pub fn group(rows: usize, columns: usize) -> Self {
        Self { rows, columns, rank: -1, text: false }
    }
    pub fn is_group(self) -> bool {
        self.rank == -1
    }
    pub fn is_vector(self) -> bool {
        self.rank == 1
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumberFormat {
    Float = 1,
    Int64 = 2,
    Int32 = 3,
}

/// Abstract read-only storage interface shared by H5AD and Zarr stores.
pub trait Storage: Send + Sync {
    fn keys(&self, path: &str) -> Result<Vec<String>, GlassError>;
    fn shape(&self, path: &str) -> Result<Shape, GlassError>;
    fn attribute(&self, name: &str, path: &str) -> Option<String>;
    fn strings(&self, path: &str, offset: usize, count: usize) -> Result<Vec<String>, GlassError>;
    fn read_f32(
        &self,
        path: &str,
        start: usize,
        count: usize,
        column: usize,
        width: usize,
    ) -> Result<Vec<f32>, GlassError>;
    fn read_i64(&self, path: &str, start: usize, count: usize) -> Result<Vec<i64>, GlassError>;
    fn read_i32(&self, path: &str, start: usize, count: usize) -> Result<Vec<i32>, GlassError>;

    /// Helper: AnnData `_index` attribute name if present (handles both vectors and nullable-string groups).
    fn index_name(&self, path: &str) -> Option<String> {
        let name = self.attribute("_index", path)?;
        if name.is_empty() {
            return None;
        }
        let full = format!("{path}/{name}");
        let s = self.shape(&full).ok()?;
        let values_is_vector = || {
            s.is_group()
                && self
                    .shape(&format!("{full}/values"))
                    .ok()
                    .is_some_and(|v| v.is_vector())
        };
        if s.is_vector() || values_is_vector() { Some(name) } else { None }
    }

    /// Helper: read all strings of a vector dataset.
    fn vector_strings(&self, path: &str) -> Result<Vec<String>, GlassError> {
        let s = self.shape(path)?;
        if !s.is_vector() {
            return Err(GlassError::new(format!("{path} is not a vector.")));
        }
        self.strings(path, 0, s.rows)
    }

    /// Helper: read string labels (handling direct string datasets, categorical groups, or nullable-string-array groups).
    fn labels(&self, path: &str, first: usize, count: usize) -> Result<Vec<String>, GlassError> {
        let s = self.shape(path)?;
        if s.is_group() {
            if self.shape(&format!("{path}/codes")).ok().is_some_and(|c| c.is_vector()) {
                let codes = self.read_f32(&format!("{path}/codes"), first, count, 0, 1)?;
                let cats = self.vector_strings(&format!("{path}/categories"))?;
                return Ok(codes
                    .into_iter()
                    .map(|c| {
                        if c.is_finite() && c >= 0.0 && (c as usize) < cats.len() {
                            cats[c as usize].clone()
                        } else {
                            String::new()
                        }
                    })
                    .collect());
            }
            if self.shape(&format!("{path}/values")).ok().is_some_and(|v| v.is_vector()) {
                let mut vals = self.strings(&format!("{path}/values"), first, count)?;
                if let Ok(mask) = self.read_f32(&format!("{path}/mask"), first, count, 0, 1) {
                    for (dst, &m) in vals.iter_mut().zip(mask.iter()) {
                        if m != 0.0 {
                            dst.clear();
                        }
                    }
                }
                return Ok(vals);
            }
        }
        self.strings(path, first, count)
    }
}

pub fn open_storage(path: &Path) -> Result<Box<dyn Storage>, GlassError> {
    let is_zarr = path.is_dir()
        || path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("zarr"));
    if is_zarr {
        Ok(Box::new(crate::zarr_store::ZarrStore::open(path)?))
    } else {
        Ok(Box::new(crate::h5_store::H5Store::open(path)?))
    }
}
