use std::io::Read;

use flate2::read::{GzDecoder, ZlibDecoder};
use half::f16;
use rayon::prelude::*;

use crate::storage::{GlassError, NumberFormat};

/// Hard cap on any decompressed chunk to prevent decompression-bomb OOMs.
pub const CHUNK_LIMIT: usize = 256 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Bounds {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

impl Bounds {
    pub fn width(self) -> f32 {
        (self.x1 - self.x0).max(0.000_01)
    }
    pub fn height(self) -> f32 {
        (self.y1 - self.y0).max(0.000_01)
    }
    pub fn center(self) -> [f32; 2] {
        [(self.x0 + self.x1) * 0.5, (self.y0 + self.y1) * 0.5]
    }
}

pub fn bounds_2d(xy: &[f32]) -> Bounds {
    let n = xy.len() / 2;
    if n == 0 {
        return Bounds { x0: f32::NAN, y0: f32::NAN, x1: f32::NAN, y1: f32::NAN };
    }
    let init = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    let (x0, y0, x1, y1) = xy
        .par_chunks(2 * 16_384)
        .map(|chunk| {
            let mut b = init;
            for p in chunk.as_chunks::<2>().0 {
                let (x, y) = (p[0], p[1]);
                if x.is_finite() && y.is_finite() {
                    b.0 = b.0.min(x);
                    b.1 = b.1.min(y);
                    b.2 = b.2.max(x);
                    b.3 = b.3.max(y);
                }
            }
            b
        })
        .reduce(|| init, |a, b| (a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3)));
    if !x0.is_finite() {
        Bounds { x0: f32::NAN, y0: f32::NAN, x1: f32::NAN, y1: f32::NAN }
    } else {
        Bounds { x0, y0, x1, y1 }
    }
}

pub fn masked_bounds(xy: &[f32], mask: &[u8]) -> Bounds {
    let n = (xy.len() / 2).min(mask.len());
    let init = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    let (x0, y0, x1, y1) = (0..n)
        .into_par_iter()
        .fold(
            || init,
            |mut b, i| {
                if mask[i] != 0 {
                    let x = xy[i * 2];
                    let y = xy[i * 2 + 1];
                    if x.is_finite() && y.is_finite() {
                        b.0 = b.0.min(x);
                        b.1 = b.1.min(y);
                        b.2 = b.2.max(x);
                        b.3 = b.3.max(y);
                    }
                }
                b
            },
        )
        .reduce(|| init, |a, b| (a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3)));
    if !x0.is_finite() {
        Bounds { x0: f32::NAN, y0: f32::NAN, x1: f32::NAN, y1: f32::NAN }
    } else {
        Bounds { x0, y0, x1, y1 }
    }
}

pub fn range_f32(values: &[f32]) -> (f32, f32) {
    let init = (f32::INFINITY, f32::NEG_INFINITY);
    let (lo, hi) = values
        .par_chunks(32_768)
        .map(|chunk| {
            let mut r = init;
            for &x in chunk {
                if x.is_finite() {
                    r.0 = r.0.min(x);
                    r.1 = r.1.max(x);
                }
            }
            r
        })
        .reduce(|| init, |a, b| (a.0.min(b.0), a.1.max(b.1)));
    if !lo.is_finite() {
        (0.0, 0.0)
    } else {
        (lo, hi)
    }
}

pub struct CategoricalStats {
    pub counts: Vec<i64>,
    pub sum_x: Vec<f64>,
    pub sum_y: Vec<f64>,
    pub sum_z: Vec<f64>,
    pub valid: Vec<i64>,
}

/// Computes category counts and coordinate centroids; invalid/out-of-range
/// values land in slot `labels` ("Unassigned").
pub fn stats_categorical(
    values: &[f32],
    xy: &[f32],
    z: Option<&[f32]>,
    labels: usize,
) -> CategoricalStats {
    let slots = labels + 1;
    let n = values.len().min(xy.len() / 2);
    let chunk_size = 65_536.max(n / (rayon::current_num_threads() * 2).max(1));
    let parts: Vec<CategoricalStats> = (0..n)
        .into_par_iter()
        .step_by(chunk_size)
        .map(|start| {
            let end = (start + chunk_size).min(n);
            let mut counts = vec![0i64; slots];
            let mut sum_x = vec![0.0f64; slots];
            let mut sum_y = vec![0.0f64; slots];
            let mut sum_z = vec![0.0f64; slots];
            let mut valid = vec![0i64; slots];
            for i in start..end {
                let raw = values[i];
                let slot = if raw.is_finite() && raw >= 0.0 && (raw as usize) < labels {
                    raw as usize
                } else {
                    labels
                };
                counts[slot] += 1;
                let x = xy[i * 2];
                let y = xy[i * 2 + 1];
                if x.is_finite() && y.is_finite() {
                    sum_x[slot] += x as f64;
                    sum_y[slot] += y as f64;
                    if let Some(zs) = z {
                        let zv = zs[i];
                        if zv.is_finite() {
                            sum_z[slot] += zv as f64;
                        }
                    }
                    valid[slot] += 1;
                }
            }
            CategoricalStats { counts, sum_x, sum_y, sum_z, valid }
        })
        .collect();

    let mut out = CategoricalStats {
        counts: vec![0; slots],
        sum_x: vec![0.0; slots],
        sum_y: vec![0.0; slots],
        sum_z: vec![0.0; slots],
        valid: vec![0; slots],
    };
    for p in parts {
        for i in 0..slots {
            out.counts[i] += p.counts[i];
            out.sum_x[i] += p.sum_x[i];
            out.sum_y[i] += p.sum_y[i];
            out.sum_z[i] += p.sum_z[i];
            out.valid[i] += p.valid[i];
        }
    }
    out
}

pub fn tally_masked(classes: &[f32], mask: &[u8], labels: usize) -> Vec<usize> {
    let n = classes.len().min(mask.len());
    let slots = labels + 1;
    let chunk_size = 65_536.max(n / (rayon::current_num_threads() * 2).max(1));
    let parts: Vec<Vec<usize>> = (0..n)
        .into_par_iter()
        .step_by(chunk_size)
        .map(|start| {
            let end = (start + chunk_size).min(n);
            let mut local = vec![0usize; slots];
            for i in start..end {
                if mask[i] != 0 {
                    let v = classes[i];
                    let slot = if v.is_finite() && v >= 0.0 && (v as usize) < labels {
                        v as usize
                    } else {
                        labels
                    };
                    local[slot] += 1;
                }
            }
            local
        })
        .collect();
    let mut out = vec![0usize; slots];
    for p in parts {
        for i in 0..slots {
            out[i] += p[i];
        }
    }
    out
}

pub fn sum_by_class(
    values: &[f32],
    classes: &[f32],
    mask: Option<&[u8]>,
    nclass: usize,
) -> (Vec<f64>, Vec<i32>, Vec<i32>) {
    let n = values.len().min(classes.len());
    let chunk_size = 65_536.max(n / (rayon::current_num_threads() * 2).max(1));
    let parts: Vec<(Vec<f64>, Vec<i32>, Vec<i32>)> = (0..n)
        .into_par_iter()
        .step_by(chunk_size)
        .map(|start| {
            let end = (start + chunk_size).min(n);
            let mut sums = vec![0.0f64; nclass];
            let mut nz = vec![0i32; nclass];
            let mut valid = vec![0i32; nclass];
            for i in start..end {
                if let Some(m) = mask
                    && m[i] == 0
                {
                    continue;
                }
                let x = values[i];
                if !x.is_finite() {
                    continue;
                }
                let c = classes[i];
                if !c.is_finite() || c < 0.0 {
                    continue;
                }
                let idx = c as usize;
                if idx >= nclass {
                    continue;
                }
                sums[idx] += x as f64;
                valid[idx] += 1;
                if x != 0.0 {
                    nz[idx] += 1;
                }
            }
            (sums, nz, valid)
        })
        .collect();
    let mut sums = vec![0.0f64; nclass];
    let mut nz = vec![0i32; nclass];
    let mut valid = vec![0i32; nclass];
    for (s, z, v) in parts {
        for i in 0..nclass {
            sums[i] += s[i];
            nz[i] += z[i];
            valid[i] += v[i];
        }
    }
    (sums, nz, valid)
}

pub fn gather_column(
    pointers: &[i64],
    rows: usize,
    offset: i64,
    indices: &[i32],
    data: &[f32],
    column: i32,
    dest: &mut [f32],
) {
    dest[..rows].par_iter_mut().enumerate().for_each(|(r, out)| {
        let lo = (pointers[r] - offset) as usize;
        let hi = (pointers[r + 1] - offset) as usize;
        let mut val = 0.0f32;
        for k in lo..hi {
            if indices[k] == column {
                val = data[k];
                break;
            }
        }
        *out = val;
    });
}

pub fn gather_rows(
    pointers: &[i64],
    rows: usize,
    offset: i64,
    indices: &[i32],
    data: &[f32],
    lookup: &[i32],
    dest: &mut [Vec<f32>],
    row_offset: usize,
) {
    let features = lookup.len();
    let chunk = 4096usize;
    let total_chunks = rows.div_ceil(chunk);
    // Use per-row scatter into disjoint slices via safe transpose buffer.
    let n_out = dest.len();
    let results: Vec<Vec<(usize, usize, f32)>> = (0..total_chunks)
        .into_par_iter()
        .map(|ci| {
            let r0 = ci * chunk;
            let r1 = (r0 + chunk).min(rows);
            let mut hits = Vec::new();
            for r in r0..r1 {
                let lo = (pointers[r] - offset) as usize;
                let hi = (pointers[r + 1] - offset) as usize;
                for k in lo..hi {
                    let col = indices[k];
                    if col >= 0 && (col as usize) < features {
                        let slot = lookup[col as usize];
                        if slot >= 0 && (slot as usize) < n_out {
                            hits.push((slot as usize, row_offset + r, data[k]));
                        }
                    }
                }
            }
            hits
        })
        .collect();
    for batch in results {
        for (slot, row, val) in batch {
            dest[slot][row] = val;
        }
    }
}

pub fn scatter_column(indices: &[i32], src: &[f32], dest: &mut [f32]) -> bool {
    let cells = dest.len();
    for (&idx, &val) in indices.iter().zip(src.iter()) {
        if idx < 0 || idx as usize >= cells {
            return false;
        }
        dest[idx as usize] = val;
    }
    true
}

pub fn pick_point(
    xy: &[f32],
    x: f32,
    y: f32,
    radius: f32,
    values: &[f32],
    focus: i32,
    mask: Option<&[u8]>,
) -> Option<usize> {
    let n = xy.len() / 2;
    let r2 = radius * radius;
    let chunk = 65_536usize;
    let total_chunks = n.div_ceil(chunk);
    #[cfg(target_arch = "x86_64")]
    let use_avx = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx = false;

    let best = (0..total_chunks)
        .into_par_iter()
        .map(|ci| {
            let start = ci * chunk;
            let end = (start + chunk).min(n);
            #[cfg(target_arch = "x86_64")]
            if use_avx && focus < 0 && mask.is_none() {
                return unsafe { pick_point_chunk_avx2(xy, start, end, x, y, r2) };
            }
            let _ = use_avx;
            let mut best_idx: Option<usize> = None;
            let mut best_d2 = r2;
            let mut best_prominent = false;
            for i in start..end {
                let px = xy[i * 2];
                let py = xy[i * 2 + 1];
                if !px.is_finite() || !py.is_finite() {
                    continue;
                }
                let dx = px - x;
                let dy = py - y;
                let d2 = dx * dx + dy * dy;
                if d2 > best_d2 {
                    continue;
                }
                let prominent = (focus < 0 || values.get(i).copied() == Some(focus as f32))
                    && mask.is_none_or(|m| m[i] != 0);
                if prominent && !best_prominent {
                    best_prominent = true;
                    best_d2 = d2;
                    best_idx = Some(i);
                } else if prominent == best_prominent && d2 <= best_d2 {
                    best_d2 = d2;
                    best_idx = Some(i);
                }
            }
            (best_prominent, best_d2, best_idx)
        })
        .reduce(
            || (false, r2, None),
            |a, b| match (a.2, b.2) {
                (None, _) => b,
                (_, None) => a,
                (Some(ai), Some(bi)) => {
                    if b.0 && !a.0 {
                        b
                    } else if a.0 && !b.0 {
                        a
                    } else if b.1 < a.1 || (b.1 == a.1 && bi > ai) {
                        b
                    } else {
                        a
                    }
                }
            },
        );
    best.2
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pick_point_chunk_avx2(
    xy: &[f32],
    start: usize,
    end: usize,
    x: f32,
    y: f32,
    r2: f32,
) -> (bool, f32, Option<usize>) {
    use std::arch::x86_64::*;
    let mut best_idx: Option<usize> = None;
    let mut best_d2 = r2;
    let q = _mm256_set_ps(y, x, y, x, y, x, y, x);
    let mut vr2 = _mm256_set1_ps(best_d2);
    let ptr = xy.as_ptr();
    let mut i = start;
    while i + 4 <= end {
        let v = unsafe { _mm256_loadu_ps(ptr.add(i * 2)) };
        let d = _mm256_sub_ps(v, q);
        let d2_xy = _mm256_mul_ps(d, d);
        // Quick reject: if any single component |dx|^2 > best_d2 or |dy|^2 > best_d2, that pair can't beat best_d2.
        let cmp = _mm256_cmp_ps(d2_xy, vr2, _CMP_LE_OQ);
        let bits = _mm256_movemask_ps(cmp) as u32;
        let cand = bits & (bits >> 1) & 0b0101_0101;
        if cand != 0 {
            for k in 0..4usize {
                if (cand & (1 << (k * 2))) != 0 {
                    let idx = i + k;
                    let px = xy[idx * 2];
                    let py = xy[idx * 2 + 1];
                    let dx = px - x;
                    let dy = py - y;
                    let d2 = dx * dx + dy * dy;
                    if d2 <= best_d2 {
                        best_d2 = d2;
                        best_idx = Some(idx);
                        vr2 = _mm256_set1_ps(best_d2);
                    }
                }
            }
        }
        i += 4;
    }
    while i < end {
        let px = xy[i * 2];
        let py = xy[i * 2 + 1];
        if px.is_finite() && py.is_finite() {
            let dx = px - x;
            let dy = py - y;
            let d2 = dx * dx + dy * dy;
            if d2 <= best_d2 {
                best_d2 = d2;
                best_idx = Some(i);
            }
        }
        i += 1;
    }
    (best_idx.is_some(), best_d2, best_idx)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn select_rect_chunk_avx2(xy: &[f32], b: Bounds, out: &mut [u8]) -> usize {
    use std::arch::x86_64::*;
    let vmin = _mm256_set_ps(b.y0, b.x0, b.y0, b.x0, b.y0, b.x0, b.y0, b.x0);
    let vmax = _mm256_set_ps(b.y1, b.x1, b.y1, b.x1, b.y1, b.x1, b.y1, b.x1);
    let n = out.len();
    let ptr = xy.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut local = 0usize;
    let mut i = 0usize;
    while i + 4 <= n {
        let v = unsafe { _mm256_loadu_ps(ptr.add(i * 2)) };
        let ge = _mm256_cmp_ps(v, vmin, _CMP_GE_OQ);
        let le = _mm256_cmp_ps(v, vmax, _CMP_LE_OQ);
        let bits = _mm256_movemask_ps(_mm256_and_ps(ge, le)) as u32;
        let both = bits & (bits >> 1);
        let b0 = both & 1;
        let b1 = (both >> 2) & 1;
        let b2 = (both >> 4) & 1;
        let b3 = (both >> 6) & 1;
        let word = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        unsafe { std::ptr::write_unaligned(out_ptr.add(i) as *mut u32, word) };
        local += (b0 + b1 + b2 + b3) as usize;
        i += 4;
    }
    while i < n {
        let x = xy[i * 2];
        let y = xy[i * 2 + 1];
        let inside = x >= b.x0 && x <= b.x1 && y >= b.y0 && y <= b.y1;
        out[i] = inside as u8;
        local += inside as usize;
        i += 1;
    }
    local
}

pub fn select_rect(
    xy: &[f32],
    b: Bounds,
    values: &[f32],
    focus: i32,
    mask: &mut [u8],
) -> usize {
    let n = (xy.len() / 2).min(mask.len());
    const CHUNK: usize = 65_536;
    #[cfg(target_arch = "x86_64")]
    let use_avx = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx = false;

    mask[..n]
        .par_chunks_mut(CHUNK)
        .enumerate()
        .map(|(ci, mchunk)| {
            let base = ci * CHUNK;
            #[cfg(target_arch = "x86_64")]
            if use_avx && focus < 0 {
                return unsafe { select_rect_chunk_avx2(&xy[base * 2..], b, mchunk) };
            }
            let _ = use_avx;
            let mut local = 0usize;
            if focus < 0 {
                for (k, m) in mchunk.iter_mut().enumerate() {
                    let i = base + k;
                    let x = xy[i * 2];
                    let y = xy[i * 2 + 1];
                    let inside = x >= b.x0 && x <= b.x1 && y >= b.y0 && y <= b.y1;
                    *m = inside as u8;
                    local += inside as usize;
                }
            } else {
                let target = focus as f32;
                for (k, m) in mchunk.iter_mut().enumerate() {
                    let i = base + k;
                    let x = xy[i * 2];
                    let y = xy[i * 2 + 1];
                    let inside = x >= b.x0
                        && x <= b.x1
                        && y >= b.y0
                        && y <= b.y1
                        && values.get(i).copied() == Some(target);
                    *m = inside as u8;
                    local += inside as usize;
                }
            }
            local
        })
        .sum()
}

#[derive(Clone, Copy)]
struct PolyEdge {
    xi: f32,
    yi: f32,
    yj: f32,
    slope: f32, // (xj - xi) / (yj - yi)
}

#[derive(Clone, Copy, Default)]
struct FourEdges {
    xi: [f32; 4],
    yi: [f32; 4],
    yj: [f32; 4],
    slope: [f32; 4],
    // Read only by the x86_64 AVX2 path.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    active: bool,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cross_four_simd(e: &FourEdges, x: f32, y: f32) -> bool {
    use std::arch::x86_64::*;
    let vy = _mm_set1_ps(y);
    let vx = _mm_set1_ps(x);
    let eyi = unsafe { _mm_loadu_ps(e.yi.as_ptr()) };
    let eyj = unsafe { _mm_loadu_ps(e.yj.as_ptr()) };
    let exi = unsafe { _mm_loadu_ps(e.xi.as_ptr()) };
    let eslope = unsafe { _mm_loadu_ps(e.slope.as_ptr()) };
    let g1 = _mm_cmpgt_ps(eyi, vy);
    let g2 = _mm_cmpgt_ps(eyj, vy);
    let straddle = _mm_xor_ps(g1, g2);
    let meet = _mm_add_ps(_mm_mul_ps(eslope, _mm_sub_ps(vy, eyi)), exi);
    let right = _mm_cmplt_ps(vx, meet);
    let hits = _mm_movemask_ps(_mm_and_ps(straddle, right)) as u32;
    (hits.count_ones() & 1) != 0
}

const POLY_BANDS: usize = 256;

#[inline]
fn poly_band(y: f32, y0: f64, scale: f64) -> usize {
    let slot = (y as f64 - y0) * scale;
    if slot <= 0.0 {
        0
    } else if slot >= (POLY_BANDS - 1) as f64 {
        POLY_BANDS - 1
    } else {
        slot as usize
    }
}

pub fn select_polygon(
    xy: &[f32],
    poly: &[[f32; 2]],
    b: Bounds,
    values: &[f32],
    focus: i32,
    mask: &mut [u8],
) -> usize {
    let n = (xy.len() / 2).min(mask.len());
    let v = poly.len();
    if v < 3 || b.y1 <= b.y0 || !b.y0.is_finite() || !b.y1.is_finite() {
        mask[..n].fill(0);
        return 0;
    }

    // Build Y-banded edge index + 4-wide SIMD blocks once per gesture (matching Native/Kernels.c).
    let y0 = b.y0 as f64;
    let scale = (POLY_BANDS as f64) / ((b.y1 as f64) - y0);
    let mut use_bands = (8..=100_000).contains(&v) && scale.is_finite();
    let mut bins = [0usize; POLY_BANDS];
    if use_bands {
        let mut j = v - 1;
        for k in 0..v {
            let yi = poly[k][1];
            let yj = poly[j][1];
            if !yi.is_finite() || !yj.is_finite() {
                use_bands = false;
                break;
            }
            if yi != yj {
                let lo = poly_band(yi.min(yj), y0, scale);
                let hi = poly_band(yi.max(yj), y0, scale);
                for slot in &mut bins[lo..=hi] {
                    *slot += 1;
                }
            }
            j = k;
        }
    }

    let mut begin = [0usize; POLY_BANDS + 1];
    let mut edges = Vec::new();
    let mut blocks = [FourEdges::default(); POLY_BANDS];
    if use_bands {
        let mut cursor = [0usize; POLY_BANDS];
        for u in 0..POLY_BANDS {
            begin[u + 1] = begin[u] + bins[u];
            cursor[u] = begin[u];
        }
        let total_entries = begin[POLY_BANDS];
        if total_entries > 0 && total_entries <= 2_000_000 {
            edges.resize(total_entries, PolyEdge { xi: 0.0, yi: 0.0, yj: 0.0, slope: 0.0 });
            let mut j = v - 1;
            for k in 0..v {
                let (xi, yi) = (poly[k][0], poly[k][1]);
                let (xj, yj) = (poly[j][0], poly[j][1]);
                if yi != yj {
                    let edge = PolyEdge {
                        xi,
                        yi,
                        yj,
                        slope: (xj - xi) / (yj - yi),
                    };
                    let lo = poly_band(yi.min(yj), y0, scale);
                    let hi = poly_band(yi.max(yj), y0, scale);
                    for u in lo..=hi {
                        edges[cursor[u]] = edge;
                        cursor[u] += 1;
                    }
                }
                j = k;
            }
            for u in 0..POLY_BANDS {
                let len = begin[u + 1] - begin[u];
                if len <= 4 {
                    let mut fe = FourEdges { active: true, ..FourEdges::default() };
                    for j in 0..len {
                        let e = edges[begin[u] + j];
                        fe.xi[j] = e.xi;
                        fe.yi[j] = e.yi;
                        fe.yj[j] = e.yj;
                        fe.slope[j] = e.slope;
                    }
                    blocks[u] = fe;
                }
            }
        } else {
            use_bands = false;
        }
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx = false;

    const CHUNK: usize = 65_536;
    let target = focus as f32;
    let edge_slice = edges.as_slice();
    mask[..n]
        .par_chunks_mut(CHUNK)
        .enumerate()
        .map(|(ci, mchunk)| {
            let base = ci * CHUNK;
            let mut local = 0usize;
            for (k, m) in mchunk.iter_mut().enumerate() {
                let i = base + k;
                let x = xy[i * 2];
                let y = xy[i * 2 + 1];
                let mut inside = false;
                if x >= b.x0
                    && x <= b.x1
                    && y >= b.y0
                    && y <= b.y1
                    && (focus < 0 || values.get(i).copied() == Some(target))
                {
                    if use_bands {
                        let band = poly_band(y, y0, scale);
                        let blk = &blocks[band];
                        #[cfg(target_arch = "x86_64")]
                        if use_avx && blk.active {
                            inside = unsafe { cross_four_simd(blk, x, y) };
                            *m = inside as u8;
                            local += inside as usize;
                            continue;
                        }
                        let _ = (use_avx, blk);
                        for e in &edge_slice[begin[band]..begin[band + 1]] {
                            if ((e.yi > y) != (e.yj > y)) && (x < e.slope * (y - e.yi) + e.xi) {
                                inside = !inside;
                            }
                        }
                    } else {
                        let mut j = v - 1;
                        for kk in 0..v {
                            let (xi, yi) = (poly[kk][0], poly[kk][1]);
                            let (xj, yj) = (poly[j][0], poly[j][1]);
                            if ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi) {
                                inside = !inside;
                            }
                            j = kk;
                        }
                    }
                }
                *m = inside as u8;
                local += inside as usize;
            }
            local
        })
        .sum()
}

pub fn filter_values(values: &[f32], low: f32, high: f32, allowed: Option<&[u8]>, out: &mut [u8]) -> usize {
    let n = values.len().min(out.len());
    const CHUNK: usize = 65_536;
    out[..n]
        .par_chunks_mut(CHUNK)
        .enumerate()
        .map(|(ci, mchunk)| {
            let base = ci * CHUNK;
            let mut local = 0usize;
            if let Some(levels) = allowed {
                for (k, m) in mchunk.iter_mut().enumerate() {
                    let x = values[base + k];
                    let hit = x.is_finite() && x >= 0.0 && (x as usize) < levels.len() && levels[x as usize] != 0;
                    *m = hit as u8;
                    local += hit as usize;
                }
            } else {
                for (k, m) in mchunk.iter_mut().enumerate() {
                    let x = values[base + k];
                    let hit = x >= low && x <= high;
                    *m = hit as u8;
                    local += hit as usize;
                }
            }
            local
        })
        .sum()
}

/// mode: 0 = replace, 1 = add, 2 = intersect, 3 = subtract
pub fn merge_selection(result: &mut [u8], previous: &[u8], mode: i32) -> usize {
    let n = result.len().min(previous.len());
    const CHUNK: usize = 65_536;
    result[..n]
        .par_chunks_mut(CHUNK)
        .enumerate()
        .map(|(ci, rchunk)| {
            let base = ci * CHUNK;
            let mut local = 0usize;
            for (k, r) in rchunk.iter_mut().enumerate() {
                let p = previous[base + k] != 0;
                let cur = *r != 0;
                let next = match mode {
                    1 => p || cur,
                    2 => p && cur,
                    3 => p && !cur,
                    _ => cur,
                };
                *r = next as u8;
                local += next as usize;
            }
            local
        })
        .sum()
}

pub fn project_3d(xy: &[f32], z: &[f32], origin: [f32; 3], right: [f32; 3], up: [f32; 3]) -> Vec<f32> {
    let n = (xy.len() / 2).min(z.len());
    let mut out = vec![0.0f32; n * 2];
    out.par_chunks_mut(2).enumerate().for_each(|(i, dst)| {
        let dx = xy[i * 2] - origin[0];
        let dy = xy[i * 2 + 1] - origin[1];
        let dz = z[i] - origin[2];
        dst[0] = dx * right[0] + dy * right[1] + dz * right[2];
        dst[1] = dx * up[0] + dy * up[1] + dz * up[2];
    });
    out
}

/// Unpack little-endian numeric bytes of `kind` into `out`.
/// kind: 1/2/4/8 = signed int, 11/12/14/18 = unsigned/bool, 22/24/28 = float (f16/f32/f64).
pub fn unpack_column(
    src: &[u8],
    count: usize,
    src_stride: usize,
    kind: i32,
    dst: &mut [u8],
    dst_stride: usize,
    format: NumberFormat,
) -> bool {
    let elem = (kind % 10) as usize;
    if elem == 0 || src_stride == 0 || dst_stride == 0 {
        return false;
    }
    let out_bytes = match format {
        NumberFormat::Float => 4,
        NumberFormat::Int32 => 4,
        NumberFormat::Int64 => 8,
    };
    for i in 0..count {
        let so = i * src_stride * elem;
        let doff = i * dst_stride * out_bytes;
        if so + elem > src.len() || doff + out_bytes > dst.len() {
            return false;
        }
        let s = &src[so..so + elem];
        let d = &mut dst[doff..doff + out_bytes];
        let val_f64: f64 = match kind {
            1 => s[0] as i8 as f64,
            2 => i16::from_le_bytes([s[0], s[1]]) as f64,
            4 => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64,
            8 => i64::from_le_bytes(s.try_into().unwrap()) as f64,
            11 => s[0] as f64,
            12 => u16::from_le_bytes([s[0], s[1]]) as f64,
            14 => u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64,
            18 => u64::from_le_bytes(s.try_into().unwrap()) as f64,
            22 => f16::from_le_bytes([s[0], s[1]]).to_f64(),
            24 => f32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64,
            28 => f64::from_le_bytes(s.try_into().unwrap()),
            _ => return false,
        };
        match format {
            NumberFormat::Float => {
                let b = (val_f64 as f32).to_le_bytes();
                d.copy_from_slice(&b);
            }
            NumberFormat::Int32 => {
                let v = match kind {
                    8 => i64::from_le_bytes(s.try_into().unwrap()) as i32,
                    18 => u64::from_le_bytes(s.try_into().unwrap()) as i32,
                    _ => val_f64 as i32,
                };
                d.copy_from_slice(&v.to_le_bytes());
            }
            NumberFormat::Int64 => {
                let v = match kind {
                    8 => i64::from_le_bytes(s.try_into().unwrap()),
                    18 => u64::from_le_bytes(s.try_into().unwrap()) as i64,
                    _ => val_f64 as i64,
                };
                d.copy_from_slice(&v.to_le_bytes());
            }
        }
    }
    true
}

/// Pure-Rust codec decompression for Zarr & Preview tiles with strict 256 MiB cap.
pub fn decompress_codec(codec: &str, src: &[u8], expected: Option<usize>) -> Result<Vec<u8>, GlassError> {
    let limit = expected.unwrap_or(CHUNK_LIMIT).min(CHUNK_LIMIT);
    match codec {
        "" | "none" => {
            if src.len() > limit {
                return Err(GlassError::new("Chunk exceeds size limit."));
            }
            Ok(src.to_vec())
        }
        "zlib" => {
            let mut dec = ZlibDecoder::new(src).take((limit + 1) as u64);
            let mut out = Vec::with_capacity(expected.unwrap_or(src.len().saturating_mul(2)).min(limit));
            dec.read_to_end(&mut out)
                .map_err(|e| GlassError::new(format!("zlib decode failed: {e}")))?;
            if out.len() > limit {
                return Err(GlassError::new("Decompressed chunk exceeds limit."));
            }
            Ok(out)
        }
        "gzip" => {
            let mut dec = GzDecoder::new(src).take((limit + 1) as u64);
            let mut out = Vec::with_capacity(expected.unwrap_or(src.len().saturating_mul(2)).min(limit));
            dec.read_to_end(&mut out)
                .map_err(|e| GlassError::new(format!("gzip decode failed: {e}")))?;
            if out.len() > limit {
                return Err(GlassError::new("Decompressed chunk exceeds limit."));
            }
            Ok(out)
        }
        "zstd" => {
            let mut dec = ruzstd::decoding::StreamingDecoder::new(src)
                .map_err(|e| GlassError::new(format!("zstd header invalid: {e}")))?
                .take((limit + 1) as u64);
            let mut out = Vec::new();
            dec.read_to_end(&mut out)
                .map_err(|e| GlassError::new(format!("zstd decode failed: {e}")))?;
            if out.len() > limit {
                return Err(GlassError::new("Decompressed chunk exceeds limit."));
            }
            Ok(out)
        }
        "blosc" => decompress_blosc(src, limit),
        other => Err(GlassError::new(format!("Unsupported compression codec: {other}"))),
    }
}

/// Pure-Rust Blosc1 decoder (supports BloscLZ, LZ4/LZ4HC, zlib, zstd + byte/bit shuffle).
pub fn decompress_blosc(src: &[u8], limit: usize) -> Result<Vec<u8>, GlassError> {
    if src.len() < 16 {
        return Err(GlassError::new("Blosc header too short."));
    }
    let flags = src[2];
    let typesize = src[3] as usize;
    let nbytes = u32::from_le_bytes([src[4], src[5], src[6], src[7]]) as usize;
    let blocksize = u32::from_le_bytes([src[8], src[9], src[10], src[11]]) as usize;
    let cbytes = u32::from_le_bytes([src[12], src[13], src[14], src[15]]) as usize;

    if nbytes > limit || cbytes > src.len() || cbytes < 16 {
        return Err(GlassError::new("Blosc chunk dimensions exceed limits."));
    }
    if nbytes == 0 {
        return Ok(Vec::new());
    }
    let byte_shuffle = (flags & 0x01) != 0;
    let memcpyed = (flags & 0x02) != 0;
    let bit_shuffle = (flags & 0x04) != 0;
    let comp_id = flags >> 5;

    if memcpyed {
        if 16 + nbytes > src.len() {
            return Err(GlassError::new("Truncated Blosc memcpy payload."));
        }
        return Ok(src[16..16 + nbytes].to_vec());
    }
    if blocksize == 0 || typesize == 0 {
        return Err(GlassError::new("Invalid Blosc block/type size."));
    }
    let nblocks = nbytes.div_ceil(blocksize);
    let bstarts_end = 16usize.checked_add(nblocks * 4).ok_or_else(|| GlassError::new("Blosc overflow."))?;
    if bstarts_end > cbytes {
        return Err(GlassError::new("Truncated Blosc block table."));
    }

    let mut out = vec![0u8; nbytes];
    for i in 0..nblocks {
        let start = u32::from_le_bytes(src[16 + i * 4..20 + i * 4].try_into().unwrap()) as usize;
        if start + 4 > cbytes {
            return Err(GlassError::new("Invalid Blosc block offset."));
        }
        let blen = nbytes.min((i + 1) * blocksize) - i * blocksize;
        let raw_csize = i32::from_le_bytes(src[start..start + 4].try_into().unwrap());
        let dst_slice = &mut out[i * blocksize..i * blocksize + blen];
        let mut tmp = vec![0u8; blen];
        if raw_csize < 0 {
            // Uncompressed block
            let csize = (-raw_csize) as usize;
            if csize != blen || start + 4 + csize > cbytes {
                return Err(GlassError::new("Invalid uncompressed Blosc block."));
            }
            tmp.copy_from_slice(&src[start + 4..start + 4 + blen]);
        } else {
            let csize = raw_csize as usize;
            if start + 4 + csize > cbytes {
                return Err(GlassError::new("Truncated Blosc block payload."));
            }
            let payload = &src[start + 4..start + 4 + csize];
            match comp_id {
                0 => blosclz_decompress(payload, &mut tmp)?,
                1 => {
                    lz4_flex::block::decompress_into(payload, &mut tmp)
                        .map_err(|e| GlassError::new(format!("Blosc LZ4 failed: {e}")))?;
                }
                3 => {
                    let mut dec = ZlibDecoder::new(payload);
                    dec.read_exact(&mut tmp)
                        .map_err(|e| GlassError::new(format!("Blosc zlib failed: {e}")))?;
                }
                5 => {
                    let mut dec = ruzstd::decoding::StreamingDecoder::new(payload)
                        .map_err(|e| GlassError::new(format!("Blosc zstd failed: {e}")))?;
                    dec.read_exact(&mut tmp)
                        .map_err(|e| GlassError::new(format!("Blosc zstd decode failed: {e}")))?;
                }
                other => return Err(GlassError::new(format!("Unsupported Blosc compressor id {other}."))),
            }
        }
        if byte_shuffle && typesize > 1 {
            unshuffle_bytes(&tmp, dst_slice, typesize);
        } else if bit_shuffle && typesize > 1 {
            unshuffle_bits(&tmp, dst_slice, typesize);
        } else {
            dst_slice.copy_from_slice(&tmp);
        }
    }
    Ok(out)
}

fn unshuffle_bytes(src: &[u8], dst: &mut [u8], typesize: usize) {
    let n = src.len();
    let nelem = n / typesize;
    let rem = n % typesize;
    for j in 0..typesize {
        let base = j * nelem;
        for i in 0..nelem {
            dst[i * typesize + j] = src[base + i];
        }
    }
    if rem > 0 {
        dst[n - rem..].copy_from_slice(&src[n - rem..]);
    }
}

fn unshuffle_bits(src: &[u8], dst: &mut [u8], typesize: usize) {
    let n = src.len();
    let elem_bits = typesize * 8;
    let nelem_aligned = (n / (typesize * 8)) * 8;
    dst.fill(0);
    for elem_block in (0..nelem_aligned).step_by(8) {
        let block_byte_off = elem_block * typesize;
        for bit_idx in 0..elem_bits {
            let b = src[block_byte_off + bit_idx];
            let byte_in_elem = bit_idx / 8;
            let bit_in_byte = bit_idx % 8;
            for k in 0..8 {
                let bit = (b >> k) & 1;
                dst[(elem_block + k) * typesize + byte_in_elem] |= bit << bit_in_byte;
            }
        }
    }
    let tail = nelem_aligned * typesize;
    if tail < n {
        dst[tail..].copy_from_slice(&src[tail..]);
    }
}

fn blosclz_decompress(src: &[u8], dst: &mut [u8]) -> Result<(), GlassError> {
    let mut ip = 0usize;
    let mut op = 0usize;
    while ip < src.len() {
        let ctrl = src[ip];
        ip += 1;
        if ctrl < 32 {
            let len = ctrl as usize + 1;
            if ip + len > src.len() || op + len > dst.len() {
                return Err(GlassError::new("BloscLZ literal overflow."));
            }
            dst[op..op + len].copy_from_slice(&src[ip..ip + len]);
            ip += len;
            op += len;
        } else {
            let mut len = (ctrl >> 5) as usize;
            let mut ofs = ((ctrl & 31) as usize) << 8;
            if len == 7 {
                if ip >= src.len() {
                    return Err(GlassError::new("BloscLZ truncated match len."));
                }
                len += src[ip] as usize;
                ip += 1;
            }
            if ip >= src.len() {
                return Err(GlassError::new("BloscLZ truncated match ofs."));
            }
            ofs += src[ip] as usize;
            ip += 1;
            // BloscLZ long offset extension (format version >= 2)
            if ofs == 0 && (ctrl & 31) == 31 && ip + 2 <= src.len() {
                let ext = u16::from_le_bytes([src[ip], src[ip + 1]]) as usize;
                ip += 2;
                ofs = ext + (31 << 8);
            }
            let match_len = len + 2;
            let ref_off = ofs + 1;
            if ref_off > op || op + match_len > dst.len() {
                return Err(GlassError::new("BloscLZ match out of bounds."));
            }
            for _ in 0..match_len {
                dst[op] = dst[op - ref_off];
                op += 1;
            }
        }
    }
    if op != dst.len() {
        return Err(GlassError::new("BloscLZ output size mismatch."));
    }
    Ok(())
}

/// Fast ranked feature search (prefix match > word/contains > accession match).
pub struct FeatureLookup {
    names: Vec<String>,
    accessions: Vec<String>,
}

impl FeatureLookup {
    pub fn new(items: &[(String, String)]) -> Self {
        let mut names = Vec::with_capacity(items.len());
        let mut accessions = Vec::with_capacity(items.len());
        for (label, acc) in items {
            names.push(label.to_ascii_uppercase());
            accessions.push(if acc != label {
                acc.to_ascii_uppercase()
            } else {
                String::new()
            });
        }
        Self { names, accessions }
    }

    pub fn matches(&self, query: &str) -> Vec<usize> {
        let q = query.trim().to_ascii_uppercase();
        if q.is_empty() {
            return (0..self.names.len()).collect();
        }
        let mut scored: Vec<(u8, usize)> = self
            .names
            .par_iter()
            .zip(self.accessions.par_iter())
            .enumerate()
            .filter_map(|(i, (name, acc))| {
                if name == &q || acc == &q {
                    Some((0, i))
                } else if name.starts_with(&q) {
                    Some((1, i))
                } else if acc.starts_with(&q) {
                    Some((2, i))
                } else if name.contains(&q) {
                    Some((3, i))
                } else if !acc.is_empty() && acc.contains(&q) {
                    Some((4, i))
                } else {
                    None
                }
            })
            .collect();
        scored.sort_unstable();
        scored.into_iter().map(|(_, i)| i).collect()
    }
}
