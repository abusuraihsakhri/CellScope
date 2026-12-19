use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::column_cache::{ColumnIndex, IndexPlan};
use crate::h5_store::H5Store;
use crate::kernels::{
    Bounds, FeatureLookup, bounds_2d, gather_column, gather_rows, range_f32, scatter_column,
    stats_categorical, sum_by_class,
};
use crate::storage::{GlassError, Storage, open_storage};
use crate::theme::{Rgba, Palette, display_field, display_map, format_sig};

pub const HEART_H5AD_BYTES: &[u8] = include_bytes!("../Resources/Heart.h5ad");
pub const BUILTIN_HEART_TAG: &str = "builtin://Heart.h5ad";

#[derive(Clone, Debug)]
pub struct Depth {
    pub axis: usize,
    pub values: Arc<Vec<f32>>,
    pub origin: [f32; 3],
    pub extent: f32,
}

#[derive(Clone, Debug)]
pub struct PlotAxis {
    #[allow(dead_code)]
    pub source: AxisSource,
    pub title: String,
    pub raw: Arc<Vec<f32>>,
    #[allow(dead_code)]
    pub low: f32,
    #[allow(dead_code)]
    pub high: f32,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum AxisSource {
    Row,
    Field(String),
    Gene(usize),
    Coordinate(String, usize),
}

impl AxisSource {
    pub fn title(&self, features: &[Feature], layer: &str) -> String {
        match self {
            AxisSource::Row => "Row number".to_string(),
            AxisSource::Field(k) => display_field(k),
            AxisSource::Gene(i) => {
                let name = features.get(*i).map(|f| f.label()).unwrap_or_else(|| format!("Column {}", i + 1));
                format!("{name} · {}", layer.replace("layers/", ""))
            }
            AxisSource::Coordinate(k, i) => format!("{} {}", display_map(k), i + 1),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ScatterPair {
    pub x: PlotAxis,
    pub y: PlotAxis,
    #[allow(dead_code)]
    pub layer: String,
}

#[derive(Clone, Debug)]
pub struct Embedding {
    pub id: u64,
    pub key: String,
    pub axes: (usize, usize),
    pub xy: Arc<Vec<f32>>,
    pub bounds: Bounds,
    pub depth: Option<Depth>,
    pub scatter: Option<ScatterPair>,
}

impl Embedding {
    pub fn cells(&self) -> usize {
        self.xy.len() / 2
    }
    pub fn label(&self) -> String {
        if self.scatter.is_some() {
            "Scatter".to_string()
        } else if self.depth.is_some() {
            format!("{} 3D", display_map(&self.key))
        } else {
            display_map(&self.key)
        }
    }
    pub fn width(&self) -> f32 {
        self.depth.as_ref().map(|d| d.extent).unwrap_or_else(|| self.bounds.width())
    }
    pub fn height(&self) -> f32 {
        self.depth.as_ref().map(|d| d.extent).unwrap_or_else(|| self.bounds.height())
    }
    pub fn center(&self) -> [f32; 2] {
        if self.depth.is_some() {
            [0.0, 0.0]
        } else {
            self.bounds.center()
        }
    }
}

#[derive(Clone, Debug)]
pub struct Category {
    pub id: usize,
    pub name: String,
    pub count: usize,
    pub center: [f32; 2],
    pub z: f32,
}

#[derive(Clone, Debug)]
pub struct Coloring {
    pub id: u64,
    pub field: String,
    pub values: Arc<Vec<f32>>,
    pub groups: Vec<Category>,
    pub largest: Vec<Category>,
    pub low: f32,
    pub high: f32,
    pub gene: Option<usize>,
}

impl Coloring {
    pub fn is_categorical(&self) -> bool {
        !self.groups.is_empty()
    }
    pub fn title(&self) -> String {
        if self.gene.is_some() {
            self.field.clone()
        } else {
            display_field(&self.field)
        }
    }
    pub fn description(&self, i: usize) -> String {
        let x = self.values.get(i).copied().unwrap_or(f32::NAN);
        if !x.is_finite() {
            return "Missing".to_string();
        }
        if self.is_categorical() {
            self.groups
                .get(x as usize)
                .map(|g| g.name.clone())
                .unwrap_or_else(|| "Unassigned".to_string())
        } else {
            format_sig(x as f64, 5)
        }
    }
    pub fn continuous(id: u64, name: String, values: Vec<f32>, gene: Option<usize>) -> Self {
        let (low, high) = range_f32(&values);
        Self {
            id,
            field: name,
            values: Arc::new(values),
            groups: Vec::new(),
            largest: Vec::new(),
            low,
            high,
            gene,
        }
    }
    pub fn categorical(id: u64, name: String, values: Vec<f32>, mut labels: Vec<String>, map: &Embedding) -> Self {
        let stats = stats_categorical(
            &values,
            &map.xy,
            map.depth.as_ref().map(|d| d.values.as_slice()),
            labels.len(),
        );
        if stats.counts[labels.len()] > 0 {
            labels.push("Unassigned".to_string());
        }
        let groups: Vec<Category> = labels
            .into_iter()
            .enumerate()
            .map(|(i, nm)| {
                let n = stats.valid[i].max(1) as f64;
                Category {
                    id: i,
                    name: nm,
                    count: stats.counts[i].max(0) as usize,
                    center: [(stats.sum_x[i] / n) as f32, (stats.sum_y[i] / n) as f32],
                    z: (stats.sum_z[i] / n) as f32,
                }
            })
            .collect();
        let mut largest: Vec<Category> = groups.iter().filter(|g| g.count > 0).cloned().collect();
        largest.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.id.cmp(&b.id)));
        let high = groups.len().saturating_sub(1) as f32;
        Self {
            id,
            field: name,
            values: Arc::new(values),
            groups,
            largest,
            low: 0.0,
            high,
            gene: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Feature {
    pub id: usize,
    pub name: String,
    pub accession: String,
}

impl Feature {
    pub fn label(&self) -> String {
        if self.name.is_empty() {
            self.accession.clone()
        } else {
            self.name.clone()
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MapSpec {
    pub key: String,
    pub dimensions: usize,
}

#[derive(Clone, Debug, Default)]
#[allow(dead_code)]
pub struct LinkedFields {
    pub root: String,
    pub maps: Vec<MapSpec>,
    pub fields: Vec<String>,
    pub cells: Vec<String>,
    pub genes: Vec<String>,
}

impl LinkedFields {
    fn discover(store: &dyn Storage, root: &str, cells: usize, genes: usize) -> Self {
        let mut maps = Vec::new();
        let mut fields = Vec::new();
        let mut cell_pairs = Vec::new();
        let mut gene_pairs = Vec::new();

        if genes > 0 {
            let varm = format!("{root}varm");
            if let Ok(keys) = store.keys(&varm) {
                for key in keys {
                    if let Ok(s) = store.shape(&format!("{varm}/{key}"))
                        && s.rank == 2
                        && s.rows == genes
                        && s.columns >= 2
                        && !s.text
                    {
                        maps.push(MapSpec { key, dimensions: s.columns });
                    }
                }
            }
            let var = format!("{root}var");
            let idx = store.index_name(&var);
            if let Ok(keys) = store.keys(&var) {
                for key in keys {
                    if Some(key.as_str()) != idx.as_deref() && !key.starts_with("__") {
                        fields.push(key);
                    }
                }
            }
        }
        if let Ok(keys) = store.keys("obsp") {
            for key in keys {
                let path = format!("obsp/{key}");
                if let Ok(s) = store.shape(&path)
                    && (s.rows == cells && (s.columns == cells || s.is_group()))
                {
                    cell_pairs.push(path);
                }
            }
        }
        if genes > 0
            && let Ok(keys) = store.keys(&format!("{root}varp"))
        {
            for key in keys {
                let path = format!("{root}varp/{key}");
                if let Ok(s) = store.shape(&path)
                    && (s.rows == genes && (s.columns == genes || s.is_group()))
                {
                    gene_pairs.push(path);
                }
            }
        }
        Self {
            root: root.to_string(),
            maps,
            fields,
            cells: cell_pairs,
            genes: gene_pairs,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Manifest {
    pub source_label: String,
    pub path: Option<PathBuf>,
    pub is_builtin: bool,
    pub is_map_preview: bool,
    pub maps: Vec<MapSpec>,
    pub fields: Vec<String>,
    pub count: usize,
    pub feature_count: usize,
    pub matrix: String,
    pub index: Option<String>,
    pub layer_keys: Vec<String>,
    pub links: LinkedFields,
    pub index_plans: HashMap<String, IndexPlan>,
}

impl Manifest {
    pub fn title(&self) -> String {
        if self.is_builtin {
            return "Adult human heart".to_string();
        }
        if let Some(ref p) = self.path {
            if let Some(entry) = crate::library::Catalog::record_for_path(p) {
                return entry.full_title();
            }
            return p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Dataset")
                .to_string();
        }
        self.source_label.clone()
    }
    pub fn preferred_field(&self) -> &str {
        self.fields.first().map(|s| s.as_str()).unwrap_or("__all__")
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub zoom: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub offset: [f32; 2],
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            yaw: 0.0,
            pitch: 0.0,
            offset: [0.0, 0.0],
        }
    }
}

impl Camera {
    pub fn scale(&self, map: &Embedding, width: f32, height: f32) -> f32 {
        let factor = if map.scatter.is_some() { 0.81 } else { 0.89 };
        ((width / map.width()).min(height / map.height()) * factor * self.zoom).max(1e-32)
    }

    pub fn world(&self, px: f32, py: f32, map: &Embedding, width: f32, height: f32) -> [f32; 2] {
        let s = self.scale(map, width, height);
        let c = map.center();
        [
            c[0] + self.offset[0] + (px - width * 0.5) / s,
            c[1] + self.offset[1] + (height * 0.5 - py) / s,
        ]
    }

    pub fn screen(&self, p: [f32; 2], map: &Embedding, width: f32, height: f32) -> [f32; 2] {
        let s = self.scale(map, width, height);
        let c = map.center();
        [
            width * 0.5 + (p[0] - c[0] - self.offset[0]) * s,
            height * 0.5 - (p[1] - c[1] - self.offset[1]) * s,
        ]
    }

    pub fn magnify(&mut self, delta: f32, px: f32, py: f32, map: &Embedding, width: f32, height: f32) {
        let before = self.world(px, py, map, width, height);
        self.zoom = (self.zoom * delta).clamp(0.25, 2000.0);
        let after = self.world(px, py, map, width, height);
        self.offset[0] += before[0] - after[0];
        self.offset[1] += before[1] - after[1];
    }

    pub fn project_point(&self, xy: [f32; 2], z: f32, map: &Embedding) -> [f32; 2] {
        if let Some(ref d) = map.depth {
            Rotation::new(self, d).point(xy, z)
        } else {
            xy
        }
    }

    pub fn projected_xy(&self, map: &Embedding) -> Arc<Vec<f32>> {
        if let Some(ref d) = map.depth {
            let r = Rotation::new(self, d);
            Arc::new(crate::kernels::project_3d(
                &map.xy,
                &d.values,
                [r.origin[0], r.origin[1], r.origin[2]],
                [r.right[0], r.right[1], r.right[2]],
                [r.up[0], r.up[1], r.up[2]],
            ))
        } else {
            Arc::clone(&map.xy)
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Rotation {
    pub origin: [f32; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
    pub front: [f32; 4],
}

impl Rotation {
    pub fn new(view: &Camera, d: &Depth) -> Self {
        let (c, s) = (view.yaw.cos(), view.yaw.sin());
        let (a, b) = (view.pitch.cos(), view.pitch.sin());
        Self {
            origin: [d.origin[0], d.origin[1], d.origin[2], 1.0 / d.extent],
            right: [c, 0.0, s, 0.0],
            up: [b * s, a, -b * c, 0.0],
            front: [-a * s, b, a * c, 0.0],
        }
    }

    pub fn point(&self, xy: [f32; 2], z: f32) -> [f32; 2] {
        let dx = xy[0] - self.origin[0];
        let dy = xy[1] - self.origin[1];
        let dz = z - self.origin[2];
        [
            dx * self.right[0] + dy * self.right[1] + dz * self.right[2],
            dx * self.up[0] + dy * self.up[1] + dz * self.up[2],
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlotStyle {
    pub size: f32,
    pub alpha: f32,
    pub light: bool,
    pub labels: bool,
    pub scheme: i32,
    pub logarithmic: bool,
    pub individual_sprites: bool,
    pub hide_others: bool,
}

impl Default for PlotStyle {
    fn default() -> Self {
        Self {
            size: 1.0,
            alpha: 0.8,
            light: false,
            labels: false,
            scheme: 0,
            logarithmic: false,
            individual_sprites: false,
            hide_others: false,
        }
    }
}

impl PlotStyle {
    pub fn background(&self) -> Rgba {
        if self.light { Palette::LIGHT } else { Palette::DARK }
    }
    pub fn diameter(&self, count: usize, zoom: f32) -> f32 {
        let fitted = (860.0 / (count.max(1) as f32).sqrt()).clamp(1.4, 8.0);
        (fitted * self.size * zoom.powf(0.32)).clamp(0.8, 56.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionMode {
    Replace = 0,
    Add = 1,
    Intersect = 2,
    Subtract = 3,
}

#[allow(dead_code)]
impl SelectionMode {
    pub fn title(self) -> &'static str {
        match self {
            Self::Replace => "Replace selection",
            Self::Add => "Add to selection",
            Self::Intersect => "Keep matches in selection",
            Self::Subtract => "Remove from selection",
        }
    }
}

#[derive(Clone, Debug)]
pub struct HeatRow {
    pub feature: Feature,
    pub means: Vec<f64>,
    pub fractions: Vec<f64>,
    pub counts: Vec<i32>,
    pub span: f64,
}

pub struct LoadedDataset {
    pub manifest: Manifest,
    pub map: Embedding,
    pub color: Coloring,
    pub features: Vec<Feature>,
    pub lookup: FeatureLookup,
}

const WORK_LIMIT: usize = 384 * 1024 * 1024;
const MAX_GROUPS: usize = 8192;

pub struct Reader {
    pub store: Box<dyn Storage>,
    pub info: Manifest,
    next_id: u64,
    cached_features: Option<Vec<Feature>>,
    pointers: HashMap<String, Arc<Vec<i64>>>,
    recent: Vec<(String, Coloring)>,
    cached_bytes: usize,
    indices: HashMap<String, ColumnIndex>,
}

impl Reader {
    pub fn open_builtin() -> Result<Self, GlassError> {
        let store = Box::new(H5Store::from_static(HEART_H5AD_BYTES)?);
        Self::from_store(store, BUILTIN_HEART_TAG.to_string(), None, true)
    }

    pub fn open_path(path: &Path) -> Result<Self, GlassError> {
        let store = open_storage(path)?;
        Self::from_store(store, path.display().to_string(), Some(path.to_path_buf()), false)
    }

    fn from_store(
        store: Box<dyn Storage>,
        label: String,
        path: Option<PathBuf>,
        is_builtin: bool,
    ) -> Result<Self, GlassError> {
        let priority = ["X_umap", "umap", "X_tsne", "X_pca", "spatial"];
        let mut options = Vec::new();
        for key in store.keys("obsm").unwrap_or_default() {
            if let Ok(s) = store.shape(&format!("obsm/{key}"))
                && s.rank == 2
                && s.rows > 0
                && s.columns > 1
                && s.columns <= 1_000_000
                && !s.text
            {
                options.push((key, s));
            }
        }
        options.sort_by(|a, b| {
            let order = |k: &str| {
                priority
                    .iter()
                    .position(|&p| p == k)
                    .unwrap_or_else(|| if k.to_ascii_lowercase().contains("umap") { 5 } else { 6 })
            };
            (order(&a.0), &a.0).cmp(&(order(&b.0), &b.0))
        });

        let x = store.shape("X").unwrap_or_default();
        let obs_index = store.index_name("obs");
        let mut n = options.first().map(|o| o.1.rows).unwrap_or(x.rows);
        if n == 0
            && let Some(ref k) = obs_index
        {
            n = store.shape(&format!("obs/{k}")).map(|s| s.rows).unwrap_or(0);
        }
        if n == 0 {
            n = store.shape("raw/X").map(|s| s.rows).unwrap_or(0);
        }
        if n == 0 {
            return Err(GlassError::new("This dataset contains no cells."));
        }
        if n > 120_000_000 {
            return Err(GlassError::new("This map exceeds the 120-million-point display limit."));
        }

        let maps: Vec<MapSpec> = options
            .into_iter()
            .filter(|o| o.1.rows == n)
            .map(|(key, s)| MapSpec { key, dimensions: s.columns })
            .collect();

        let important = [
            "cell_type",
            "celltype",
            "cell_types",
            "cell_type_label",
            "bulk_labels",
            "annotation",
            "cell_states",
            "leiden",
            "louvain",
            "cluster",
            "clusters",
            "tissue",
            "region",
            "organ",
            "assay",
            "sample",
        ];
        let mut fields: Vec<String> = store
            .keys("obs")
            .unwrap_or_default()
            .into_iter()
            .filter(|k| {
                Some(k.as_str()) != obs_index.as_deref()
                    && !k.starts_with("__")
                    && !k.ends_with("_ontology_term_id")
                    && k != "observation_joinid"
            })
            .collect();
        fields.sort_by(|a, b| {
            let oa = important.iter().position(|&p| p == a).unwrap_or(100);
            let ob = important.iter().position(|&p| p == b).unwrap_or(100);
            (oa, a).cmp(&(ob, b))
        });

        let root = if x.rows == n && x.columns > 0 { "" } else { "raw/" };
        let matrix = if root.is_empty() { x } else { store.shape("raw/X").unwrap_or_default() };
        let m = if matrix.rows == n && matrix.columns > 0 && matrix.columns <= 2_000_000 {
            matrix.columns
        } else {
            0
        };
        let mut layer_keys = Vec::new();
        if m > 0 {
            layer_keys.push(format!("{root}X"));
            if root.is_empty() {
                for key in store.keys("layers").unwrap_or_default() {
                    if let Ok(s) = store.shape(&format!("layers/{key}"))
                        && s.rows == n
                        && s.columns == m
                    {
                        layer_keys.push(format!("layers/{key}"));
                    }
                }
            }
        }
        let links = LinkedFields::discover(store.as_ref(), root, n, m);
        let mut index_plans = HashMap::new();
        if let Some(ref p) = path
            && p.is_file()
        {
            for layer in &layer_keys {
                if let Some(plan) = IndexPlan::detect(store.as_ref(), p, layer, n, m) {
                    index_plans.insert(layer.clone(), plan);
                }
            }
        }
        let is_map_preview = store.attribute("map_only", "").as_deref() == Some("true");

        let info = Manifest {
            source_label: label,
            path,
            is_builtin,
            is_map_preview,
            maps,
            fields,
            count: n,
            feature_count: m,
            matrix: format!("{root}X"),
            index: obs_index,
            layer_keys,
            links,
            index_plans,
        };

        Ok(Self {
            store,
            info,
            next_id: 1,
            cached_features: None,
            pointers: HashMap::new(),
            recent: Vec::new(),
            cached_bytes: 0,
            indices: HashMap::new(),
        })
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Fast initial load skipping `var` gene names so the first GPU frame renders immediately.
    pub fn initial_fast(&mut self) -> Result<LoadedDataset, GlassError> {
        let map = if let Some(first_map) = self.info.maps.first().cloned() {
            self.embedding(&first_map.key, (0, 1), false, None)?
        } else {
            self.first_scatter()?
        };
        let mut color = None;
        let candidates: Vec<String> = self.info.fields.iter().take(5).cloned().collect();
        for f in candidates {
            if let Ok(c) = self.annotation(&f, &map, false)
                && c.groups.len() > 1
            {
                color = Some(c);
                break;
            }
        }
        let color = match color {
            Some(c) => c,
            None => {
                let pref = self.info.preferred_field().to_string();
                self.annotation(&pref, &map, false)
                    .or_else(|_| self.annotation("__all__", &map, false))?
            }
        };
        Ok(LoadedDataset {
            manifest: self.info.clone(),
            map,
            color,
            features: Vec::new(),
            lookup: FeatureLookup::new(&[]),
        })
    }

    pub fn initial(&mut self) -> Result<LoadedDataset, GlassError> {
        let mut loaded = self.initial_fast()?;
        let features = self.features().unwrap_or_default();
        let pairs: Vec<(String, String)> = features.iter().map(|f| (f.label(), f.accession.clone())).collect();
        loaded.lookup = FeatureLookup::new(&pairs);
        loaded.features = features;
        Ok(loaded)
    }

    pub fn embedding(
        &mut self,
        key: &str,
        axes: (usize, usize),
        genes: bool,
        z: Option<usize>,
    ) -> Result<Embedding, GlassError> {
        let specs = if genes { &self.info.links.maps } else { &self.info.maps };
        let prefix = if genes {
            format!("{}varm/", self.info.links.root)
        } else {
            "obsm/".to_string()
        };
        let count = if genes { self.info.feature_count } else { self.info.count };
        let spec = specs
            .iter()
            .find(|s| s.key == key)
            .ok_or_else(|| GlassError::new("Embedding not found."))?;
        if axes.0 == axes.1 || axes.0.max(axes.1) >= spec.dimensions {
            return Err(GlassError::new("Choose two distinct axes present in this map."));
        }
        let path = format!("{prefix}{key}");
        let xy = if axes.1 == axes.0 + 1 {
            self.store.read_f32(&path, 0, count, axes.0, 2)?
        } else {
            let xs = self.store.read_f32(&path, 0, count, axes.0, 1)?;
            let ys = self.store.read_f32(&path, 0, count, axes.1, 1)?;
            let mut out = vec![0.0f32; count * 2];
            for i in 0..count {
                out[i * 2] = xs[i];
                out[i * 2 + 1] = ys[i];
            }
            out
        };
        let bounds = bounds_2d(&xy);
        if !bounds.x0.is_finite() {
            return Err(GlassError::new("This embedding has no points with finite coordinates."));
        }
        let mut depth = None;
        if let Some(za) = z {
            if za >= spec.dimensions || za == axes.0 || za == axes.1 {
                return Err(GlassError::new("Choose a distinct third axis."));
            }
            let zv = self.store.read_f32(&path, 0, count, za, 1)?;
            let (lo, hi) = range_f32(&zv);
            let extent = bounds.width().max(bounds.height()).max(hi - lo);
            let c = bounds.center();
            depth = Some(Depth {
                axis: za,
                values: Arc::new(zv),
                origin: [c[0], c[1], (lo + hi) * 0.5],
                extent,
            });
        }
        Ok(Embedding {
            id: self.alloc_id(),
            key: key.to_string(),
            axes,
            xy: Arc::new(xy),
            bounds,
            depth,
            scatter: None,
        })
    }

    pub fn numeric_fields(&self) -> Vec<String> {
        let mut out = Vec::new();
        for field in &self.info.fields {
            let key = format!("obs/{field}");
            let Ok(mut s) = self.store.shape(&key) else { continue };
            if s.is_group() {
                s = match self.store.shape(&format!("{key}/values")) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
            }
            if s.is_vector() && s.rows == self.info.count && !s.text {
                let has_cats = self
                    .store
                    .shape(&format!("obs/__categories/{field}"))
                    .map(|c| c.is_vector())
                    .unwrap_or(false);
                if !has_cats {
                    out.push(field.clone());
                }
            }
        }
        out
    }

    pub fn first_scatter(&mut self) -> Result<Embedding, GlassError> {
        let fields = self.numeric_fields();
        let mut axes: Vec<AxisSource> = fields.into_iter().take(2).map(AxisSource::Field).collect();
        for i in 0..self.info.feature_count.min(2) {
            if axes.len() < 2 {
                axes.push(AxisSource::Gene(i));
            }
        }
        if axes.len() == 1 {
            axes.insert(0, AxisSource::Row);
        }
        if axes.len() < 2 {
            return Err(GlassError::new(
                "No displayable axes found. Choose a file with saved coordinates, numeric annotations or gene measurements.",
            ));
        }
        let layer = self.info.matrix.clone();
        self.scatter(axes[0].clone(), axes[1].clone(), &layer)
    }

    pub fn scatter(&mut self, x_src: AxisSource, y_src: AxisSource, layer: &str) -> Result<Embedding, GlassError> {
        if x_src == y_src {
            return Err(GlassError::new("Pick two different axes."));
        }
        let n = self.info.count;
        let gene_ids: Vec<usize> = [&x_src, &y_src]
            .into_iter()
            .filter_map(|s| if let AxisSource::Gene(i) = s { Some(*i) } else { None })
            .collect();
        let genes = if gene_ids.is_empty() {
            Vec::new()
        } else {
            self.expression(&gene_ids, layer, &AtomicBool::new(false), &|_| {})?
        };
        let features = if gene_ids.is_empty() {
            Vec::new()
        } else {
            self.features().unwrap_or_default()
        };
        let mut xy = vec![0.0f32; n * 2];

        let mut build_axis = |src: &AxisSource, lane: usize| -> Result<PlotAxis, GlassError> {
            let raw = match src {
                AxisSource::Row => (1..=n).map(|i| i as f32).collect(),
                AxisSource::Gene(i) => genes
                    .iter()
                    .find(|c| c.gene == Some(*i))
                    .ok_or_else(|| GlassError::new("This feature is unavailable."))?
                    .values
                    .to_vec(),
                AxisSource::Field(field) => {
                    let path = format!("obs/{field}");
                    let s = self.store.shape(&path)?;
                    if s.is_group() {
                        let mut v = self.store.read_f32(&format!("{path}/values"), 0, n, 0, 1)?;
                        if let Ok(mask) = self.store.read_f32(&format!("{path}/mask"), 0, n, 0, 1) {
                            for (dst, &m) in v.iter_mut().zip(mask.iter()) {
                                if m != 0.0 {
                                    *dst = f32::NAN;
                                }
                            }
                        }
                        v
                    } else {
                        self.store.read_f32(&path, 0, n, 0, 1)?
                    }
                }
                AxisSource::Coordinate(k, axis) => self.store.read_f32(&format!("obsm/{k}"), 0, n, *axis, 1)?,
            };
            let (low, high) = range_f32(&raw);
            let span = (high as f64) - (low as f64);
            let scale = if span > 0.0 { (2.0 / span) as f32 } else { 0.0 };
            let shift = if span > 0.0 {
                (-((low as f64) + (high as f64)) / span) as f32
            } else {
                0.0
            };
            for i in 0..n {
                xy[i * 2 + lane] = raw[i] * scale + shift;
            }
            Ok(PlotAxis {
                source: src.clone(),
                title: src.title(&features, layer),
                raw: Arc::new(raw),
                low,
                high,
            })
        };

        let x_axis = build_axis(&x_src, 0)?;
        let y_axis = build_axis(&y_src, 1)?;
        let bounds = bounds_2d(&xy);
        Ok(Embedding {
            id: self.alloc_id(),
            key: "scatter".to_string(),
            axes: (0, 1),
            xy: Arc::new(xy),
            bounds,
            depth: None,
            scatter: Some(ScatterPair {
                x: x_axis,
                y: y_axis,
                layer: layer.to_string(),
            }),
        })
    }

    pub fn annotation(&mut self, field: &str, map: &Embedding, genes: bool) -> Result<Coloring, GlassError> {
        let n = if genes { self.info.feature_count } else { self.info.count };
        if field == "__all__" {
            let id = self.alloc_id();
            return Ok(Coloring::categorical(
                id,
                field.to_string(),
                vec![0.0; n],
                vec!["All cells".to_string()],
                map,
            ));
        }
        let prefix = if genes {
            format!("{}var/", self.info.links.root)
        } else {
            "obs/".to_string()
        };
        let key = format!("{prefix}{field}");
        let s = self.store.shape(&key)?;
        if s.is_group() {
            if let Ok(cs) = self.store.shape(&format!("{key}/codes"))
                && cs.rows == n
            {
                let cat_shape = self.store.shape(&format!("{key}/categories"))?;
                if cat_shape.rows > MAX_GROUPS {
                    return Err(GlassError::new(format!("Field has more than {MAX_GROUPS} categories.")));
                }
                let names = self.store.vector_strings(&format!("{key}/categories"))?;
                let codes = self.store.read_f32(&format!("{key}/codes"), 0, n, 0, 1)?;
                let id = self.alloc_id();
                return Ok(Coloring::categorical(id, field.to_string(), codes, names, map));
            }
            let nested = self.store.shape(&format!("{key}/values"))?;
            if nested.rows == n && !nested.text {
                let mut v = self.store.read_f32(&format!("{key}/values"), 0, n, 0, 1)?;
                if let Ok(mask) = self.store.read_f32(&format!("{key}/mask"), 0, n, 0, 1) {
                    for (dst, &m) in v.iter_mut().zip(mask.iter()) {
                        if m != 0.0 {
                            *dst = f32::NAN;
                        }
                    }
                }
                let id = self.alloc_id();
                return Ok(Coloring::continuous(id, field.to_string(), v, None));
            }
            if nested.rows == n && nested.text {
                let mut lookup: HashMap<String, usize> = HashMap::new();
                let mut labels: Vec<String> = Vec::new();
                let mut v = vec![0.0f32; n];
                for lo in (0..n).step_by(32_768) {
                    let cnt = (n - lo).min(32_768);
                    let strings = self.store.labels(&key, lo, cnt)?;
                    for (i, label) in strings.into_iter().enumerate() {
                        if let Some(&idx) = lookup.get(&label) {
                            v[lo + i] = idx as f32;
                        } else {
                            if labels.len() >= MAX_GROUPS {
                                return Err(GlassError::new(format!("Field has more than {MAX_GROUPS} categories.")));
                            }
                            let idx = labels.len();
                            lookup.insert(label.clone(), idx);
                            labels.push(label);
                            v[lo + i] = idx as f32;
                        }
                    }
                }
                let id = self.alloc_id();
                return Ok(Coloring::categorical(id, field.to_string(), v, labels, map));
            }
        }
        if !s.is_vector() || s.rows != n {
            return Err(GlassError::new("This annotation is not a single value per cell."));
        }
        if s.text {
            let mut lookup: HashMap<String, usize> = HashMap::new();
            let mut labels: Vec<String> = Vec::new();
            let mut v = vec![0.0f32; n];
            for lo in (0..n).step_by(32_768) {
                let cnt = (n - lo).min(32_768);
                let strings = self.store.labels(&key, lo, cnt)?;
                for (i, label) in strings.into_iter().enumerate() {
                    if let Some(&idx) = lookup.get(&label) {
                        v[lo + i] = idx as f32;
                    } else {
                        if labels.len() >= MAX_GROUPS {
                            return Err(GlassError::new(format!("Field has more than {MAX_GROUPS} categories.")));
                        }
                        let idx = labels.len();
                        lookup.insert(label.clone(), idx);
                        labels.push(label);
                        v[lo + i] = idx as f32;
                    }
                }
            }
            let id = self.alloc_id();
            return Ok(Coloring::categorical(id, field.to_string(), v, labels, map));
        }
        let v = self.store.read_f32(&key, 0, n, 0, 1)?;
        if let Ok(cs) = self.store.shape(&format!("{prefix}__categories/{field}"))
            && cs.is_vector()
        {
            let labels = self.store.vector_strings(&format!("{prefix}__categories/{field}"))?;
            if labels.len() <= MAX_GROUPS {
                let id = self.alloc_id();
                return Ok(Coloring::categorical(id, field.to_string(), v, labels, map));
            }
        }
        let id = self.alloc_id();
        Ok(Coloring::continuous(id, field.to_string(), v, None))
    }

    pub fn features(&mut self) -> Result<Vec<Feature>, GlassError> {
        if let Some(ref f) = self.cached_features {
            return Ok(f.clone());
        }
        let n = self.info.feature_count;
        if n == 0 {
            return Ok(Vec::new());
        }
        let key = if self.info.matrix == "raw/X" { "raw/var" } else { "var" };
        let names = self.store.keys(key).unwrap_or_default();
        let symbol = ["feature_name", "gene_symbols", "gene_symbol", "gene_name", "symbol", "gene", "Gene"]
            .into_iter()
            .find(|s| names.iter().any(|k| k == s));
        let ids = if let Some(idx_name) = self.store.index_name(key) {
            self.store.labels(&format!("{key}/{idx_name}"), 0, n).unwrap_or_default()
        } else {
            Vec::new()
        };
        let symbols = if let Some(sym) = symbol {
            self.store.labels(&format!("{key}/{sym}"), 0, n).unwrap_or_default()
        } else {
            Vec::new()
        };
        let list: Vec<Feature> = (0..n)
            .map(|i| {
                let acc = ids.get(i).cloned().unwrap_or_else(|| format!("Column {}", i + 1));
                let name = symbols.get(i).cloned().unwrap_or_else(|| acc.clone());
                Feature { id: i, name, accession: acc }
            })
            .collect();
        self.cached_features = Some(list.clone());
        Ok(list)
    }

    pub fn cell_name(&self, row: usize) -> String {
        if let Some(ref idx) = self.info.index
            && let Ok(mut v) = self.store.labels(&format!("obs/{idx}"), row, 1)
            && let Some(s) = v.pop()
        {
            return s;
        }
        format!("#{}", row + 1)
    }

    pub fn offsets(&mut self, path: &str, length: usize, limit: usize) -> Result<Arc<Vec<i64>>, GlassError> {
        if let Some(p) = self.pointers.get(path) {
            return Ok(Arc::clone(p));
        }
        let s = self.store.shape(&format!("{path}/indptr"))?;
        if s.rows != length + 1 {
            return Err(GlassError::new(format!("Invalid sparse index in {path}.")));
        }
        let p = self.store.read_i64(&format!("{path}/indptr"), 0, length + 1)?;
        if p.first().copied() != Some(0) || p.last().copied() != Some(limit as i64) {
            return Err(GlassError::new(format!("Incomplete sparse matrix in {path}.")));
        }
        let arc = Arc::new(p);
        if length <= 10_000_000 {
            if self.pointers.len() > 2 {
                self.pointers.clear();
            }
            self.pointers.insert(path.to_string(), Arc::clone(&arc));
        }
        Ok(arc)
    }

    pub fn expression(
        &mut self,
        genes: &[usize],
        layer: &str,
        cancel: &AtomicBool,
        progress: &dyn Fn(f64),
    ) -> Result<Vec<Coloring>, GlassError> {
        if genes.is_empty() {
            return Ok(Vec::new());
        }
        let n = self.info.count;
        let mut found: HashMap<usize, Coloring> = HashMap::new();
        let mut missing = Vec::new();
        for &g in genes {
            let key = format!("{layer}:{g}");
            if let Some(pos) = self.recent.iter().position(|(k, _)| k == &key) {
                let pair = self.recent.remove(pos);
                found.insert(g, pair.1.clone());
                self.recent.insert(0, pair);
            } else if !missing.contains(&g) {
                missing.push(g);
            }
        }
        missing.sort_unstable();

        if !missing.is_empty() {
            let features = self.features()?;
            // Try optional column cache first if present on disk.
            if !self.indices.contains_key(layer)
                && let Some(plan) = self.info.index_plans.get(layer)
                && plan.is_present()
                && let Ok(idx) = ColumnIndex::open(plan.clone())
            {
                self.indices.insert(layer.to_string(), idx);
            }
            let vectors = if let Some(idx) = self.indices.get(layer) {
                let mut out = Vec::with_capacity(missing.len());
                for (i, &g) in missing.iter().enumerate() {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(GlassError::new("Cancelled"));
                    }
                    out.push(idx.read_column(g)?);
                    progress((i + 1) as f64 / missing.len() as f64);
                }
                out
            } else {
                self.slices(&missing, layer, n, self.info.feature_count, false, cancel, progress)?
            };
            for (g, vals) in missing.into_iter().zip(vectors) {
                let label = features.get(g).map(|f| f.label()).unwrap_or_else(|| format!("Column {}", g + 1));
                let id = self.alloc_id();
                let c = Coloring::continuous(id, label, vals, Some(g));
                found.insert(g, c.clone());
                self.cache_coloring(format!("{layer}:{g}"), c);
            }
        }

        Ok(genes.iter().filter_map(|g| found.get(g).cloned()).collect())
    }

    #[allow(dead_code)]
    pub fn pair_row(
        &mut self,
        index: usize,
        layer: &str,
        cancel: &AtomicBool,
        progress: &dyn Fn(f64),
    ) -> Result<Coloring, GlassError> {
        let key = format!("row:{layer}:{index}");
        if let Some(pos) = self.recent.iter().position(|(k, _)| k == &key) {
            let pair = self.recent.remove(pos);
            let c = pair.1.clone();
            self.recent.insert(0, pair);
            return Ok(c);
        }
        let is_cell = self.info.links.cells.iter().any(|k| k == layer);
        let is_gene = self.info.links.genes.iter().any(|k| k == layer);
        let n = if is_cell { self.info.count } else { self.info.feature_count };
        let len = if is_gene { self.info.feature_count } else { self.info.count };
        let vals = self.slices(&[index], layer, n, len, true, cancel, progress)?.pop().unwrap();
        let short = layer.rsplit('/').next().unwrap_or(layer);
        let title = format!("{short} · {} {}", if is_gene { "gene" } else { "cell" }, index + 1);
        let id = self.alloc_id();
        let c = Coloring::continuous(id, title, vals, None);
        self.cache_coloring(key, c.clone());
        Ok(c)
    }

    pub fn slices(
        &mut self,
        ids: &[usize],
        layer: &str,
        n: usize,
        length: usize,
        rows: bool,
        cancel: &AtomicBool,
        progress: &dyn Fn(f64),
    ) -> Result<Vec<Vec<f32>>, GlassError> {
        if n == 0 || length == 0 || ids.iter().any(|&i| i >= length) {
            return Err(GlassError::new("Row or column is out of range."));
        }
        let mut outputs = vec![vec![0.0f32; n]; ids.len()];
        let shape = self.store.shape(layer)?;
        if shape.rank == 2 {
            for (i, &col) in ids.iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return Err(GlassError::new("Cancelled"));
                }
                outputs[i] = if rows {
                    self.store.read_f32(layer, col, 1, 0, n)?
                } else {
                    self.store.read_f32(layer, 0, n, col, 1)?
                };
                progress((i + 1) as f64 / ids.len() as f64);
            }
            return Ok(outputs);
        }

        let kind = self
            .store
            .attribute("encoding-type", layer)
            .or_else(|| self.store.attribute("h5sparse_format", layer))
            .unwrap_or_default();
        let nz = self.store.shape(&format!("{layer}/indices"))?.rows;
        let csc = kind == "csc_matrix" || kind == "csc";
        let csr = kind == "csr_matrix" || kind == "csr";
        if !csc && !csr {
            return Err(GlassError::new(format!("Unsupported matrix encoding in {layer}.")));
        }

        if (rows && csr) || (!rows && csc) {
            let small_slice = ids.len() == 1 && length > 65_536 && !self.pointers.contains_key(layer);
            let ptrs = if small_slice { None } else { Some(self.offsets(layer, length, nz)?) };
            for (i, &col) in ids.iter().enumerate() {
                let (first, limit) = if let Some(ref p) = ptrs {
                    (p[col] as usize, p[col + 1] as usize)
                } else {
                    let pair = self.store.read_i64(&format!("{layer}/indptr"), col, 2)?;
                    (pair[0] as usize, pair[1] as usize)
                };
                for pos in (first..limit).step_by(2_097_152) {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(GlassError::new("Cancelled"));
                    }
                    let count = (limit - pos).min(2_097_152);
                    let idx = self.store.read_i32(&format!("{layer}/indices"), pos, count)?;
                    let data = self.store.read_f32(&format!("{layer}/data"), pos, count, 0, 1)?;
                    if !scatter_column(&idx, &data, &mut outputs[i]) {
                        return Err(GlassError::new(format!("Invalid index in {layer}.")));
                    }
                }
                progress((i + 1) as f64 / ids.len() as f64);
            }
        } else {
            let p = self.offsets(layer, n, nz)?;
            let block = 8_388_608usize;
            let mut lookup = vec![-1i32; if ids.len() > 1 { length } else { 0 }];
            if ids.len() > 1 {
                for (k, &id) in ids.iter().enumerate() {
                    lookup[id] = k as i32;
                }
            }
            let mut lo = 0usize;
            while lo < n {
                if cancel.load(Ordering::Relaxed) {
                    return Err(GlassError::new("Cancelled"));
                }
                let start = p[lo] as usize;
                let mut hi = lo;
                while hi < n && (p[hi + 1] as usize) - start <= block {
                    hi += 1;
                }
                if hi == lo {
                    return Err(GlassError::new(format!("Oversized sparse row in {layer}.")));
                }
                let count = (p[hi] as usize) - start;
                if count > 0 {
                    let idx = self.store.read_i32(&format!("{layer}/indices"), start, count)?;
                    let data = self.store.read_f32(&format!("{layer}/data"), start, count, 0, 1)?;
                    if ids.len() == 1 {
                        gather_column(
                            &p[lo..=hi],
                            hi - lo,
                            p[lo],
                            &idx,
                            &data,
                            ids[0] as i32,
                            &mut outputs[0][lo..hi],
                        );
                    } else {
                        gather_rows(&p[lo..=hi], hi - lo, p[lo], &idx, &data, &lookup, &mut outputs, lo);
                    }
                }
                lo = hi;
                progress(hi as f64 / n as f64);
            }
        }
        Ok(outputs)
    }

    pub fn summarize_heatmap(
        &mut self,
        pinned: &[Feature],
        layer: &str,
        group: &Coloring,
        mask: Option<&[u8]>,
        cancel: &AtomicBool,
    ) -> Result<Vec<HeatRow>, GlassError> {
        let ids: Vec<usize> = pinned.iter().map(|f| f.id).collect();
        let cols = self.expression(&ids, layer, cancel, &|_| {})?;
        let nclass = group.groups.len();
        let mut rows = Vec::with_capacity(pinned.len());
        for (feat, col) in pinned.iter().zip(cols.iter()) {
            let (sums, nz, valid) = sum_by_class(&col.values, &group.values, mask, nclass);
            let mut means = vec![0.0f64; nclass];
            let mut fractions = vec![0.0f64; nclass];
            let mut span = 0.0f64;
            for i in 0..nclass {
                if valid[i] > 0 {
                    means[i] = sums[i] / valid[i] as f64;
                    fractions[i] = nz[i] as f64 / valid[i] as f64;
                    span = span.max(means[i].abs());
                }
            }
            if span == 0.0 {
                span = 1.0;
            }
            rows.push(HeatRow {
                feature: feat.clone(),
                means,
                fractions,
                counts: valid,
                span,
            });
        }
        Ok(rows)
    }

    pub fn build_index(&mut self, layer: &str, cancel: &AtomicBool, progress: &dyn Fn(f64)) -> Result<(), GlassError> {
        let plan = self
            .info
            .index_plans
            .get(layer)
            .cloned()
            .ok_or_else(|| GlassError::new("Layer is not indexable."))?;
        let nz = self.store.shape(&format!("{layer}/indices"))?.rows;
        let ptrs = self.offsets(layer, plan.rows, nz)?;
        ColumnIndex::build(&plan, self.store.as_ref(), &ptrs, cancel, progress)
    }

    pub fn remove_index(&mut self, layer: &str) -> Result<(), GlassError> {
        self.indices.remove(layer);
        if let Some(plan) = self.info.index_plans.get(layer) {
            plan.remove()?;
        }
        Ok(())
    }

    fn cache_coloring(&mut self, key: String, c: Coloring) {
        self.cached_bytes += c.values.len() * 4;
        self.recent.insert(0, (key, c));
        while (self.cached_bytes > WORK_LIMIT || self.recent.len() > 48) && self.recent.len() > 1 {
            if let Some((_, old)) = self.recent.pop() {
                self.cached_bytes = self.cached_bytes.saturating_sub(old.values.len() * 4);
            }
        }
    }
}
