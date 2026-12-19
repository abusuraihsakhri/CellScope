use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};

use eframe::egui::{self, Pos2, Vec2};
use eframe::egui_wgpu;

use crate::atlas::{
    Camera, Coloring, Embedding, Feature, HeatRow, Manifest, PlotStyle, SelectionMode,
};
use crate::kernels::FeatureLookup;
use crate::library::Collection;
use crate::renderer::CellGpuState;
use crate::worker::{self, WorkerCmd, WorkerMsg};
use crate::theme::{Ink, apply_visuals, format_int};

use self::files::load_recents;

mod chrome;
mod tools;
mod files;
mod heatmap;
mod input;
mod inspector;
mod modals;
mod plot;
mod selection;

#[derive(Clone, Copy, PartialEq, Eq)]
enum PointerMode {
    Pan,
    Box,
    Lasso,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum InspectorTab {
    Fields,
    Genes,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Modal {
    Library,
    Scatter,
    Details,
    Help,
    Filter,
}

/// Row index, cell name and its top expressed genes.
type ProbedCell = (usize, String, Vec<(String, f32)>);

#[derive(Clone)]
struct SelectionSnapshot {
    mask: Option<Arc<Vec<u8>>>,
    mask_id: u64,
    count: usize,
    counts: Vec<usize>,
}

pub struct CellglassApp {
    gpu: Option<Arc<CellGpuState>>,
    render_state: Option<egui_wgpu::RenderState>,
    tx_cmd: Sender<WorkerCmd>,
    rx_msg: Receiver<WorkerCmdDoneOrMsg>,
    cancel: Arc<AtomicBool>,

    // Loaded dataset state
    manifest: Option<Manifest>,
    map: Option<Embedding>,
    color: Option<Coloring>,
    grouping: Option<Coloring>,
    comparison: Option<Coloring>,
    features: Vec<Feature>,
    lookup: FeatureLookup,
    layer: String,
    index_present: bool,

    // Selection state
    selection: Option<Arc<Vec<u8>>>,
    mask_id: u64,
    next_mask_id: u64,
    selection_count: usize,
    selected_counts: Vec<usize>,
    selection_mode: SelectionMode,
    undo_stack: Vec<SelectionSnapshot>,
    redo_stack: Vec<SelectionSnapshot>,
    focus: Option<usize>,

    // Viewport & tool state
    camera: Camera,
    tool: PointerMode,
    ink: Ink,
    light_ui: bool,
    style: PlotStyle,
    drag_active: bool,
    drag_mode: PointerMode,
    drag_start: Pos2,
    drag_origin_cam: Camera,
    drag_turning: bool,
    lasso_path: Vec<Pos2>,
    last_plot_size: Vec2,

    // UI chrome state
    show_sources: bool,
    show_inspector: bool,
    inspector_tab: InspectorTab,
    show_links: bool,
    modal: Option<Modal>,
    show_style_popover: bool,
    filter_collection: Option<Collection>,
    catalog_search: String,
    gene_search: String,
    gene_results: Vec<usize>,
    focus_gene_box: bool,
    group_search: String,

    // Filter modal state
    filter_levels: HashSet<usize>,
    filter_query: String,
    filter_low: String,
    filter_high: String,

    // Custom scatter dialog state
    scatter_x_kind: usize,
    scatter_y_kind: usize,
    scatter_x_field: String,
    scatter_y_field: String,
    scatter_x_gene: usize,
    scatter_y_gene: usize,
    scatter_x_coord: (String, usize),
    scatter_y_coord: (String, usize),

    // Heatmap & pinned genes
    pinned: Vec<Feature>,
    heat: Vec<HeatRow>,
    show_heat: bool,
    heat_selected: bool,
    dot_plot: bool,
    heat_hover: Option<String>,

    // Probed cell & linked pair matrix
    probed: Option<ProbedCell>,
    selected_cell_pair: String,

    // Recents & status
    recents: Vec<PathBuf>,
    busy: Option<String>,
    progress: f64,
    status: String,
    error_popup: Option<String>,
    active_download_id: Option<String>,
    downloading_preview: bool,
    transfer_notice: Option<String>,
    startup_bench: Option<(std::time::Instant, PathBuf, bool)>,
}

type WorkerCmdDoneOrMsg = WorkerMsg;

impl CellglassApp {
    pub fn new(cc: &eframe::CreationContext<'_>, initial_path: Option<PathBuf>) -> Self {
        crate::theme::load_native_fonts(&cc.egui_ctx);
        let light_ui = files::load_light_theme();
        let ink = apply_visuals(&cc.egui_ctx, light_ui);

        let (render_state, gpu) = match cc.wgpu_render_state.clone() {
            Some(rs) => {
                let state = Arc::new(CellGpuState::new(&rs.device, rs.target_format));
                (Some(rs), Some(state))
            }
            None => (None, None),
        };

        let cancel = Arc::new(AtomicBool::new(false));
        let (tx_cmd, rx_msg) = worker::spawn(cc.egui_ctx.clone(), Arc::clone(&cancel));

        let recents = load_recents();
        let mut app = Self {
            gpu,
            render_state,
            tx_cmd,
            rx_msg,
            cancel,
            manifest: None,
            map: None,
            color: None,
            grouping: None,
            comparison: None,
            features: Vec::new(),
            lookup: FeatureLookup::new(&[]),
            layer: String::new(),
            index_present: false,
            selection: None,
            mask_id: 0,
            next_mask_id: 1,
            selection_count: 0,
            selected_counts: Vec::new(),
            selection_mode: SelectionMode::Replace,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            focus: None,
            camera: Camera::default(),
            tool: PointerMode::Pan,
            ink,
            light_ui,
            style: PlotStyle { light: light_ui, ..PlotStyle::default() },
            drag_active: false,
            drag_mode: PointerMode::Pan,
            drag_start: Pos2::ZERO,
            drag_origin_cam: Camera::default(),
            drag_turning: false,
            lasso_path: Vec::new(),
            last_plot_size: Vec2::new(960.0, 720.0),
            show_sources: true,
            show_inspector: true,
            inspector_tab: InspectorTab::Fields,
            show_links: false,
            modal: None,
            show_style_popover: false,
            filter_collection: None,
            catalog_search: String::new(),
            gene_search: String::new(),
            gene_results: Vec::new(),
            focus_gene_box: false,
            group_search: String::new(),
            filter_levels: HashSet::new(),
            filter_query: String::new(),
            filter_low: String::new(),
            filter_high: String::new(),
            scatter_x_kind: 0,
            scatter_y_kind: 0,
            scatter_x_field: String::new(),
            scatter_y_field: String::new(),
            scatter_x_gene: 0,
            scatter_y_gene: 1,
            scatter_x_coord: (String::new(), 0),
            scatter_y_coord: (String::new(), 1),
            pinned: Vec::new(),
            heat: Vec::new(),
            show_heat: false,
            heat_selected: false,
            dot_plot: false,
            heat_hover: None,
            probed: None,
            selected_cell_pair: String::new(),
            recents,
            busy: Some("Loading adult human heart atlas".to_string()),
            progress: 0.0,
            status: "Ready".to_string(),
            error_popup: None,
            active_download_id: None,
            downloading_preview: false,
            transfer_notice: None,
            startup_bench: None,
        };

        if let Some(p) = initial_path {
            app.open_path(p);
        } else {
            let _ = app.tx_cmd.send(WorkerCmd::OpenBuiltin);
        }
        app
    }

    pub fn enable_startup_bench(&mut self, start: std::time::Instant, out_path: PathBuf) {
        self.startup_bench = Some((start, out_path, false));
    }

    fn poll_worker(&mut self) {
        use std::sync::mpsc::TryRecvError;
        // Set once the worker thread is gone, so the error is not shown every frame.
        static WORKER_GONE: AtomicBool = AtomicBool::new(false);
        loop {
            let msg = match self.rx_msg.try_recv() {
                Ok(msg) => msg,
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    // Report on first detection and again whenever a new job is left waiting.
                    if !WORKER_GONE.swap(true, Ordering::Relaxed) || self.busy.is_some() {
                        self.busy = None;
                        self.progress = 0.0;
                        self.active_download_id = None;
                        self.error_popup =
                            Some("The background worker stopped. Please restart CellScope.".to_string());
                    }
                    break;
                }
            };
            match msg {
                WorkerMsg::Progress(p, label) => {
                    self.progress = p;
                    self.busy = Some(label);
                }
                WorkerMsg::Loaded(loaded) => {
                    self.busy = None;
                    self.progress = 0.0;
                    self.active_download_id = None;
                    let path_opt = loaded.manifest.path.clone();
                    self.layer = loaded.manifest.matrix.clone();
                    self.index_present = loaded
                        .manifest
                        .index_plans
                        .get(&self.layer)
                        .map(|p| p.is_present())
                        .unwrap_or(false);
                    self.status = format!(
                        "Loaded {} cells · {}",
                        format_int(loaded.manifest.count),
                        loaded.map.label()
                    );
                    if let Some(f) = loaded.manifest.fields.first() {
                        self.scatter_x_field = f.clone();
                        self.scatter_y_field = loaded.manifest.fields.get(1).cloned().unwrap_or_else(|| f.clone());
                    }
                    if let Some(m) = loaded.manifest.maps.first() {
                        self.scatter_x_coord = (m.key.clone(), 0);
                        self.scatter_y_coord = (m.key.clone(), 1.min(m.dimensions.saturating_sub(1)));
                    }
                    self.grouping = if loaded.color.is_categorical() {
                        Some(loaded.color.clone())
                    } else {
                        None
                    };
                    self.features = loaded.features;
                    self.lookup = loaded.lookup;
                    self.gene_results = (0..self.features.len()).collect();
                    self.gene_search.clear();
                    self.pinned.clear();
                    self.heat.clear();
                    self.show_heat = false;
                    self.comparison = None;
                    self.focus = None;
                    self.probed = None;
                    self.selected_cell_pair = loaded.manifest.links.cells.first().cloned().unwrap_or_default();
                    self.clear_selection_internal();
                    self.camera = Camera::default();
                    self.color = Some(loaded.color);
                    self.map = Some(loaded.map);
                    self.manifest = Some(loaded.manifest);
                    if let Some(p) = path_opt {
                        self.record_recent(p);
                    }
                }
                WorkerMsg::FeaturesReady(feats, lookup) => {
                    self.gene_results = lookup.matches(&self.gene_search);
                    self.features = feats;
                    self.lookup = lookup;
                }
                WorkerMsg::MapReady(emb, col) => {
                    self.busy = None;
                    self.progress = 0.0;
                    self.camera = Camera::default();
                    if col.is_categorical() && self.grouping.is_none() {
                        self.grouping = Some(col.clone());
                    }
                    // Keep active gene color if already viewing a gene.
                    if self.color.as_ref().and_then(|c| c.gene).is_none() {
                        self.color = Some(col);
                    }
                    self.status = format!("Switched to {}", emb.label());
                    self.map = Some(emb);
                }
                WorkerMsg::ColorReady { color, set_grouping, switch_tab } => {
                    self.busy = None;
                    self.progress = 0.0;
                    if set_grouping && color.is_categorical() {
                        self.grouping = Some(color.clone());
                        self.update_selected_counts();
                    }
                    if let Some(tab) = switch_tab {
                        self.inspector_tab = tab;
                    }
                    self.focus = None;
                    self.status = format!("Colored by {}", color.title());
                    self.color = Some(color);
                }
                WorkerMsg::HeatReady { rows, selected } => {
                    self.busy = None;
                    self.heat = rows;
                    self.heat_selected = selected;
                    self.show_heat = true;
                }
                WorkerMsg::CellProbed { row, name, top_genes } => {
                    self.probed = Some((row, name, top_genes));
                }
                WorkerMsg::IndexChanged { layer, present, msg } => {
                    self.busy = None;
                    self.progress = 0.0;
                    if self.layer == layer {
                        self.index_present = present;
                    }
                    self.status = msg;
                }
                WorkerMsg::DownloadDone { path, msg } => {
                    self.busy = None;
                    self.progress = 0.0;
                    self.active_download_id = None;
                    self.status = msg;
                    self.modal = None;
                    self.open_path(path);
                }
                WorkerMsg::Notice(msg) => {
                    if self.active_download_id.is_some() { self.transfer_notice = Some(msg.clone()); }
                    self.busy = None;
                    self.progress = 0.0;
                    self.active_download_id = None;
                    self.status = msg;
                }
                WorkerMsg::Error(err) => {
                    if self.active_download_id.is_some() { self.transfer_notice = Some(err.clone()); }
                    self.busy = None;
                    self.progress = 0.0;
                    if self.active_download_id.take().is_none() || self.modal != Some(Modal::Library) { self.error_popup = Some(err); }
                }
            }
        }
    }

    fn show_gene(&mut self, feat: &Feature) {
        self.busy = Some(format!("Loading {}", feat.label()));
        let _ = self.tx_cmd.send(WorkerCmd::ShowGene {
            gene: feat.id,
            layer: self.layer.clone(),
        });
    }

    fn toggle_pin(&mut self, feat: &Feature) {
        if let Some(pos) = self.pinned.iter().position(|f| f.id == feat.id) {
            self.pinned.remove(pos);
        } else if self.pinned.len() < 16 {
            self.pinned.push(feat.clone());
        }
    }

    fn summarize(&mut self, selected_only: bool) {
        let Some(group) = self.grouping.clone() else { return };
        if self.pinned.is_empty() {
            return;
        }
        self.busy = Some("Computing cell-type summary".to_string());
        let _ = self.tx_cmd.send(WorkerCmd::Summarize {
            pinned: self.pinned.clone(),
            layer: self.layer.clone(),
            group,
            mask: self.selection.clone(),
            selected_only,
        });
    }
}

impl eframe::App for CellglassApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ink = self.ink;
        let ctx = ui.ctx().clone();
        self.poll_worker();
        self.handle_shortcuts(&ctx);
        self.handle_dropped_files(&ctx);

        egui::Panel::top("titlebar")
            .frame(egui::Frame::NONE.fill(ink.toolbar))
            .show(ui, |ui| {
                self.draw_titlebar(ui);
            });

        egui::Panel::bottom("footer")
            .frame(egui::Frame::NONE.fill(ink.toolbar))
            .show(ui, |ui| {
                self.draw_footer(ui);
            });

        if self.show_sources {
            egui::Panel::left("sidebar")
                .resizable(true)
                .default_size(210.0)
                .min_size(170.0)
                .frame(egui::Frame::NONE.fill(ink.rail))
                .show(ui, |ui| {
                    self.draw_sidebar(ui);
                });
        }

        if self.show_inspector {
            egui::Panel::right("inspector")
                .resizable(true)
                .default_size(310.0)
                .min_size(220.0)
                .max_size((ui.available_width() - 300.0).clamp(220.0, 480.0))
                .frame(egui::Frame::NONE.fill(ink.panel))
                .show(ui, |ui| {
                    self.draw_inspector(ui);
                });
        }

        if self.show_links {
            egui::Panel::right("links_panel")
                .resizable(true)
                .default_size(220.0)
                .frame(egui::Frame::NONE.fill(ink.rail))
                .show(ui, |ui| {
                    self.draw_links_panel(ui);
                });
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(ink.bg))
            .show(ui, |ui| {
                self.draw_map_toolbar(ui);
                if self.show_heat {
                    let plot_h = (ui.available_height() - 185.0).max(160.0);
                    ui.allocate_ui(Vec2::new(ui.available_width(), plot_h), |ui| {
                        self.draw_plots_area(ui);
                    });
                    ui.separator();
                    self.draw_heatmap(ui);
                } else {
                    self.draw_plots_area(ui);
                }
            });

        self.draw_modals(&ctx);

        // If running cold startup benchmark, record time right after the first real dataset frame renders.
        if self.map.is_some()
            && self.color.is_some()
            && let Some((start, ref out_path, ref mut done)) = self.startup_bench
            && !*done
        {
            *done = true;
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            let adapter_info = self
                .render_state
                .as_ref()
                .map(|rs| {
                    let info = rs.adapter.get_info();
                    serde_json::json!({
                        "name": info.name,
                        "backend": format!("{:?}", info.backend),
                        "device_type": format!("{:?}", info.device_type),
                    })
                })
                .unwrap_or(serde_json::Value::Null);
            let cells = self.manifest.as_ref().map(|m| m.count).unwrap_or(0);
            let payload = serde_json::json!({
                "main_to_first_frame_ms": elapsed_ms,
                "cells": cells,
                "adapter": adapter_info,
            });
            let _ = fs::write(out_path, serde_json::to_vec_pretty(&payload).unwrap_or_default());
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}
