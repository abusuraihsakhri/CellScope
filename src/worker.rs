//! Background thread that owns the dataset reader and runs every slow job
//! (file reads, summaries, exports, downloads) off the UI thread.

use std::panic::{self, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

use eframe::egui;

use crate::app::InspectorTab;
use crate::atlas::{AxisSource, Coloring, Embedding, Feature, HeatRow, LoadedDataset, Reader};
use crate::csv_export;
use crate::kernels::FeatureLookup;
use crate::library::{Entry, download_full, download_preview};
use crate::storage::GlassError;

// Channel messages are sent once per user action, so variant size doesn't matter.
#[allow(clippy::large_enum_variant)]
pub(crate) enum WorkerCmd {
    OpenBuiltin,
    OpenPath(PathBuf),
    ChooseMap { key: String, axes: (usize, usize), z: Option<usize> },
    Scatter { x: AxisSource, y: AxisSource, layer: String },
    Annotate { field: String, map: Embedding },
    ShowGene { gene: usize, layer: String },
    Summarize { pinned: Vec<Feature>, layer: String, group: Coloring, mask: Option<Arc<Vec<u8>>>, selected_only: bool },
    InspectCell { row: usize, layer: String, want_profile: bool },
    ColorPairRow { index: usize, layer: String },
    ExportSelection { path: PathBuf, mask: Arc<Vec<u8>>, map: Embedding, color: Coloring, group: Option<Coloring> },
    ExportSummary { path: PathBuf, rows: Vec<HeatRow>, layer: String, group: Coloring, selected: bool },
    BuildIndex(String),
    RemoveIndex(String),
    DownloadPreview(Entry),
    DownloadFull(Entry),
}

#[allow(clippy::large_enum_variant)]
pub(crate) enum WorkerMsg {
    Progress(f64, String),
    Loaded(LoadedDataset),
    FeaturesReady(Vec<Feature>, FeatureLookup),
    MapReady(Embedding, Coloring),
    ColorReady { color: Coloring, set_grouping: bool, switch_tab: Option<InspectorTab> },
    HeatReady { rows: Vec<HeatRow>, selected: bool },
    CellProbed { row: usize, name: String, top_genes: Vec<(String, f32)> },
    IndexChanged { layer: String, present: bool, msg: String },
    DownloadDone { path: PathBuf, msg: String },
    Notice(String),
    Error(String),
}

/// Start the worker thread. `cancel` is reset before each command and can be set by the UI to stop it.
pub(crate) fn spawn(ctx: egui::Context, cancel: Arc<AtomicBool>) -> (Sender<WorkerCmd>, Receiver<WorkerMsg>) {
    let (tx_cmd, rx_cmd) = mpsc::channel::<WorkerCmd>();
    let (tx_msg, rx_msg) = mpsc::channel::<WorkerMsg>();
    thread::spawn(move || {
        let mut reader: Option<Reader> = None;
        while let Ok(cmd) = rx_cmd.recv() {
            cancel.store(false, Ordering::Relaxed);
            let send = |m: WorkerMsg| {
                let _ = tx_msg.send(m);
                ctx.request_repaint();
            };
            // The reader is kept after a panic: it happened inside one operation, and
            // dropping it would leave the UI showing a dataset that no command can reach.
            run_guarded(&send, || handle(cmd, &mut reader, &cancel, &send));
        }
    });
    (tx_cmd, rx_msg)
}

/// Run one job and turn a panic into an error message so the worker loop keeps going.
fn run_guarded(send: &dyn Fn(WorkerMsg), job: impl FnOnce()) {
    if let Err(payload) = panic::catch_unwind(AssertUnwindSafe(job)) {
        let detail = payload
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned());
        let msg = match detail {
            Some(d) => format!("Internal error, the operation was stopped: {d}"),
            None => "Internal error, the operation was stopped".to_string(),
        };
        send(WorkerMsg::Error(msg));
    }
}

fn open(reader: &mut Option<Reader>, opened: Result<Reader, GlassError>, send: &dyn Fn(WorkerMsg)) {
    match opened.and_then(|mut r| {
        let loaded = r.initial_fast()?;
        Ok((r, loaded))
    }) {
        Ok((mut r, loaded)) => {
            send(WorkerMsg::Loaded(loaded));
            if let Ok(feats) = r.features() {
                let pairs: Vec<(String, String)> = feats.iter().map(|f| (f.label(), f.accession.clone())).collect();
                let lookup = FeatureLookup::new(&pairs);
                send(WorkerMsg::FeaturesReady(feats, lookup));
            }
            *reader = Some(r);
        }
        Err(e) => send(WorkerMsg::Error(e.to_string())),
    }
}

fn handle(cmd: WorkerCmd, reader: &mut Option<Reader>, cancel: &AtomicBool, send: &dyn Fn(WorkerMsg)) {
    match cmd {
        WorkerCmd::OpenBuiltin => open(reader, Reader::open_builtin(), send),
        WorkerCmd::OpenPath(path) => open(reader, Reader::open_path(&path), send),
        WorkerCmd::ChooseMap { key, axes, z } => {
            if let Some(r) = reader.as_mut() {
                match r.embedding(&key, axes, false, z) {
                    Ok(emb) => {
                        let pref = r.info.preferred_field().to_string();
                        let col = r
                            .annotation(&pref, &emb, false)
                            .or_else(|_| r.annotation("__all__", &emb, false));
                        match col {
                            Ok(c) => send(WorkerMsg::MapReady(emb, c)),
                            Err(e) => send(WorkerMsg::Error(e.to_string())),
                        }
                    }
                    Err(e) => send(WorkerMsg::Error(e.to_string())),
                }
            }
        }
        WorkerCmd::Scatter { x, y, layer } => {
            if let Some(r) = reader.as_mut() {
                match r.scatter(x, y, &layer) {
                    Ok(emb) => {
                        let pref = r.info.preferred_field().to_string();
                        let col = r
                            .annotation(&pref, &emb, false)
                            .or_else(|_| r.annotation("__all__", &emb, false));
                        match col {
                            Ok(c) => send(WorkerMsg::MapReady(emb, c)),
                            Err(e) => send(WorkerMsg::Error(e.to_string())),
                        }
                    }
                    Err(e) => send(WorkerMsg::Error(e.to_string())),
                }
            }
        }
        WorkerCmd::Annotate { field, map } => {
            if let Some(r) = reader.as_mut() {
                match r.annotation(&field, &map, false) {
                    Ok(c) => {
                        let is_cat = c.is_categorical();
                        send(WorkerMsg::ColorReady {
                            color: c,
                            set_grouping: is_cat,
                            switch_tab: Some(InspectorTab::Fields),
                        });
                    }
                    Err(e) => send(WorkerMsg::Error(e.to_string())),
                }
            }
        }
        WorkerCmd::ShowGene { gene, layer } => {
            if let Some(r) = reader.as_mut() {
                let cb = |p: f64| send(WorkerMsg::Progress(p, "Reading gene expression".to_string()));
                match r.expression(&[gene], &layer, cancel, &cb) {
                    Ok(mut cols) => {
                        if let Some(c) = cols.pop() {
                            send(WorkerMsg::ColorReady {
                                color: c,
                                set_grouping: false,
                                switch_tab: None,
                            });
                        }
                    }
                    Err(e) => {
                        if e.0 != "Cancelled" {
                            send(WorkerMsg::Error(e.to_string()));
                        } else {
                            send(WorkerMsg::Notice("Cancelled".to_string()));
                        }
                    }
                }
            }
        }
        WorkerCmd::Summarize { pinned, layer, group, mask, selected_only } => {
            if let Some(r) = reader.as_mut() {
                let mref = if selected_only {
                    mask.as_deref().map(|v| v.as_slice())
                } else {
                    None
                };
                match r.summarize_heatmap(&pinned, &layer, &group, mref, cancel) {
                    Ok(rows) => send(WorkerMsg::HeatReady { rows, selected: selected_only }),
                    Err(e) => send(WorkerMsg::Error(e.to_string())),
                }
            }
        }
        WorkerCmd::InspectCell { row, layer, want_profile } => {
            if let Some(r) = reader.as_mut() {
                let name = r.cell_name(row);
                let mut top_genes = Vec::new();
                if want_profile && r.info.feature_count > 0
                    && let Ok(vals) = r.slices(&[row], &layer, r.info.feature_count, r.info.count, true, cancel, &|_| {})
                        && let Some(profile) = vals.first()
                        && let Ok(feats) = r.features()
                    {
                        let mut nz: Vec<(usize, f32)> = profile
                            .iter()
                            .enumerate()
                            .filter(|(_, v)| v.is_finite() && **v != 0.0)
                            .map(|(i, &v)| (i, v))
                            .collect();
                        nz.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
                        for (idx, val) in nz.into_iter().take(40) {
                            let label = feats.get(idx).map(|f| f.label()).unwrap_or_else(|| format!("Gene {idx}"));
                            top_genes.push((label, val));
                        }
                    }
                send(WorkerMsg::CellProbed { row, name, top_genes });
            }
        }
        WorkerCmd::ColorPairRow { index, layer } => {
            if let Some(r) = reader.as_mut() {
                let cb = |p: f64| send(WorkerMsg::Progress(p, format!("Reading {layer} row")));
                match r.pair_row(index, &layer, cancel, &cb) {
                    Ok(c) => send(WorkerMsg::ColorReady {
                        color: c,
                        set_grouping: false,
                        switch_tab: None,
                    }),
                    Err(e) => send(WorkerMsg::Error(e.to_string())),
                }
            }
        }
        WorkerCmd::ExportSelection { path, mask, map, color, group } => {
            if let Some(r) = reader.as_ref() {
                match csv_export::export_selection(&path, r, &mask, &map, &color, group.as_ref()) {
                    Ok(()) => send(WorkerMsg::Notice(format!(
                        "Exported {}",
                        path.file_name().and_then(|n| n.to_str()).unwrap_or("CSV")
                    ))),
                    Err(e) => send(WorkerMsg::Error(e.to_string())),
                }
            }
        }
        WorkerCmd::ExportSummary { path, rows, layer, group, selected } => {
            match csv_export::export_summary(&path, &rows, &layer, &group, selected) {
                Ok(()) => send(WorkerMsg::Notice(format!(
                    "Exported {}",
                    path.file_name().and_then(|n| n.to_str()).unwrap_or("CSV")
                ))),
                Err(e) => send(WorkerMsg::Error(e.to_string())),
            }
        }
        WorkerCmd::BuildIndex(layer) => {
            if let Some(r) = reader.as_mut() {
                let cb = |p: f64| send(WorkerMsg::Progress(p, "Indexing genes".to_string()));
                match r.build_index(&layer, cancel, &cb) {
                    Ok(()) => send(WorkerMsg::IndexChanged {
                        layer,
                        present: true,
                        msg: "Gene index ready".to_string(),
                    }),
                    Err(e) => send(WorkerMsg::Error(e.to_string())),
                }
            }
        }
        WorkerCmd::RemoveIndex(layer) => {
            if let Some(r) = reader.as_mut() {
                match r.remove_index(&layer) {
                    Ok(()) => send(WorkerMsg::IndexChanged {
                        layer,
                        present: false,
                        msg: "Removed local gene index".to_string(),
                    }),
                    Err(e) => send(WorkerMsg::Error(e.to_string())),
                }
            }
        }
        WorkerCmd::DownloadPreview(entry) => {
            let cb = |p: f64| send(WorkerMsg::Progress(p, format!("Downloading map · {}", entry.name)));
            match download_preview(&entry, cancel, &cb) {
                Ok(path) => send(WorkerMsg::DownloadDone {
                    path,
                    msg: format!("Map ready · {}", entry.name),
                }),
                Err(e) if e.0 == "Cancelled" => send(WorkerMsg::Notice("Map download cancelled".into())),
                Err(e) => send(WorkerMsg::Error(e.to_string())),
            }
        }
        WorkerCmd::DownloadFull(entry) => {
            let cb = |p: f64| send(WorkerMsg::Progress(p, format!("Downloading {}", entry.name)));
            match download_full(&entry, cancel, &cb) {
                Ok(path) => send(WorkerMsg::DownloadDone {
                    path,
                    msg: format!("Downloaded {}", entry.full_title()),
                }),
                Err(e) => {
                    if e.0 == "Paused" {
                        send(WorkerMsg::Notice("Download paused (progress saved)".to_string()));
                    } else {
                        send(WorkerMsg::Error(e.to_string()));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn panic_becomes_error_and_next_job_runs() {
        let got: RefCell<Vec<WorkerMsg>> = RefCell::new(Vec::new());
        let send = |m: WorkerMsg| got.borrow_mut().push(m);

        run_guarded(&send, || panic!("boom"));
        run_guarded(&send, || send(WorkerMsg::Notice("after".to_string())));

        let got = got.into_inner();
        assert_eq!(got.len(), 2);
        assert!(matches!(&got[0], WorkerMsg::Error(e) if e.contains("boom")));
        assert!(matches!(&got[1], WorkerMsg::Notice(n) if n == "after"));
    }

    #[test]
    fn formatted_panic_message_is_kept() {
        let got: RefCell<Vec<WorkerMsg>> = RefCell::new(Vec::new());
        let send = |m: WorkerMsg| got.borrow_mut().push(m);

        let n = 7;
        run_guarded(&send, || panic!("bad row {n}"));

        assert!(matches!(&got.borrow()[0], WorkerMsg::Error(e) if e.contains("bad row 7")));
    }
}
