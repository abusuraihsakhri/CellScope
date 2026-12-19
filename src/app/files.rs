use std::fs;
use std::path::PathBuf;

use crate::renderer::SceneData;
use crate::worker::WorkerCmd;

use super::CellglassApp;

impl CellglassApp {
    pub(super) fn open_builtin(&mut self) {
        self.busy = Some("Opening adult human heart atlas".to_string());
        let _ = self.tx_cmd.send(WorkerCmd::OpenBuiltin);
    }

    pub(super) fn open_path(&mut self, path: PathBuf) {
        self.busy = Some(format!(
            "Opening {}",
            path.file_name().and_then(|n| n.to_str()).unwrap_or("dataset")
        ));
        let _ = self.tx_cmd.send(WorkerCmd::OpenPath(path));
    }

    pub(super) fn open_file_dialog(&mut self) {
        if let Some(p) = rfd::FileDialog::new()
            .set_title("Open AnnData H5AD file")
            .add_filter("AnnData H5AD", &["h5ad", "h5"])
            .pick_file()
        {
            self.open_path(p);
        }
    }

    pub(super) fn open_folder_dialog(&mut self) {
        if let Some(p) = rfd::FileDialog::new()
            .set_title("Open AnnData Zarr folder")
            .pick_folder()
        {
            self.open_path(p);
        }
    }

    pub(super) fn save_plot_png(&mut self) {
        let (Some(gpu), Some(rs), Some(map), Some(color)) =
            (self.gpu.as_ref(), self.render_state.as_ref(), self.map.as_ref(), self.color.as_ref())
        else {
            return;
        };
        let default_name = format!(
            "{} - plot.png",
            self.manifest.as_ref().map(|m| m.title()).unwrap_or_else(|| "CellScope".to_string())
        );
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(&default_name)
            .add_filter("PNG image", &["png"])
            .save_file()
        {
            let scene = SceneData {
                slot: 99,
                map: map.clone(),
                color: color.clone(),
                mask: self.selection.clone(),
                mask_id: self.mask_id,
                focus: self.focus.map(|f| f as i32).unwrap_or(-1),
                style: self.style,
                camera: self.camera,
            };
            let w = self.last_plot_size.x.round().max(640.0) as u32;
            let h = self.last_plot_size.y.round().max(480.0) as u32;
            match gpu.render_png(&rs.device, &rs.queue, &scene, w, h, 2.0, &path) {
                Ok(()) => self.status = format!("Saved {}", path.file_name().and_then(|n| n.to_str()).unwrap_or("PNG")),
                Err(e) => self.error_popup = Some(e.to_string()),
            }
        }
    }

    pub(super) fn export_selection_csv(&mut self) {
        let (Some(mask), Some(map), Some(color)) =
            (self.selection.clone(), self.map.clone(), self.color.clone())
        else {
            return;
        };
        let default_name = format!(
            "{} - selection.csv",
            self.manifest.as_ref().map(|m| m.title()).unwrap_or_else(|| "CellScope".to_string())
        );
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(&default_name)
            .add_filter("CSV file", &["csv"])
            .save_file()
        {
            self.busy = Some("Exporting selection CSV".to_string());
            let _ = self.tx_cmd.send(WorkerCmd::ExportSelection {
                path,
                mask,
                map,
                color,
                group: self.grouping.clone(),
            });
        }
    }

    pub(super) fn export_summary_csv(&mut self) {
        let Some(group) = self.grouping.clone() else { return };
        if self.heat.is_empty() {
            return;
        }
        let default_name = format!(
            "{} - group summary.csv",
            self.manifest.as_ref().map(|m| m.title()).unwrap_or_else(|| "CellScope".to_string())
        );
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(&default_name)
            .add_filter("CSV file", &["csv"])
            .save_file()
        {
            self.busy = Some("Exporting summary CSV".to_string());
            let _ = self.tx_cmd.send(WorkerCmd::ExportSummary {
                path,
                rows: self.heat.clone(),
                layer: self.layer.clone(),
                group,
                selected: self.heat_selected,
            });
        }
    }

    pub(super) fn record_recent(&mut self, path: PathBuf) {
        self.recents.retain(|p| p != &path);
        self.recents.insert(0, path);
        self.recents.truncate(8);
        save_recents(&self.recents);
    }
}

fn recents_file() -> Option<PathBuf> {
    directories::ProjectDirs::from("com", "arshamg", "Cellglass")
        .map(|d| d.config_dir().join("recents.json"))
}

pub(super) fn load_recents() -> Vec<PathBuf> {
    let Some(p) = recents_file() else { return Vec::new() };
    let Ok(bytes) = fs::read(p) else { return Vec::new() };
    serde_json::from_slice(&bytes).unwrap_or_default()
}

fn save_recents(paths: &[PathBuf]) {
    let Some(p) = recents_file() else { return };
    if let Some(parent) = p.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(bytes) = serde_json::to_vec(paths) {
        let _ = fs::write(p, bytes);
    }
}

fn theme_file() -> Option<PathBuf> {
    recents_file().map(|p| p.with_file_name("theme.txt"))
}

pub(super) fn load_light_theme() -> bool {
    theme_file().and_then(|p| std::fs::read_to_string(p).ok()).as_deref() == Some("light")
}

pub(super) fn save_light_theme(light: bool) -> std::io::Result<()> {
    let path = theme_file().ok_or_else(|| std::io::Error::other("Configuration directory unavailable"))?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, if light { "light" } else { "dark" })
}
