use std::path::PathBuf;

use eframe::egui;

use crate::atlas::Camera;

use super::{CellglassApp, InspectorTab, Modal};

impl CellglassApp {
    pub(super) fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        let (ctrl, shift) = ctx.input(|i| (i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift));
        if ctrl && ctx.input(|i| i.key_pressed(egui::Key::O)) {
            self.open_file_dialog();
        }
        let new_window = ctx.input(|i| {
            i.events.iter().any(|e| {
                matches!(e, egui::Event::Key { key: egui::Key::N, pressed: true, repeat: false, .. })
            })
        });
        if ctrl && new_window {
            // A second process gives the new window its own independent state.
            let spawned = std::env::current_exe().and_then(|exe| std::process::Command::new(exe).spawn());
            if let Err(e) = spawned {
                self.error_popup = Some(format!("Could not open a new window: {e}"));
            }
        }
        if ctrl && ctx.input(|i| i.key_pressed(egui::Key::B)) {
            self.modal = Some(Modal::Library);
        }
        if ctrl && ctx.input(|i| i.key_pressed(egui::Key::Num1)) {
            self.show_sources = !self.show_sources;
        }
        if ctrl && ctx.input(|i| i.key_pressed(egui::Key::Num2)) {
            self.show_inspector = !self.show_inspector;
        }
        if ctrl && ctx.input(|i| i.key_pressed(egui::Key::F)) {
            self.show_inspector = true;
            self.inspector_tab = InspectorTab::Genes;
            self.focus_gene_box = true;
        }
        if ctrl && ctx.input(|i| i.key_pressed(egui::Key::G)) {
            self.show_links = !self.show_links;
        }
        if ctrl && ctx.input(|i| i.key_pressed(egui::Key::D)) {
            if self.comparison.is_some() {
                self.comparison = None;
            } else {
                self.comparison = self.color.clone();
            }
        }
        if ctrl && ctx.input(|i| i.key_pressed(egui::Key::L)) {
            self.style.labels = !self.style.labels;
        }
        if ctrl && !shift && ctx.input(|i| i.key_pressed(egui::Key::I)) {
            self.modal = Some(Modal::Details);
        }
        if ctrl && shift && ctx.input(|i| i.key_pressed(egui::Key::I)) {
            self.invert_selection();
        }
        if ctrl && !shift && ctx.input(|i| i.key_pressed(egui::Key::Num0)) {
            self.camera = Camera::default();
        }
        if ctrl && shift && ctx.input(|i| i.key_pressed(egui::Key::Num0)) {
            self.fit_selection();
        }
        if ctrl && ctx.input(|i| i.key_pressed(egui::Key::K)) {
            self.clear_selection();
        }
        if ctrl && !shift && ctx.input(|i| i.key_pressed(egui::Key::Z)) {
            self.undo_selection();
        }
        if ctrl && shift && ctx.input(|i| i.key_pressed(egui::Key::Z)) {
            self.redo_selection();
        }
        if ctrl && shift && ctx.input(|i| i.key_pressed(egui::Key::S)) {
            self.save_plot_png();
        }
        if ctrl && shift && ctx.input(|i| i.key_pressed(egui::Key::E)) {
            self.export_selection_csv();
        }
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            if self.modal.is_some() {
                self.modal = None;
            } else if self.focus.is_some() {
                self.focus = None;
            } else if self.selection.is_some() {
                self.clear_selection();
            }
        }
    }

    pub(super) fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path().map(|p| p.to_path_buf()))
                .collect()
        });
        if let Some(p) = dropped.into_iter().next() {
            self.open_path(p);
        }
    }
}
