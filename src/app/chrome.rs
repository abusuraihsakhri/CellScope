use std::sync::atomic::Ordering;

use eframe::egui::{self, Align, Layout, RichText};

use super::tools::Icon;
use crate::library::{Catalog, Collection};
use crate::theme::format_int;

use super::{CellglassApp, Modal};

impl CellglassApp {
    pub(super) fn draw_titlebar(&mut self, ui: &mut egui::Ui) {
        let ink = self.ink;
        egui::Frame::NONE
            .fill(ink.toolbar)
            .inner_margin(egui::Margin::symmetric(12, 8))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let compact = ui.available_width() < 980.0;
                    ui.spacing_mut().item_spacing.x = 5.0;
                    if Icon::Library
                        .action(
                            ui,
                            "Library",
                            compact,
                            self.show_sources,
                            "Toggle library (Ctrl+1)",
                        )
                        .clicked()
                    {
                        self.show_sources = !self.show_sources;
                    }
                    ui.separator();
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 0.0;
                        let title = self
                            .manifest
                            .as_ref()
                            .map(|m| m.title())
                            .unwrap_or_else(|| "CellScope".to_string());
                        ui.set_max_width(
                            (ui.available_width() - if compact { 270.0 } else { 590.0 }).max(100.0),
                        );
                        ui.add(egui::Label::new(crate::theme::section_title(title)).truncate());
                        if let Some(ref m) = self.manifest {
                            let sub = if m.is_map_preview {
                                format!("{} cells  ·  Map preview", format_int(m.count))
                            } else {
                                format!(
                                    "{} cells  ·  {} genes{}",
                                    format_int(m.count),
                                    format_int(m.feature_count),
                                    if m.is_builtin { " in preview" } else { "" }
                                )
                            };
                            ui.add(
                                egui::Label::new(RichText::new(sub).size(12.0).color(ink.sub))
                                    .truncate(),
                            );
                        }
                    });

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if Icon::Inspector
                            .action(
                                ui,
                                "Inspector",
                                compact,
                                self.show_inspector,
                                "Toggle inspector (Ctrl+2)",
                            )
                            .clicked()
                        {
                            self.show_inspector = !self.show_inspector;
                        }
                        let (icon, target) = if self.light_ui {
                            (Icon::Moon, "Dark")
                        } else {
                            (Icon::Sun, "Light")
                        };
                        if icon
                            .action(
                                ui,
                                target,
                                true,
                                false,
                                &format!("Switch to {target} theme"),
                            )
                            .clicked()
                        {
                            self.light_ui = !self.light_ui;
                            self.style.light = self.light_ui;
                            self.ink = crate::theme::apply_visuals(ui.ctx(), self.light_ui);
                            if let Err(err) = super::files::save_light_theme(self.light_ui) {
                                self.status = format!("Could not save theme preference ({err})");
                            }
                            ui.ctx().request_repaint();
                        }
                        Icon::Export.menu(ui, "Export", compact, |ui| {
                            if ui.button("Save plot as PNG (2×)…").clicked() {
                                ui.close();
                                self.save_plot_png();
                            }
                            if ui
                                .add_enabled(
                                    self.selection.is_some(),
                                    egui::Button::new("Export selected cells (CSV)…"),
                                )
                                .clicked()
                            {
                                ui.close();
                                self.export_selection_csv();
                            }
                            ui.separator();
                            if ui.button("Dataset details…").clicked() {
                                ui.close();
                                self.modal = Some(Modal::Details);
                            }
                            if ui.button("Shortcuts & help…").clicked() {
                                ui.close();
                                self.modal = Some(Modal::Help);
                            }
                        });
                        let comparing = self.comparison.is_some();
                        let tip = if comparing {
                            "End comparison (Ctrl+D)"
                        } else {
                            "Compare with another coloring (Ctrl+D)"
                        };
                        if ui
                            .add_enabled_ui(self.color.is_some(), |ui| {
                                Icon::Compare.action(ui, "Compare", compact, comparing, tip)
                            })
                            .inner
                            .clicked()
                        {
                            if self.comparison.is_some() {
                                self.comparison = None;
                            } else {
                                self.comparison = self.color.clone();
                            }
                        }
                        ui.separator();
                        if Icon::Catalog
                            .action(
                                ui,
                                "Catalog",
                                compact,
                                self.modal == Some(Modal::Library),
                                "Browse public datasets (Ctrl+B)",
                            )
                            .clicked()
                        {
                            self.modal = Some(Modal::Library);
                        }
                        Icon::Open.menu(ui, "Open", compact, |ui| {
                            if ui.button("Open H5AD file… (Ctrl+O)").clicked() {
                                ui.close();
                                self.open_file_dialog();
                            }
                            if ui.button("Open Zarr folder…").clicked() {
                                ui.close();
                                self.open_folder_dialog();
                            }
                        });
                    });
                });
            });
    }

    pub(super) fn draw_sidebar(&mut self, ui: &mut egui::Ui) {
        let ink = self.ink;
        egui::Frame::NONE
            .fill(ink.rail)
            .inner_margin(egui::Margin::symmetric(10, 12))
            .show(ui, |ui| {
                ui.label(crate::theme::section_title("Library"));
                ui.add_space(6.0);
                let is_builtin = self.manifest.as_ref().is_some_and(|m| m.is_builtin);
                if ui
                    .add_sized(
                        [ui.available_width(), 28.0],
                        egui::Button::selectable(is_builtin, "Adult human heart"),
                    )
                    .clicked()
                {
                    self.open_builtin();
                }

                ui.add_space(14.0);
                ui.label(crate::theme::section_title("Collections"));
                ui.add_space(6.0);
                for col in Collection::ALL {
                    let count = Catalog::entries()
                        .iter()
                        .filter(|e| e.source() == col)
                        .count();
                    let text = col.name();
                    if ui
                        .add_sized(
                            [ui.available_width(), 26.0],
                            egui::Button::new(RichText::new(text).size(13.0))
                                .right_text(
                                    RichText::new(count.to_string()).monospace().color(ink.sub),
                                )
                                .frame_when_inactive(false),
                        )
                        .clicked()
                    {
                        self.filter_collection = Some(col);
                        self.modal = Some(Modal::Library);
                    }
                }

                if !self.recents.is_empty() {
                    ui.add_space(14.0);
                    ui.label(crate::theme::section_title("Recent"));
                    ui.add_space(6.0);
                    let recents = self.recents.clone();
                    for p in recents {
                        let name = p
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("Dataset")
                            .to_string();
                        let active =
                            self.manifest.as_ref().and_then(|m| m.path.as_ref()) == Some(&p);
                        if ui
                            .add_sized(
                                [ui.available_width(), 24.0],
                                egui::Button::selectable(active, name).truncate(),
                            )
                            .on_hover_text(p.display().to_string())
                            .clicked()
                        {
                            self.open_path(p);
                        }
                    }
                }

                ui.with_layout(Layout::bottom_up(Align::LEFT), |ui| {
                    if Icon::Help
                        .action(
                            ui,
                            "Shortcuts & help",
                            false,
                            false,
                            "Keyboard shortcuts and help",
                        )
                        .clicked()
                    {
                        self.modal = Some(Modal::Help);
                    }
                });
            });
    }

    pub(super) fn draw_footer(&mut self, ui: &mut egui::Ui) {
        let ink = self.ink;
        egui::Frame::NONE
            .fill(ink.toolbar)
            .inner_margin(egui::Margin::symmetric(12, 5))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if let Some(ref busy) = self.busy {
                        ui.spinner();
                        ui.label(RichText::new(busy).size(11.5).color(ink.accent));
                        if self.progress > 0.0 && self.progress < 1.0 {
                            ui.add(
                                egui::ProgressBar::new(self.progress as f32).desired_width(140.0),
                            );
                        }
                        if ui.small_button("Cancel").clicked() {
                            self.cancel.store(true, Ordering::Relaxed);
                        }
                    } else {
                        ui.label(RichText::new(&self.status).size(11.5).color(ink.sub));
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if let Some((row, ref name, _)) = self.probed {
                            ui.label(
                                RichText::new(format!("Cell {name} (#{})", row + 1))
                                    .size(11.0)
                                    .color(ink.sub),
                            );
                            ui.separator();
                        }
                        ui.label(
                            RichText::new(format!("Zoom {:.2}×", self.camera.zoom))
                                .size(11.0)
                                .monospace()
                                .color(ink.muted),
                        );
                        if self.selection.is_some() {
                            ui.separator();
                            if ui.small_button("Fit sel").clicked() {
                                self.fit_selection();
                            }
                            if ui.small_button("Invert").clicked() {
                                self.invert_selection();
                            }
                        }
                        if !self.undo_stack.is_empty() && ui.small_button("Undo").clicked() {
                            self.undo_selection();
                        }
                    });
                });
            });
    }
}
