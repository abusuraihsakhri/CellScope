use eframe::egui::{self, Align, Align2, Layout, RichText, ScrollArea, Vec2};

use crate::atlas::{AxisSource, SelectionMode};
use crate::kernels::filter_values;
use crate::library::{CREDITS_TXT, Catalog, Collection};
use crate::theme::{display_field, display_map, format_int};
use crate::worker::WorkerCmd;

use super::tools::Icon;
use super::{CellglassApp, Modal};
use crate::library::Entry;
use std::sync::atomic::Ordering;

impl CellglassApp {
    pub(super) fn draw_modals(&mut self, ctx: &egui::Context) {
        let ink = self.ink;
        if let Some(err) = self.error_popup.clone() {
            let mut keep = true;
            egui::Window::new("CellScope")
                .open(&mut keep)
                .collapsible(false)
                .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.label(&err);
                    ui.add_space(8.0);
                    if ui.button("OK").clicked() {
                        self.error_popup = None;
                    }
                });
            if !keep {
                self.error_popup = None;
            }
        }
        let Some(modal) = self.modal else { return };
        let mut open = true;
        match modal {
            Modal::Library => {
                egui::Window::new("Dataset catalog")
                    .open(&mut open)
                    .collapsible(false)
                    .default_size([840.0, 560.0])
                    .min_size([560.0, 340.0])
                    .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                    .show(ctx, |ui| self.catalog_ui(ui));
            }
            Modal::Scatter => {
                egui::Window::new("Custom Scatter Plot")
                    .open(&mut open)
                    .collapsible(false)
                    .default_size([400.0, 260.0])
                    .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                    .show(ctx, |ui| {
                        let fields = self
                            .manifest
                            .as_ref()
                            .map(|m| m.fields.clone())
                            .unwrap_or_default();
                        let maps = self
                            .manifest
                            .as_ref()
                            .map(|m| m.maps.clone())
                            .unwrap_or_default();
                        ui.label("X axis");
                        ui.horizontal(|ui| {
                            ui.selectable_value(&mut self.scatter_x_kind, 0, "Gene");
                            ui.selectable_value(&mut self.scatter_x_kind, 1, "Annotation");
                            ui.selectable_value(&mut self.scatter_x_kind, 2, "Coord");
                            ui.selectable_value(&mut self.scatter_x_kind, 3, "Row");
                        });
                        match self.scatter_x_kind {
                            0 => {
                                let label = self
                                    .features
                                    .get(self.scatter_x_gene)
                                    .map(|f| f.label())
                                    .unwrap_or_default();
                                egui::ComboBox::from_id_salt("sx_gene")
                                    .selected_text(label)
                                    .show_ui(ui, |ui| {
                                        for f in self.features.iter().take(200) {
                                            ui.selectable_value(
                                                &mut self.scatter_x_gene,
                                                f.id,
                                                f.label(),
                                            );
                                        }
                                    });
                            }
                            1 => {
                                egui::ComboBox::from_id_salt("sx_field")
                                    .selected_text(display_field(&self.scatter_x_field))
                                    .show_ui(ui, |ui| {
                                        for f in &fields {
                                            ui.selectable_value(
                                                &mut self.scatter_x_field,
                                                f.clone(),
                                                display_field(f),
                                            );
                                        }
                                    });
                            }
                            2 => {
                                if let Some(m) = maps.first() {
                                    ui.horizontal(|ui| {
                                        self.scatter_x_coord.0 = m.key.clone();
                                        for d in 0..m.dimensions.min(6) {
                                            ui.selectable_value(
                                                &mut self.scatter_x_coord.1,
                                                d,
                                                format!("{} {}", display_map(&m.key), d + 1),
                                            );
                                        }
                                    });
                                }
                            }
                            _ => {}
                        }
                        ui.separator();
                        ui.label("Y axis");
                        ui.horizontal(|ui| {
                            ui.selectable_value(&mut self.scatter_y_kind, 0, "Gene");
                            ui.selectable_value(&mut self.scatter_y_kind, 1, "Annotation");
                            ui.selectable_value(&mut self.scatter_y_kind, 2, "Coord");
                            ui.selectable_value(&mut self.scatter_y_kind, 3, "Row");
                        });
                        match self.scatter_y_kind {
                            0 => {
                                let label = self
                                    .features
                                    .get(self.scatter_y_gene)
                                    .map(|f| f.label())
                                    .unwrap_or_default();
                                egui::ComboBox::from_id_salt("sy_gene")
                                    .selected_text(label)
                                    .show_ui(ui, |ui| {
                                        for f in self.features.iter().take(200) {
                                            ui.selectable_value(
                                                &mut self.scatter_y_gene,
                                                f.id,
                                                f.label(),
                                            );
                                        }
                                    });
                            }
                            1 => {
                                egui::ComboBox::from_id_salt("sy_field")
                                    .selected_text(display_field(&self.scatter_y_field))
                                    .show_ui(ui, |ui| {
                                        for f in &fields {
                                            ui.selectable_value(
                                                &mut self.scatter_y_field,
                                                f.clone(),
                                                display_field(f),
                                            );
                                        }
                                    });
                            }
                            2 => {
                                if let Some(m) = maps.first() {
                                    ui.horizontal(|ui| {
                                        self.scatter_y_coord.0 = m.key.clone();
                                        for d in 0..m.dimensions.min(6) {
                                            ui.selectable_value(
                                                &mut self.scatter_y_coord.1,
                                                d,
                                                format!("{} {}", display_map(&m.key), d + 1),
                                            );
                                        }
                                    });
                                }
                            }
                            _ => {}
                        }
                        ui.add_space(12.0);
                        ui.horizontal(|ui| {
                            if ui.button("Plot scatter").clicked() {
                                let x = match self.scatter_x_kind {
                                    0 => AxisSource::Gene(self.scatter_x_gene),
                                    1 => AxisSource::Field(self.scatter_x_field.clone()),
                                    2 => AxisSource::Coordinate(
                                        self.scatter_x_coord.0.clone(),
                                        self.scatter_x_coord.1,
                                    ),
                                    _ => AxisSource::Row,
                                };
                                let y = match self.scatter_y_kind {
                                    0 => AxisSource::Gene(self.scatter_y_gene),
                                    1 => AxisSource::Field(self.scatter_y_field.clone()),
                                    2 => AxisSource::Coordinate(
                                        self.scatter_y_coord.0.clone(),
                                        self.scatter_y_coord.1,
                                    ),
                                    _ => AxisSource::Row,
                                };
                                self.busy = Some("Building scatter plot".to_string());
                                let _ = self.tx_cmd.send(WorkerCmd::Scatter {
                                    x,
                                    y,
                                    layer: self.layer.clone(),
                                });
                                self.modal = None;
                            }
                            if ui.button("Cancel").clicked() {
                                self.modal = None;
                            }
                        });
                    });
            }
            Modal::Details => {
                egui::Window::new("Dataset Details")
                    .open(&mut open)
                    .collapsible(false)
                    .default_size([480.0, 340.0])
                    .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                    .show(ctx, |ui| {
                        if let Some(ref m) = self.manifest {
                            ui.heading(m.title());
                            ui.label(
                                RichText::new(format!(
                                    "{} cells · {} genes · Layer: {}",
                                    format_int(m.count),
                                    format_int(m.feature_count),
                                    m.matrix
                                ))
                                .color(ink.sub),
                            );
                            ui.separator();
                            if m.is_builtin {
                                ui.label("Adult human heart atlas excerpt (Litviňuková et al., Nature 2020) bundled offline inside cellglass.exe.");
                                ui.horizontal(|ui| {
                                    if ui.link("Study DOI ↗").clicked() {
                                        let _ = open::that("https://doi.org/10.1038/s41586-020-2797-4");
                                    }
                                    if ui.link("CC BY 4.0 ↗").clicked() {
                                        let _ = open::that("https://creativecommons.org/licenses/by/4.0/");
                                    }
                                });
                            } else if let Some(ref p) = m.path {
                                ui.label(RichText::new(p.display().to_string()).monospace().size(11.0).color(ink.sub));
                                if let Some(entry) = Catalog::record_for_path(p) {
                                    ui.horizontal(|ui| {
                                        if ui.link(format!("{} on CZ CELLxGENE ↗", entry.series)).clicked() {
                                            let _ = open::that(&entry.page);
                                        }
                                        if ui.link(format!("DOI: {} ↗", entry.doi)).clicked() {
                                            let _ = open::that(format!("https://doi.org/{}", entry.doi));
                                        }
                                    });
                                }
                            }
                            if let Some(plan) = m.index_plans.get(&self.layer) {
                                ui.separator();
                                ui.horizontal(|ui| {
                                    if self.index_present {
                                        ui.label(format!("Local gene index · {}", plan.size_label()));
                                        if ui.button("Remove index").clicked() {
                                            let _ = self.tx_cmd.send(WorkerCmd::RemoveIndex(self.layer.clone()));
                                        }
                                    } else {
                                        ui.label(format!("Optional CSR gene index (~{})", plan.estimate_label()));
                                        if ui.button("Build index").clicked() {
                                            self.busy = Some("Indexing genes".to_string());
                                            let _ = self.tx_cmd.send(WorkerCmd::BuildIndex(self.layer.clone()));
                                        }
                                    }
                                });
                            }
                            ui.separator();
                            ScrollArea::vertical().max_height(100.0).show(ui, |ui| {
                                ui.label(RichText::new(CREDITS_TXT).size(10.5).color(ink.muted));
                            });
                        }
                    });
            }
            Modal::Help => {
                egui::Window::new("Using CellScope")
                    .open(&mut open)
                    .collapsible(false)
                    .default_size([420.0, 380.0])
                    .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                    .show(ctx, |ui| {
                        let rows = [
                            ("Open H5AD file", "Ctrl+O"),
                            ("Open a new window", "Ctrl+N"),
                            ("Browse 52 public datasets", "Ctrl+B"),
                            ("Toggle library / inspector", "Ctrl+1 / Ctrl+2"),
                            ("Find a gene", "Ctrl+F"),
                            ("Compare color views", "Ctrl+D"),
                            ("Toggle cell gene profile", "Ctrl+G"),
                            ("Toggle group labels", "Ctrl+L"),
                            ("Dataset details", "Ctrl+I"),
                            ("Zoom around pointer", "Scroll wheel"),
                            ("Fit map", "Ctrl+0 / double-click"),
                            ("Rectangle / Lasso select", "Shift / Alt + drag"),
                            (
                                "Fit / Invert / Clear selection",
                                "Ctrl+Shift+0 / I / Ctrl+K",
                            ),
                            ("Undo / Redo selection", "Ctrl+Z / Ctrl+Shift+Z"),
                            ("Save plot PNG (2×)", "Ctrl+Shift+S"),
                            ("Export selected CSV", "Ctrl+Shift+E"),
                        ];
                        for (desc, key) in rows {
                            ui.horizontal(|ui| {
                                ui.label(desc);
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(
                                        RichText::new(key).monospace().size(11.5).color(ink.accent),
                                    );
                                });
                            });
                        }
                    });
            }
            Modal::Filter => {
                egui::Window::new("Filter Cells")
                    .open(&mut open)
                    .collapsible(false)
                    .default_size([320.0, 360.0])
                    .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                    .show(ctx, |ui| {
                        if let Some(c) = self.color.clone() {
                            ui.label(RichText::new(format!("Select by {}", c.title())).strong());
                            ui.horizontal(|ui| {
                                for m in [
                                    SelectionMode::Replace,
                                    SelectionMode::Add,
                                    SelectionMode::Intersect,
                                    SelectionMode::Subtract,
                                ] {
                                    ui.selectable_value(
                                        &mut self.selection_mode,
                                        m,
                                        match m {
                                            SelectionMode::Replace => "Replace",
                                            SelectionMode::Add => "Add",
                                            SelectionMode::Intersect => "Intersect",
                                            SelectionMode::Subtract => "Subtract",
                                        },
                                    );
                                }
                            });
                            ui.separator();
                            if c.is_categorical() {
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.filter_query)
                                        .hint_text("Search groups…"),
                                );
                                let fq = self.filter_query.to_ascii_lowercase();
                                ScrollArea::vertical().max_height(200.0).show(ui, |ui| {
                                    for g in &c.largest {
                                        if !fq.is_empty()
                                            && !g.name.to_ascii_lowercase().contains(&fq)
                                        {
                                            continue;
                                        }
                                        let mut on = self.filter_levels.contains(&g.id);
                                        if ui.checkbox(&mut on, &g.name).changed() {
                                            if on {
                                                self.filter_levels.insert(g.id);
                                            } else {
                                                self.filter_levels.remove(&g.id);
                                            }
                                        }
                                    }
                                });
                            } else {
                                ui.horizontal(|ui| {
                                    ui.label("Min:");
                                    ui.text_edit_singleline(&mut self.filter_low);
                                });
                                ui.horizontal(|ui| {
                                    ui.label("Max:");
                                    ui.text_edit_singleline(&mut self.filter_high);
                                });
                            }
                            ui.separator();
                            ui.horizontal(|ui| {
                                if ui.button("Apply filter").clicked() {
                                    let mut out = vec![0u8; c.values.len()];
                                    if c.is_categorical() {
                                        let mut allowed = vec![0u8; c.groups.len()];
                                        for &id in &self.filter_levels {
                                            if id < allowed.len() {
                                                allowed[id] = 1;
                                            }
                                        }
                                        filter_values(
                                            &c.values,
                                            0.0,
                                            0.0,
                                            Some(&allowed),
                                            &mut out,
                                        );
                                    } else if let (Ok(lo), Ok(hi)) = (
                                        self.filter_low.parse::<f32>(),
                                        self.filter_high.parse::<f32>(),
                                    ) && lo <= hi
                                    {
                                        filter_values(&c.values, lo, hi, None, &mut out);
                                    }
                                    self.apply_selection_mask(out);
                                    self.modal = None;
                                }
                                if ui.button("Cancel").clicked() {
                                    self.modal = None;
                                }
                            });
                        }
                    });
            }
        }
        if !open {
            self.modal = None;
        }
    }
}

impl CellglassApp {
    fn start_transfer(&mut self, entry: &Entry, preview: bool) {
        let cmd = if preview {
            WorkerCmd::DownloadPreview(entry.clone())
        } else {
            WorkerCmd::DownloadFull(entry.clone())
        };
        self.cancel.store(false, Ordering::Relaxed);
        if self.tx_cmd.send(cmd).is_err() {
            self.transfer_notice = Some("Download worker unavailable. Restart CellScope.".into());
            return;
        }
        self.transfer_notice = None;
        self.downloading_preview = preview;
        self.active_download_id = Some(entry.id.clone());
        self.progress = 0.0;
        self.busy = Some(format!("Connecting to CELLxGENE · {}", entry.name));
    }

    fn catalog_ui(&mut self, ui: &mut egui::Ui) {
        let ink = self.ink;
        ui.spacing_mut().item_spacing.y = 6.0;
        ui.spacing_mut().interact_size.y = 28.0;
        ui.add(
            egui::TextEdit::singleline(&mut self.catalog_search)
                .hint_text("Search datasets or collections")
                .desired_width(f32::INFINITY),
        );
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut self.filter_collection, None, "All datasets");
            for c in Collection::ALL {
                ui.selectable_value(&mut self.filter_collection, Some(c), c.name())
                    .on_hover_text(c.subtitle());
            }
        });
        if let Some(id) = &self.active_download_id {
            let stopping = self.cancel.load(Ordering::Relaxed);
            let action = if self.downloading_preview {
                "Cancel"
            } else {
                "Pause"
            };
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(!stopping, egui::Button::new(action))
                    .clicked()
                {
                    self.cancel.store(true, Ordering::Relaxed);
                }
                let state = if stopping {
                    "Stopping transfer…"
                } else if self.progress >= 1.0 {
                    "Verifying dataset…"
                } else {
                    self.busy.as_deref().unwrap_or("Connecting…")
                };
                ui.spinner();
                ui.add(egui::Label::new(crate::theme::section_title(state)).truncate());
            });
            if let Some(entry) = Catalog::entries().iter().find(|e| &e.id == id) {
                let total = if self.downloading_preview {
                    entry.preview().map_or(0, |p| p.bytes as u64)
                } else {
                    entry.bytes
                };
                let label = format!(
                    "{} / {}   ({:.1}%)",
                    crate::theme::format_bytes((self.progress * total as f64) as u64),
                    crate::theme::format_bytes(total),
                    self.progress * 100.0
                );
                ui.add(egui::ProgressBar::new(self.progress as f32).text(label));
            }
        } else if let Some(msg) = self.transfer_notice.clone() {
            ui.horizontal_wrapped(|ui| {
                if Icon::Close
                    .action(ui, "Dismiss", true, false, "Dismiss message")
                    .clicked()
                {
                    self.transfer_notice = None;
                }
                ui.label(msg);
            });
        }
        let q = self.catalog_search.trim().to_lowercase();
        let entries: Vec<_> = Catalog::entries()
            .iter()
            .filter(|e| {
                self.filter_collection.is_none_or(|c| e.source() == c)
                    && (q.is_empty() || e.full_title().to_lowercase().contains(&q))
            })
            .collect();
        ui.separator();
        ui.label(RichText::new(format!("{} datasets    ·    Map previews contain coordinates and annotations. Full files include expression data.", entries.len())).size(12.0).color(ink.sub));
        if entries.is_empty() {
            ui.label("No matches. Try another dataset name or select All datasets.");
        }
        let busy = self.busy.is_some() || self.active_download_id.is_some();
        egui::ScrollArea::vertical()
            .id_salt((
                "catalog",
                self.catalog_search.as_str(),
                self.filter_collection.map(|c| c.name()),
            ))
            .auto_shrink([false, false])
            .show_rows(ui, 64.0, entries.len(), |ui, rows| {
                for index in rows {
                    let entry = entries[index];
                    let partial = entry.retained_bytes();
                    let width = ui.available_width();
                    ui.allocate_ui_with_layout(
                        Vec2::new(width, 64.0),
                        Layout::left_to_right(Align::Center),
                        |ui| {
                            ui.allocate_ui_with_layout(
                                Vec2::new(width - 282.0, 60.0),
                                Layout::top_down(Align::LEFT),
                                |ui| {
                                    ui.spacing_mut().item_spacing.y = 1.0;
                                    ui.add(
                                        egui::Label::new(crate::theme::section_title(&entry.name))
                                            .truncate(),
                                    )
                                    .on_hover_text(entry.full_title());
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&entry.series).size(12.0).color(ink.sub),
                                        )
                                        .truncate(),
                                    );
                                    let size = if partial > 0 {
                                        format!(
                                            "{} of {} saved",
                                            crate::theme::format_bytes(partial),
                                            entry.size_label()
                                        )
                                    } else {
                                        entry.size_label()
                                    };
                                    let stats = format!(
                                        "{} cells   ·   {} genes   ·   {}",
                                        format_int(entry.cells),
                                        format_int(entry.features),
                                        size
                                    );
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&stats).size(12.0).color(ink.sub),
                                        )
                                        .truncate(),
                                    )
                                    .on_hover_text(stats);
                                },
                            );
                            ui.add_enabled_ui(!busy, |ui| {
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let local = entry.has_file();

                                    let (icon, label) = if local {
                                        (Icon::Open, "Open full")
                                    } else if partial > 0 {
                                        (Icon::Export, "Resume")
                                    } else {
                                        (Icon::Export, "Download")
                                    };
                                    if icon
                                        .action(
                                            ui,
                                            label,
                                            false,
                                            false,
                                            &format!("Full H5AD · {}", entry.size_label()),
                                        )
                                        .clicked()
                                    {
                                        if local {
                                            self.modal = None;
                                            self.open_path(entry.destination());
                                        } else {
                                            self.start_transfer(entry, false);
                                        }
                                    }
                                    if entry.has_preview() {
                                        if Icon::Open
                                            .action(ui, "Open map", false, false, "Open saved map")
                                            .clicked()
                                        {
                                            self.modal = None;
                                            self.open_path(entry.preview_dir());
                                        }
                                    } else if let Some(plan) = entry.preview()
                                        && ui
                                            .button(format!("Map · {}", plan.size_label()))
                                            .on_hover_text("Download map preview")
                                            .clicked()
                                    {
                                        self.start_transfer(entry, true);
                                    }
                                });
                            });
                        },
                    );
                }
            });
    }
}
