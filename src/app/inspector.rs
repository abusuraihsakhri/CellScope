use eframe::egui::{
    self, Align, Align2, Color32, CornerRadius, FontId, Layout, Pos2, Rect, RichText, ScrollArea,
    Sense, Vec2,
};

use crate::worker::WorkerCmd;
use crate::theme::{Palette, display_field, format_int, format_sig};

use super::{CellglassApp, InspectorTab, Modal};

fn tab_width(ui: &egui::Ui) -> f32 {
    ((ui.available_width() - ui.spacing().item_spacing.x) * 0.5).floor()
}

impl CellglassApp {
    pub(super) fn draw_inspector(&mut self, ui: &mut egui::Ui) {
        let ink = self.ink;
        egui::Frame::NONE
            .fill(ink.panel)
            .inner_margin(egui::Margin::symmetric(0, 0))
            .show(ui, |ui| {
                // Header
                egui::Frame::NONE.inner_margin(12.0).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(crate::theme::section_title("Color by"));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if let Some(ref m) = self.manifest
                                && m.layer_keys.len() > 1
                            {
                                egui::ComboBox::from_id_salt("layer_pick")
                                    .selected_text(&self.layer)
                                    .width(90.0)
                                    .show_ui(ui, |ui| {
                                        for l in &m.layer_keys {
                                            if ui.selectable_label(&self.layer == l, l).clicked() {
                                                self.layer = l.clone();
                                                self.index_present = m.index_plans.get(l).is_some_and(|p| p.is_present());
                                            }
                                        }
                                    });
                            }
                        });
                    });
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        let w = tab_width(ui);
                        if ui.add_sized([w, 26.0], egui::Button::selectable(self.inspector_tab == InspectorTab::Fields, "Annotations")).clicked() {
                            self.inspector_tab = InspectorTab::Fields;
                            if self.color.as_ref().is_some_and(|c| c.gene.is_some())
                                && let Some(g) = self.grouping.clone()
                            {
                                self.color = Some(g);
                            }
                        }
                        if ui.add_sized([w, 26.0], egui::Button::selectable(self.inspector_tab == InspectorTab::Genes, "Genes")).clicked() {
                            self.inspector_tab = InspectorTab::Genes;
                        }
                    });
                    ui.add_space(8.0);
                    if self.inspector_tab == InspectorTab::Fields {
                        if let Some(manifest) = self.manifest.clone() {
                            let selected = self
                                .color
                                .as_ref()
                                .filter(|c| c.gene.is_none())
                                .or(self.grouping.as_ref())
                                .map(|c| c.field.clone())
                                .unwrap_or_else(|| "__all__".to_string());
                            egui::ComboBox::from_id_salt("field_pick")
                                .selected_text(display_field(&selected))
                                .width(ui.available_width())
                                .show_ui(ui, |ui| {
                                    if ui.selectable_label(selected == "__all__", "All cells").clicked()
                                        && let Some(map) = self.map.clone()
                                    {
                                        let _ = self.tx_cmd.send(WorkerCmd::Annotate { field: "__all__".to_string(), map });
                                    }
                                    for f in &manifest.fields {
                                        if ui.selectable_label(&selected == f, display_field(f)).clicked()
                                            && let Some(map) = self.map.clone()
                                        {
                                            self.busy = Some(format!("Loading {}", display_field(f)));
                                            let _ = self.tx_cmd.send(WorkerCmd::Annotate { field: f.clone(), map });
                                        }
                                    }
                                });
                        }
                    } else {
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut self.gene_search)
                                .hint_text("Search gene name or ID…")
                                .desired_width(ui.available_width()),
                        );
                        if self.focus_gene_box {
                            resp.request_focus();
                            self.focus_gene_box = false;
                        }
                        if resp.changed() {
                            self.gene_results = self.lookup.matches(&self.gene_search);
                        }
                        if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))
                            && let Some(&idx) = self.gene_results.first()
                                && let Some(feat) = self.features.get(idx).cloned()
                            {
                                self.show_gene(&feat);
                            }
                    }
                });

                ui.separator();

                // Continuous color bar
                if let Some(ref c) = self.color
                    && !c.is_categorical()
                {
                    egui::Frame::NONE.inner_margin(egui::Margin::symmetric(12, 8)).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(c.title()).size(12.0).strong());
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if self.style.logarithmic {
                                    ui.label(RichText::new("log").size(10.0).color(ink.accent));
                                }
                            });
                        });
                        ui.add_space(4.0);
                        let (bar, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 10.0), Sense::hover());
                        let stops = Palette::gradient(self.style.light, self.style.scheme);
                        let steps = 5;
                        for s in 0..steps {
                            let x0 = bar.min.x + bar.width() * (s as f32 / steps as f32);
                            let x1 = bar.min.x + bar.width() * ((s + 1) as f32 / steps as f32);
                            let mut mesh = egui::Mesh::default();
                            let c0 = stops[s].to_color32();
                            let c1 = stops[s + 1].to_color32();
                            mesh.colored_vertex(Pos2::new(x0, bar.min.y), c0);
                            mesh.colored_vertex(Pos2::new(x1, bar.min.y), c1);
                            mesh.colored_vertex(Pos2::new(x1, bar.max.y), c1);
                            mesh.colored_vertex(Pos2::new(x0, bar.max.y), c0);
                            mesh.add_triangle(0, 1, 2);
                            mesh.add_triangle(0, 2, 3);
                            ui.painter().add(mesh);
                        }
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(format_sig(c.low as f64, 4)).size(10.5).color(ink.sub));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(RichText::new(format_sig(c.high as f64, 4)).size(10.5).color(ink.sub));
                            });
                        });
                    });
                    ui.separator();
                }

                // Body (Annotations legend OR Genes list)
                let reserve = if !self.pinned.is_empty() { 110.0 } else { 0.0 }
                    + if self.selection.is_some() { 40.0 } else { 0.0 };
                let body_h = (ui.available_height() - reserve).max(80.0);

                if self.inspector_tab == InspectorTab::Fields {
                    if let Some(group) = self.grouping.clone() {
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            ui.add_space(12.0);
                            ui.label(RichText::new(format!("{} groups", group.largest.len())).size(11.0).color(ink.sub));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.add_space(12.0);
                                if self.focus.is_some() {
                                    if ui.small_button("Show all").clicked() {
                                        self.focus = None;
                                    }
                                } else {
                                    ui.label(
                                        RichText::new(if self.selected_counts.is_empty() { "Cells" } else { "Selected" })
                                            .size(11.0)
                                            .color(ink.sub),
                                    );
                                }
                            });
                        });
                        if group.groups.len() > 24 {
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                ui.add_space(12.0);
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.group_search)
                                        .hint_text("Filter groups…")
                                        .desired_width(ui.available_width() - 12.0),
                                );
                            });
                        }
                        let q = self.group_search.to_ascii_lowercase();
                        let total_cells = if self.selected_counts.is_empty() {
                            group.values.len().max(1) as f32
                        } else {
                            self.selection_count.max(1) as f32
                        };
                        ScrollArea::vertical().id_salt("legend_scroll").max_height(body_h).show(ui, |ui| {
                            ui.add_space(4.0);
                            for g in &group.largest {
                                if !q.is_empty() && !g.name.to_ascii_lowercase().contains(&q) {
                                    continue;
                                }
                                let focused = self.focus == Some(g.id);
                                let muted = self.focus.is_some() && !focused;
                                let count = self.selected_counts.get(g.id).copied().unwrap_or(g.count);
                                let frac = (count as f32 / total_cells).clamp(0.0, 1.0);
                                let (r, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width() - 8.0, 24.0), Sense::click());
                                let row_r = r.translate(Vec2::new(4.0, 0.0));
                                let dot_col = Palette::group(g.id, self.style.light).to_color32();
                                // Subtle proportional abundance bar behind each legend row.
                                let bar_r = Rect::from_min_size(
                                    row_r.min,
                                    Vec2::new((row_r.width() * frac).max(2.0), row_r.height()),
                                );
                                let bar_alpha = if focused { 46 } else if muted { 10 } else { 20 };
                                ui.painter().rect_filled(
                                    bar_r,
                                    CornerRadius::same(4),
                                    Color32::from_rgba_unmultiplied(dot_col.r(), dot_col.g(), dot_col.b(), bar_alpha),
                                );
                                if focused || resp.hovered() {
                                    let bg = if focused {
                                        Color32::from_rgba_unmultiplied(120, 178, 255, 42)
                                    } else {
                                        Color32::from_rgba_unmultiplied(255, 255, 255, 14)
                                    };
                                    ui.painter().rect_filled(row_r, CornerRadius::same(5), bg);
                                }
                                ui.painter().circle_filled(Pos2::new(row_r.min.x + 12.0, row_r.center().y), 4.5, dot_col);
                                let txt_col = if muted { ink.muted } else { ink.text };
                                let mut name = egui::text::LayoutJob::simple_singleline(
                                    g.name.clone(), FontId::proportional(12.5), txt_col,
                                );
                                name.wrap = egui::text::TextWrapping::truncate_at_width((row_r.width() - 98.0).max(1.0));
                                let galley = ui.painter().layout_job(name);
                                let pos = Pos2::new(row_r.left() + 24.0, row_r.center().y - galley.size().y * 0.5);
                                if galley.elided {
                                    resp.clone().on_hover_text(&g.name);
                                }
                                ui.painter().galley(pos, galley, txt_col);
                                ui.painter().text(
                                    Pos2::new(row_r.max.x - 8.0, row_r.center().y),
                                    Align2::RIGHT_CENTER,
                                    format_int(count),
                                    FontId::monospace(10.5),
                                    ink.sub,
                                );
                                if resp.clicked() {
                                    if self.color.as_ref().map(|c| c.id) != Some(group.id) {
                                        self.color = Some(group.clone());
                                    }
                                    self.focus = if focused { None } else { Some(g.id) };
                                }
                            }
                        });
                    }
                } else if self.manifest.as_ref().is_some_and(|m| m.is_map_preview) {
                    egui::Frame::NONE.inner_margin(14.0).show(ui, |ui| {
                        ui.label(RichText::new("Map preview").strong());
                        ui.label(
                            RichText::new("This lightweight preview contains cell positions and selected annotations. Download the full H5AD from the catalog for gene expression.")
                                .size(12.0)
                                .color(ink.sub),
                        );
                        if ui.button("Open Catalog…").clicked() {
                            self.modal = Some(Modal::Library);
                        }
                    });
                } else if self.features.is_empty() {
                    egui::Frame::NONE.inner_margin(14.0).show(ui, |ui| {
                        ui.label(RichText::new("No expression matrix in this file.").size(12.0).color(ink.sub));
                    });
                } else {
                    let shown = self.gene_results.len();
                    ui.horizontal(|ui| {
                        ui.add_space(12.0);
                        ui.label(RichText::new(format!("{} genes", format_int(shown))).size(11.0).color(ink.sub));
                    });
                    ScrollArea::vertical().id_salt("genes_scroll").max_height(body_h).show(ui, |ui| {
                        let active_gene = self.color.as_ref().and_then(|c| c.gene);
                        let visible_genes: Vec<usize> = self.gene_results.iter().take(400).copied().collect();
                        for idx in visible_genes {
                            let Some(feat) = self.features.get(idx).cloned() else { continue };
                            let is_active = active_gene == Some(feat.id);
                            let is_pinned = self.pinned.iter().any(|p| p.id == feat.id);
                            ui.horizontal(|ui| {
                                ui.add_space(8.0);
                                let btn_w = ui.available_width() - 34.0;
                                if ui
                                    .add_sized([btn_w, 24.0], egui::Button::selectable(is_active, feat.label()))
                                    .on_hover_text(&feat.accession)
                                    .clicked()
                                {
                                    self.show_gene(&feat);
                                }
                                if ui
                                    .small_button(if is_pinned { "★" } else { "☆" })
                                    .on_hover_text(if is_pinned { "Unpin gene" } else { "Pin for heatmap comparison" })
                                    .clicked()
                                {
                                    self.toggle_pin(&feat);
                                }
                            });
                        }
                    });
                }

                // Pinned genes tray + Compare by cell type button
                if !self.pinned.is_empty() {
                    ui.separator();
                    egui::Frame::NONE.inner_margin(10.0).show(ui, |ui| {
                        ui.label(crate::theme::section_title(format!("Pinned ({})", self.pinned.len())));
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            let mut remove_id = None;
                            let pinned_clone = self.pinned.clone();
                            for f in &pinned_clone {
                                ui.horizontal(|ui| {
                                    if ui.small_button(f.label()).clicked() {
                                        self.show_gene(f);
                                    }
                                    if ui.small_button("×").clicked() {
                                        remove_id = Some(f.id);
                                    }
                                });
                            }
                            if let Some(rid) = remove_id {
                                self.pinned.retain(|f| f.id != rid);
                            }
                        });
                        ui.add_space(6.0);
                        if ui
                            .add_enabled(self.grouping.is_some(), egui::Button::new("Compare by cell type"))
                            .clicked()
                        {
                            self.summarize(false);
                        }
                    });
                }

                // Selection footer bar inside inspector
                if self.selection.is_some() {
                    ui.separator();
                    egui::Frame::NONE.inner_margin(10.0).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(format!("{} selected", format_int(self.selection_count))).size(12.0));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.small_button("✕").on_hover_text("Clear selection").clicked() {
                                    self.clear_selection();
                                }
                                if ui.small_button("Export").clicked() {
                                    self.export_selection_csv();
                                }
                            });
                        });
                    });
                }
            });
    }

    pub(super) fn draw_links_panel(&mut self, ui: &mut egui::Ui) {
        let ink = self.ink;
        egui::Frame::NONE.fill(ink.rail).inner_margin(12.0).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(crate::theme::section_title("Cell profile"));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.small_button("✕").clicked() {
                        self.show_links = false;
                    }
                });
            });
            ui.add_space(6.0);
            if let Some((row, ref name, ref genes)) = self.probed {
                ui.label(RichText::new(name).strong().size(12.5));
                ui.label(RichText::new(format!("Row #{}", format_int(row + 1))).size(11.0).color(ink.sub));
                if let Some(ref c) = self.color {
                    ui.label(RichText::new(format!("{}: {}", c.title(), c.description(row))).size(11.5).color(ink.aqua));
                }
                if let Some(ref m) = self.manifest
                    && !m.links.cells.is_empty()
                {
                    ui.add_space(6.0);
                    ui.label(crate::theme::section_title("Neighbor matrix (obsp)"));
                    egui::ComboBox::from_id_salt("cell_pair_pick")
                        .selected_text(&self.selected_cell_pair)
                        .width(ui.available_width())
                        .show_ui(ui, |ui| {
                            for p in &m.links.cells {
                                ui.selectable_value(&mut self.selected_cell_pair, p.clone(), p);
                            }
                        });
                    if !self.selected_cell_pair.is_empty()
                        && ui.small_button("Color by this cell's row").clicked()
                    {
                        self.busy = Some(format!("Reading {} · cell {}", self.selected_cell_pair, row + 1));
                        let _ = self.tx_cmd.send(WorkerCmd::ColorPairRow {
                            index: row,
                            layer: self.selected_cell_pair.clone(),
                        });
                    }
                }
                ui.separator();
                if genes.is_empty() {
                    ui.label(RichText::new("Click a cell while Profile is open to inspect its top expressed genes.").size(11.0).color(ink.sub));
                } else {
                    ScrollArea::vertical().id_salt("profile_scroll").show(ui, |ui| {
                        for (g, v) in genes {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(g).size(11.5));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(RichText::new(format_sig(*v as f64, 4)).size(11.0).monospace().color(ink.aqua));
                                });
                            });
                        }
                    });
                }
            } else {
                ui.label(RichText::new("Click any cell on the plot to inspect its metadata and expression profile.").size(11.5).color(ink.sub));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspector_does_not_expand_on_redraw() {
        for legacy in [true, false] {
            let ctx = egui::Context::default();
            crate::theme::apply_visuals(&ctx, false);
            let mut widths = Vec::new();
            for _ in 0..150 {
                let mut remaining = 0.0;
                let input = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1200.0, 800.0))),
                    ..Default::default()
                };
                let _ = ctx.run_ui(input, |ui| {
                    egui::Panel::right("inspector")
                        .default_size(270.0)
                        .min_size(220.0)
                        .frame(egui::Frame::NONE)
                        .show(ui, |ui| {
                            egui::Frame::NONE.inner_margin(12.0).show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    let w = if legacy {
                                        (ui.available_width() - 6.0) * 0.5
                                    } else {
                                        tab_width(ui)
                                    };
                                    for label in ["Annotations", "Genes"] {
                                        ui.add_sized([w, 26.0], egui::Button::selectable(false, label));
                                    }
                                });
                            });
                        });
                    remaining = ui.available_width();
                });
                widths.push(remaining);
            }
            eprintln!("legacy={legacy}: remaining width {} -> {}", widths[0], widths[149]);
            if !legacy {
                assert!(widths.iter().all(|w| (*w - widths[0]).abs() < 1.0));
            }
        }
    }
}
