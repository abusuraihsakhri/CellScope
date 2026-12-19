use eframe::egui::{
    self, Align, Align2, Color32, CornerRadius, FontId, Layout, RichText, ScrollArea, Sense, Vec2,
};

use crate::theme::{Palette, format_sig};

use super::CellglassApp;

impl CellglassApp {
    pub(super) fn draw_heatmap(&mut self, ui: &mut egui::Ui) {
        let ink = self.ink;
        let Some(group) = self.grouping.clone() else { return };
        let top: Vec<_> = group.largest.iter().take(60).cloned().collect();
        egui::Frame::NONE
            .fill(ink.panel)
            .inner_margin(egui::Margin::symmetric(14, 8))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("MEAN BY {}", group.title().to_uppercase())).size(10.0).strong().color(ink.muted));
                    if group.largest.len() > 60 {
                        ui.label(RichText::new("60 largest groups").size(10.0).color(ink.sub));
                    }
                    ui.add_space(12.0);
                    let info_text = self
                        .heat_hover
                        .as_deref()
                        .unwrap_or(if self.dot_plot { "Size shows % nonzero" } else { "Color scaled per gene" });
                    ui.label(RichText::new(info_text).size(11.0).color(ink.sub));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button("✕").on_hover_text("Close heatmap").clicked() {
                            self.show_heat = false;
                        }
                        if ui.small_button("CSV").on_hover_text("Export summary as CSV").clicked() {
                            self.export_summary_csv();
                        }
                        let mode_lbl = if self.dot_plot { "Heatmap" } else { "Dot plot" };
                        if ui.small_button(mode_lbl).clicked() {
                            self.dot_plot = !self.dot_plot;
                        }
                        if self.selection.is_some() {
                            let scope_lbl = if self.heat_selected { "Selected" } else { "All cells" };
                            if ui.small_button(scope_lbl).clicked() {
                                self.summarize(!self.heat_selected);
                            }
                        }
                    });
                });
                ui.add_space(4.0);
                self.heat_hover = None;
                let max_h = (self.heat.len() as f32 * 22.0 + 28.0).min(156.0);
                ScrollArea::both().max_height(max_h).show(ui, |ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
                    // Header dots
                    ui.horizontal(|ui| {
                        ui.add_sized([82.0, 16.0], egui::Label::new(""));
                        for g in &top {
                            let (r, resp) = ui.allocate_exact_size(Vec2::new(19.0, 16.0), Sense::click());
                            ui.painter().circle_filled(r.center(), 4.5, Palette::group(g.id, self.style.light).to_color32());
                            if resp.hovered() {
                                self.heat_hover = Some(g.name.clone());
                            }
                            if resp.clicked() {
                                self.color = Some(group.clone());
                                self.focus = if self.focus == Some(g.id) { None } else { Some(g.id) };
                            }
                        }
                    });
                    let heat_rows = self.heat.clone();
                    for row in &heat_rows {
                        ui.horizontal(|ui| {
                            if ui
                                .add_sized([82.0, 17.0], egui::Button::new(RichText::new(row.feature.label()).size(11.0)).fill(Color32::TRANSPARENT))
                                .clicked()
                            {
                                self.show_gene(&row.feature);
                            }
                            for g in &top {
                                let mean = row.means[g.id];
                                let cnt = row.counts[g.id];
                                let frac = row.fractions[g.id];
                                let (r, resp) = ui.allocate_exact_size(Vec2::new(19.0, 17.0), Sense::click());
                                if cnt == 0 {
                                    ui.painter().text(r.center(), Align2::CENTER_CENTER, "−", FontId::proportional(9.0), ink.muted);
                                } else {
                                    let base = if mean < 0.0 { ink.warm_neg } else { ink.aqua };
                                    let alpha = (0.12 + 0.88 * (mean.abs() / row.span)) as f32;
                                    let fill = Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), (alpha * 255.0) as u8);
                                    if self.dot_plot {
                                        let rad = (8.0 * frac.sqrt() as f32).max(1.5);
                                        ui.painter().circle_filled(r.center(), rad, fill);
                                    } else {
                                        ui.painter().rect_filled(r, CornerRadius::same(2), fill);
                                    }
                                }
                                if resp.hovered() {
                                    self.heat_hover = Some(if cnt > 0 {
                                        format!("{} · {}  {}  ·  {:.1}% nonzero", g.name, row.feature.label(), format_sig(mean, 3), frac * 100.0)
                                    } else {
                                        format!("{} · No finite observations", g.name)
                                    });
                                }
                                if resp.clicked() {
                                    self.show_gene(&row.feature);
                                }
                            }
                        });
                    }
                });
            });
    }
}
