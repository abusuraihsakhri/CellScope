use super::tools::Icon;
use eframe::egui::{
    self, Align, Align2, Color32, CornerRadius, FontId, Id, Layout, Pos2, Rect, RichText, Sense,
    Stroke, StrokeKind, Vec2,
};

use crate::atlas::{Camera, Coloring, Rotation};
use crate::kernels::{Bounds, pick_point, select_polygon, select_rect};
use crate::renderer::SceneData;
use crate::worker::WorkerCmd;
use crate::theme::{Ink, display_map};

use super::{CellglassApp, PointerMode, Modal};

impl CellglassApp {
    pub(super) fn draw_map_toolbar(&mut self, ui: &mut egui::Ui) {
        let ink = self.ink;
        egui::Frame::NONE
            .fill(ink.panel)
            .inner_margin(egui::Margin::symmetric(12, 6))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                let compact = ui.available_width() < 790.0;
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    if let (Some(manifest), Some(map)) = (self.manifest.clone(), self.map.clone()) {
                        let current_label = map.label();
                        egui::ComboBox::from_id_salt("map_picker")
                            .selected_text(current_label)
                            .width(130.0)
                            .show_ui(ui, |ui| {
                                for spec in &manifest.maps {
                                    let sel = map.key == spec.key && map.depth.is_none();
                                    if ui.selectable_label(sel, display_map(&spec.key)).clicked() {
                                        self.busy = Some(format!("Loading {}", display_map(&spec.key)));
                                        let _ = self.tx_cmd.send(WorkerCmd::ChooseMap {
                                            key: spec.key.clone(),
                                            axes: (0, 1),
                                            z: None,
                                        });
                                    }
                                    if spec.dimensions >= 3 {
                                        let sel3 = map.key == spec.key && map.depth.is_some();
                                        let lbl = format!("{} 3D", display_map(&spec.key));
                                        if ui.selectable_label(sel3, lbl).clicked() {
                                            self.busy = Some(format!("Loading {} 3D", display_map(&spec.key)));
                                            let _ = self.tx_cmd.send(WorkerCmd::ChooseMap {
                                                key: spec.key.clone(),
                                                axes: (0, 1),
                                                z: Some(2),
                                            });
                                        }
                                    }
                                }
                                ui.separator();
                                if ui.button("Custom scatter…").clicked() {
                                    self.modal = Some(Modal::Scatter);
                                }
                            });
                    }

                    ui.separator();
                    for (mode, icon, label, tip) in [
                        (PointerMode::Pan, Icon::Pan, "Pan", "Drag to pan (orbit in 3D)"),
                        (PointerMode::Box, Icon::Rectangle, "Rect", "Rectangle select (or Shift+drag)"),
                        (PointerMode::Lasso, Icon::Lasso, "Lasso", "Lasso select (or Alt+drag)"),
                    ] {
                        if icon.action(ui, label, compact, self.tool == mode, tip)
                            .clicked()
                        {
                            self.tool = mode;
                        }
                    }

                    ui.separator();
                    if Icon::Filter.action(ui, "Filter", compact, false, "Filter cells by category or numeric range")
                        .clicked()
                        && let Some(ref c) = self.color {
                            self.filter_low = format!("{}", c.low);
                            self.filter_high = format!("{}", c.high);
                            self.filter_levels.clear();
                            if let Some(f) = self.focus {
                                self.filter_levels.insert(f);
                            }
                            self.modal = Some(Modal::Filter);
                        }
                    if Icon::Fit.action(ui, "Fit", compact, false, "Fit map (Ctrl+0)").clicked() {
                        self.camera = Camera::default();
                    }
                    if Icon::Profile.action(ui, "Profile", compact, self.show_links, "Cell profile (Ctrl+G)")
                        .clicked()
                    {
                        self.show_links = !self.show_links;
                    }

                    ui.separator();
                    {
                        let style_btn = Icon::Display.action(ui, "Display", compact, self.show_style_popover, "Display settings");
                        if style_btn.clicked() {
                            self.show_style_popover = !self.show_style_popover;
                        }
                        if self.show_style_popover {
                            let anchor = style_btn.rect.left_bottom();
                            egui::Area::new(Id::unique("style_popover"))
                                .fixed_pos(Pos2::new((anchor.x - 210.0).max(12.0), anchor.y + 6.0))
                                .order(egui::Order::Foreground)
                                .show(ui.ctx(), |ui| {
                                    egui::Frame::popup(ui.style())
                                        .fill(ink.panel)
                                        .stroke(Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 32)))
                                        .inner_margin(14.0)
                                        .show(ui, |ui| {
                                            ui.set_width(240.0);
                                            ui.horizontal(|ui| {
                                                ui.label(crate::theme::section_title("Display settings"));
                                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                    if Icon::Close.action(ui, "Close", true, false, "Close display settings").clicked() {
                                                        self.show_style_popover = false;
                                                    }
                                                });
                                            });
                                            ui.add_space(6.0);
                                            ui.add(egui::Slider::new(&mut self.style.size, 0.3..=3.5).text("Point size"));
                                            ui.add(egui::Slider::new(&mut self.style.alpha, 0.08..=1.0).text("Opacity"));
                                            ui.separator();
                                            ui.horizontal(|ui| {
                                                ui.label("Palette");
                                                ui.selectable_value(&mut self.style.scheme, 0, "Warm");
                                                ui.selectable_value(&mut self.style.scheme, 1, "Ocean");
                                            });
                                            ui.checkbox(&mut self.style.logarithmic, "Log color scale");
                                            ui.checkbox(&mut self.style.light, "Light canvas");
                                            ui.checkbox(&mut self.style.labels, "Group labels (Ctrl+L)");
                                            ui.checkbox(&mut self.style.hide_others, "Hide other cells");
                                            ui.checkbox(&mut self.style.individual_sprites, "Blend individual points");
                                        });
                                });
                        }
                        if Icon::Labels.action(ui, "Labels", compact, self.style.labels, "Group labels (Ctrl+L)")
                            .clicked()
                        {
                            self.style.labels = !self.style.labels;
                        }
                    }
                });
            });
    }

    pub(super) fn draw_plot_panel(&mut self, ui: &mut egui::Ui, slot: usize, color: Coloring, is_primary: bool) {
        let Some(map) = self.map.clone() else {
            ui.centered_and_justified(|ui| {
                ui.label(RichText::new("Open an H5AD or Zarr dataset to begin").color(self.ink.sub));
            });
            return;
        };

        let avail = ui.available_size();
        if avail.x < 20.0 || avail.y < 20.0 {
            return;
        }
        if is_primary {
            self.last_plot_size = avail;
        }
        let (rect, response) = ui.allocate_exact_size(avail, Sense::click_and_drag());
        let ppp = ui.ctx().pixels_per_point();
        let px_w = (rect.width() * ppp).round().max(8.0) as u32;
        let px_h = (rect.height() * ppp).round().max(8.0) as u32;

        // Render GPU scene into cached offscreen texture.
        if let (Some(gpu), Some(rs)) = (self.gpu.as_ref(), self.render_state.as_ref()) {
            let scene = SceneData {
                slot,
                map: map.clone(),
                color: color.clone(),
                mask: self.selection.clone(),
                mask_id: self.mask_id,
                focus: self.focus.map(|f| f as i32).unwrap_or(-1),
                style: self.style,
                camera: self.camera,
            };
            let tex_id = gpu.render_to_egui(rs, &scene, px_w, px_h, ppp);
            ui.painter().image(
                tex_id,
                rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        }

        // Handle scroll zoom centered on pointer.
        if response.hovered() {
            let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll_y.abs() > 0.1 {
                let ptr = ui.input(|i| i.pointer.hover_pos()).unwrap_or(rect.center());
                let local = ptr - rect.min;
                let factor = (scroll_y * 0.0045).clamp(-0.4, 0.4).exp();
                self.camera.magnify(factor, local.x, local.y, &map, rect.width(), rect.height());
            }
        }

        // Double click to reset camera.
        if response.double_clicked() {
            self.camera = Camera::default();
        }

        // Drag handling (pan / 3D orbit / box / lasso).
        let (shift, alt, ctrl) = ui.input(|i| (i.modifiers.shift, i.modifiers.alt, i.modifiers.ctrl));
        if response.drag_started()
            && let Some(pos) = ui.input(|i| i.pointer.press_origin())
        {
            self.drag_active = true;
            self.drag_start = pos;
            self.drag_origin_cam = self.camera;
            self.drag_mode = if shift {
                PointerMode::Box
            } else if alt {
                PointerMode::Lasso
            } else {
                self.tool
            };
            self.drag_turning = map.depth.is_some() && self.drag_mode == PointerMode::Pan && !ctrl;
            self.lasso_path.clear();
            self.lasso_path.push(pos);
        }
        if self.drag_active && response.dragged()
            && let Some(cur) = ui.input(|i| i.pointer.hover_pos()) {
                match self.drag_mode {
                    PointerMode::Pan => {
                        let dx = cur.x - self.drag_start.x;
                        let dy = cur.y - self.drag_start.y;
                        if self.drag_turning {
                            self.camera.yaw = self.drag_origin_cam.yaw + dx * 0.009;
                            self.camera.pitch = (self.drag_origin_cam.pitch + dy * 0.009)
                                .clamp(-std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2);
                        } else {
                            let l0 = self.drag_start - rect.min;
                            let l1 = cur - rect.min;
                            let w0 = self.drag_origin_cam.world(l0.x, l0.y, &map, rect.width(), rect.height());
                            let w1 = self.drag_origin_cam.world(l1.x, l1.y, &map, rect.width(), rect.height());
                            self.camera.offset = [
                                self.drag_origin_cam.offset[0] + w0[0] - w1[0],
                                self.drag_origin_cam.offset[1] + w0[1] - w1[1],
                            ];
                        }
                    }
                    PointerMode::Box => {
                        self.lasso_path = vec![self.drag_start, cur];
                    }
                    PointerMode::Lasso => {
                        if self.lasso_path.last().is_none_or(|p| p.distance(cur) >= 4.0) {
                            self.lasso_path.push(cur);
                        }
                    }
                }
            }
        if self.drag_active && response.drag_stopped() {
            if self.drag_mode != PointerMode::Pan && self.lasso_path.len() >= 2 {
                let world_pts: Vec<[f32; 2]> = self
                    .lasso_path
                    .iter()
                    .map(|p| {
                        let l = *p - rect.min;
                        self.drag_origin_cam.world(l.x, l.y, &map, rect.width(), rect.height())
                    })
                    .collect();
                let mut box_b = Bounds {
                    x0: world_pts[0][0],
                    y0: world_pts[0][1],
                    x1: world_pts[0][0],
                    y1: world_pts[0][1],
                };
                for p in &world_pts {
                    box_b.x0 = box_b.x0.min(p[0]);
                    box_b.y0 = box_b.y0.min(p[1]);
                    box_b.x1 = box_b.x1.max(p[0]);
                    box_b.y1 = box_b.y1.max(p[1]);
                }
                let xy = self.drag_origin_cam.projected_xy(&map);
                let focus = self.focus.map(|f| f as i32).unwrap_or(-1);
                let mut mask = vec![0u8; map.cells()];
                if self.drag_mode == PointerMode::Box {
                    select_rect(&xy, box_b, &color.values, focus, &mut mask);
                } else {
                    select_polygon(&xy, &world_pts, box_b, &color.values, focus, &mut mask);
                }
                self.apply_selection_mask(mask);
            }
            self.drag_active = false;
            self.lasso_path.clear();
        }

        // Single-click cell inspection.
        if response.clicked()
            && !self.drag_active
            && let Some(pos) = response.interact_pointer_pos()
        {
            let l = pos - rect.min;
            let world = self.camera.world(l.x, l.y, &map, rect.width(), rect.height());
            let radius = 10.0 / self.camera.scale(&map, rect.width(), rect.height());
            let xy = self.camera.projected_xy(&map);
            let focus = self.focus.map(|f| f as i32).unwrap_or(-1);
            if let Some(hit) = pick_point(&xy, world[0], world[1], radius, &color.values, focus, self.selection.as_deref().map(|m| m.as_slice())) {
                let _ = self.tx_cmd.send(WorkerCmd::InspectCell {
                    row: hit,
                    layer: self.layer.clone(),
                    want_profile: self.show_links,
                });
            }
        }

        // Selection overlay (rect / lasso).
        if self.drag_active && self.drag_mode != PointerMode::Pan && self.lasso_path.len() >= 2 {
            let stroke = Stroke::new(1.5, Ink::AQUA);
            let fill = Color32::from_rgba_unmultiplied(84, 216, 197, 28);
            if self.drag_mode == PointerMode::Box {
                let r = Rect::from_two_pos(self.lasso_path[0], self.lasso_path[1]);
                ui.painter().rect(r, 0.0, fill, stroke, StrokeKind::Inside);
            } else {
                let mut closed = self.lasso_path.clone();
                closed.push(closed[0]);
                ui.painter().add(egui::Shape::line(closed, stroke));
            }
        }

        // Group labels overlay at centroids.
        if self.style.labels && color.is_categorical() {
            let fg = if self.style.light {
                Color32::from_rgb(20, 26, 38)
            } else {
                Color32::from_rgb(242, 246, 252)
            };
            let bg = if self.style.light {
                Color32::from_rgba_unmultiplied(255, 255, 255, 190)
            } else {
                Color32::from_rgba_unmultiplied(15, 21, 34, 190)
            };
            for g in color.largest.iter().take(32) {
                if let Some(f) = self.focus
                    && f != g.id
                {
                    continue;
                }
                let p2 = self.camera.project_point(g.center, g.z, &map);
                let sp = self.camera.screen(p2, &map, rect.width(), rect.height());
                let pos = Pos2::new(rect.min.x + sp[0], rect.min.y + sp[1]);
                if !rect.shrink(16.0).contains(pos) {
                    continue;
                }
                let galley = ui.painter().layout_no_wrap(g.name.clone(), FontId::proportional(10.5), fg);
                let chip = Rect::from_center_size(pos, galley.size() + Vec2::new(8.0, 4.0));
                ui.painter().rect_filled(chip, CornerRadius::same(4), bg);
                ui.painter().galley(chip.min + Vec2::new(4.0, 2.0), galley, fg);
            }
        }

        // Top-left title badge when comparing side-by-side.
        if self.comparison.is_some() {
            let badge_pos = rect.min + Vec2::new(12.0, 10.0);
            let galley = ui.painter().layout_no_wrap(color.title(), FontId::proportional(12.0), Ink::TEXT);
            let r = Rect::from_min_size(badge_pos, galley.size() + Vec2::new(14.0, 8.0));
            ui.painter().rect_filled(r, CornerRadius::same(6), Color32::from_rgba_unmultiplied(18, 25, 38, 215));
            ui.painter().galley(r.min + Vec2::new(7.0, 4.0), galley, Ink::TEXT);
        }

        // Custom scatter axis labels.
        if let Some(ref sc) = map.scatter {
            let fg = if self.style.light { Color32::from_rgb(40, 48, 62) } else { Ink::SUB };
            ui.painter().text(
                Pos2::new(rect.center().x, rect.max.y - 12.0),
                Align2::CENTER_CENTER,
                &sc.x.title,
                FontId::proportional(11.5),
                fg,
            );
            ui.painter().text(
                Pos2::new(rect.min.x + 12.0, rect.min.y + 18.0),
                Align2::LEFT_CENTER,
                format!("↑ {}", sc.y.title),
                FontId::proportional(11.5),
                fg,
            );
        }

        // 3D Axis compass overlay.
        if let Some(ref d) = map.depth
            && is_primary
        {
            let center = Pos2::new(rect.min.x + 48.0, rect.max.y - 48.0);
            ui.painter().circle_filled(center, 36.0, Color32::from_rgba_unmultiplied(20, 27, 42, 220));
            ui.painter().circle_stroke(center, 36.0, Stroke::new(1.0, Ink::HAIRLINE));
            let rot = Rotation::new(&self.camera, d);
            let names = [map.axes.0 + 1, map.axes.1 + 1, d.axis + 1];
            let cols = [Color32::from_rgb(255, 153, 144), Ink::AQUA, Ink::ACCENT];
            let mut order = [0usize, 1, 2];
            order.sort_by(|&a, &b| rot.front[a].total_cmp(&rot.front[b]));
            for i in order {
                let x = rot.right[i];
                let y = -rot.up[i];
                let tip = Pos2::new(center.x + x * 21.0, center.y + y * 21.0);
                let lbl = Pos2::new(center.x + x * 29.0, center.y + y * 29.0);
                let c = cols[i];
                ui.painter().line_segment([center, tip], Stroke::new(2.0, c));
                ui.painter().circle_filled(tip, 2.5, c);
                ui.painter().text(lbl, Align2::CENTER_CENTER, names[i].to_string(), FontId::monospace(9.5), c);
            }
        }

        if is_primary && rect.width() > 200.0 && rect.height() > 80.0 {
            let size = Vec2::new(176.0, 38.0);
            let controls = Rect::from_min_size(rect.max - size - Vec2::splat(12.0), size);
            ui.painter().rect_filled(controls, CornerRadius::same(6), self.ink.panel);
            ui.painter().rect_stroke(controls, CornerRadius::same(6), Stroke::new(1.0, self.ink.hairline), StrokeKind::Inside);
            ui.scope_builder(egui::UiBuilder::new().max_rect(controls.shrink(3.0)), |ui| {
                ui.horizontal_centered(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    if Icon::Minus.action(ui, "-", true, false, "Zoom out").clicked() {
                        self.camera.zoom = (self.camera.zoom / 1.35).clamp(0.25, 2000.0);
                    }
                    ui.add_sized([66.0, 32.0], egui::Label::new(
                        RichText::new(format!("{:.0}%", self.camera.zoom * 100.0)).size(12.0).monospace()
                    ));
                    if Icon::Plus.action(ui, "+", true, false, "Zoom in").clicked() {
                        self.camera.zoom = (self.camera.zoom * 1.35).clamp(0.25, 2000.0);
                    }
                    if Icon::Fit.action(ui, "Fit", true, false, "Fit map (Ctrl+0)").clicked() {
                        self.camera = Camera::default();
                    }
                });
            });
        }
    }

    pub(super) fn draw_plots_area(&mut self, ui: &mut egui::Ui) {
        let ink = self.ink;
        let Some(active_color) = self.color.clone() else {
            ui.centered_and_justified(|ui| {
                if self.busy.is_some() {
                    ui.spinner();
                } else {
                    ui.label(RichText::new("No dataset loaded").color(ink.sub));
                }
            });
            return;
        };
        if let Some(comp) = self.comparison.clone() {
            let half_w = (ui.available_width() - 4.0) * 0.5;
            let h = ui.available_height();
            ui.horizontal(|ui| {
                ui.allocate_ui(Vec2::new(half_w, h), |ui| {
                    self.draw_plot_panel(ui, 1, comp, false);
                });
                ui.separator();
                ui.allocate_ui(Vec2::new(half_w, h), |ui| {
                    self.draw_plot_panel(ui, 0, active_color, true);
                });
            });
        } else {
            self.draw_plot_panel(ui, 0, active_color, true);
        }
    }
}
