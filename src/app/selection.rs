use std::sync::Arc;

use crate::atlas::SelectionMode;
use crate::kernels::{masked_bounds, merge_selection, tally_masked};
use crate::theme::format_int;

use super::{CellglassApp, SelectionSnapshot};

impl CellglassApp {
    pub(super) fn push_undo(&mut self) {
        self.undo_stack.push(SelectionSnapshot {
            mask: self.selection.clone(),
            mask_id: self.mask_id,
            count: self.selection_count,
            counts: self.selected_counts.clone(),
        });
        if self.undo_stack.len() > 30 {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
    }

    pub(super) fn apply_selection_mask(&mut self, mut next: Vec<u8>) {
        self.push_undo();
        let count = if let (Some(prev), mode) = (self.selection.as_deref(), self.selection_mode) {
            if mode == SelectionMode::Replace {
                next.iter().filter(|&&b| b != 0).count()
            } else {
                merge_selection(&mut next, prev, mode as i32)
            }
        } else {
            next.iter().filter(|&&b| b != 0).count()
        };
        if count == 0 {
            self.selection = None;
            self.mask_id = 0;
            self.selection_count = 0;
            self.selected_counts.clear();
            self.status = "Selection cleared".to_string();
        } else {
            self.mask_id = self.next_mask_id;
            self.next_mask_id += 1;
            self.selection = Some(Arc::new(next));
            self.selection_count = count;
            self.update_selected_counts();
            self.status = format!("{} cells selected", format_int(count));
        }
        if self.heat_selected {
            self.heat_selected = false;
            self.heat.clear();
            self.show_heat = false;
        }
    }

    pub(super) fn update_selected_counts(&mut self) {
        if let (Some(mask), Some(group)) = (self.selection.as_deref(), self.grouping.as_ref()) {
            self.selected_counts = tally_masked(&group.values, mask, group.groups.len());
        } else {
            self.selected_counts.clear();
        }
    }

    pub(super) fn clear_selection_internal(&mut self) {
        self.selection = None;
        self.mask_id = 0;
        self.selection_count = 0;
        self.selected_counts.clear();
        self.undo_stack.clear();
        self.redo_stack.clear();
    }

    pub(super) fn clear_selection(&mut self) {
        if self.selection.is_some() {
            self.push_undo();
        }
        self.selection = None;
        self.mask_id = 0;
        self.selection_count = 0;
        self.selected_counts.clear();
        self.status = "Selection cleared".to_string();
    }

    pub(super) fn undo_selection(&mut self) {
        if let Some(snap) = self.undo_stack.pop() {
            self.redo_stack.push(SelectionSnapshot {
                mask: self.selection.clone(),
                mask_id: self.mask_id,
                count: self.selection_count,
                counts: self.selected_counts.clone(),
            });
            self.selection = snap.mask;
            self.mask_id = snap.mask_id;
            self.selection_count = snap.count;
            self.selected_counts = snap.counts;
        }
    }

    pub(super) fn redo_selection(&mut self) {
        if let Some(snap) = self.redo_stack.pop() {
            self.undo_stack.push(SelectionSnapshot {
                mask: self.selection.clone(),
                mask_id: self.mask_id,
                count: self.selection_count,
                counts: self.selected_counts.clone(),
            });
            self.selection = snap.mask;
            self.mask_id = snap.mask_id;
            self.selection_count = snap.count;
            self.selected_counts = snap.counts;
        }
    }

    pub(super) fn invert_selection(&mut self) {
        let Some(ref cur) = self.selection else { return };
        let inv: Vec<u8> = cur.iter().map(|&b| if b == 0 { 1 } else { 0 }).collect();
        let prev_mode = self.selection_mode;
        self.selection_mode = SelectionMode::Replace;
        self.apply_selection_mask(inv);
        self.selection_mode = prev_mode;
    }

    pub(super) fn fit_selection(&mut self) {
        let (Some(mask), Some(map)) = (self.selection.as_deref(), self.map.as_ref()) else {
            return;
        };
        let xy = self.camera.projected_xy(map);
        let b = masked_bounds(&xy, mask);
        if !b.x0.is_finite() {
            return;
        }
        let target_w = b.width().max(map.width() * 0.002);
        let target_h = b.height().max(map.height() * 0.002);
        let zoom = (map.width() / target_w).min(map.height() / target_h).clamp(0.25, 2000.0);
        let c = b.center();
        let mc = map.center();
        self.camera.zoom = zoom;
        self.camera.offset = [c[0] - mc[0], c[1] - mc[1]];
    }
}
