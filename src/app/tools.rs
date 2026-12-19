use eframe::egui::{
    self, Button, FontFamily, FontId, Response, RichText, Ui, WidgetInfo, WidgetType,
};

// Segoe Fluent / MDL2 assets. Keep text available even on machines without these fonts.
#[derive(Clone, Copy)]
pub(super) enum Icon {
    Library = 0xe8f1,
    Inspector = 0xe8a1,
    Open = 0xe8b7,
    Catalog = 0xe8a9,
    Compare = 0xe7c4,
    Export = 0xe896,
    Sun = 0xe706,
    Moon = 0xe708,
    Pan = 0xe7c2,
    Rectangle = 0xe922,
    Lasso = 0xe924,
    Filter = 0xe71c,
    Fit = 0xe740,
    Profile = 0xe946,
    Labels = 0xe8ec,
    Display = 0xe790,
    Plus = 0xe710,
    Minus = 0xe738,
    Close = 0xe711,
    Help = 0xe9ce,
    Down = 0xe70d,
}

impl Icon {
    fn glyph(self, ui: &Ui, size: f32) -> Option<RichText> {
        let ch = char::from_u32(self as u32)?;
        let font = FontId::new(size, FontFamily::Name("Windows icons".into()));
        ui.fonts_mut(|fonts| fonts.has_glyph(&font, ch))
            .then(|| RichText::new(ch.to_string()).font(font))
    }

    fn button(self, ui: &Ui, label: &'static str, compact: bool) -> Button<'static> {
        let button = match self.glyph(ui, 16.0) {
            Some(icon) if compact => Button::new(icon),
            Some(icon) => Button::new((icon, label)),
            None => Button::new(label),
        };
        button
            .gap(6.0)
            .min_size(egui::vec2(32.0, 32.0))
            .frame_when_inactive(false)
    }

    pub(super) fn action(
        self,
        ui: &mut Ui,
        label: &'static str,
        compact: bool,
        selected: bool,
        tip: &str,
    ) -> Response {
        let response = ui.add(
            self.button(ui, label, compact)
                .selected(selected)
                .frame_when_inactive(selected),
        );
        response.widget_info(|| WidgetInfo::labeled(WidgetType::Button, response.enabled(), label));
        response.on_hover_text(tip)
    }

    pub(super) fn menu(
        self,
        ui: &mut Ui,
        label: &'static str,
        compact: bool,
        contents: impl FnOnce(&mut Ui),
    ) {
        let mut button = self.button(ui, label, compact);
        if !compact && let Some(arrow) = Icon::Down.glyph(ui, 10.0) {
            button = button.right_text(arrow);
        }
        let (response, _) =
            egui::containers::menu::MenuButton::from_button(button).ui(ui, contents);
        response.widget_info(|| WidgetInfo::labeled(WidgetType::Button, true, label));
        response.on_hover_text(label);
    }
}
