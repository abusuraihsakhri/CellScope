use eframe::egui::{self, Color32, CornerRadius, Stroke, Visuals};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rgba(pub [f32; 4]);

impl Rgba {
    pub const fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self([r, g, b, a])
    }

    pub const fn hex(bits: u32) -> Self {
        Self([
            ((bits >> 16) & 0xFF) as f32 / 255.0,
            ((bits >> 8) & 0xFF) as f32 / 255.0,
            (bits & 0xFF) as f32 / 255.0,
            1.0,
        ])
    }

    pub fn to_color32(self) -> Color32 {
        Color32::from_rgba_unmultiplied(
            (self.0[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.0[1].clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.0[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.0[3].clamp(0.0, 1.0) * 255.0).round() as u8,
        )
    }

    pub fn as_array(self) -> [f32; 4] {
        self.0
    }
}

pub struct Palette;

impl Palette {
    pub const DARK: Rgba = Rgba::new(0.061, 0.086, 0.133, 1.0);
    pub const LIGHT: Rgba = Rgba::new(0.978, 0.981, 0.99, 1.0);

    pub const HUES: [u32; 32] = [
        0x54D8C5, 0x9AB2FF, 0xF7CF62, 0xFF9281, 0xBA98FF, 0x68BDF7, 0xE78ACC, 0xA3D77C,
        0xF4AC5C, 0x7CE2F3, 0x8A99FC, 0xE992AA, 0xA6E3CC, 0xEFDA9C, 0xCE94EF, 0x5EBCC3,
        0xED727F, 0xF7C278, 0x6AABFF, 0xD6D974, 0x9987E7, 0x77C798, 0xC38C71, 0xBFBBF9,
        0xC881B1, 0xC1EAEC, 0x94A5BC, 0xF199CC, 0x93D8FB, 0xCFAB89, 0xF6AA87, 0xCBC7EB,
    ];

    pub const WARM: [u32; 6] = [0x344563, 0x4C66B6, 0x9B71D9, 0xEB86A2, 0xFCAD69, 0xFCE986];
    pub const OCEAN: [u32; 6] = [0x314563, 0x4559A6, 0x447FBF, 0x47BAAE, 0x9AE497, 0xF9ED8C];
    pub const ROSE: [u32; 6] = [0xECEAF8, 0xC2BAEB, 0x8387D1, 0x954A9B, 0xBB426D, 0x901138];

    pub fn group(i: usize, light: bool) -> Rgba {
        let mut c = if i < Self::HUES.len() {
            Rgba::hex(Self::HUES[i])
        } else {
            let hue = ((i as f64) * 0.618_033_988_749_895).fract();
            let sat = 0.48 + 0.10 * ((i % 3) as f64);
            let val = 0.83 + 0.07 * ((i % 3) as f64);
            hsv_to_rgba(hue as f32, sat as f32, val as f32)
        };
        if light {
            c = Rgba::new(
                (c.0[0] * 1.05 - 0.21).max(0.0),
                (c.0[1] * 1.05 - 0.23).max(0.0),
                (c.0[2] * 1.05 - 0.19).max(0.0),
                1.0,
            );
        }
        c
    }

    pub fn gradient(light: bool, scheme: i32) -> [Rgba; 6] {
        let src = if light && scheme == 0 {
            &Self::ROSE
        } else if scheme == 1 {
            &Self::OCEAN
        } else {
            &Self::WARM
        };
        src.map(Rgba::hex)
    }
}

fn hsv_to_rgba(h: f32, s: f32, v: f32) -> Rgba {
    let h6 = (h.rem_euclid(1.0)) * 6.0;
    let sector = h6.floor() as i32;
    let f = h6 - sector as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    let (r, g, b) = match sector % 6 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    Rgba::new(r, g, b, 1.0)
}

/// Cellglass dark UI ink tokens.
#[derive(Clone, Copy)]
pub struct Ink {
    pub bg: Color32,
    pub toolbar: Color32,
    pub rail: Color32,
    pub panel: Color32,
    pub surface: Color32,
    pub hairline: Color32,
    pub text: Color32,
    pub sub: Color32,
    pub muted: Color32,
    pub accent: Color32,
    pub aqua: Color32,
    pub warm_neg: Color32,
}

impl Ink {
    pub const LIGHT: Self = Self {
        bg: Color32::from_rgb(249, 250, 252),
        toolbar: Color32::from_rgb(244, 246, 249),
        rail: Color32::from_rgb(246, 247, 249),
        panel: Color32::from_rgb(255, 255, 255),
        surface: Color32::from_rgb(235, 239, 244),
        hairline: Color32::from_rgb(200, 207, 216),
        text: Color32::from_rgb(26, 33, 43),
        sub: Color32::from_rgb(68, 81, 99),
        muted: Color32::from_rgb(87, 99, 116),
        accent: Color32::from_rgb(0, 87, 166),
        aqua: Color32::from_rgb(0, 106, 95),
        warm_neg: Color32::from_rgb(167, 52, 22),
    };
    pub const DARK: Self = Self {
        bg: Self::BG,
        toolbar: Self::TOOLBAR,
        rail: Self::RAIL,
        panel: Self::PANEL,
        surface: Self::SURFACE,
        hairline: Self::HAIRLINE,
        text: Self::TEXT,
        sub: Self::SUB,
        muted: Self::MUTED,
        accent: Self::ACCENT,
        aqua: Self::AQUA,
        warm_neg: Self::WARM_NEG,
    };
    pub const BG: Color32 = Color32::from_rgb(16, 22, 34);
    pub const TOOLBAR: Color32 = Color32::from_rgb(35, 39, 46);
    pub const RAIL: Color32 = Color32::from_rgb(26, 30, 36);
    pub const PANEL: Color32 = Color32::from_rgb(31, 35, 42);
    pub const SURFACE: Color32 = Color32::from_rgb(44, 49, 58);
    pub const HAIRLINE: Color32 = Color32::from_rgb(65, 71, 81);
    pub const TEXT: Color32 = Color32::from_rgb(236, 241, 249);
    pub const SUB: Color32 = Color32::from_rgb(148, 163, 188);
    pub const MUTED: Color32 = Color32::from_rgb(160, 172, 187);
    pub const ACCENT: Color32 = Color32::from_rgb(120, 178, 255);
    pub const AQUA: Color32 = Color32::from_rgb(84, 216, 197);
    pub const WARM_NEG: Color32 = Color32::from_rgb(247, 151, 122);
    pub const HEART: Color32 = Color32::from_rgb(255, 145, 140);
    pub const LUNG: Color32 = Color32::from_rgb(81, 213, 195);
    pub const TABULA: Color32 = Color32::from_rgb(148, 175, 255);
    pub const RETINA: Color32 = Color32::from_rgb(252, 181, 121);
}

pub fn apply_visuals(ctx: &egui::Context, light: bool) -> Ink {
    let ink = if light { Ink::LIGHT } else { Ink::DARK };
    ctx.set_theme(if light { egui::Theme::Light } else { egui::Theme::Dark });
    let mut v = if light { Visuals::light() } else { Visuals::dark() };
    v.panel_fill = ink.panel;
    v.window_fill = ink.rail;
    v.extreme_bg_color = ink.bg;
    v.code_bg_color = ink.surface;
    v.window_stroke = Stroke::new(1.0, ink.hairline);
    v.window_corner_radius = CornerRadius::same(6);
    v.menu_corner_radius = CornerRadius::same(4);
    v.selection.bg_fill = if light { Color32::from_rgb(207, 229, 252) } else { Color32::from_rgb(47, 73, 105) };
    v.selection.stroke = Stroke::new(1.0, ink.accent);
    v.override_text_color = Some(ink.text);
    v.weak_text_color = Some(ink.muted);
    v.hyperlink_color = ink.accent;
    v.widgets.noninteractive.bg_fill = ink.panel;
    v.widgets.noninteractive.weak_bg_fill = ink.panel;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, ink.hairline);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, ink.text);
    let hover = if light { Color32::from_rgb(226, 237, 248) } else { Color32::from_rgb(53, 64, 78) };
    for (widget, fill, border) in [
        (&mut v.widgets.inactive, ink.surface, ink.hairline),
        (&mut v.widgets.hovered, hover, ink.accent),
        (&mut v.widgets.active, v.selection.bg_fill, ink.accent),
        (&mut v.widgets.open, v.selection.bg_fill, ink.accent),
    ] {
        widget.bg_fill = fill;
        widget.weak_bg_fill = fill;
        widget.bg_stroke = Stroke::new(1.0, border);
        widget.fg_stroke = Stroke::new(1.0, ink.text);
        widget.corner_radius = CornerRadius::same(4);
    }
    v.widgets.hovered.expansion = 0.0;
    v.widgets.active.expansion = 0.0;
    ctx.set_visuals(v);
    ctx.all_styles_mut(|style| {
        style.spacing.button_padding = egui::vec2(7.0, 4.0);
    });
    ink
}

pub fn section_title(text: impl Into<String>) -> egui::RichText {
    egui::RichText::new(text).size(13.0).family(egui::FontFamily::Name("Section".into()))
}

pub fn load_native_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let mut loaded_ui = false;
    for path in [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\seguisb.ttf",
    ] {
        if let Ok(bytes) = std::fs::read(path)
            && path.ends_with("segoeui.ttf")
        {
            fonts.font_data.insert(
                "segoe_ui".to_owned(),
                std::sync::Arc::new(egui::FontData::from_owned(bytes)),
            );
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .insert(0, "segoe_ui".to_owned());
            loaded_ui = true;
            break;
        }
    }
    if loaded_ui
        && let Ok(bytes) = std::fs::read(r"C:\Windows\Fonts\consola.ttf")
    {
        fonts.font_data.insert(
            "consolas".to_owned(),
            std::sync::Arc::new(egui::FontData::from_owned(bytes)),
        );
        fonts
            .families
            .entry(egui::FontFamily::Monospace)
            .or_default()
            .insert(0, "consolas".to_owned());
    }
    let mut headings = fonts.families[&egui::FontFamily::Proportional].clone();
    if let Ok(bytes) = std::fs::read(r"C:\Windows\Fonts\seguisb.ttf") {
        fonts.font_data.insert("semibold".into(), egui::FontData::from_owned(bytes).into());
        headings.insert(0, "semibold".into());
    }
    fonts.families.insert(egui::FontFamily::Name("Section".into()), headings);
    // Prefer the local Windows 11 icon face, with Windows 10 support.
    let mut icons = Vec::new();
    for name in ["SegoeIcons", "segmdl2"] {
        if let Ok(bytes) = std::fs::read(format!(r"C:\Windows\Fonts\{name}.ttf")) {
            fonts.font_data.insert(name.into(), egui::FontData::from_owned(bytes).into());
            icons.push(name.to_owned());
        }
    }
    icons.extend(fonts.families[&egui::FontFamily::Proportional].clone());
    fonts.families.insert(egui::FontFamily::Name("Windows icons".into()), icons);
    ctx.set_fonts(fonts);
}

pub fn format_int(n: usize) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

pub fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1000.0;
    const MB: f64 = 1_000_000.0;
    const GB: f64 = 1_000_000_000.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.0} KB", b / KB)
    } else {
        format!("{} B", bytes)
    }
}

pub fn format_sig(x: f64, digits: usize) -> String {
    if !x.is_finite() {
        return "NaN".to_string();
    }
    if x == 0.0 {
        return "0".to_string();
    }
    let abs = x.abs();
    if !(1e-3..1e6).contains(&abs) {
        return format!("{:.prec$e}", x, prec = digits.saturating_sub(1));
    }
    let mag = abs.log10().floor() as i32;
    let decimals = (digits as i32 - 1 - mag).max(0) as usize;
    let s = format!("{:.prec$}", x, prec = decimals);
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

pub fn display_map(name: &str) -> String {
    let s = name.strip_prefix("X_").unwrap_or(name);
    if s.eq_ignore_ascii_case("tsne") {
        return "t-SNE".to_string();
    }
    s.replace('_', " ").to_uppercase()
}

pub fn display_field(name: &str) -> String {
    match name {
        "__all__" => "All cells".to_string(),
        "n_genes" => "Genes detected".to_string(),
        "n_counts" => "Total counts".to_string(),
        "cell_states" => "Cell state".to_string(),
        "percent_mito" => "Mitochondrial fraction".to_string(),
        _ => {
            let mut chars = name.chars();
            match chars.next() {
                Some(c) => {
                    let mut out = c.to_uppercase().to_string();
                    out.push_str(&chars.as_str().replace('_', " "));
                    out
                }
                None => String::new(),
            }
        }
    }
}

/// Procedurally render the Cellglass icon (matching Tools/Icon.swift).
pub fn generate_app_icon(size: u32) -> eframe::egui::IconData {
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    let s = size as f32 / 1024.0;
    let dot_colors = [0xFBC17Du32, 0xFB999A, 0xB69DF6, 0x7AB7FF, 0x5FDFD2, 0x96F4D4];

    // Precompute C-shaped dot centers.
    let mut dots: Vec<(f32, f32, f32, [f32; 3])> = Vec::new();
    let rings = if size < 64 { 2 } else { 5 };
    for ring in 0..rings {
        let radius = if size < 64 {
            204.0 + ring as f32 * 105.0
        } else {
            156.0 + ring as f32 * 48.0
        };
        let count = (if size < 64 { 9 } else { 18 }) + ring * 3;
        for j in 0..count {
            let u = j as f32 / (count - 1) as f32;
            let a = (0.215 + u * 1.57 + 0.022 * (ring as f32 * 2.0 + u * 8.0).sin())
                * std::f32::consts::PI;
            let x = 500.0 + radius * a.cos();
            let y = 512.0 - radius * a.sin();
            let r = ((if size < 64 { 84.0 } else { 42.0 }) - ring as f32 * 2.0) * 0.5;
            let c = Rgba::hex(dot_colors[((u * 5.6) as usize).min(5)]).0;
            dots.push((x, y, r, [c[0], c[1], c[2]]));
        }
    }
    let center_c = Rgba::hex(0xE4F9FF).0;
    dots.push((503.0, 512.0, 52.0, [center_c[0], center_c[1], center_c[2]]));

    for py in 0..size {
        for px in 0..size {
            let x = (px as f32 + 0.5) / s;
            let y = (py as f32 + 0.5) / s;
            // Signed distance to rounded rect (95,95)-(929,929), radius 194.
            let rx = (x - 512.0).abs() - (417.0 - 194.0);
            let ry = (y - 512.0).abs() - (417.0 - 194.0);
            let outside = (rx.max(0.0).powi(2) + ry.max(0.0).powi(2)).sqrt();
            let inside = rx.max(ry).min(0.0);
            let sd = outside + inside - 194.0;
            let bg_alpha = (0.5 - sd * s).clamp(0.0, 1.0);
            if bg_alpha <= 0.0 {
                continue;
            }
            let t = ((1024.0 - y) / 1024.0 * 0.75 + x / 1024.0 * 0.25).clamp(0.0, 1.0);
            let c0 = Rgba::hex(0x11172E).0;
            let c1 = Rgba::hex(0x2E4260).0;
            let mut r = c0[0] + (c1[0] - c0[0]) * t;
            let mut g = c0[1] + (c1[1] - c0[1]) * t;
            let mut b = c0[2] + (c1[2] - c0[2]) * t;

            // Subtle border stroke.
            let border = (1.0 - (sd.abs() - 2.0).max(0.0) * 0.35).clamp(0.0, 1.0) * 0.55;
            let bc = Rgba::hex(0x9AC6FF).0;
            r = r * (1.0 - border) + bc[0] * border;
            g = g * (1.0 - border) + bc[1] * border;
            b = b * (1.0 - border) + bc[2] * border;

            for &(dx, dy, dr, dc) in &dots {
                let d = ((x - dx).powi(2) + (y - dy).powi(2)).sqrt() - dr;
                let a = (0.5 - d * s).clamp(0.0, 1.0);
                if a > 0.0 {
                    r = r * (1.0 - a) + dc[0] * a;
                    g = g * (1.0 - a) + dc[1] * a;
                    b = b * (1.0 - a) + dc[2] * a;
                }
            }
            let idx = ((py * size + px) * 4) as usize;
            rgba[idx] = (r.clamp(0.0, 1.0) * 255.0) as u8;
            rgba[idx + 1] = (g.clamp(0.0, 1.0) * 255.0) as u8;
            rgba[idx + 2] = (b.clamp(0.0, 1.0) * 255.0) as u8;
            rgba[idx + 3] = (bg_alpha * 255.0) as u8;
        }
    }

    eframe::egui::IconData {
        rgba,
        width: size,
        height: size,
    }
}
