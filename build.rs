use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

fn hex_rgb(bits: u32) -> [f32; 3] {
    [
        ((bits >> 16) & 0xFF) as f32 / 255.0,
        ((bits >> 8) & 0xFF) as f32 / 255.0,
        (bits & 0xFF) as f32 / 255.0,
    ]
}

fn render_icon_png(size: u32) -> Vec<u8> {
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    let s = size as f32 / 1024.0;
    let dot_colors = [0xFBC17Du32, 0xFB999A, 0xB69DF6, 0x7AB7FF, 0x5FDFD2, 0x96F4D4];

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
            let c = hex_rgb(dot_colors[((u * 5.6) as usize).min(5)]);
            dots.push((x, y, r, c));
        }
    }
    dots.push((503.0, 512.0, 52.0, hex_rgb(0xE4F9FF)));

    for py in 0..size {
        for px in 0..size {
            let x = (px as f32 + 0.5) / s;
            let y = (py as f32 + 0.5) / s;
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
            let c0 = hex_rgb(0x11172E);
            let c1 = hex_rgb(0x2E4260);
            let mut r = c0[0] + (c1[0] - c0[0]) * t;
            let mut g = c0[1] + (c1[1] - c0[1]) * t;
            let mut b = c0[2] + (c1[2] - c0[2]) * t;
            let border = (1.0 - (sd.abs() - 2.0).max(0.0) * 0.35).clamp(0.0, 1.0) * 0.55;
            let bc = hex_rgb(0x9AC6FF);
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

    // Encode BMP/DIB inside ICO (uncompressed 32-bit BGRA + AND mask) — universally supported by rc.exe & Explorer!
    let row_bytes = (size * 4) as usize;
    let mask_row = (size.div_ceil(32) * 4) as usize;
    let mut dib = Vec::with_capacity(40 + row_bytes * size as usize + mask_row * size as usize);
    dib.extend_from_slice(&40u32.to_le_bytes()); // biSize
    dib.extend_from_slice(&(size as i32).to_le_bytes()); // biWidth
    dib.extend_from_slice(&((size * 2) as i32).to_le_bytes()); // biHeight (color + mask)
    dib.extend_from_slice(&1u16.to_le_bytes()); // biPlanes
    dib.extend_from_slice(&32u16.to_le_bytes()); // biBitCount
    dib.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
    dib.extend_from_slice(&((row_bytes * size as usize) as u32).to_le_bytes());
    dib.extend_from_slice(&[0u8; 16]); // ppm + colors
    // Bottom-up BGRA scanlines
    for y in (0..size).rev() {
        for x in 0..size {
            let idx = ((y * size + x) * 4) as usize;
            dib.push(rgba[idx + 2]);
            dib.push(rgba[idx + 1]);
            dib.push(rgba[idx]);
            dib.push(rgba[idx + 3]);
        }
    }
    dib.resize(dib.len() + mask_row * size as usize, 0);
    dib
}

fn write_ico(path: &Path) -> std::io::Result<()> {
    let sizes = [16u32, 32, 48, 64, 128];
    let images: Vec<(u32, Vec<u8>)> = sizes.iter().map(|&sz| (sz, render_icon_png(sz))).collect();
    let mut out = Vec::new();
    out.extend_from_slice(&0u16.to_le_bytes()); // reserved
    out.extend_from_slice(&1u16.to_le_bytes()); // ICO type
    out.extend_from_slice(&(images.len() as u16).to_le_bytes());
    let mut offset = 6u32 + (images.len() as u32) * 16;
    for (sz, data) in &images {
        out.push(if *sz >= 256 { 0 } else { *sz as u8 });
        out.push(if *sz >= 256 { 0 } else { *sz as u8 });
        out.push(0); // colors
        out.push(0); // reserved
        out.extend_from_slice(&1u16.to_le_bytes()); // planes
        out.extend_from_slice(&32u16.to_le_bytes()); // bpp
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        offset += data.len() as u32;
    }
    for (_, data) in images {
        out.extend_from_slice(&data);
    }
    fs::write(path, out)
}

fn find_rc_exe() -> Option<PathBuf> {
    let base = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    let entries = fs::read_dir(base).ok()?;
    let mut candidates = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path().join(r"x64\rc.exe");
        if p.is_file() {
            candidates.push(p);
        }
    }
    candidates.sort();
    candidates.pop()
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // The version resource embeds the package version.
    println!("cargo:rerun-if-env-changed=CARGO_PKG_VERSION");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let Some(rc_exe) = find_rc_exe() else {
        println!("cargo:warning=rc.exe not found; skipping PE icon embedding");
        return;
    };
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let ico_path = out_dir.join("cellglass.ico");
    let rc_path = out_dir.join("cellglass.rc");
    let res_path = out_dir.join("cellglass.res");
    if write_ico(&ico_path).is_err() {
        return;
    }
    let ico_escaped = ico_path.to_string_lossy().replace('\\', "\\\\");
    let version = env::var("CARGO_PKG_VERSION").unwrap();
    let mut parts = version
        .split(['.', '-', '+'])
        .map(|p| p.parse::<u16>().unwrap_or(0));
    let (major, minor, patch) = (
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
    );
    let mut rc = File::create(&rc_path).unwrap();
    writeln!(rc, "1 ICON \"{ico_escaped}\"").unwrap();
    write!(
        rc,
        r#"
1 VERSIONINFO
FILEVERSION {major},{minor},{patch},0
PRODUCTVERSION {major},{minor},{patch},0
FILEFLAGSMASK 0x3fL
FILEFLAGS 0x0L
FILEOS 0x40004L
FILETYPE 0x1L
FILESUBTYPE 0x0L
BEGIN
    BLOCK "StringFileInfo"
    BEGIN
        BLOCK "040904b0"
        BEGIN
            VALUE "CompanyName", "Cellglass contributors"
            VALUE "FileDescription", "CellScope"
            VALUE "FileVersion", "{version}"
            VALUE "InternalName", "cellglass"
            VALUE "OriginalFilename", "CellScope.exe"
            VALUE "ProductName", "CellScope"
            VALUE "ProductVersion", "{version}"
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x409, 1200
    END
END
"#
    )
    .unwrap();
    drop(rc);

    let status = Command::new(rc_exe)
        .arg("/nologo")
        .arg("/fo")
        .arg(&res_path)
        .arg(&rc_path)
        .status();
    if status.is_ok_and(|s| s.success()) && res_path.is_file() {
        // Embed PE resource only into the main GUI binary `cellglass`, not lib/bench.
        println!("cargo:rustc-link-arg-bin=cellglass={}", res_path.display());
    }
}
