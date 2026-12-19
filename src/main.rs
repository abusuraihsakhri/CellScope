#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;

use cellglass::{app, theme};

/// Keep the default panic output and also append a line to crash.log, since release
/// builds have no console.
fn install_crash_log() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = append_crash_line(info);
        previous(info);
    }));
}

fn append_crash_line(info: &std::panic::PanicHookInfo) -> std::io::Result<()> {
    use std::io::Write;
    let dirs = directories::ProjectDirs::from("com", "arshamg", "Cellglass").ok_or(std::io::ErrorKind::NotFound)?;
    let dir = dirs.data_local_dir();
    std::fs::create_dir_all(dir)?;
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let thread = std::thread::current();
    let name = thread.name().unwrap_or("unnamed");
    let payload = info.payload();
    let msg = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(|s| s.as_str()))
        .unwrap_or("non-string panic payload");
    let location = info
        .location()
        .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
        .unwrap_or_else(|| "unknown location".to_string());
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("crash.log"))?;
    writeln!(file, "{secs} thread '{name}' panicked at {location}: {}", msg.replace('\n', " "))
}

fn main() -> eframe::Result<()> {
    install_crash_log();
    let args: Vec<String> = std::env::args().collect();
    let mut initial_path: Option<PathBuf> = None;
    let mut startup_bench_out: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--bench-startup" && i + 1 < args.len() {
            startup_bench_out = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else if initial_path.is_none() && !args[i].starts_with("--") {
            initial_path = Some(PathBuf::from(&args[i]));
            i += 1;
        } else {
            i += 1;
        }
    }

    let start_instant = std::time::Instant::now();
    let icon = theme::generate_app_icon(64);
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("CellScope")
            .with_inner_size([1360.0, 860.0])
            .with_min_inner_size([720.0, 560.0])
            .with_drag_and_drop(true)
            .with_icon(icon),
        ..Default::default()
    };
    eframe::run_native(
        "CellScope",
        options,
        Box::new(move |cc| {
            let mut app = app::CellglassApp::new(cc, initial_path);
            if let Some(out) = startup_bench_out {
                app.enable_startup_bench(start_instant, out);
            }
            Ok(Box::new(app))
        }),
    )
}
