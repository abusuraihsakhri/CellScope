use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::atlas::{Coloring, Embedding, HeatRow, Reader};
use crate::storage::GlassError;

/// Protect text fields that spreadsheets could interpret as formulas (CSV injection).
pub fn quote_csv(s: &str) -> String {
    let trimmed = s.trim_start();
    let needs_prefix = trimmed
        .chars()
        .next()
        .is_some_and(|c| matches!(c, '=' | '+' | '@' | '-'));
    let escaped = if needs_prefix {
        format!("'{s}").replace('"', "\"\"")
    } else {
        s.replace('"', "\"\"")
    };
    format!("\"{escaped}\"")
}

fn write_atomic(path: &Path, f: impl FnOnce(&mut BufWriter<File>) -> Result<(), GlassError>) -> Result<(), GlassError> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let tmp = parent.join(format!(
        ".{}.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("export")
    ));
    let file = File::create(&tmp).map_err(|e| GlassError::new(format!("Couldn't create export file: {e}")))?;
    let mut writer = BufWriter::with_capacity(262_144, file);
    if let Err(e) = f(&mut writer) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    writer.flush().map_err(|e| GlassError::new(e.to_string()))?;
    drop(writer);
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp, path).map_err(|e| GlassError::new(format!("Couldn't save export file: {e}")))?;
    Ok(())
}

pub fn export_selection(
    path: &Path,
    reader: &Reader,
    mask: &[u8],
    map: &Embedding,
    color: &Coloring,
    group: Option<&Coloring>,
) -> Result<(), GlassError> {
    if mask.len() != map.cells() {
        return Err(GlassError::new("Reopen this selection before exporting."));
    }
    write_atomic(path, |w| {
        let extra = if map.scatter.is_some() {
            ",x_axis,y_axis"
        } else if map.depth.is_some() {
            ",z"
        } else {
            ""
        };
        writeln!(w, "row_1_based,cell_id,x,y,grouping,group,field,value{extra}")
            .map_err(|e| GlassError::new(e.to_string()))?;
        let grouping_q = quote_csv(group.map(|g| g.field.as_str()).unwrap_or(""));
        let field_q = quote_csv(&color.field);
        let axis_suffix = map
            .scatter
            .as_ref()
            .map(|sc| format!(",{},{}", quote_csv(&sc.x.title), quote_csv(&sc.y.title)))
            .unwrap_or_default();

        for first in (0..mask.len()).step_by(32_768) {
            let end = (first + 32_768).min(mask.len());
            if !mask[first..end].contains(&1) {
                continue;
            }
            let names = if let Some(ref idx) = reader.info.index {
                reader.store.labels(&format!("obs/{idx}"), first, end - first).unwrap_or_default()
            } else {
                Vec::new()
            };
            for (i, &m) in mask.iter().enumerate().take(end).skip(first) {
                if m == 0 {
                    continue;
                }
                let id = names
                    .get(i - first)
                    .cloned()
                    .unwrap_or_else(|| (i + 1).to_string());
                let x = map
                    .scatter
                    .as_ref()
                    .map(|sc| sc.x.raw[i])
                    .unwrap_or_else(|| map.xy[i * 2]);
                let y = map
                    .scatter
                    .as_ref()
                    .map(|sc| sc.y.raw[i])
                    .unwrap_or_else(|| map.xy[i * 2 + 1]);
                let gname = quote_csv(&group.map(|g| g.description(i)).unwrap_or_default());
                let val_str = if color.is_categorical() {
                    quote_csv(&color.description(i))
                } else if color.values[i].is_finite() {
                    color.values[i].to_string()
                } else {
                    String::new()
                };
                if let Some(ref d) = map.depth {
                    writeln!(
                        w,
                        "{},{},{},{},{},{},{},{},{}",
                        i + 1,
                        quote_csv(&id),
                        x,
                        y,
                        grouping_q,
                        gname,
                        field_q,
                        val_str,
                        d.values[i]
                    )
                    .map_err(|e| GlassError::new(e.to_string()))?;
                } else {
                    writeln!(
                        w,
                        "{},{},{},{},{},{},{},{}{}",
                        i + 1,
                        quote_csv(&id),
                        x,
                        y,
                        grouping_q,
                        gname,
                        field_q,
                        val_str,
                        axis_suffix
                    )
                    .map_err(|e| GlassError::new(e.to_string()))?;
                }
            }
        }
        Ok(())
    })
}

pub fn export_summary(
    path: &Path,
    rows: &[HeatRow],
    layer: &str,
    group: &Coloring,
    selected: bool,
) -> Result<(), GlassError> {
    write_atomic(path, |w| {
        writeln!(w, "scope,layer,grouping,group,gene,accession,finite_measurements,mean,nonzero_fraction")
            .map_err(|e| GlassError::new(e.to_string()))?;
        let scope = if selected { "selection" } else { "all" };
        let layer_q = quote_csv(layer);
        let group_q = quote_csv(&group.field);
        for row in rows {
            let gene_q = quote_csv(&row.feature.label());
            let acc_q = quote_csv(&row.feature.accession);
            for g in &group.largest {
                let cnt = row.counts.get(g.id).copied().unwrap_or(0);
                if cnt > 0 {
                    writeln!(
                        w,
                        "{scope},{layer_q},{group_q},{},{gene_q},{acc_q},{cnt},{},{}",
                        quote_csv(&g.name),
                        row.means[g.id],
                        row.fractions[g.id]
                    )
                    .map_err(|e| GlassError::new(e.to_string()))?;
                } else {
                    writeln!(
                        w,
                        "{scope},{layer_q},{group_q},{},{gene_q},{acc_q},0,,",
                        quote_csv(&g.name)
                    )
                    .map_err(|e| GlassError::new(e.to_string()))?;
                }
            }
        }
        Ok(())
    })
}
