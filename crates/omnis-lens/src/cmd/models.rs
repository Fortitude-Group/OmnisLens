//! `oil models`: every model found in Ollama, LM Studio and the download cache.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use omnis_lens_core::gguf::reader::GgufFile;
use omnis_lens_core::model::config::{ModelConfig, SUPPORTED_ARCHS};
use omnis_lens_core::models_dir::{ModelRef, ModelSource, list_models};
use serde_json::{Value, json};

use crate::cmd::model_arg::Locations;
use crate::errors::Failure;

/// Whether the engine can run a model, and if not, why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Support {
    Supported,
    /// A readable model the engine doesn't handle (architecture or quant).
    Unsupported(String),
    /// A file that isn't a usable GGUF.
    Unreadable(String),
}

/// What `oil models` knows about one file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inspection {
    pub architecture: Option<String>,
    pub quant: Option<String>,
    pub support: Support,
}

/// Reads a GGUF header and works out its architecture, quant and support status.
pub fn inspect(path: &Path) -> Inspection {
    let file = match GgufFile::open(path) {
        Ok(f) => f,
        Err(e) => {
            return Inspection {
                architecture: None,
                quant: None,
                support: Support::Unreadable(Failure::from(e).message),
            };
        }
    };
    let h = &file.header;
    let architecture = h.architecture().map(str::to_string);
    let support = match ModelConfig::from_gguf(h) {
        Ok(_) => Support::Supported,
        Err(omnis_lens_core::Error::Unsupported(m)) => Support::Unsupported(m),
        Err(e) => Support::Unreadable(e.to_string()),
    };
    Inspection {
        architecture,
        quant: quant_label(h.get_u64("general.file_type"), h),
        support,
    }
}

/// Fails with exit code 3 unless the engine can run the model, saying why.
pub fn ensure_supported(model: &ModelRef) -> Result<(), Failure> {
    match inspect(&model.path).support {
        Support::Supported => Ok(()),
        Support::Unsupported(why) => Err(Failure::new(
            crate::errors::EXIT_UNSUPPORTED,
            format!(
                "OmnisLens can't run {} yet: {why}. Run `oil models` to see which of your models it can run.",
                model.display
            ),
        )),
        Support::Unreadable(why) => Err(Failure::new(
            crate::errors::EXIT_UNSUPPORTED,
            format!("{} can't be read as a model: {why}", model.display),
        )),
    }
}

/// `general.file_type` names the quant mix (`Q4_K_M`); without it, the tensor type holding the
/// most bytes stands in.
fn quant_label(file_type: Option<u64>, h: &omnis_lens_core::gguf::reader::GgufHeader) -> Option<String> {
    let named = file_type.and_then(|t| {
        Some(match t {
            0 => "F32",
            1 => "F16",
            2 => "Q4_0",
            3 => "Q4_1",
            7 => "Q8_0",
            8 => "Q5_0",
            9 => "Q5_1",
            10 => "Q2_K",
            11 => "Q3_K_S",
            12 => "Q3_K_M",
            13 => "Q3_K_L",
            14 => "Q4_K_S",
            15 => "Q4_K_M",
            16 => "Q5_K_S",
            17 => "Q5_K_M",
            18 => "Q6_K",
            32 => "BF16",
            _ => return None,
        })
    });
    if let Some(n) = named {
        return Some(n.to_string());
    }
    let mut bytes: BTreeMap<&str, u64> = BTreeMap::new();
    for t in h.tensors.iter().filter(|t| t.shape.len() >= 2) {
        *bytes.entry(t.ggml_type.name()).or_default() += t.n_bytes;
    }
    bytes
        .into_iter()
        .max_by_key(|(_, b)| *b)
        .map(|(n, _)| n.to_string())
}

/// One row of the listing.
#[derive(Debug, Clone)]
pub struct Row {
    pub model: ModelRef,
    pub info: Inspection,
}

fn source_label(s: &ModelSource) -> &'static str {
    match s {
        ModelSource::Ollama { .. } => "Ollama",
        ModelSource::LmStudio => "LM Studio",
        ModelSource::Downloaded => "downloaded",
        ModelSource::Path => "file",
    }
}

/// Models already fetched by `oil`, which sit flat in the cache folder.
fn list_downloaded(cache_dir: &Path) -> Vec<ModelRef> {
    let Ok(rd) = fs::read_dir(cache_dir) else {
        return Vec::new();
    };
    let mut out: Vec<ModelRef> = rd
        .flatten()
        .filter(|e| {
            e.path()
                .extension()
                .is_some_and(|x| x.eq_ignore_ascii_case("gguf"))
        })
        .filter_map(|e| {
            let path = fs::canonicalize(e.path()).ok()?;
            let size_bytes = fs::metadata(&path).ok()?.len();
            Some(ModelRef {
                display: e.file_name().to_string_lossy().into_owned(),
                path,
                source: ModelSource::Downloaded,
                size_bytes,
            })
        })
        .collect();
    out.sort_by(|a, b| a.display.cmp(&b.display));
    out
}

pub fn collect(loc: &Locations) -> Vec<Row> {
    let mut models = list_models(&loc.roots);
    models.extend(list_downloaded(&loc.cache_dir));
    models
        .into_iter()
        .map(|model| {
            let info = inspect(&model.path);
            Row { model, info }
        })
        .collect()
}

/// Decimal gigabytes or megabytes, the way file managers show them.
pub fn human_size(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1e9 {
        format!("{:.1} GB", b / 1e9)
    } else {
        format!("{:.0} MB", b / 1e6)
    }
}

fn status_text(s: &Support) -> String {
    match s {
        Support::Supported => "supported".into(),
        Support::Unsupported(why) => format!("not supported: {why}"),
        Support::Unreadable(why) => format!("unreadable: {why}"),
    }
}

pub fn render_json(rows: &[Row]) -> Value {
    let models: Vec<Value> = rows
        .iter()
        .map(|r| {
            let (status, reason) = match &r.info.support {
                Support::Supported => ("supported", None),
                Support::Unsupported(w) => ("unsupported", Some(w.as_str())),
                Support::Unreadable(w) => ("unreadable", Some(w.as_str())),
            };
            json!({
                "name": r.model.display,
                "source": source_label(&r.model.source),
                "path": r.model.path.display().to_string(),
                "architecture": r.info.architecture,
                "quant": r.info.quant,
                "size_bytes": r.model.size_bytes,
                "supported": r.info.support == Support::Supported,
                "status": status,
                "reason": reason,
            })
        })
        .collect();
    json!({ "models": models, "supported_architectures": SUPPORTED_ARCHS })
}

pub fn render_text(rows: &[Row]) -> String {
    if rows.is_empty() {
        return "No models found. Looked in Ollama, LM Studio and the oil download folder.\n\
                Run `oil run qwen3.5-0.8b` to download a small one.\n"
            .to_string();
    }
    let cells: Vec<[String; 5]> = rows
        .iter()
        .map(|r| {
            [
                r.model.display.clone(),
                r.info.architecture.clone().unwrap_or_else(|| "-".into()),
                r.info.quant.clone().unwrap_or_else(|| "-".into()),
                human_size(r.model.size_bytes),
                status_text(&r.info.support),
            ]
        })
        .collect();
    let heads = ["MODEL", "ARCHITECTURE", "QUANT", "SIZE", "STATUS"];
    let mut widths = heads.map(str::len);
    for row in &cells {
        for (w, c) in widths.iter_mut().zip(row) {
            *w = (*w).max(c.chars().count());
        }
    }
    let line = |cols: [&str; 5]| {
        let mut s = String::new();
        for (i, c) in cols.iter().enumerate() {
            if i == 4 {
                s.push_str(c);
            } else {
                s.push_str(&format!("{c:<w$}  ", w = widths[i]));
            }
        }
        s.push('\n');
        s
    };
    let mut out = line(heads);
    for row in &cells {
        out.push_str(&line([&row[0], &row[1], &row[2], &row[3], &row[4]]));
    }
    let ok = rows
        .iter()
        .filter(|r| r.info.support == Support::Supported)
        .count();
    out.push_str(&format!("\n{} models, {ok} supported.\n", rows.len()));
    out
}

pub fn run(loc: &Locations, json_out: bool) -> Result<(), Failure> {
    let rows = collect(loc);
    if json_out {
        println!("{}", serde_json::to_string_pretty(&render_json(&rows))?);
    } else {
        print!("{}", render_text(&rows));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{gguf_bytes, locations_with_lmstudio};

    #[test]
    fn lists_supported_unsupported_and_unreadable_models() {
        let dir = tempfile::tempdir().unwrap();
        let loc = locations_with_lmstudio(dir.path());
        let root = dir.path().join("lm");
        fs::create_dir_all(root.join("pub/llama-GGUF")).unwrap();
        fs::write(root.join("pub/llama-GGUF/l.gguf"), gguf_bytes("llama")).unwrap();
        fs::write(root.join("pub/llama-GGUF/bad.gguf"), b"GGUF").unwrap();
        fs::create_dir_all(&loc.cache_dir).unwrap();
        fs::write(loc.cache_dir.join("dl.gguf"), gguf_bytes("qwen2")).unwrap();

        let rows = collect(&loc);
        assert_eq!(rows.len(), 3);
        let by = |n: &str| rows.iter().find(|r| r.model.display.ends_with(n)).unwrap();
        assert!(matches!(&by("l.gguf").info.support, Support::Unsupported(m) if m.contains("llama")));
        assert_eq!(by("l.gguf").info.architecture.as_deref(), Some("llama"));
        assert!(matches!(by("bad.gguf").info.support, Support::Unreadable(_)));
        // qwen2 without its config keys is a damaged qwen2 file, not a supported one.
        assert!(matches!(by("dl.gguf").info.support, Support::Unreadable(_)));
        assert_eq!(by("dl.gguf").model.source, ModelSource::Downloaded);

        let json = render_json(&rows);
        let models = json["models"].as_array().unwrap();
        assert_eq!(models.len(), 3);
        assert!(models.iter().all(|m| m["supported"] == false));
        let text = render_text(&rows);
        assert!(text.starts_with("MODEL"));
        assert!(text.contains("3 models, 0 supported."));
    }

    #[test]
    fn empty_listing_says_where_it_looked() {
        let dir = tempfile::tempdir().unwrap();
        let loc = locations_with_lmstudio(dir.path());
        let rows = collect(&loc);
        assert!(rows.is_empty());
        assert!(render_text(&rows).contains("No models found"));
        assert_eq!(render_json(&rows)["models"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn sizes_read_like_a_file_manager() {
        assert_eq!(human_size(2_740_937_888), "2.7 GB");
        assert_eq!(human_size(532_517_120), "533 MB");
    }
}
