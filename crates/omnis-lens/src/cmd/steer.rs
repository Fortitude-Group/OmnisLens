//! `oil steer compute` and `oil steer list` (T060, research D8, contracts/steering-vector.md).
//!
//! `compute` runs every pair's two texts through the model, averages each layer's residual
//! stream over the text's tokens, and takes the mean of (positive - negative) at the chosen
//! layer: contrastive activation addition. The vector is written as `<name>.safetensors` plus
//! `<name>.json`, stamped with the same model fingerprint `oil serve` checks.

use std::io::BufRead;
use std::path::{Path, PathBuf};

use omnis_lens_core::device::AdapterChoice;
use omnis_lens_core::session::{Session, SessionOptions};
use omnis_lens_core::steer::{SCHEMA, SteeringMeta, SteeringVector};

use super::load::load_session;
use crate::errors::Failure;
use crate::steering_pack;

/// One line of a pairs file. Only `positive` and `negative` are read (the contract's
/// `id` and `topic` are for auditing).
#[derive(Debug, Clone, PartialEq)]
pub struct Pair {
    pub positive: String,
    pub negative: String,
}

fn parse_pair(line: &str) -> Result<Pair, String> {
    let v: serde_json::Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
    let field = |k: &str| {
        v.get(k)
            .and_then(|x| x.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(str::to_owned)
            .ok_or_else(|| format!("missing or empty \"{k}\""))
    };
    Ok(Pair {
        positive: field("positive")?,
        negative: field("negative")?,
    })
}

pub fn read_pairs(path: &Path) -> Result<Vec<Pair>, Failure> {
    let f = std::fs::File::open(path)
        .map_err(|e| Failure::usage(format!("Couldn't open the pairs file {}: {e}", path.display())))?;
    let mut out = Vec::new();
    for (n, line) in std::io::BufReader::new(f).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let p = parse_pair(&line)
            .map_err(|e| Failure::usage(format!("{} line {}: not a pair ({e})", path.display(), n + 1)))?;
        out.push(p);
    }
    if out.is_empty() {
        return Err(Failure::usage(format!("{} has no pairs", path.display())));
    }
    Ok(out)
}

/// `formal-casual` reads as `Formal ↔ casual`.
pub fn display_name(id: &str) -> String {
    let mut parts = id.splitn(2, '-');
    let a = parts.next().unwrap_or(id);
    let mut first = a.chars();
    let a = first
        .next()
        .map(|c| c.to_uppercase().collect::<String>() + first.as_str())
        .unwrap_or_default();
    match parts.next() {
        Some(b) => format!("{a} \u{2194} {b}"),
        None => a,
    }
}

/// `steering/<slug>/` naming: `qwen3.5-0.8b` for a Qwen3.5 0.8B file, else the file stem.
///
/// `general.size_label` comes from the model file, so the slug keeps only `[a-z0-9._-]`
/// (anything else becomes `-`) and can never be `.` or `..`: it is always one folder name
/// inside the steering folder, whatever the file says.
pub fn model_slug(arch: &str, size_label: Option<&str>, path: &Path) -> String {
    let raw = match (arch, size_label) {
        ("qwen35", Some(s)) => format!("qwen3.5-{}", s.to_lowercase()),
        ("qwen2", Some(s)) => format!("qwen2.5-{}", s.to_lowercase()),
        _ => path
            .file_stem()
            .map(|s| s.to_string_lossy().to_lowercase())
            .unwrap_or_else(|| "model".into()),
    };
    let slug: String = raw
        .chars()
        .map(|c| match c {
            'a'..='z' | '0'..='9' | '.' | '_' | '-' => c,
            _ => '-',
        })
        .collect();
    if slug.trim_matches('.').is_empty() {
        "model".into()
    } else {
        slug
    }
}

/// Mean of `pos - neg` over pairs, at one layer.
pub fn mean_difference(diffs: &[Vec<f32>]) -> Vec<f32> {
    let n = diffs.len().max(1) as f64;
    let h = diffs.first().map_or(0, Vec::len);
    (0..h)
        .map(|i| (diffs.iter().map(|d| d[i] as f64).sum::<f64>() / n) as f32)
        .collect()
}

/// The per-layer mean residuals of one text.
fn residuals(s: &mut Session, text: &str) -> Result<Vec<f32>, Failure> {
    let ids = s.tokenizer.encode(text, false)?;
    Ok(s.mean_residuals(&ids)?)
}

pub struct ComputeArgs<'a> {
    pub model: &'a str,
    pub pairs: &'a Path,
    pub layers: &'a [u32],
    pub name: Option<&'a str>,
    pub out: Option<&'a Path>,
}

/// What one capture pass over the pairs gives.
pub struct Capture {
    /// `diffs[layer][pair]`: the pair's (positive - negative) token-averaged residual.
    pub diffs: Vec<Vec<Vec<f32>>>,
    /// Mean L2 norm of the token-averaged residual per layer, over both sides of every pair.
    pub norms: Vec<f32>,
}

/// Captures every layer's (positive - negative) mean per pair.
pub fn capture_diffs(s: &mut Session, pairs: &[Pair]) -> Result<Capture, Failure> {
    let (nl, h) = (s.cfg.n_layers as usize, s.cfg.hidden as usize);
    let mut diffs = vec![Vec::with_capacity(pairs.len()); nl];
    let mut norms = vec![0f64; nl];
    for (k, p) in pairs.iter().enumerate() {
        let a = residuals(s, &p.positive)?;
        let b = residuals(s, &p.negative)?;
        for (l, d) in diffs.iter_mut().enumerate() {
            d.push((0..h).map(|i| a[l * h + i] - b[l * h + i]).collect());
            for x in [&a, &b] {
                let sq: f64 = x[l * h..(l + 1) * h].iter().map(|v| (*v as f64).powi(2)).sum();
                norms[l] += sq.sqrt();
            }
        }
        if (k + 1) % 50 == 0 {
            eprintln!("  {} of {} pairs", k + 1, pairs.len());
        }
    }
    let n = (2 * pairs.len()).max(1) as f64;
    Ok(Capture {
        diffs,
        norms: norms.into_iter().map(|x| (x / n) as f32).collect(),
    })
}

/// A strength range for a vector: a push up to the layer's typical (token-averaged) residual
/// norm. The qwen3.5 0.8B sweep (measurements/steering-sweep.md) found replies stay coherent
/// and on-trait up to about there and break down at twice it. Returns `(max, recommended)`,
/// rounded to two significant figures.
pub fn strength_range(vector_norm: f32, residual_norm: f32) -> (f32, f32) {
    if vector_norm <= 0.0 || !vector_norm.is_finite() || !residual_norm.is_finite() {
        return (1.0, 0.5);
    }
    // Rounded in f64 so 1.3 is stored as the f32 nearest 1.3, not 13 * 0.1 in f32.
    let max = (residual_norm as f64 / vector_norm as f64).max(1.0);
    let mag = 10f64.powf(max.log10().floor() - 1.0);
    let max = (max / mag).round() * mag;
    let rec = ((max / 2.0 / mag).round() * mag).max(0.5);
    (max as f32, rec as f32)
}

pub fn compute(choice: &AdapterChoice, a: &ComputeArgs) -> Result<(), Failure> {
    let pairs = read_pairs(a.pairs)?;
    let model = super::prepare_model(Some(a.model), false)?;
    let sig = steering_pack::signature(&model.path)?;
    let longest = pairs
        .iter()
        .map(|p| p.positive.len().max(p.negative.len()))
        .max()
        .unwrap_or(0);
    let opts = SessionOptions {
        max_ctx: Some((longest as u32 + 64).next_multiple_of(64).max(256)),
        capture: true,
        batched_prefill: false,
        ..SessionOptions::default()
    };
    eprintln!("Loading {}...", model.display);
    let mut s = load_session(choice, &model, &opts)?;
    let nl = s.cfg.n_layers;
    let layers: Vec<u32> = if a.layers.is_empty() {
        vec![nl * 2 / 5]
    } else {
        a.layers.to_vec()
    };
    if let Some(&bad) = layers.iter().find(|&&l| l >= nl) {
        return Err(Failure::usage(format!(
            "--layer {bad} is out of range: the model has {nl} layers (0 to {})",
            nl - 1
        )));
    }
    eprintln!("Capturing {} pairs at layers {layers:?}...", pairs.len());
    let cap = capture_diffs(&mut s, &pairs)?;
    let base = a.name.map(str::to_owned).unwrap_or_else(|| {
        a.pairs
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "steer".into())
    });
    let dir: PathBuf = match a.out {
        Some(d) => d.to_path_buf(),
        None => {
            let file = omnis_lens_core::gguf::reader::GgufFile::open(&model.path)?;
            let size = file.header.get_str("general.size_label").map(str::to_owned);
            let arch = file.header.architecture().unwrap_or("").to_string();
            steering_pack::root().join(model_slug(&arch, size.as_deref(), &model.path))
        }
    };
    for &layer in &layers {
        let id = if layers.len() > 1 {
            format!("{base}-l{layer}")
        } else {
            base.clone()
        };
        let vector = mean_difference(&cap.diffs[layer as usize]);
        let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
        let resid = cap.norms[layer as usize];
        let (max, recommended) = strength_range(norm, resid);
        let meta = Meta {
            base: &base,
            id: &id,
            layer,
            range: [-max, max],
            recommended,
            pairs_path: a.pairs,
            pairs: pairs.len(),
        };
        let v = SteeringVector {
            meta: meta.build(sig.clone()),
            vector,
        };
        v.save(&dir, &id)?;
        println!(
            "Wrote {} (layer {layer}, vector norm {norm:.3}, residual norm {resid:.2}, range +/-{max}).",
            dir.join(format!("{id}.safetensors")).display(),
        );
    }
    Ok(())
}

struct Meta<'a> {
    base: &'a str,
    id: &'a str,
    layer: u32,
    range: [f32; 2],
    recommended: f32,
    pairs_path: &'a Path,
    pairs: usize,
}

impl Meta<'_> {
    fn build(&self, model: omnis_lens_core::steer::ModelSignature) -> SteeringMeta {
        let (b, c) = self.base.split_once('-').unwrap_or((self.base, ""));
        SteeringMeta {
            schema: SCHEMA.into(),
            id: self.id.to_string(),
            name: display_name(self.base),
            description: if c.is_empty() {
                format!("Positive pushes replies towards {b}.")
            } else {
                format!("Positive pushes replies towards {b}; negative towards {c}.")
            },
            layer: self.layer,
            range: self.range,
            recommended: self.recommended,
            model,
            method: Some("CAA mean difference over token-averaged residuals".into()),
            pairs_file: self
                .pairs_path
                .file_name()
                .map(|f| format!("pairs/{}", f.to_string_lossy())),
            pairs: Some(self.pairs as u32),
            created_by: Some(format!("oil steer compute {}", env!("CARGO_PKG_VERSION"))),
        }
    }
}

pub fn list(model: &str, json: bool) -> Result<(), Failure> {
    let model = super::prepare_model(Some(model), false)?;
    let sig = steering_pack::signature(&model.path)?;
    let root = steering_pack::root();
    let found = steering_pack::matching(&root, &sig);
    if json {
        let v: Vec<_> = found
            .iter()
            .map(|f| {
                serde_json::json!({
                    "id": f.vector.meta.id,
                    "name": f.vector.meta.name,
                    "layer": f.vector.meta.layer,
                    "range": f.vector.meta.range,
                    "recommended": f.vector.meta.recommended,
                    "dir": f.dir.display().to_string(),
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&v)?);
        return Ok(());
    }
    if found.is_empty() {
        println!(
            "No steering controls for {} in {}. Build one with `oil steer compute`.",
            model.display,
            root.display()
        );
        return Ok(());
    }
    println!("Steering controls for {}:", model.display);
    for f in &found {
        let m = &f.vector.meta;
        println!(
            "  {:<18} {:<22} layer {:<3} range {} to {}, try {}",
            m.id, m.name, m.layer, m.range[0], m.range[1], m.recommended
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_slugs_and_means() {
        assert_eq!(display_name("formal-casual"), "Formal \u{2194} casual");
        assert_eq!(display_name("brevity"), "Brevity");
        let p = Path::new("x/Qwen3.5-0.8B-Q4_K_M.gguf");
        assert_eq!(model_slug("qwen35", Some("0.8B"), p), "qwen3.5-0.8b");
        assert_eq!(model_slug("llama", None, p), "qwen3.5-0.8b-q4_k_m");
        assert_eq!(
            mean_difference(&[vec![1.0, 2.0], vec![3.0, -2.0]]),
            vec![2.0, 0.0]
        );
        assert_eq!(strength_range(0.2, 10.0), (50.0, 25.0));
        assert_eq!(strength_range(1.0, 100.0), (100.0, 50.0));
        assert_eq!(strength_range(0.0, 10.0), (1.0, 0.5));
        assert_eq!(strength_range(0.670, 0.855).0.to_string(), "1.3");
    }

    /// Security review T105: `general.size_label` from a downloaded file must not steer where
    /// `oil steer compute` writes.
    #[test]
    fn a_hostile_size_label_stays_one_folder_name() {
        let p = Path::new("m.gguf");
        for label in ["../../evil", "..\\..\\evil", "/etc/x", "C:\\x", "a/b", "0.8B\0x"] {
            let slug = model_slug("qwen35", Some(label), p);
            assert!(!slug.contains(['/', '\\', ':', '\0']), "{label}: {slug}");
            let joined = Path::new("root").join(&slug);
            assert_eq!(joined.parent(), Some(Path::new("root")), "{label}: {slug}");
            assert_eq!(joined.components().count(), 2, "{label}: {slug}");
        }
        assert_eq!(model_slug("llama", None, Path::new("..")), "model");
        assert_eq!(model_slug("llama", None, Path::new("x/...gguf")), "model");
    }

    #[test]
    fn pairs_file_parses_and_reports_bad_lines() {
        let tmp = tempfile::tempdir().unwrap();
        let ok = tmp.path().join("a.jsonl");
        std::fs::write(
            &ok,
            "{\"id\":\"a-1\",\"positive\":\"Good day.\",\"negative\":\"Hi.\",\"topic\":\"x\"}\n\n{\"positive\":\"p\",\"negative\":\"n\"}\n",
        )
        .unwrap();
        let v = read_pairs(&ok).unwrap();
        assert_eq!(v.len(), 2);
        assert_eq!(v[0].negative, "Hi.");
        let bad = tmp.path().join("b.jsonl");
        std::fs::write(&bad, "{\"positive\":\"p\"}\n").unwrap();
        let e = read_pairs(&bad).unwrap_err();
        assert!(e.message.contains("line 1"), "{}", e.message);
    }
}
