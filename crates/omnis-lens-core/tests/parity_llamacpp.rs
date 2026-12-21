//! T042: golden parity against llama.cpp b13435 (FR-004, SC-002).
//!
//! Fixtures: `tests/fixtures/parity/*.json`, made by `scripts/fixtures/make-parity-fixtures.ps1`
//! (llama-server at temperature 0, 64 greedy ids for each of the 20 prompts in
//! `bench/prompts/parity.jsonl`). One file per model; its `model` field (or failing that its
//! file name) says which: `qwen3.5:0.8b`, `qwen3.5:4b`, or `qwen2.5-0.5b`.
//!
//! For every prompt the first generated token must be identical (or, failing that, within
//! `TIE_LOGITS` of llama.cpp's pick in our own logits, a near-tie), and over the whole prompt set
//! at least 95 % of positions must agree teacher-forced: our greedy pick given llama.cpp's own
//! history. That is a per-token measure. Free-running positional agreement is printed as well,
//! with the median first divergence, but not asserted: one near-tie flip (the two engines differ
//! in float order) makes every later position of that prompt count as a miss, so it measures where
//! the first tie falls more than whether the engine is right. Cases that llama.cpp ended on EOS
//! compare only the tokens it produced.
//!
//! Without fixtures or models the test prints SKIP and passes.

mod common;

use std::path::{Path, PathBuf};

use omnis_lens_core::session::{Cancel, Event, GenerateRequest, Session, SessionOptions};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    #[serde(default)]
    model: Option<String>,
    /// The GGUF the fixture was made from, when it records one (used if it exists here).
    #[serde(default, alias = "model_file", alias = "file", alias = "path")]
    gguf: Option<String>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    #[serde(default)]
    prompt: String,
    prompt_ids: Vec<u32>,
    #[serde(alias = "ids", alias = "tokens")]
    generated_ids: Vec<u32>,
}

/// Required share of matching tokens (SC-002).
const MIN_AGREEMENT: f64 = 0.95;
/// A first-token mismatch within this many logits of llama.cpp's pick counts as a near-tie. Every
/// mismatch measured on the three fixtures sat under 0.17 (largest 0.163, on Qwen2.5 0.5B).
const TIE_LOGITS: f32 = 0.25;

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/parity")
}

/// The local GGUF a fixture was made from.
fn model_path(label: &str) -> Option<PathBuf> {
    let l = label.to_lowercase();
    if l.contains("qwen2.5") || l.contains("qwen25") || l.contains("0.5b") {
        common::qwen25_or_skip()
    } else if l.contains("0.8b") {
        common::model_or_skip("qwen3.5:0.8b", "OIL_QWEN35_08B_GGUF")
    } else if l.contains("4b") {
        common::model_or_skip("qwen3.5:4b", "OIL_QWEN35_4B_GGUF")
    } else {
        eprintln!("SKIP: no model mapping for fixture {label}");
        None
    }
}

fn check(gpu: omnis_lens_core::device::Gpu, path: &Path, label: &str, fx: &Fixture) -> Result<(), String> {
    let longest = fx
        .cases
        .iter()
        .map(|c| c.prompt_ids.len() + c.generated_ids.len())
        .max()
        .unwrap_or(0);
    let opts = SessionOptions {
        max_ctx: Some((longest as u32 + 16).next_multiple_of(256)),
        ..Default::default()
    };
    let mut s = Session::load(gpu, path, &opts).map_err(|e| e.to_string())?;
    let (mut same, mut total, mut forced_same) = (0usize, 0usize, 0usize);
    let mut problems = Vec::new();
    let mut divergences = Vec::new();
    for (i, c) in fx.cases.iter().enumerate() {
        let n = c.generated_ids.len();
        let mut ours = Vec::new();
        let mut req = GenerateRequest::greedy(c.prompt_ids.clone(), n as u32);
        req.stop.clear();
        s.generate(&req, &Cancel::new(), &mut |Event::Token { id, .. }| ours.push(id))
            .map_err(|e| e.to_string())?;
        let free = ours.iter().zip(&c.generated_ids).filter(|(a, b)| a == b).count();
        let forced = s
            .teacher_forced(&c.prompt_ids, &c.generated_ids)
            .map_err(|e| e.to_string())?;
        let tf = forced
            .iter()
            .zip(&c.generated_ids)
            .filter(|(a, b)| a == b)
            .count();
        let diverge = ours
            .iter()
            .zip(&c.generated_ids)
            .position(|(a, b)| a != b)
            .unwrap_or(n);
        eprintln!(
            "{label} #{i}: free {free}/{n} (first divergence {diverge}), teacher-forced {tf}/{n}  {:?}",
            c.prompt.chars().take(40).collect::<String>()
        );
        if let (Some(&a), Some(&b)) = (ours.first(), c.generated_ids.first())
            && a != b
        {
            // A first-token mismatch passes only as a near-tie: rerun one step and compare the two
            // logits. llama.cpp's CPU path rounds activations to 8 bits inside its dot products,
            // which moves logits by about this much.
            let req = GenerateRequest::greedy(c.prompt_ids.clone(), 1);
            s.generate(&req, &Cancel::new(), &mut |_| {})
                .map_err(|e| e.to_string())?;
            let l = s.read_logits();
            let gap = l[a as usize] - l[b as usize];
            eprintln!("{label} #{i}: first token {a} vs llama.cpp {b}, logit gap {gap:.3}");
            if gap > TIE_LOGITS {
                problems.push(format!(
                    "#{i}: first token {a} vs llama.cpp {b} (logit gap {gap:.3} > {TIE_LOGITS})"
                ));
            }
        }
        divergences.push(diverge);
        same += free;
        forced_same += tf;
        total += n;
    }
    let free = same as f64 / total.max(1) as f64;
    let agree = forced_same as f64 / total.max(1) as f64;
    divergences.sort_unstable();
    eprintln!(
        "{label}: teacher-forced agreement {:.1}%, free-running {:.1}%, median first divergence {} over {} prompts",
        agree * 100.0,
        free * 100.0,
        divergences[divergences.len() / 2],
        fx.cases.len()
    );
    if agree < MIN_AGREEMENT {
        problems.push(format!("teacher-forced agreement {:.1}% < 95%", agree * 100.0));
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(format!("{label}: {}", problems.join("; ")))
    }
}

#[test]
fn greedy_output_matches_llamacpp() {
    let dir = fixture_dir();
    let mut files: Vec<PathBuf> = match std::fs::read_dir(&dir) {
        Ok(rd) => rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "json"))
            .collect(),
        Err(_) => Vec::new(),
    };
    if files.is_empty() {
        eprintln!(
            "SKIP: no parity fixtures in {} (scripts/fixtures/make-parity-fixtures.ps1 makes them)",
            dir.display()
        );
        return;
    }
    files.sort();
    let mut failures = Vec::new();
    for f in files {
        let text = std::fs::read_to_string(&f).unwrap();
        let fx: Fixture = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", f.display()));
        let stem = f.file_stem().unwrap().to_string_lossy().to_string();
        let label = fx.model.clone().unwrap_or(stem);
        let recorded = fx.gguf.as_ref().map(PathBuf::from).filter(|p| p.exists());
        let Some(path) = recorded.or_else(|| model_path(&label)) else {
            continue;
        };
        let Some(gpu) = common::gpu_or_skip() else { return };
        let (gpu, _turn) = gpu.into_parts();
        if let Err(e) = check(gpu, &path, &label, &fx) {
            failures.push(e);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
