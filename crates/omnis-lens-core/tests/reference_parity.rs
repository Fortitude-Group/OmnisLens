//! T037: the CPU reference forward pass against llama.cpp b13435 on the real models.
//!
//! Fixtures come from `scripts/fixtures/make-reference-fixtures.ps1` (llama-server, CPU, greedy,
//! 16 tokens, top-5 log-probs per step). The tests need the local GGUFs, so they are ignored by
//! default:
//!
//! ```text
//! cargo test --release -p omnis-lens-core --features reference --test reference_parity -- --ignored --nocapture
//! ```
//!
//! Each case is run teacher-forced on llama.cpp's own tokens, so one near-tie can't cascade:
//! at every step our argmax is compared with llama.cpp's pick, and the first step's top-5 set
//! must match. There are two llama.cpp runs per model:
//!
//! - on the weights requantised to F32 (`*-f32.json`): the same values the reference dequantises,
//!   and llama.cpp keeps activations in f32, so all 16 steps must match and the log-probs of
//!   llama.cpp's top-5 must agree within [`F32_LOGPROB_TOL`];
//! - on the file as shipped (Q8_0): llama.cpp's CPU matmul rounds activations to Q8_0, which
//!   moves log-probs by up to ~0.3, so one miss in 16 is allowed where llama.cpp's top two are
//!   under 0.05 apart, or where its own F32 run, with the same context, picked our token; and
//!   the first-step top-5 set may differ only if it equals the F32 run's set.
#![cfg(feature = "reference")]

use std::path::{Path, PathBuf};
use std::time::Instant;

use omnis_lens_core::gguf::reader::{GgufFile, GgufHeader};
use omnis_lens_core::models_dir::{ModelRoots, resolve};
use omnis_lens_core::reference::RefModel;
use omnis_lens_core::reference::ops::{argmax, log_softmax, top_n};
use omnis_lens_core::tokenizer::{Tokenizer, TokenizerConfig};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    prompt: String,
    prompt_ids: Vec<u32>,
    generated_ids: Vec<u32>,
    steps: Vec<Step>,
}

#[derive(Deserialize)]
struct Step {
    id: u32,
    top: Vec<Top>,
}

#[derive(Deserialize)]
struct Top {
    id: u32,
    logprob: f32,
}

/// A miss against the shipped (Q8_0) file is excused when llama.cpp's top two are this close.
const NEAR_TIE: f32 = 0.05;
/// Largest log-prob difference allowed against llama.cpp on the F32 weights.
const F32_LOGPROB_TOL: f32 = 0.02;

fn fixture(name: &str) -> Fixture {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/reference/{name}.json"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn ollama(name: &str) -> PathBuf {
    resolve(name, &ModelRoots::from_env())
        .unwrap_or_else(|e| panic!("resolving {name}: {e}"))
        .unwrap_or_else(|| panic!("{name} is not in the local Ollama store (ollama pull {name})"))
        .path
}

fn qwen25_path() -> PathBuf {
    let p = std::env::var_os("OIL_QWEN25_GGUF")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"D:\omnis-lens-cache\models\qwen2.5-0.5b-instruct-q8_0.gguf"));
    assert!(
        p.exists(),
        "Qwen2.5 0.5B GGUF not found at {} (set OIL_QWEN25_GGUF)",
        p.display()
    );
    p
}

fn strings(h: &GgufHeader, key: &str) -> Vec<String> {
    h.get(key)
        .and_then(|v| v.as_array())
        .map(|a| a.iter().map(|x| x.as_str().expect("string").to_owned()).collect())
        .unwrap_or_default()
}

fn tokenizer(h: &GgufHeader) -> Tokenizer {
    Tokenizer::new(TokenizerConfig {
        tokens: strings(h, "tokenizer.ggml.tokens"),
        merges: strings(h, "tokenizer.ggml.merges"),
        token_types: h
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().map(|x| x.as_i64().expect("int") as i32).collect())
            .unwrap_or_default(),
        pre: h.get_str("tokenizer.ggml.pre").unwrap_or_default().to_owned(),
        eos_token_id: h.get_u64("tokenizer.ggml.eos_token_id").map(|v| v as u32),
    })
    .expect("tokenizer builds")
}

/// What one teacher-forced case produced.
struct CaseRun {
    /// Our argmax at each step.
    ours: Vec<u32>,
    first_top5_ok: bool,
    /// Our first-step top-5 ids, sorted.
    top5: Vec<u32>,
    /// Largest |our log-prob - llama.cpp's| over llama.cpp's top-5 at every step.
    max_lp_diff: f32,
}

/// Feeds the prompt, then llama.cpp's own tokens, recording our pick at every step.
fn run_case(model: &RefModel, case: &Case) -> CaseRun {
    let mut st = model.new_state();
    let mut logits = Vec::new();
    for (pos, &t) in case.prompt_ids.iter().enumerate() {
        logits = model.forward(&mut st, t, pos);
    }
    let mut run = CaseRun {
        ours: Vec::new(),
        first_top5_ok: false,
        top5: Vec::new(),
        max_lp_diff: 0.0,
    };
    for (i, s) in case.steps.iter().enumerate() {
        let lp = log_softmax(&logits);
        for t in &s.top {
            run.max_lp_diff = run.max_lp_diff.max((lp[t.id as usize] - t.logprob).abs());
        }
        if i == 0 {
            let mut ours: Vec<u32> = top_n(&logits, 5).into_iter().map(|x| x as u32).collect();
            let mut theirs: Vec<u32> = s.top.iter().map(|t| t.id).collect();
            ours.sort_unstable();
            theirs.sort_unstable();
            run.first_top5_ok = ours == theirs;
            run.top5 = ours;
        }
        run.ours.push(argmax(&logits) as u32);
        if i + 1 < case.steps.len() {
            logits = model.forward(&mut st, s.id, case.prompt_ids.len() + i);
        }
    }
    run
}

/// Checks the model against `<name>.json` (llama.cpp on the file as shipped) and
/// `<name>-f32.json` (llama.cpp on the same weights requantised to F32).
fn check(name: &str, path: &Path) {
    let q8 = fixture(name);
    let f32x = fixture(&format!("{name}-f32"));
    let file = GgufFile::open(path).expect("open gguf");
    let tok = tokenizer(&file.header);
    let t0 = Instant::now();
    let model = RefModel::load(&file).expect("load reference model");
    eprintln!("{name}: loaded in {:.1} s", t0.elapsed().as_secs_f32());

    let mut failures = Vec::new();
    for (case, exact) in q8.cases.iter().zip(&f32x.cases) {
        assert_eq!(case.prompt, exact.prompt, "fixtures list the same prompts");
        let ids = tok.encode(&case.prompt, false).expect("encode");
        assert_eq!(
            ids, case.prompt_ids,
            "{name} {:?}: prompt ids differ from llama.cpp",
            case.prompt
        );
        assert_eq!(ids, exact.prompt_ids);
        assert_eq!(case.steps.len(), case.generated_ids.len());

        // Exact arithmetic: every step and the log-probs must agree.
        let started = Instant::now();
        let r = run_case(&model, exact);
        let per_tok = started.elapsed().as_secs_f32() / (ids.len() + exact.steps.len()) as f32;
        let matched = r
            .ours
            .iter()
            .zip(&exact.generated_ids)
            .filter(|(a, b)| a == b)
            .count();
        eprintln!(
            "  {:?} vs llama.cpp F32: {matched}/{} match, first-step top-5 {}, max |logprob diff| {:.5}, {per_tok:.3} s/token",
            case.prompt,
            exact.steps.len(),
            if r.first_top5_ok { "same" } else { "DIFFERENT" },
            r.max_lp_diff
        );
        if matched != exact.steps.len() || !r.first_top5_ok || r.max_lp_diff > F32_LOGPROB_TOL {
            failures.push(format!(
                "{name} {:?} vs F32: {matched}/{} match, top-5 ok {}, max logprob diff {} (tolerance {F32_LOGPROB_TOL})\n  ours  {:?}\n  llama {:?}",
                case.prompt,
                exact.steps.len(),
                r.first_top5_ok,
                r.max_lp_diff,
                r.ours,
                exact.generated_ids
            ));
        }

        // The shipped file: llama.cpp rounds activations to Q8_0 here, so a near-tie may flip.
        let r = run_case(&model, case);
        let mut misses = Vec::new();
        for (i, s) in case.steps.iter().enumerate() {
            if r.ours[i] == s.id {
                continue;
            }
            let gap = s.top[0].logprob - s.top.get(1).map_or(f32::NEG_INFINITY, |t| t.logprob);
            // llama.cpp's F32 run saw the same context at this step and picked our token.
            let f32_agrees =
                case.generated_ids[..i] == exact.generated_ids[..i] && exact.generated_ids[i] == r.ours[i];
            misses.push((i, r.ours[i], s.id, gap, f32_agrees));
        }
        eprintln!(
            "  {:?} vs llama.cpp as shipped: {}/{} match, first-step top-5 {}, max |logprob diff| {:.4}, misses (step, ours, llama, llama top-2 gap, llama F32 agrees with us) {misses:?}",
            case.prompt,
            case.steps.len() - misses.len(),
            case.steps.len(),
            if r.first_top5_ok { "same" } else { "DIFFERENT" },
            r.max_lp_diff
        );
        let excused = |m: &(usize, u32, u32, f32, bool)| m.3 < NEAR_TIE || m.4;
        // Ranks 4-6 can swap under Q8_0 rounding; then our set must be llama.cpp's F32 set.
        let mut exact_top5: Vec<u32> = exact.steps[0].top.iter().map(|t| t.id).collect();
        exact_top5.sort_unstable();
        if !r.first_top5_ok {
            eprintln!(
                "    first-step top-5 vs shipped differs; ours {:?}, llama.cpp F32 {exact_top5:?}",
                r.top5
            );
        }
        let top5_ok = r.first_top5_ok || r.top5 == exact_top5;
        if !top5_ok || misses.len() > 1 || !misses.iter().all(excused) {
            failures.push(format!(
                "{name} {:?} vs shipped file: top-5 ok {}, misses {misses:?}",
                case.prompt, r.first_top5_ok
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[ignore = "needs the local qwen3.5:0.8b Ollama model"]
fn qwen35_08b_matches_llama_cpp() {
    check("qwen35-0.8b", &ollama("qwen3.5:0.8b"));
}

#[test]
#[ignore = "needs D:\\omnis-lens-cache\\models\\qwen2.5-0.5b-instruct-q8_0.gguf"]
fn qwen25_05b_matches_llama_cpp() {
    check("qwen25-0.5b", &qwen25_path());
}

/// Seconds per decoded token on this machine; prints only. Set `OIL_REF_SPEED_MODELS` to a
/// comma-separated list of model names (default `qwen3.5:0.8b,qwen3.5:4b`).
#[test]
#[ignore = "timing run on the local models"]
fn reference_speed() {
    let names = std::env::var("OIL_REF_SPEED_MODELS").unwrap_or_else(|_| "qwen3.5:0.8b,qwen3.5:4b".into());
    for name in names.split(',') {
        let file = GgufFile::open(ollama(name)).expect("open gguf");
        let t0 = Instant::now();
        let model = RefModel::load(&file).expect("load");
        let load = t0.elapsed().as_secs_f32();
        let mut st = model.new_state();
        let n = 8;
        let t1 = Instant::now();
        let mut tok = 760u32;
        for pos in 0..n {
            tok = argmax(&model.forward(&mut st, tok, pos)) as u32;
        }
        eprintln!(
            "{name}: load {load:.1} s, {:.3} s/token over {n} tokens",
            t1.elapsed().as_secs_f32() / n as f32
        );
    }
}
