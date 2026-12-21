//! Per-kernel decode profile (T084).
//!
//! ```text
//! cargo run --release -p omnis-lens-core --example profile_decode -- qwen3.5:4b \
//!     [--depth 0] [--tokens 32] [--ctx 4096] [--peak 912] [--gpu 0] [--bench]
//!     [--warmup-ms 2000] [--rounds 3] [--skip rope,attention_decode] [--json out.json]
//! ```
//!
//! The model is an Ollama name or a GGUF path. `--peak` is the card's memory bandwidth in GB/s
//! for the "% of peak" column. `--bench` also loads a session and runs the real decode loop
//! (`Session::bench`, readback included) at the same depth. `--skip` drops the dispatches whose
//! labels contain any of the given strings, so the untimed rate gives their marginal cost.

use std::time::Duration;

use omnis_lens_core::device::{AdapterChoice, open_blocking};
use omnis_lens_core::models_dir::{ModelRoots, resolve};
use omnis_lens_core::plan::profile::{ProfileOptions, profile_decode};
use omnis_lens_core::session::{Session, SessionOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1));
    let num = |n: &str, d: u32| flag(n).and_then(|v| v.parse().ok()).unwrap_or(d);
    let model = args.first().ok_or("usage: profile_decode <model> [flags]")?;
    let path = match resolve(model, &ModelRoots::from_env())? {
        Some(m) => m.path,
        None => model.into(),
    };
    let o = ProfileOptions {
        depth: num("--depth", 0),
        tokens: num("--tokens", 32),
        warmup: 8,
        warmup_ms: num("--warmup-ms", 2000),
        untimed_rounds: num("--rounds", 3),
        skip: flag("--skip")
            .map(|v| v.split(',').map(str::to_owned).collect())
            .unwrap_or_default(),
        max_ctx: num("--ctx", 4096),
    };
    let peak: f64 = flag("--peak").and_then(|v| v.parse().ok()).unwrap_or(912.0);
    let choice = AdapterChoice {
        gpu: flag("--gpu").cloned(),
        backend: None,
    };
    let gpu = open_blocking(&choice)?;
    let mut p = profile_decode(&gpu, &path, &o)?;
    p.model = model.clone();
    println!("{}", p.markdown(peak));
    if let Some(out) = flag("--json") {
        let rows: Vec<serde_json::Value> = p
            .dispatches
            .iter()
            .map(|d| serde_json::json!({"label": d.label, "us": d.us, "bytes": d.bytes}))
            .collect();
        std::fs::write(out, serde_json::to_string_pretty(&rows)?)?;
    }
    drop(gpu);
    if args.iter().any(|a| a == "--bench") {
        let gpu = open_blocking(&choice)?;
        let opts = SessionOptions {
            max_ctx: Some(o.max_ctx),
            ..Default::default()
        };
        let mut s = Session::load(gpu, &path, &opts)?;
        for run in 0..3 {
            let t = s.bench(o.depth, 16, num("--gen", 64), Duration::from_secs(120))?;
            println!(
                "bench run {run}: decode {:.1} tok/s, {} dispatches per token",
                t.decode_tok_s, t.dispatches_per_token
            );
        }
    }
    Ok(())
}
