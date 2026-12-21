//! Where prefill time goes (wave C). Builds the real prefill graph, then times it whole and
//! one kernel family at a time: each family's dispatches compiled into their own program and
//! run on their own. Cost of these kernels doesn't depend on the data, so the parts add up to
//! roughly the whole; the gap between the sum and the whole is pass and barrier overhead.
//!
//! Run: `cargo test --release -p omnis-lens-core --test profile_prefill -- --ignored --nocapture`
//! with `OIL_PROFILE_MODEL` (default `qwen3.5:4b`), `OIL_PROFILE_TOKENS` (512) and
//! `OIL_PROFILE_DEPTH` (0). Timings are wall clock per submit, fastest of 5 after a warm-up.

mod common;

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use omnis_lens_core::device::Gpu;
use omnis_lens_core::gguf::reader::GgufFile;
use omnis_lens_core::kernels::Kernels;
use omnis_lens_core::model::config::{Arch, ModelConfig};
use omnis_lens_core::model::{self, State};
use omnis_lens_core::plan::buffers::wait_bounded;
use omnis_lens_core::plan::graph::{Graph, Node, Step};
use omnis_lens_core::plan::program::Program;
use omnis_lens_core::plan::weights::GpuWeights;

fn env_u32(k: &str, d: u32) -> u32 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// The kernel family of a dispatch label (`L3 matmul_quant ffn_up` -> `matmul ffn_up`).
fn family(label: &str) -> String {
    let rest = match label.split_once(' ') {
        Some((l, r)) if l.starts_with('L') && l[1..].parse::<u32>().is_ok() => r,
        _ => label,
    };
    if let Some(what) = rest
        .strip_prefix("matmul_quant ")
        .or_else(|| rest.strip_prefix("matmul_coop "))
        .or_else(|| rest.strip_prefix("matmul_coop8 "))
    {
        return format!("matmul {what}");
    }
    if rest.starts_with("gated_delta_net_chunked") {
        return rest.to_string();
    }
    rest.split(' ').next().unwrap_or(rest).to_string()
}

fn time_program(gpu: &Gpu, prog: &Program, step: &Step) -> Duration {
    let (dev, q) = (&gpu.device, &gpu.queue);
    let mut runs = Vec::new();
    for i in 0..6 {
        prog.write_params(q, step);
        let mut enc = dev.create_command_encoder(&Default::default());
        prog.record(&mut enc, step);
        let t = Instant::now();
        q.submit([enc.finish()]);
        wait_bounded(dev).unwrap();
        if i > 0 {
            runs.push(t.elapsed());
        }
    }
    // The fastest run: the GPU is shared, so slower runs mostly measure other work.
    runs.into_iter().min().unwrap()
}

fn build(ks: &Kernels, gpu: &Gpu, cfg: &ModelConfig, w: &GpuWeights, st: &State) -> Graph {
    match cfg.arch {
        Arch::Qwen35 => model::qwen35::prefill(ks, &gpu.device, cfg, w, st).unwrap(),
        Arch::Qwen2 => model::build(ks, gpu, cfg, w, st)
            .unwrap()
            .prefill
            .expect("qwen2 prefill graph"),
    }
}

#[test]
#[ignore = "needs a model and a GPU; run in release with --ignored --nocapture"]
fn prefill_profile() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let name = std::env::var("OIL_PROFILE_MODEL").unwrap_or_else(|_| "qwen3.5:4b".into());
    let Some(path) = common::model_or_skip(&name, "OIL_PROFILE_GGUF") else {
        return;
    };
    let rows = env_u32("OIL_PROFILE_TOKENS", 512);
    let depth = env_u32("OIL_PROFILE_DEPTH", 0);
    let file = GgufFile::open(&path).unwrap();
    let cfg = ModelConfig::from_gguf(&file.header).unwrap();
    let w = GpuWeights::load(&gpu.device, &file, |n| {
        n.strip_prefix("blk.")
            .and_then(|r| r.split('.').next())
            .and_then(|i| i.parse::<u32>().ok())
            .is_none_or(|i| i < cfg.n_layers)
    })
    .unwrap();
    let st = State::new(&gpu.device, &cfg, (depth + rows + 16).max(4096), rows, false);
    let ks = Kernels::new(&gpu);
    let step = Step {
        pos0: depth,
        n_tokens: rows,
        sample: false,
    };

    let whole = Program::new(&gpu.device, &gpu.queue, build(&ks, &gpu, &cfg, &w, &st)).unwrap();
    let t_whole = time_program(&gpu, &whole, &step);
    drop(whole);

    let mut fams: Vec<String> = build(&ks, &gpu, &cfg, &w, &st)
        .dispatches()
        .map(|d| family(&d.label))
        .collect();
    let counts: BTreeMap<String, usize> = fams.iter().fold(BTreeMap::new(), |mut m, f| {
        *m.entry(f.clone()).or_default() += 1;
        m
    });
    fams.sort();
    fams.dedup();
    let mut parts: Vec<(String, Duration)> = Vec::new();
    for f in &fams {
        let mut g = build(&ks, &gpu, &cfg, &w, &st);
        g.nodes
            .retain(|n| matches!(n, Node::Dispatch(d) if family(&d.label) == *f));
        let p = Program::new(&gpu.device, &gpu.queue, g).unwrap();
        parts.push((f.clone(), time_program(&gpu, &p, &step)));
    }
    parts.sort_by_key(|p| std::cmp::Reverse(p.1));
    let sum: Duration = parts.iter().map(|p| p.1).sum();
    eprintln!(
        "PROVISIONAL {name} on {}: prefill {rows} tokens at depth {depth}: whole {:.1} ms ({:.0} tok/s), parts sum {:.1} ms",
        gpu.report.name,
        t_whole.as_secs_f64() * 1e3,
        rows as f64 / t_whole.as_secs_f64(),
        sum.as_secs_f64() * 1e3
    );
    for (f, t) in &parts {
        eprintln!(
            "  {:>8.2} ms {:>5.1}%  x{:<3} {f}",
            t.as_secs_f64() * 1e3,
            100.0 * t.as_secs_f64() / sum.as_secs_f64(),
            counts[f]
        );
    }
}

/// pp512 at depths 0, 512 and 2048 through `Session::bench` (prefill tok/s and TTFT, median of
/// `OIL_PROFILE_RUNS` runs after one warm-up), for before/after comparisons. Same env vars as
/// `prefill_profile`.
#[test]
#[ignore = "needs a model and a GPU; run in release with --ignored --nocapture"]
fn prefill_bench() {
    use omnis_lens_core::session::{Session, SessionOptions};
    let Some(gpu) = common::gpu_or_skip() else { return };
    let name = std::env::var("OIL_PROFILE_MODEL").unwrap_or_else(|_| "qwen3.5:4b".into());
    let Some(path) = common::model_or_skip(&name, "OIL_PROFILE_GGUF") else {
        return;
    };
    let pp = env_u32("OIL_PROFILE_TOKENS", 512);
    let runs = env_u32("OIL_PROFILE_RUNS", 3) as usize;
    let gpu_name = gpu.report.name.clone();
    let opts = SessionOptions {
        max_ctx: Some(2048 + pp + 16),
        ..Default::default()
    };
    let (gpu, _turn) = gpu.into_parts();
    let mut s = Session::load(gpu, &path, &opts).unwrap();
    let timeout = Duration::from_secs(600);
    for depth in [0, 512, 2048] {
        s.bench(depth, pp, 2, timeout).unwrap();
        let mut t: Vec<_> = (0..runs)
            .map(|_| s.bench(depth, pp, 2, timeout).unwrap())
            .collect();
        t.sort_by_key(|b| b.ttft);
        let m = t[t.len() / 2];
        eprintln!(
            "PROVISIONAL {name} on {gpu_name}: pp{pp} depth {depth}: {:.0} tok/s, TTFT {:.1} ms",
            m.prefill_tok_s,
            m.ttft.as_secs_f64() * 1e3
        );
    }
}
