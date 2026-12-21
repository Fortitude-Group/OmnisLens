//! T043: two greedy runs give identical ids, and seeded sampling reproduces.
//!
//! Needs `qwen3.5:0.8b` (or `OIL_QWEN35_08B_GGUF`) and a GPU, so it skips elsewhere.

mod common;

use omnis_lens_core::sampler::SamplingConfig;
use omnis_lens_core::session::{Cancel, Event, GenerateRequest, Session, SessionOptions};

fn ids(s: &mut Session, req: &GenerateRequest) -> Vec<u32> {
    let mut out = Vec::new();
    s.generate(req, &Cancel::new(), &mut |Event::Token { id, .. }| out.push(id))
        .unwrap();
    out
}

#[test]
fn greedy_and_seeded_runs_reproduce() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let Some(path) = common::model_or_skip("qwen3.5:0.8b", "OIL_QWEN35_08B_GGUF") else {
        return;
    };
    let opts = SessionOptions {
        max_ctx: Some(512),
        ..Default::default()
    };
    let (gpu, _turn) = gpu.into_parts();
    let mut s = Session::load(gpu, &path, &opts).unwrap();
    let prompt = s
        .tokenizer
        .encode("Once upon a time, in a small village,", false)
        .unwrap();

    let greedy = GenerateRequest::greedy(prompt.clone(), 32);
    let a = ids(&mut s, &greedy);
    let b = ids(&mut s, &greedy);
    assert_eq!(a, b, "greedy runs differ");

    let mut seeded = GenerateRequest::greedy(prompt.clone(), 32);
    seeded.sampling = SamplingConfig {
        temperature: 0.9,
        top_k: 40,
        top_p: 0.95,
        ..Default::default()
    };
    seeded.seed = Some(1234);
    let x = ids(&mut s, &seeded);
    let y = ids(&mut s, &seeded);
    assert_eq!(x, y, "the same seed gave different tokens");
    seeded.seed = Some(98765);
    let z = ids(&mut s, &seeded);
    eprintln!("greedy {a:?}\nseed 1234 {x:?}\nseed 98765 {z:?}");
    assert_ne!(x, z, "two seeds gave the same 32 tokens");
}
