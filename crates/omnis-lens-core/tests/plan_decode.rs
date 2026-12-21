//! T040: the decode plan records a bounded number of dispatches per token, in one submit.
//!
//! Needs `qwen3.5:0.8b` (or `OIL_QWEN35_08B_GGUF`) and a GPU, so it skips elsewhere.

mod common;

use omnis_lens_core::model::config::LayerKind;
use omnis_lens_core::session::{Cancel, GenerateRequest, Session, SessionOptions};

#[test]
fn decode_dispatches_per_token_stay_within_the_plan_budget() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let Some(path) = common::model_or_skip("qwen3.5:0.8b", "OIL_QWEN35_08B_GGUF") else {
        return;
    };
    let opts = SessionOptions {
        max_ctx: Some(1024),
        ..Default::default()
    };
    let (gpu, _turn) = gpu.into_parts();
    let mut s = Session::load(gpu, &path, &opts).unwrap();
    let cfg = s.cfg.clone();
    let full = cfg.layer_kind.iter().filter(|k| **k == LayerKind::Full).count() as u32;
    let linear = cfg.n_layers - full;
    // Fused decode (T085). Per linear layer: input GEMV (+conv), delta net, ssm_out (+gated
    // norm); per full layer: QKV GEMV, attention partial (rope folded in), combine, attn_output;
    // FFN 2 each (gate/up + SwiGLU, down); embed, head, sampler 2. (One GEMV per weight type: the Q8_0
    // 0.8B model has one type throughout.)
    let budget = 1 + linear * (3 + 2) + full * (4 + 2) + 3;
    eprintln!("decode budget {} (expected {budget})", s.decode_budget());
    assert_eq!(s.decode_budget(), budget, "labels: {:#?}", s.decode_labels());

    // Short context: no combine pass. Long context: one combine per full layer.
    let ids = s.tokenizer.encode("Count from one to ten:", false).unwrap();
    let f = s
        .generate(&GenerateRequest::greedy(ids, 8), &Cancel::new(), &mut |_| {})
        .unwrap();
    eprintln!(
        "ctx < 256: {} dispatches per token, {:.1} tok/s (PROVISIONAL, shared GPU)",
        f.dispatches_per_token, f.decode_tok_s
    );
    assert_eq!(f.dispatches_per_token, budget - full);
    let long: Vec<u32> = s
        .tokenizer
        .encode(&"one two three four five six seven eight ".repeat(40), false)
        .unwrap();
    let f = s
        .generate(&GenerateRequest::greedy(long, 4), &Cancel::new(), &mut |_| {})
        .unwrap();
    eprintln!("ctx > 256: {} dispatches per token", f.dispatches_per_token);
    assert!(f.prompt_tokens > 256);
    assert_eq!(f.dispatches_per_token, budget);
}

/// Teacher-forced perplexity through the decode graph, with int8 activations off and on, plus each
/// path's greedy continuation: the model-level check behind the int8 graph tests' limits.
/// `OIL_PPL_MODEL` (default qwen3.5:0.8b), `OIL_PPL_TEXT` (a text file), `OIL_PPL_TOKENS` (3000).
#[test]
#[ignore = "measurement: OIL_PPL_TEXT=<file> cargo test --release --test plan_decode -- --ignored --nocapture"]
fn decode_int8_activation_perplexity() {
    use omnis_lens_core::session::Event;
    let Ok(text) = std::env::var("OIL_PPL_TEXT").map(|p| std::fs::read_to_string(p).unwrap()) else {
        return;
    };
    let model = std::env::var("OIL_PPL_MODEL").unwrap_or_else(|_| "qwen3.5:0.8b".into());
    let max: usize = std::env::var("OIL_PPL_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3000);
    let Some(path) = common::model_or_skip(&model, "OIL_PPL_GGUF") else {
        return;
    };
    let mut greedy = Vec::new();
    for int8 in [false, true] {
        let Some(gpu) = common::gpu_or_skip() else { return };
        let (gpu, _turn) = gpu.into_parts();
        let opts = SessionOptions {
            max_ctx: Some(4096),
            int8_activations: Some(int8),
            ..Default::default()
        };
        let mut s = Session::load(gpu, &path, &opts).unwrap();
        let ids = s.tokenizer.encode(&text, false).unwrap();
        let ids = &ids[..ids.len().min(max)];
        let (ctx, ans) = ids.split_at(8);
        let nll = -s.score_answer(ctx, ans).unwrap() / ans.len() as f64;
        eprintln!(
            "{model} int8={int8}: {} tokens, perplexity {:.4}",
            ans.len(),
            nll.exp()
        );
        let prompt = s
            .tokenizer
            .encode("The capital of France is Paris, and the capital of", false)
            .unwrap();
        let mut out = Vec::new();
        let req = GenerateRequest::greedy(prompt, 64);
        s.generate(&req, &Cancel::new(), &mut |Event::Token { id, .. }| out.push(id))
            .unwrap();
        greedy.push(out);
    }
    let same = greedy[0]
        .iter()
        .zip(&greedy[1])
        .take_while(|(a, b)| a == b)
        .count();
    eprintln!("greedy: {same} of {} tokens identical", greedy[0].len());
}
