//! T038: the qwen35 GPU graph against the CPU reference (T037) on Qwen3.5 0.8B, layer by layer.
//!
//! Needs the local `qwen3.5:0.8b` Ollama model (or `OIL_QWEN35_08B_GGUF`) and a GPU; the CPU
//! reference is slow in debug builds, so run in release:
//!
//! ```text
//! cargo test --release -p omnis-lens-core --features reference --test graph_qwen35 -- --ignored --nocapture
//! ```
#![cfg(feature = "reference")]

mod common;

use omnis_lens_core::gguf::reader::GgufFile;
use omnis_lens_core::reference::RefModel;
use omnis_lens_core::reference::ops::argmax;
use omnis_lens_core::session::{Cancel, Event, GenerateRequest, Session, SessionOptions};

/// Largest scaled error allowed per layer output. The GPU keeps K and V in f16 and sums in a
/// different order; everything else is f32 like the reference.
const LAYER_TOL: f32 = 5e-3;

fn opts(capture: bool, batched: bool) -> SessionOptions {
    SessionOptions {
        max_ctx: Some(1024),
        capture,
        batched_prefill: batched,
        // The strict tests hold the f32-activation path to the all-f32 limit; the int8 path
        // (the default on discrete GPUs) has named tests of its own below.
        int8_activations: Some(false),
        ..Default::default()
    }
}

/// Runs `prompt` and returns the first generated id (greedy) plus the ids streamed.
fn greedy_ids(s: &mut Session, prompt: &[u32], n: u32) -> Vec<u32> {
    let mut ids = Vec::new();
    let req = GenerateRequest::greedy(prompt.to_vec(), n);
    s.generate(&req, &Cancel::new(), &mut |Event::Token { id, .. }| ids.push(id))
        .expect("generate");
    ids
}

fn ref_logits(m: &RefModel, prompt: &[u32]) -> (Vec<f32>, omnis_lens_core::reference::Trace) {
    let mut st = m.new_state();
    for (p, &t) in prompt[..prompt.len() - 1].iter().enumerate() {
        m.forward(&mut st, t, p);
    }
    m.forward_traced(&mut st, *prompt.last().expect("prompt"), prompt.len() - 1)
}

#[test]
#[ignore = "needs qwen3.5:0.8b and a GPU; run in release with --ignored"]
fn qwen35_decode_graph_matches_reference_layer_by_layer() {
    let Some(path) = common::model_or_skip("qwen3.5:0.8b", "OIL_QWEN35_08B_GGUF") else {
        return;
    };
    layers_match(&path, &[1, 2, 5, usize::MAX], Some(false), LAYER_TOL, LAYER_TOL);
}

/// The 0.8B's int8-activation path: its many-row Q8_0 GEMVs stage x as int8 in workgroup
/// memory. On the 3080 Ti the worst layer read 9.8e-3 and the logits 2.1e-2 (prompt[..1]),
/// greedy output matched for 64 of 64 tokens, and perplexity over 2992 tokens went from 14.9756
/// to 14.9734 (measurements/decode-round2-gemv.md). Same limits as the 4B's int8 test.
#[test]
#[ignore = "needs qwen3.5:0.8b and a GPU; run in release with --ignored"]
fn qwen35_08b_int8_decode_graph_matches_reference() {
    let Some(path) = common::model_or_skip("qwen3.5:0.8b", "OIL_QWEN35_08B_GGUF") else {
        return;
    };
    layers_match(&path, &[1, 2, 5, usize::MAX], Some(true), 0.1, 3e-2);
}

/// The 4B Q4_K_M file mixes Q4_K, Q6_K and Q8_0, so its projections take several GEMV
/// dispatches per layer. Its f32 reference needs ~16 GB of RAM and is slow, so two prompts only.
#[test]
#[ignore = "needs qwen3.5:4b, a GPU and 16 GB of RAM; run in release with --ignored"]
fn qwen35_4b_decode_graph_matches_reference() {
    let Some(path) = common::model_or_skip("qwen3.5:4b", "OIL_QWEN35_4B_GGUF") else {
        return;
    };
    // The f32-activation path, held to the all-f32 limit.
    layers_match(&path, &[1, 6], Some(false), LAYER_TOL, LAYER_TOL);
}

/// The int8-activation path the 4B decodes with on discrete GPUs (quantize_x, XQ8). Rounding
/// each GEMV input to int8 blocks costs what llama.cpp's q8_1 path costs: on the 3080 Ti the
/// worst layer reads 7.1e-2 (layer 29, where ffn_down's SwiGLU input has a few huge channels)
/// and the logits 1.5e-2, against 1.8e-4 with f32 activations. It doesn't show at model level:
/// greedy output is byte-identical and teacher-forced perplexity over 3069 tokens moved from
/// 13.0070 to 13.0079 (measurements/decode-int8-gemv.md). So it gets limits of its own, and must
/// still pick the reference's first token.
#[test]
#[ignore = "needs qwen3.5:4b and a GPU; run in release with --ignored"]
fn qwen35_4b_int8_decode_graph_matches_reference() {
    let Some(path) = common::model_or_skip("qwen3.5:4b", "OIL_QWEN35_4B_GGUF") else {
        return;
    };
    layers_match(&path, &[1, 6], Some(true), 0.1, 3e-2);
}

fn layers_match(path: &std::path::Path, lens: &[usize], int8: Option<bool>, layer_tol: f32, logit_tol: f32) {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let path = path.to_path_buf();
    let file = GgufFile::open(&path).unwrap();
    let m = RefModel::load(&file).unwrap();
    let (gpu, _turn) = gpu.into_parts();
    let o = SessionOptions {
        int8_activations: int8,
        ..opts(true, false)
    };
    let mut s = Session::load(gpu, &path, &o).unwrap();
    let ids = s
        .tokenizer
        .encode("The capital of France is Paris, and the capital of", false)
        .unwrap();
    let hidden = s.cfg.hidden as usize;
    for &k in lens {
        let k = k.min(ids.len());
        let prompt = &ids[..k];
        let got = greedy_ids(&mut s, prompt, 1);
        let cap = s.read_capture().unwrap();
        let logits = s.read_logits();
        let (want_logits, trace) = ref_logits(&m, prompt);
        let mut worst = (0f32, 0usize);
        let mut errs = Vec::new();
        for (i, lt) in trace.layers.iter().enumerate() {
            let want = lt.get("out").unwrap();
            let e = common::scaled_err(&cap[i * hidden..(i + 1) * hidden], want);
            errs.push(format!(
                "L{i}{} {e:.1e}",
                if lt.kind == omnis_lens_core::model::config::LayerKind::Full {
                    "F"
                } else {
                    ""
                }
            ));
            if e > worst.0 {
                worst = (e, i);
            }
        }
        let le = common::scaled_err(&logits, &want_logits);
        eprintln!("prompt[..{k}]: {} | logits {le:.1e}", errs.join(" "));
        assert!(
            worst.0 < layer_tol,
            "layer {} diverges: scaled error {}",
            worst.1,
            worst.0
        );
        assert!(le < logit_tol, "logits diverge: scaled error {le}");
        assert_eq!(got[0] as usize, argmax(&want_logits), "first token differs");
    }
}

#[test]
#[ignore = "needs qwen3.5:0.8b and a GPU; run in release with --ignored"]
fn qwen35_batched_prefill_matches_reference() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let Some(path) = common::model_or_skip("qwen3.5:0.8b", "OIL_QWEN35_08B_GGUF") else {
        return;
    };
    let file = GgufFile::open(&path).unwrap();
    let m = RefModel::load(&file).unwrap();
    // 16-token prefill chunks, so a 40-token prompt also exercises chunks starting past 0.
    let o = SessionOptions {
        prefill_rows: 16,
        ..opts(false, true)
    };
    let (gpu, _turn) = gpu.into_parts();
    let mut s = Session::load(gpu, &path, &o).unwrap();
    let text = "A lighthouse keeper counts the ships that pass each night and writes their names down.";
    let ids = s.tokenizer.encode(text, false).unwrap();
    let prompt = &ids[..ids.len().min(40)];
    assert!(prompt.len() > 16, "prompt is only {} tokens", prompt.len());
    let n = 6;
    let got = greedy_ids(&mut s, prompt, 1);
    let logits = s.read_logits();
    let mut st = m.new_state();
    let mut want = Vec::new();
    for (p, &t) in prompt.iter().enumerate() {
        want = m.forward(&mut st, t, p);
    }
    let le = common::scaled_err(&logits, &want);
    eprintln!("prefill {} tokens: logits scaled error {le:.1e}", prompt.len());
    assert!(le < LAYER_TOL, "prefill logits diverge: {le}");
    assert_eq!(got[0] as usize, argmax(&want));
    // Greedy continuation after the batched prefill against the reference's own.
    let got = greedy_ids(&mut s, prompt, n);
    let mut ref_ids = vec![argmax(&want) as u32];
    for i in 0..n as usize - 1 {
        let l = m.forward(&mut st, ref_ids[i], prompt.len() + i);
        ref_ids.push(argmax(&l) as u32);
    }
    eprintln!("gpu {got:?}\nref {ref_ids:?}");
    assert_eq!(got, ref_ids);
}

/// Past 256 positions decode attention splits the cache and runs a combine pass. The CPU
/// reference is too slow for 300 tokens, so this compares the batched prefill + split-KV decode
/// against the token-by-token path (each verified against the reference above).
#[test]
#[ignore = "needs qwen3.5:0.8b and a GPU; run in release with --ignored"]
fn qwen35_long_context_batched_and_token_paths_agree() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let Some(path) = common::model_or_skip("qwen3.5:0.8b", "OIL_QWEN35_08B_GGUF") else {
        return;
    };
    let text = "A short story about a lighthouse keeper who counts the ships. ".repeat(30);
    let (gpu, _turn) = gpu.into_parts();
    let mut a = Session::load(gpu, &path, &opts(false, true)).unwrap();
    let ids = a.tokenizer.encode(&text, false).unwrap();
    let prompt = &ids[..ids.len().min(400)];
    assert!(prompt.len() > 300);
    let batched = greedy_ids(&mut a, prompt, 24);
    let la = a.read_logits();
    drop(a);
    let gpu = common::gpu_or_skip().unwrap();
    let (gpu, _turn) = gpu.into_parts();
    let mut b = Session::load(gpu, &path, &opts(false, false)).unwrap();
    let token = greedy_ids(&mut b, prompt, 24);
    let lb = b.read_logits();
    let e = common::scaled_err(&la, &lb);
    eprintln!("batched {batched:?}\ntoken   {token:?}\nlast logits scaled diff {e:.1e}");
    assert_eq!(batched, token);
    assert!(e < LAYER_TOL);
}
