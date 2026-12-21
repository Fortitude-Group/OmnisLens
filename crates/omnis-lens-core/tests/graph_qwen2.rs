//! T039: the qwen2 GPU graph against the CPU reference (T037) on Qwen2.5 0.5B Instruct Q8_0,
//! layer by layer, plus a greedy continuation.
//!
//! Needs `D:\omnis-lens-cache\models\qwen2.5-0.5b-instruct-q8_0.gguf` (or `OIL_QWEN25_GGUF`) and
//! a GPU; run in release:
//!
//! ```text
//! cargo test --release -p omnis-lens-core --features reference --test graph_qwen2 -- --ignored --nocapture
//! ```
#![cfg(feature = "reference")]

mod common;

use omnis_lens_core::gguf::reader::GgufFile;
use omnis_lens_core::reference::RefModel;
use omnis_lens_core::reference::ops::argmax;
use omnis_lens_core::session::{Cancel, Event, GenerateRequest, Session, SessionOptions};

const LAYER_TOL: f32 = 5e-3;

fn greedy_ids(s: &mut Session, prompt: &[u32], n: u32) -> Vec<u32> {
    let mut ids = Vec::new();
    s.generate(
        &GenerateRequest::greedy(prompt.to_vec(), n),
        &Cancel::new(),
        &mut |Event::Token { id, .. }| ids.push(id),
    )
    .expect("generate");
    ids
}

#[test]
#[ignore = "needs the Qwen2.5 0.5B GGUF and a GPU; run in release with --ignored"]
fn qwen2_decode_graph_matches_reference_layer_by_layer() {
    decode_matches(false, LAYER_TOL, LAYER_TOL);
}

/// The int8-activation path (the default on discrete GPUs). Qwen2.5's outlier dimensions make
/// int8 rounding cost more than on Qwen3.5: on the 3080 Ti layer 22 read 0.13 and the logits
/// 4.3e-2 at prompt[..1], while greedy output matched for 64 of 64 tokens and perplexity over
/// 2992 tokens went from 20.4211 to 20.4354 (+0.07%, measurements/decode-round2-gemv.md).
#[test]
#[ignore = "needs the Qwen2.5 0.5B GGUF and a GPU; run in release with --ignored"]
fn qwen2_int8_decode_graph_matches_reference() {
    decode_matches(true, 0.25, 6e-2);
}

fn decode_matches(int8: bool, layer_tol: f32, logit_tol: f32) {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let Some(path) = common::qwen25_or_skip() else {
        return;
    };
    let file = GgufFile::open(&path).unwrap();
    let m = RefModel::load(&file).unwrap();
    // Captures come from decode steps, so the prompt goes token by token here.
    let opts = SessionOptions {
        max_ctx: Some(512),
        capture: true,
        batched_prefill: false,
        int8_activations: Some(int8),
        ..Default::default()
    };
    let (gpu, _turn) = gpu.into_parts();
    let mut s = Session::load(gpu, &path, &opts).unwrap();
    eprintln!("LM head tied: {}", s.cfg.tied);
    let ids = s
        .tokenizer
        .encode("The capital of France is Paris, and the capital of", false)
        .unwrap();
    let hidden = s.cfg.hidden as usize;
    for k in [1, 4, ids.len()] {
        let prompt = &ids[..k];
        let got = greedy_ids(&mut s, prompt, 1);
        let cap = s.read_capture().unwrap();
        let logits = s.read_logits();
        let mut st = m.new_state();
        for (p, &t) in prompt[..k - 1].iter().enumerate() {
            m.forward(&mut st, t, p);
        }
        let (want, trace) = m.forward_traced(&mut st, prompt[k - 1], k - 1);
        let errs: Vec<f32> = trace
            .layers
            .iter()
            .enumerate()
            .map(|(i, lt)| common::scaled_err(&cap[i * hidden..(i + 1) * hidden], lt.get("out").unwrap()))
            .collect();
        let le = common::scaled_err(&logits, &want);
        eprintln!(
            "prompt[..{k}]: {} | logits {le:.1e}",
            errs.iter()
                .enumerate()
                .map(|(i, e)| format!("L{i} {e:.1e}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        let (wi, we) = errs
            .iter()
            .enumerate()
            .fold((0, 0f32), |a, (i, &e)| if e > a.1 { (i, e) } else { a });
        assert!(we < layer_tol, "layer {wi} diverges: {we}");
        assert!(le < logit_tol, "logits diverge: {le}");
        assert_eq!(got[0] as usize, argmax(&want));
    }
    // A greedy continuation against the reference's own.
    let n = 16;
    let got = greedy_ids(&mut s, &ids, n);
    let mut st = m.new_state();
    let mut l = Vec::new();
    for (p, &t) in ids.iter().enumerate() {
        l = m.forward(&mut st, t, p);
    }
    let mut want = vec![argmax(&l) as u32];
    for i in 0..n as usize - 1 {
        l = m.forward(&mut st, want[i], ids.len() + i);
        want.push(argmax(&l) as u32);
    }
    eprintln!("gpu {got:?}\nref {want:?}");
    let same = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
    assert!(same >= n as usize - 2, "diverged after {same} tokens");
}

#[test]
#[ignore = "needs the Qwen2.5 0.5B GGUF and a GPU; run in release with --ignored"]
fn qwen2_batched_prefill_matches_reference() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let Some(path) = common::qwen25_or_skip() else {
        return;
    };
    let file = GgufFile::open(&path).unwrap();
    let m = RefModel::load(&file).unwrap();
    // 16-token chunks, so the prompt also runs chunks that start past position 0.
    let opts = SessionOptions {
        max_ctx: Some(512),
        prefill_rows: 16,
        int8_activations: Some(false),
        ..Default::default()
    };
    let (gpu, _turn) = gpu.into_parts();
    let mut s = Session::load(gpu, &path, &opts).unwrap();
    let text = "A lighthouse keeper counts the ships that pass each night and writes their names down.";
    let ids = s.tokenizer.encode(text, false).unwrap();
    let prompt = &ids[..ids.len().min(40)];
    assert!(prompt.len() > 16, "prompt is only {} tokens", prompt.len());
    let n = 8;
    greedy_ids(&mut s, prompt, 1);
    let logits = s.read_logits();
    let mut st = m.new_state();
    let mut l = Vec::new();
    for (p, &t) in prompt.iter().enumerate() {
        l = m.forward(&mut st, t, p);
    }
    let le = common::scaled_err(&logits, &l);
    eprintln!("prefill {} tokens: logits scaled error {le:.1e}", prompt.len());
    assert!(le < LAYER_TOL, "prefill logits diverge: {le}");
    let got = greedy_ids(&mut s, prompt, n);
    let mut want = vec![argmax(&l) as u32];
    for i in 0..n as usize - 1 {
        l = m.forward(&mut st, want[i], prompt.len() + i);
        want.push(argmax(&l) as u32);
    }
    eprintln!("gpu {got:?}\nref {want:?}");
    let same = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
    assert!(same >= n as usize - 2, "diverged after {same} tokens");
}
