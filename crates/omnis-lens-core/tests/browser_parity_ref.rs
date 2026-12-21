//! Native reference for the browser parity test (T104, `tests/e2e/browser_parity.spec.ts`).
//!
//! Ignored by default: the e2e test runs it with `--ignored`. It takes the first five prompts of
//! the Qwen2.5 0.5B llama.cpp fixture (raw prompt ids), generates greedily on the native core
//! with the same context the browser uses, and writes the ids to `OIL_BROWSER_PARITY_OUT` as
//! JSON. The browser must produce the same ids from the same wasm-compiled core.

mod common;

use std::path::Path;

use omnis_lens_core::session::{Cancel, Event, FinishReason, GenerateRequest, Session, SessionOptions};
use serde_json::{Value, json};

/// Prompts compared, new tokens per prompt, and the context (the demo's `MAX_CTX`).
const PROMPTS: usize = 5;
const NEW_TOKENS: u32 = 64;
const MAX_CTX: u32 = 2048;

#[test]
#[ignore = "run by tests/e2e/browser_parity.spec.ts"]
fn browser_parity_reference() {
    let Ok(out) = std::env::var("OIL_BROWSER_PARITY_OUT") else {
        eprintln!("SKIP: set OIL_BROWSER_PARITY_OUT to the JSON file to write");
        return;
    };
    let Some(model) = common::qwen25_or_skip() else {
        return;
    };
    let Some(gpu) = common::gpu_or_skip() else { return };
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/parity/qwen25-0.5b.json");
    let fx: Value = serde_json::from_str(&std::fs::read_to_string(&fixture).expect("fixture")).expect("json");
    let opts = SessionOptions {
        max_ctx: Some(MAX_CTX),
        // The browser's adapter reports no device type (wgpu's WebGPU backend says Other), so
        // it never takes the discrete-GPU int8-activation path. Pin native to the same f32 path,
        // or greedy runs drift apart on near-ties by token 20 to 50 and the comparison stops
        // being like for like.
        int8_activations: Some(false),
        ..Default::default()
    };
    let (gpu, _turn) = gpu.into_parts();
    let mut s = Session::load(gpu, &model, &opts).expect("load");
    let mut cases = Vec::new();
    for case in fx["cases"].as_array().expect("cases").iter().take(PROMPTS) {
        let prompt_ids: Vec<u32> = serde_json::from_value(case["prompt_ids"].clone()).expect("ids");
        let mut ids = Vec::new();
        let req = GenerateRequest::greedy(prompt_ids.clone(), NEW_TOKENS);
        let fin = s
            .generate(&req, &Cancel::new(), &mut |ev| {
                let Event::Token { id, .. } = ev;
                ids.push(id);
            })
            .expect("generate");
        // The last event may repeat the last id to flush held-back text; EOS is never emitted.
        let real = fin.completion_tokens - u32::from(fin.reason == FinishReason::Stop);
        ids.truncate(real as usize);
        cases.push(json!({
            "id": case["id"],
            "prompt_ids": prompt_ids,
            "ids": ids,
            "llamacpp_ids": case["generated_ids"],
        }));
    }
    let doc = json!({ "model": model.display().to_string(), "max_ctx": MAX_CTX, "cases": cases });
    std::fs::write(&out, serde_json::to_string_pretty(&doc).expect("json")).expect("write reference");
    eprintln!("wrote {out}");
}
