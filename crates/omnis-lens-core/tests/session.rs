//! T041: the session's lifecycle and generate contract on Qwen3.5 0.8B.
//!
//! Needs `qwen3.5:0.8b` (or `OIL_QWEN35_08B_GGUF`) and a GPU, so it skips elsewhere.

mod common;

use omnis_lens_core::Error;
use omnis_lens_core::session::{
    Cancel, Event, FinishReason, GenerateRequest, Session, SessionOptions, SessionState,
};

fn load() -> Option<(Session, common::GpuTurn)> {
    let gpu = common::gpu_or_skip()?;
    let path = common::model_or_skip("qwen3.5:0.8b", "OIL_QWEN35_08B_GGUF")?;
    let opts = SessionOptions {
        max_ctx: Some(512),
        ..Default::default()
    };
    let (gpu, turn) = gpu.into_parts();
    Some((Session::load(gpu, &path, &opts).unwrap(), turn))
}

fn collect(s: &mut Session, req: &GenerateRequest) -> (Vec<u32>, String, FinishReason, u32) {
    let (mut ids, mut text) = (Vec::new(), String::new());
    let f = s
        .generate(
            req,
            &Cancel::new(),
            &mut |Event::Token { id, text: t, .. }| {
                ids.push(id);
                text.push_str(&t);
            },
        )
        .unwrap();
    (ids, text, f.reason, f.completion_tokens)
}

#[test]
fn generate_streams_stops_and_resets_between_requests() {
    let Some((mut s, _turn)) = load() else { return };
    assert_eq!(s.state(), SessionState::Ready);
    let prompt = s
        .tokenizer
        .encode("The days of the week are Monday,", false)
        .unwrap();

    // max_tokens.
    let req = GenerateRequest::greedy(prompt.clone(), 12);
    let (ids, text, reason, n) = collect(&mut s, &req);
    eprintln!("{text:?}");
    assert_eq!((reason, n, ids.len()), (FinishReason::Length, 12, 12));
    assert_eq!(s.state(), SessionState::Ready);
    assert_eq!(
        text,
        s.tokenizer.decode(&ids, false),
        "streamed text equals the decoded ids"
    );

    // State resets per request: the same request gives the same tokens.
    let (ids2, ..) = collect(&mut s, &req);
    assert_eq!(ids, ids2);

    // A stop string: the text ends just before it, and it is not emitted.
    let stop = text.split_whitespace().nth(1).expect("two words").to_string();
    let mut req_s = req.clone();
    req_s.stop = vec![stop.clone()];
    let (_, text_s, reason, _) = collect(&mut s, &req_s);
    eprintln!("stop {stop:?}: {text_s:?}");
    assert_eq!(reason, FinishReason::Stop);
    assert!(!text_s.contains(&stop));
    assert!(text.starts_with(&text_s), "{text_s:?} is a prefix of {text:?}");

    // An EOS id: generation stops on it and doesn't emit it. Pick a token that first appears
    // at index k >= 2, so the stop lands exactly there.
    let k = (2..ids.len())
        .find(|&k| !ids[..k].contains(&ids[k]))
        .expect("a fresh token");
    s.eos.push(ids[k]);
    let (ids_e, _, reason, n) = collect(&mut s, &req);
    s.eos.pop();
    assert_eq!(reason, FinishReason::Stop);
    assert_eq!(ids_e, ids[..k]);
    assert_eq!(n as usize, k + 1);
}

#[test]
fn cancel_takes_effect_within_one_token() {
    let Some((mut s, _turn)) = load() else { return };
    let prompt = s
        .tokenizer
        .encode("Write a long poem about the sea.", false)
        .unwrap();
    let cancel = Cancel::new();
    let mut seen = 0;
    let c2 = cancel.clone();
    let f = s
        .generate(&GenerateRequest::greedy(prompt, 200), &cancel, &mut |_| {
            seen += 1;
            if seen == 3 {
                c2.cancel();
            }
        })
        .unwrap();
    assert_eq!(f.reason, FinishReason::Cancelled);
    assert_eq!(seen, 3, "no token streamed after the cancel");
    assert_eq!(s.state(), SessionState::Ready);
}

#[test]
fn context_and_input_checks() {
    let Some((mut s, _turn)) = load() else { return };
    let ctx = s.max_ctx();
    let req = GenerateRequest::greedy(vec![1; 500], ctx - 499);
    let e = s.generate(&req, &Cancel::new(), &mut |_| {}).unwrap_err();
    assert!(matches!(e, Error::ContextLength { prompt: 500, .. }), "{e}");
    assert_eq!(e.exit_code(), 2);
    assert!(e.to_string().contains("500") && e.to_string().contains(&ctx.to_string()));
    let e = s
        .generate(&GenerateRequest::greedy(vec![], 4), &Cancel::new(), &mut |_| {})
        .unwrap_err();
    assert_eq!(e.exit_code(), 2);
    // Exactly filling the context is allowed.
    let f = s
        .generate(
            &GenerateRequest::greedy(vec![1; 500], ctx - 500),
            &Cancel::new(),
            &mut |_| {},
        )
        .unwrap();
    assert!(matches!(f.reason, FinishReason::Length | FinishReason::Stop));
}

#[test]
fn load_fails_with_exit_5_when_memory_is_short() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let Some(path) = common::model_or_skip("qwen3.5:0.8b", "OIL_QWEN35_08B_GGUF") else {
        return;
    };
    let opts = SessionOptions {
        memory_budget_mb: Some(64),
        ..Default::default()
    };
    let (gpu, _turn) = gpu.into_parts();
    let e = Session::load(gpu, &path, &opts)
        .err()
        .expect("must not fit in 64 MB");
    eprintln!("{e}");
    assert_eq!(e.exit_code(), 5);
    assert!(matches!(e, Error::OutOfMemory { free_mb: 64, .. }));
}
