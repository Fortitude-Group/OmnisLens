//! T054: the glass-box trace wired into the session. With nobody subscribed a token records
//! exactly the plain decode list (FR-018); with a subscriber every generated token after the
//! first produces a trace with attention, memory, lens and final top-k sections.
//!
//! Needs `qwen3.5:0.8b` (or `OIL_QWEN35_08B_GGUF`) and a GPU, so it skips elsewhere.

mod common;

use std::sync::{Arc, Mutex};

use omnis_lens_core::session::{Cancel, Event, Finish, GenerateRequest, Session, SessionOptions};
use omnis_lens_core::trace::ring::{Lookup, TokenTrace};

fn load(trace: bool) -> Option<(Session, common::GpuTurn)> {
    let path = common::model_or_skip("qwen3.5:0.8b", "OIL_QWEN35_08B_GGUF")?;
    let gpu = common::gpu_or_skip()?;
    let opts = SessionOptions {
        max_ctx: Some(256),
        trace,
        ..Default::default()
    };
    let (gpu, turn) = gpu.into_parts();
    Some((Session::load(gpu, &path, &opts).unwrap(), turn))
}

fn run(s: &mut Session, n: u32) -> (Vec<u32>, Finish) {
    let prompt = s.tokenizer.encode("The capital of France is", false).unwrap();
    let mut ids = Vec::new();
    let f = s
        .generate(
            &GenerateRequest::greedy(prompt, n),
            &Cancel::new(),
            &mut |Event::Token { id, .. }| ids.push(id),
        )
        .unwrap();
    (ids, f)
}

#[test]
fn plain_dispatch_list_is_unchanged_by_trace_code() {
    let Some((mut plain, _plain_turn)) = load(false) else {
        return;
    };
    let (ids_plain, f_plain) = run(&mut plain, 16);
    let labels = plain.decode_labels();
    drop(plain);
    let Some((mut traced, _traced_turn)) = load(true) else {
        return;
    };
    assert!(traced.can_trace(), "qwen3.5 builds the traced list");
    assert_eq!(
        labels,
        traced.decode_labels(),
        "the plain list is the same dispatch for dispatch"
    );
    assert!(!traced.trace_config().enabled());
    let (ids_off, f_off) = run(&mut traced, 16);
    assert_eq!(ids_plain, ids_off, "trace built but off: same tokens");
    assert_eq!(
        f_plain.dispatches_per_token, f_off.dispatches_per_token,
        "trace off records the plain list"
    );
}

#[test]
fn subscribed_tokens_carry_every_section() {
    let Some((mut s, _turn)) = load(true) else { return };
    let got: Arc<Mutex<Vec<TokenTrace>>> = Arc::default();
    let sink = got.clone();
    s.set_trace_sink(Some(Box::new(move |t: &TokenTrace| {
        sink.lock().unwrap().push(t.clone())
    })));
    s.set_trace_request(42);
    let (ids_off, _) = run(&mut s, 12);
    assert!(got.lock().unwrap().is_empty(), "no subscriber, no traces");
    let sub = s.trace_config().subscribe();
    let (ids_on, f) = run(&mut s, 12);
    drop(sub);
    assert_eq!(ids_off, ids_on, "tracing doesn't change greedy output");
    assert!(f.dispatches_per_token > 0);
    let traces = got.lock().unwrap().clone();
    assert_eq!(
        traces.len(),
        11,
        "every token after the first (which comes from the prompt pass)"
    );
    let n_layers = s.cfg.n_layers as usize;
    for (k, t) in traces.iter().enumerate() {
        assert_eq!((t.request, t.index), (42, k as u32 + 1));
        assert_eq!(t.token_id, ids_on[k + 1]);
        assert_eq!(t.attention.len(), s.cfg.full_layers().count());
        assert!(!t.memory.is_empty());
        let lens = t.lens.as_ref().expect("lens");
        assert_eq!(lens.logits.len(), n_layers * lens.ids.len());
        // The final top-1 is the token greedy decoding picked.
        assert_eq!(t.final_topk[0].0, t.token_id, "final top-1 at token {k}");
        let p: f32 = t.final_topk.iter().map(|e| e.1).sum();
        assert!(p > 0.0 && p <= 1.001, "probabilities: {p}");
        // Attention weights of a head sum to at most 1 and the top one is positive.
        let a = &t.attention[0];
        assert!(a.topk[0].1.to_f32() > 0.0);
    }
    // The full lens answers for a stored token and reports a missing one as unknown.
    match s.full_lens(42, 3, (n_layers - 1) as u32).unwrap() {
        Lookup::Present(top) => assert_eq!(top[0].0, traces[2].token_id, "last layer agrees"),
        other => panic!("lens: {other:?}"),
    }
    assert!(matches!(s.full_lens(42, 999, 0).unwrap(), Lookup::Unknown));
}
