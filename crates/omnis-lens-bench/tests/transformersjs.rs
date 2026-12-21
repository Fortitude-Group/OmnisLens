//! transformers.js runner: line protocol parsing, and the process plumbing against a fake child.
use std::path::PathBuf;
use std::time::{Duration, Instant};

use omnis_lens_bench::harness::*;
use omnis_lens_bench::transformersjs::*;

fn cfg() -> Config {
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fake-tjs.mjs");
    Config {
        program: "node".into(),
        script,
        model: "onnx-community/Qwen3.5-4B-ONNX-OPT".into(),
        dtype: "q4f16".into(),
        gpu: "high".into(),
        load_timeout: Duration::from_secs(30),
        env: vec![],
    }
}

fn model() -> ModelRecord {
    ModelRecord {
        file: "m.gguf".into(),
        sha256: "aa".into(),
        bytes: 1,
        arch: "qwen35".into(),
    }
}

fn case(depth: u32) -> Case {
    Case {
        depth,
        prompt_tokens: 512,
        gen_tokens: 128,
    }
}

/// The fake lives in tests/fixtures, so node_modules is faked by creating it next to the script.
fn with_node_modules() {
    let d = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/node_modules");
    std::fs::create_dir_all(d).unwrap();
}

#[test]
fn parses_every_line_kind() {
    assert!(
        matches!(parse_line(r#"{"event":"ready","chrome":"150","adapter":{"vendor":"nvidia","description":"RTX"}}"#).unwrap(),
        Reply::Ready { chrome, adapter, .. } if chrome == "150" && adapter == "nvidia RTX")
    );
    assert_eq!(
        parse_line(r#"{"event":"failed","error":"no WebGPU adapter"}"#).unwrap(),
        Reply::Failed("no WebGPU adapter".into())
    );
    assert_eq!(
        parse_line(r#"{"ok":false,"error":"boom"}"#).unwrap(),
        Reply::Error("boom".into())
    );
    let s = parse_line(
        r#"{"ok":true,"sample":{"load_ms":null,"ttft_ms":1.5,"prefill_tok_s":2.5,"decode_tok_s":3.5}}"#,
    )
    .unwrap();
    assert_eq!(
        s,
        Reply::Sample(Sample {
            load_ms: None,
            ttft_ms: Some(1.5),
            prefill_tok_s: Some(2.5),
            decode_tok_s: Some(3.5)
        })
    );
    assert!(parse_line("not json").is_err());
}

#[test]
fn info_states_the_quantisation_exception() {
    let r = TransformersJsRunner::new(cfg());
    let i = r.info();
    assert_eq!(r.model_sha256(), None);
    assert!(i.model.as_deref().unwrap().contains("q4f16"));
    assert!(i.note.as_deref().unwrap().contains("different quantisation"));
}

#[test]
fn drives_a_child_and_reports_samples_and_errors() {
    with_node_modules();
    let mut r = TransformersJsRunner::new(cfg());
    r.prepare(&model()).expect("fake starts");
    assert!(r.info().backend.contains("Chrome 150.0.1"));
    let s = r.run(&case(512), Duration::from_secs(10)).unwrap();
    assert_eq!((s.ttft_ms, s.decode_tok_s), (Some(612.0), Some(50.0)));
    assert!(
        matches!(r.run(&case(999), Duration::from_secs(10)), Err(RunError::Failed(e)) if e.contains("3 of 8"))
    );
    r.finish();
}

#[test]
fn a_hung_child_is_killed_at_the_timeout() {
    with_node_modules();
    let mut c = cfg();
    c.env = vec![("FAKE_MODE".into(), "hang".into())];
    let mut r = TransformersJsRunner::new(c);
    r.prepare(&model()).unwrap();
    let t = Instant::now();
    assert!(matches!(
        r.run(&case(0), Duration::from_millis(500)),
        Err(RunError::Timeout(_))
    ));
    assert!(t.elapsed() < Duration::from_secs(5));
    assert!(
        matches!(
            r.run(&case(0), Duration::from_millis(500)),
            Err(RunError::Failed(_))
        ),
        "dead child is not reused"
    );
}

#[test]
fn a_failed_start_gives_the_reason() {
    with_node_modules();
    let mut c = cfg();
    c.env = vec![("FAKE_MODE".into(), "nostart".into())];
    let e = TransformersJsRunner::new(c).prepare(&model()).unwrap_err();
    assert!(e.contains("no WebGPU adapter"), "{e}");
}
