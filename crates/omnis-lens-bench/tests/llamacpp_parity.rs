//! llama-server parity (T078): scoring with a stub engine, fixture and response parsing, and one
//! ignored live run against a cached llama.cpp build.
use omnis_lens_bench::llamacpp::parity::*;
use serde_json::json;

const FIXTURE: &str = include_str!("../../omnis-lens-core/tests/fixtures/parity/qwen35-0.8b.json");
const PROMPTS: &str = include_str!("../../../bench/prompts/parity.jsonl");

/// An engine that follows the reference except where told otherwise.
struct Stub {
    /// Forced picks differ from the reference at these (case-local) positions.
    wrong_at: Vec<usize>,
    /// Free-running output diverges at this index.
    diverge_at: Option<usize>,
    gap: f32,
}

impl ParitySubject for Stub {
    fn teacher_forced(&mut self, _p: &[u32], forced: &[u32]) -> Result<Vec<u32>, String> {
        Ok(forced
            .iter()
            .enumerate()
            .map(|(i, &t)| if self.wrong_at.contains(&i) { t + 1 } else { t })
            .collect())
    }
    fn generate(&mut self, _p: &[u32], n: usize) -> Result<Vec<u32>, String> {
        // The stub does not know the reference here; 1.. are never the reference's ids in these
        // tests, so build it from the forced path instead: see `case` below.
        Ok((0..n as u32)
            .map(|i| {
                if self.diverge_at.is_some_and(|d| i as usize >= d) {
                    9_999
                } else {
                    1_000 + i
                }
            })
            .collect())
    }
    fn first_logit_gap(&mut self, _p: &[u32], _a: u32, _b: u32) -> Result<f32, String> {
        Ok(self.gap)
    }
}

fn case(id: &str, n: usize, first_gap: Option<f32>) -> ParityCase {
    ParityCase {
        id: id.into(),
        prompt_ids: vec![1, 2, 3],
        generated_ids: (0..n as u32).map(|i| 1_000 + i).collect(),
        first_gap,
    }
}

#[test]
fn perfect_agreement_passes() {
    let mut s = Stub {
        wrong_at: vec![],
        diverge_at: None,
        gap: 0.0,
    };
    let o = measure(&mut s, &[case("a", 10, None), case("b", 10, None)], "x").unwrap();
    assert_eq!(o.parity.token_agreement_pct, 100.0);
    assert_eq!(o.free_running_agreement_pct, 100.0);
    assert_eq!(o.parity.prompts, 2);
    assert_eq!(o.parity.first_divergence_median, 10.0);
    assert!(o.passes());
}

#[test]
fn teacher_forced_is_per_token_not_per_prompt() {
    // One wrong pick in 20 positions is 95 %, exactly the bar; two is below it.
    let mut s = Stub {
        wrong_at: vec![7],
        diverge_at: Some(7),
        gap: 0.0,
    };
    let o = measure(&mut s, &[case("a", 20, None)], "x").unwrap();
    assert!((o.parity.token_agreement_pct - 95.0).abs() < 1e-9);
    assert!(o.passes());
    // Free-running agreement is lower and is not the gate.
    assert!(o.free_running_agreement_pct < o.parity.token_agreement_pct);
    assert_eq!(o.parity.first_divergence_median, 7.0);
    let mut s = Stub {
        wrong_at: vec![7, 9],
        diverge_at: None,
        gap: 0.0,
    };
    assert!(!measure(&mut s, &[case("a", 20, None)], "x").unwrap().passes());
}

#[test]
fn first_token_mismatch_passes_only_as_a_near_tie() {
    // Reference says its top two logits were 0.1 apart: a tie, so the mismatch is allowed.
    let mut s = Stub {
        wrong_at: vec![0],
        diverge_at: None,
        gap: 5.0,
    };
    let o = measure(&mut s, &[case("a", 100, Some(0.1))], "x").unwrap();
    assert!(o.first_token_failures.is_empty() && o.passes());
    // Clear gap: fails even though 99 % of tokens agree.
    let o = measure(&mut s, &[case("a", 100, Some(1.5))], "x").unwrap();
    assert_eq!(o.first_token_failures.len(), 1);
    assert!(!o.passes());
    // No recorded gap (a fixture): fall back to our own logit gap, in either sign.
    let mut tie = Stub {
        wrong_at: vec![0],
        diverge_at: None,
        gap: -0.2,
    };
    assert!(measure(&mut tie, &[case("a", 100, None)], "x").unwrap().passes());
    let mut far = Stub {
        wrong_at: vec![0],
        diverge_at: None,
        gap: 0.26,
    };
    assert!(!measure(&mut far, &[case("a", 100, None)], "x").unwrap().passes());
}

#[test]
fn nothing_to_compare_is_an_error_not_a_pass() {
    let mut s = Stub {
        wrong_at: vec![],
        diverge_at: None,
        gap: 0.0,
    };
    assert!(measure(&mut s, &[], "x").is_err());
    assert!(measure(&mut s, &[case("a", 0, None)], "x").is_err());
}

#[test]
fn median_of_first_divergence_uses_the_middle_of_an_even_count() {
    let mut s = Stub {
        wrong_at: vec![],
        diverge_at: Some(2),
        gap: 0.0,
    };
    let o = measure(&mut s, &[case("a", 4, None), case("b", 8, None)], "x").unwrap();
    assert_eq!(o.parity.first_divergence_median, 2.0);
}

#[test]
fn the_real_fixture_loads() {
    let cases = load_fixture(FIXTURE).unwrap();
    assert_eq!(cases.len(), 20);
    assert_eq!(cases[0].id, "p01");
    assert!(
        cases
            .iter()
            .all(|c| !c.prompt_ids.is_empty() && !c.generated_ids.is_empty())
    );
    assert!(cases.iter().all(|c| c.first_gap.is_none()));
    assert!(load_fixture("{}").is_err());
}

#[test]
fn prompt_file_parses_to_twenty() {
    let p = parse_prompts(PROMPTS).unwrap();
    assert_eq!(p.len(), 20);
    assert_eq!(p[1].id, "p02");
}

#[test]
fn server_responses_parse() {
    assert_eq!(
        parse_tokenize(&json!({"tokens": [1, 2, 3]})).unwrap(),
        vec![1, 2, 3]
    );
    assert!(parse_tokenize(&json!({})).is_err());
    let v = json!({
        "tokens": [271, 5],
        "completion_probabilities": [
            { "id": 271, "logprob": -0.5, "top_logprobs": [
                { "id": 271, "logprob": -0.5 }, { "id": 9, "logprob": -0.75 } ] },
            { "id": 5, "logprob": -0.1, "top_logprobs": [] }
        ]
    });
    let (ids, gap) = parse_completion(&v).unwrap();
    assert_eq!(ids, vec![271, 5]);
    assert!((gap.unwrap() - 0.25).abs() < 1e-6);
    let (_, none) = parse_completion(&json!({"tokens": [1]})).unwrap();
    assert!(none.is_none());
    assert!(parse_completion(&json!({"content": "x"})).is_err());
}

#[test]
fn against_label_names_build_and_temperature() {
    assert_eq!(against_label("b13435"), "llama.cpp b13435 llama-server temp 0");
}

#[test]
fn a_missing_model_is_an_error_before_anything_starts() {
    use omnis_lens_bench::llamacpp::BuildDir;
    use std::time::Duration;
    let b = BuildDir {
        build: "b0".into(),
        dir: ".".into(),
        bench: "llama-bench".into(),
        server: None,
        version_line: String::new(),
    };
    let e = Server::start(
        &b,
        "no/such.gguf".as_ref(),
        0,
        512,
        Duration::from_secs(1),
        Duration::from_secs(1),
    )
    .err()
    .unwrap();
    assert!(e.contains("model not found"), "{e}");
}

/// Live: the cached CPU build with llama-server, run CPU-only (-ngl 0) as the fixture script does, on
/// the Ollama blob for qwen3.5:0.8b. Its ids for the first prompts must equal the stored fixture's
/// (same build, same flags). Set OIL_PARITY_GGUF to the model file.
#[test]
#[ignore = "needs a cached llama.cpp build and a Qwen3.5 0.8B GGUF"]
fn live_server_reproduces_the_fixture() {
    use omnis_lens_bench::llamacpp::{BUILD, Backend, cache_dir, find_build};
    use std::time::Duration;
    let gguf = std::env::var("OIL_PARITY_GGUF").expect("OIL_PARITY_GGUF");
    // The fixture was made on the CPU build; other builds run -ngl 0 through a different path and
    // were far too slow on the dev box to be a useful check.
    let build = find_build(&cache_dir(), Backend::Cpu, BUILD)
        .ok()
        .filter(|b| b.server.is_some())
        .expect("a cached CPU build with llama-server");
    let server = Server::start(
        &build,
        gguf.as_ref(),
        0,
        1024,
        Duration::from_secs(300),
        Duration::from_secs(600),
    )
    .unwrap();
    let want = load_fixture(FIXTURE).unwrap();
    let prompts = parse_prompts(PROMPTS).unwrap();
    let got = server.reference(&prompts[..2], 64).unwrap();
    for (g, w) in got.iter().zip(&want) {
        assert_eq!(g.prompt_ids, w.prompt_ids, "{}", g.id);
        assert_eq!(g.generated_ids, w.generated_ids, "{}", g.id);
        assert!(g.first_gap.is_some(), "server returned no top logprobs");
    }
}
