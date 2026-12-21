//! T021: token ids must equal llama.cpp b13435's `llama-tokenize` on every corpus sample, for
//! Qwen3.5 (pre `qwen35`) and Qwen2.5 (pre `qwen2`). Fixtures come from
//! `scripts/fixtures/make-tokenizer-fixtures.ps1`; the vocab files are the GGUF tokeniser metadata
//! extracted with gguf-py.

use std::path::{Path, PathBuf};

use omnis_lens_core::tokenizer::{StreamDecoder, Tokenizer, TokenizerConfig};
use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;

#[derive(Deserialize)]
struct Vocab {
    pre: String,
    tokens: Vec<String>,
    merges: Vec<String>,
    token_types: Vec<i32>,
    eos_token_id: Option<u32>,
}

#[derive(Deserialize)]
struct Sample {
    text: String,
    ids: Vec<u32>,
}

#[derive(Deserialize)]
struct Expected {
    pre: String,
    samples: Vec<Sample>,
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tokenizer")
}

fn read<T: for<'de> Deserialize<'de>>(name: &str) -> T {
    let path = fixtures().join(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn load(model: &str) -> (Tokenizer, Expected) {
    let v: Vocab = read(&format!("{model}-vocab.json"));
    let expected: Expected = read(&format!("{model}.json"));
    assert_eq!(v.pre, expected.pre);
    let tok = Tokenizer::new(TokenizerConfig {
        tokens: v.tokens,
        merges: v.merges,
        token_types: v.token_types,
        pre: v.pre,
        eos_token_id: v.eos_token_id,
    })
    .expect("tokenizer builds");
    (tok, expected)
}

fn check(model: &str) {
    let (tok, expected) = load(model);
    assert!(expected.samples.len() >= 50, "corpus too small");
    let mut failures = Vec::new();
    for s in &expected.samples {
        let ids = tok.encode(&s.text, false).unwrap();
        if ids != s.ids {
            failures.push(format!("{:?}\n  ours:  {ids:?}\n  llama: {:?}", s.text, s.ids));
        }
        let nfc: String = s.text.nfc().collect();
        assert_eq!(tok.decode(&ids, true), nfc, "decode(encode(x)) for {:?}", s.text);

        let mut stream = StreamDecoder::new(true);
        let mut streamed: String = ids.iter().map(|&i| stream.push(&tok, i)).collect();
        streamed.push_str(&stream.finish());
        assert_eq!(streamed, nfc, "streamed decode for {:?}", s.text);
    }
    assert!(
        failures.is_empty(),
        "{model}: {} of {} samples differ from llama.cpp:\n{}",
        failures.len(),
        expected.samples.len(),
        failures.join("\n")
    );
}

#[test]
fn qwen35_matches_llama_cpp() {
    check("qwen35");
}

#[test]
fn qwen25_matches_llama_cpp() {
    check("qwen25");
}

#[test]
fn qwen35_special_tokens() {
    let (tok, _) = load("qwen35");
    let sp = tok.special();
    assert_eq!(sp.endoftext, Some(248044));
    assert_eq!(sp.im_start, Some(248045));
    assert_eq!(sp.im_end, Some(248046));
    assert_eq!(sp.think_open, Some(248068));
    assert_eq!(sp.think_close, Some(248069));
    assert_eq!(sp.eos, vec![248046, 248044]);
    let ids = tok.encode("<|im_start|>user\nhi<|im_end|>\n", true).unwrap();
    assert_eq!(ids.first(), Some(&248045));
    assert!(ids.contains(&248046));
    assert_eq!(tok.decode(&ids, false), "user\nhi\n");
    assert_eq!(tok.decode(&ids, true), "<|im_start|>user\nhi<|im_end|>\n");
}
