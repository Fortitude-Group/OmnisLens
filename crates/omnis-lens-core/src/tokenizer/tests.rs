//! Unit tests for the BPE and the streaming decoder on a small hand-made vocabulary.

use super::bpe::{Tokenizer, TokenizerConfig, byte_to_char, token_type};
use super::stream::StreamDecoder;

/// 256 byte tokens, then merges for "Ġh"+"e", "l"+"l", "ll"+"o" etc., then specials.
fn toy() -> Tokenizer {
    let table = byte_to_char();
    let mut tokens: Vec<String> = table.iter().map(|c| c.to_string()).collect();
    let merges = ["h e", "l l", "ll o", "he llo", "Ġ w", "Ġw o", "a a", "aa aa"];
    for m in merges {
        tokens.push(m.replace(' ', ""));
    }
    let mut types = vec![token_type::NORMAL; tokens.len()];
    for (t, ty) in [
        ("<|im_start|>", token_type::CONTROL),
        ("<|im_end|>", token_type::CONTROL),
        ("<think>", token_type::USER_DEFINED),
    ] {
        tokens.push(t.into());
        types.push(ty);
    }
    Tokenizer::new(TokenizerConfig {
        tokens,
        merges: merges.iter().map(|s| s.to_string()).collect(),
        token_types: types,
        pre: "qwen35".into(),
        eos_token_id: None,
    })
    .unwrap()
}

fn id(t: &Tokenizer, s: &str) -> u32 {
    (0..t.vocab_size() as u32)
        .find(|&i| t.token_bytes(i) == Some(s.as_bytes()))
        .unwrap()
}

#[test]
fn merges_follow_rank() {
    let t = toy();
    let ids = t.encode("hello", false).unwrap();
    assert_eq!(ids, [id(&t, "hello")]);
    // "aaaaa" -> aa aa a -> aaaa a
    let ids = t.encode("aaaaa", false).unwrap();
    assert_eq!(ids, [id(&t, "aaaa"), id(&t, "a")]);
}

#[test]
fn roundtrip_bytes() {
    let t = toy();
    for s in ["hello world", "héllo 😀 中文", "a\r\n\tb  ", ""] {
        assert_eq!(t.decode(&t.encode(s, false).unwrap(), true), s);
    }
}

#[test]
fn specials_partition() {
    let t = toy();
    let start = t.special().im_start.unwrap();
    let think = t.special().think_open.unwrap();
    let ids = t.encode("<|im_start|>hello<think>", true).unwrap();
    assert_eq!(ids, [start, id(&t, "hello"), think]);
    // Control tokens stay text without parse_special; user-defined ones don't.
    let ids = t.encode("<|im_start|><think>", false).unwrap();
    assert!(!ids.contains(&start));
    assert_eq!(*ids.last().unwrap(), think);
    assert_eq!(t.special().eos, vec![t.special().im_end.unwrap()]);
    assert_eq!(t.decode(&[start, id(&t, "hello")], false), "hello");
}

#[test]
fn nfc_applies() {
    let t = toy();
    assert_eq!(
        t.encode("e\u{301}", false).unwrap(),
        t.encode("\u{e9}", false).unwrap()
    );
}

#[test]
fn stream_holds_partial_utf8() {
    let t = toy();
    let ids = t.encode("a😀b", false).unwrap();
    assert_eq!(ids.len(), 6, "a + 4 emoji bytes + b");
    let mut d = StreamDecoder::new(false);
    let pieces: Vec<String> = ids.iter().map(|&i| d.push(&t, i)).collect();
    assert_eq!(pieces, ["a", "", "", "", "😀", "b"]);
    assert_eq!(d.finish(), "");

    let mut d = StreamDecoder::new(false);
    assert_eq!(d.push(&t, ids[1]), "");
    assert_eq!(d.pending().len(), 1);
    assert_eq!(d.push(&t, id(&t, "a")), "\u{fffd}a");
    assert_eq!(d.push(&t, ids[1]), "");
    assert_eq!(d.finish(), "\u{fffd}");
}

#[test]
fn rejects_bad_config() {
    let bad = TokenizerConfig {
        tokens: vec!["a".into()],
        pre: "qwen35".into(),
        ..Default::default()
    };
    assert!(Tokenizer::new(bad).is_err(), "missing byte tokens");
}
