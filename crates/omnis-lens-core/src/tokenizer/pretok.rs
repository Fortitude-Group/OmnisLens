//! Pre-tokeniser regexes by `tokenizer.ggml.pre` (T020).
//!
//! The patterns are the ones llama.cpp uses at release b13435, which are the models' own
//! `tokenizer.json` "Split" patterns with the `(?i:…)` contraction group written out as explicit
//! case variants:
//! <https://github.com/ggml-org/llama.cpp/blob/b13435/src/llama-vocab.cpp>
//! (`LLAMA_VOCAB_PRE_TYPE_QWEN2` and `LLAMA_VOCAB_PRE_TYPE_QWEN35`).
//!
//! `fancy-regex` is needed for the `\s+(?!\S)` lookahead, which keeps the last space of a run of
//! spaces attached to the following word.

use fancy_regex::Regex;

use crate::{Error, Result};

/// Qwen2 / Qwen2.5 (and the DeepSeek-R1 Qwen distills). Digits split one at a time.
pub const QWEN2_PATTERN: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Qwen3.5: as Qwen2, but combining marks (`\p{M}`) count as letters, so a letter followed by
/// its accents stays one pre-token.
pub const QWEN35_PATTERN: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Which pre-tokeniser a vocabulary uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreKind {
    Qwen2,
    Qwen35,
}

impl PreKind {
    /// Maps a `tokenizer.ggml.pre` value to a pre-tokeniser, using llama.cpp's aliases.
    pub fn from_gguf(pre: &str) -> Result<Self> {
        match pre {
            "qwen2" | "deepseek-r1-qwen" => Ok(PreKind::Qwen2),
            "qwen35" => Ok(PreKind::Qwen35),
            other => Err(Error::Unsupported(format!(
                "tokenizer.ggml.pre = {other:?} (supported: qwen2, qwen35)"
            ))),
        }
    }

    pub fn pattern(self) -> &'static str {
        match self {
            PreKind::Qwen2 => QWEN2_PATTERN,
            PreKind::Qwen35 => QWEN35_PATTERN,
        }
    }
}

/// Splits text into the chunks that BPE then merges independently.
#[derive(Debug)]
pub struct PreTokenizer {
    kind: PreKind,
    regex: Regex,
}

impl PreTokenizer {
    pub fn new(kind: PreKind) -> Result<Self> {
        let regex = Regex::new(kind.pattern())
            .map_err(|e| Error::Runtime(format!("pre-tokeniser regex for {kind:?}: {e}")))?;
        Ok(Self { kind, regex })
    }

    pub fn kind(&self) -> PreKind {
        self.kind
    }

    /// The pre-tokens of `text`, in order. Every byte of `text` lands in exactly one chunk.
    pub fn split<'t>(&self, text: &'t str) -> Result<Vec<&'t str>> {
        let mut out = Vec::new();
        let mut last = 0;
        for m in self.regex.find_iter(text) {
            let m = m.map_err(|e| Error::Runtime(format!("pre-tokeniser: {e}")))?;
            // The patterns cover every character, but never drop text if one slips through.
            if m.start() > last {
                out.push(&text[last..m.start()]);
            }
            out.push(m.as_str());
            last = m.end();
        }
        if last < text.len() {
            out.push(&text[last..]);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(kind: PreKind, text: &str) -> Vec<String> {
        let p = PreTokenizer::new(kind).unwrap();
        p.split(text).unwrap().into_iter().map(str::to_owned).collect()
    }

    #[test]
    fn spaces_attach_to_the_next_word() {
        assert_eq!(split(PreKind::Qwen35, "a   b"), ["a", "  ", " b"]);
        assert_eq!(split(PreKind::Qwen35, "end   "), ["end", "   "]);
    }

    #[test]
    fn digits_split_one_at_a_time() {
        assert_eq!(split(PreKind::Qwen2, "x 2026"), ["x", " ", "2", "0", "2", "6"]);
    }

    #[test]
    fn contractions_any_case() {
        assert_eq!(split(PreKind::Qwen2, "IT'S we'Ll"), ["IT", "'S", " we", "'Ll"]);
    }

    #[test]
    fn marks_join_letters_only_in_qwen35() {
        let text = "e\u{301}x";
        assert_eq!(split(PreKind::Qwen35, text), [text]);
        assert_eq!(split(PreKind::Qwen2, text), ["e", "\u{301}x"]);
    }

    #[test]
    fn newlines_group() {
        assert_eq!(split(PreKind::Qwen35, "a\n\n  b"), ["a", "\n\n", " ", " b"]);
    }

    #[test]
    fn unknown_pre_is_unsupported() {
        assert!(matches!(PreKind::from_gguf("llama3"), Err(Error::Unsupported(_))));
    }
}
