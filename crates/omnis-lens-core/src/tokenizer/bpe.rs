//! Byte-level BPE (T020), the GPT-2 scheme Qwen uses (`tokenizer.ggml.model = gpt2`).
//!
//! Ported from the TypeScript tokeniser (`src/tokeniser/bpe.ts`) and matched against llama.cpp's
//! `llm_tokenizer_bpe` (b13435):
//!
//! 1. Text is cut around special tokens: user-defined tokens (`<think>`, `<tool_call>`, …) always,
//!    control tokens (`<|im_start|>`, …) only when `parse_special` is set. Longest token first,
//!    as llama.cpp's `tokenizer_st_partition` does.
//! 2. Each plain fragment is NFC-normalised (the Hugging Face tokenizer's normaliser; llama.cpp
//!    skips it) and split by the pre-tokeniser regex.
//! 3. Each chunk's UTF-8 bytes map to vocab ids through the GPT-2 byte alphabet, then merge by
//!    rank: lowest rank first, leftmost first on ties. Merge results are cached per chunk.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::Mutex;

use unicode_normalization::{UnicodeNormalization, is_nfc};

use super::pretok::{PreKind, PreTokenizer};
use crate::{Error, Result};

/// `tokenizer.ggml.token_type` values (llama.cpp `llama_token_type`).
pub mod token_type {
    pub const NORMAL: i32 = 1;
    pub const UNKNOWN: i32 = 2;
    pub const CONTROL: i32 = 3;
    pub const USER_DEFINED: i32 = 4;
    pub const UNUSED: i32 = 5;
    pub const BYTE: i32 = 6;
}

/// The tokeniser's inputs, as plain data straight from the GGUF metadata.
#[derive(Debug, Clone, Default)]
pub struct TokenizerConfig {
    /// `tokenizer.ggml.tokens`, indexed by id.
    pub tokens: Vec<String>,
    /// `tokenizer.ggml.merges`, rank order, each `"left right"`.
    pub merges: Vec<String>,
    /// `tokenizer.ggml.token_type`, indexed by id (empty means all normal).
    pub token_types: Vec<i32>,
    /// `tokenizer.ggml.pre`.
    pub pre: String,
    /// `tokenizer.ggml.eos_token_id`.
    pub eos_token_id: Option<u32>,
}

/// Ids of the tokens the engine treats specially (looked up by text, so absent ones are `None`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpecialTokens {
    pub im_start: Option<u32>,
    pub im_end: Option<u32>,
    pub endoftext: Option<u32>,
    pub think_open: Option<u32>,
    pub think_close: Option<u32>,
    /// Every id that ends generation: `eos_token_id`, `<|im_end|>`, `<|endoftext|>`.
    pub eos: Vec<u32>,
}

/// Chunks longer than this skip the cache (long whitespace or symbol runs are rare repeats).
const CACHE_MAX_CHUNK: usize = 64;
const CACHE_MAX_ENTRIES: usize = 1 << 16;

pub struct Tokenizer {
    pre: PreTokenizer,
    /// Byte form of every token, as decoding emits it.
    token_bytes: Vec<Vec<u8>>,
    token_types: Vec<i32>,
    /// Token id of each single byte.
    byte_ids: [u32; 256],
    /// (left id, right id) -> (rank, merged id).
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Special tokens that the partition step matches, longest first: (text, id, is_control).
    specials: Vec<(String, u32, bool)>,
    special: SpecialTokens,
    cache: Mutex<HashMap<String, Vec<u32>>>,
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("pre", &self.pre.kind())
            .field("vocab", &self.token_bytes.len())
            .field("merges", &self.merges.len())
            .field("special", &self.special)
            .finish()
    }
}

/// GPT-2's byte -> printable char table (`bytes_to_unicode`).
pub fn byte_to_char() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut extra = 0u32;
    for b in 0..256u32 {
        let printable =
            (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
        let cp = if printable {
            b
        } else {
            extra += 1;
            255 + extra
        };
        table[b as usize] = char::from_u32(cp).unwrap_or('\0');
    }
    table
}

fn is_special_type(t: i32) -> bool {
    matches!(
        t,
        token_type::CONTROL | token_type::USER_DEFINED | token_type::UNKNOWN
    )
}

impl Tokenizer {
    pub fn new(cfg: TokenizerConfig) -> Result<Self> {
        let pre = PreTokenizer::new(PreKind::from_gguf(&cfg.pre)?)?;
        let n = cfg.tokens.len();
        if n == 0 || n > u32::MAX as usize {
            return Err(Error::Runtime(format!("tokenizer has {n} tokens")));
        }
        if !cfg.token_types.is_empty() && cfg.token_types.len() != n {
            return Err(Error::Runtime(format!(
                "tokenizer has {n} tokens but {} token types",
                cfg.token_types.len()
            )));
        }
        let token_types = if cfg.token_types.is_empty() {
            vec![token_type::NORMAL; n]
        } else {
            cfg.token_types
        };

        let table = byte_to_char();
        let mut char_to_byte: HashMap<char, u8> = HashMap::with_capacity(256);
        for (b, c) in table.iter().enumerate() {
            char_to_byte.insert(*c, b as u8);
        }

        let mut vocab: HashMap<&str, u32> = HashMap::with_capacity(n);
        let mut token_bytes = Vec::with_capacity(n);
        let mut specials = Vec::new();
        for (id, text) in cfg.tokens.iter().enumerate() {
            let id = id as u32;
            vocab.entry(text.as_str()).or_insert(id);
            let ty = token_types[id as usize];
            if is_special_type(ty) {
                // Added tokens are stored as plain UTF-8, not in the byte alphabet.
                token_bytes.push(text.as_bytes().to_vec());
                if !text.is_empty() {
                    specials.push((text.clone(), id, ty != token_type::USER_DEFINED));
                }
            } else {
                let mut bytes = Vec::with_capacity(text.len());
                for c in text.chars() {
                    match char_to_byte.get(&c) {
                        Some(b) => bytes.push(*b),
                        None => bytes.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()),
                    }
                }
                token_bytes.push(bytes);
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));

        let mut byte_ids = [0u32; 256];
        for (b, c) in table.iter().enumerate() {
            byte_ids[b] = *vocab
                .get(c.encode_utf8(&mut [0; 4]) as &str)
                .ok_or_else(|| Error::Runtime(format!("vocab has no token for byte {b:#04x}")))?;
        }

        let mut merges = HashMap::with_capacity(cfg.merges.len());
        let mut joined = String::new();
        for (rank, line) in cfg.merges.iter().enumerate() {
            let Some((l, r)) = line.split_once(' ') else {
                return Err(Error::Runtime(format!("malformed merge {rank}: {line:?}")));
            };
            joined.clear();
            joined.push_str(l);
            joined.push_str(r);
            if let (Some(&li), Some(&ri), Some(&mi)) =
                (vocab.get(l), vocab.get(r), vocab.get(joined.as_str()))
            {
                merges.entry((li, ri)).or_insert((rank as u32, mi));
            }
        }

        let find = |s: &str| vocab.get(s).copied();
        let mut special = SpecialTokens {
            im_start: find("<|im_start|>"),
            im_end: find("<|im_end|>"),
            endoftext: find("<|endoftext|>"),
            think_open: find("<think>"),
            think_close: find("</think>"),
            eos: Vec::new(),
        };
        for id in [cfg.eos_token_id, special.im_end, special.endoftext]
            .into_iter()
            .flatten()
        {
            if (id as usize) < n && !special.eos.contains(&id) {
                special.eos.push(id);
            }
        }

        Ok(Self {
            pre,
            token_bytes,
            token_types,
            byte_ids,
            merges,
            specials,
            special,
            cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.token_bytes.len()
    }

    pub fn special(&self) -> &SpecialTokens {
        &self.special
    }

    pub fn pre_kind(&self) -> PreKind {
        self.pre.kind()
    }

    /// The bytes a token decodes to (control tokens give their text).
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.token_bytes.get(id as usize).map(Vec::as_slice)
    }

    pub fn token_type(&self, id: u32) -> Option<i32> {
        self.token_types.get(id as usize).copied()
    }

    pub fn is_control(&self, id: u32) -> bool {
        self.token_type(id) == Some(token_type::CONTROL)
    }

    /// Encodes text. With `parse_special`, control tokens written in the text (`<|im_start|>`)
    /// become their ids; user-defined tokens (`<think>`) always do, as in llama.cpp.
    pub fn encode(&self, text: &str, parse_special: bool) -> Result<Vec<u32>> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 1);
        for frag in self.partition(text, parse_special) {
            match frag {
                Fragment::Token(id) => ids.push(id),
                Fragment::Text(t) => self.encode_plain(t, &mut ids)?,
            }
        }
        Ok(ids)
    }

    fn partition<'t>(&self, text: &'t str, parse_special: bool) -> Vec<Fragment<'t>> {
        let mut frags = vec![Fragment::Text(text)];
        for (tok, id, is_control) in &self.specials {
            if *is_control && !parse_special {
                continue;
            }
            if !frags
                .iter()
                .any(|f| matches!(f, Fragment::Text(t) if t.contains(tok.as_str())))
            {
                continue;
            }
            let mut next = Vec::with_capacity(frags.len() + 2);
            for f in frags {
                let Fragment::Text(mut t) = f else {
                    next.push(f);
                    continue;
                };
                while let Some(at) = t.find(tok.as_str()) {
                    if at > 0 {
                        next.push(Fragment::Text(&t[..at]));
                    }
                    next.push(Fragment::Token(*id));
                    t = &t[at + tok.len()..];
                }
                if !t.is_empty() {
                    next.push(Fragment::Text(t));
                }
            }
            frags = next;
        }
        frags
    }

    fn encode_plain(&self, text: &str, ids: &mut Vec<u32>) -> Result<()> {
        if is_nfc(text) {
            self.encode_normalised(text, ids)
        } else {
            let nfc: String = text.nfc().collect();
            self.encode_normalised(&nfc, ids)
        }
    }

    fn encode_normalised(&self, text: &str, ids: &mut Vec<u32>) -> Result<()> {
        for chunk in self.pre.split(text)? {
            if chunk.len() > CACHE_MAX_CHUNK {
                ids.extend(self.bpe(chunk.as_bytes()));
                continue;
            }
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = cache.get(chunk) {
                ids.extend_from_slice(hit);
                continue;
            }
            let merged = self.bpe(chunk.as_bytes());
            ids.extend_from_slice(&merged);
            if cache.len() >= CACHE_MAX_ENTRIES {
                cache.clear();
            }
            cache.insert(chunk.to_owned(), merged);
        }
        Ok(())
    }

    /// Merges one chunk: a linked list of symbols and a heap of candidate pairs ordered by
    /// (rank, position), so the lowest-rank, leftmost pair merges first.
    fn bpe(&self, bytes: &[u8]) -> Vec<u32> {
        let n = bytes.len();
        if n <= 1 {
            return bytes.iter().map(|b| self.byte_ids[*b as usize]).collect();
        }
        let mut id: Vec<u32> = bytes.iter().map(|b| self.byte_ids[*b as usize]).collect();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut alive = vec![true; n];
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>, l: usize, r: usize, id: &[u32]| {
            if let Some(&(rank, _)) = self.merges.get(&(id[l], id[r])) {
                heap.push(Reverse((rank, l, r, id[l], id[r])));
            }
        };
        for i in 0..n - 1 {
            push(&mut heap, i, i + 1, &id);
        }
        while let Some(Reverse((_, l, r, lid, rid))) = heap.pop() {
            if !alive[l] || !alive[r] || next[l] != r || id[l] != lid || id[r] != rid {
                continue;
            }
            id[l] = self.merges[&(lid, rid)].1;
            alive[r] = false;
            next[l] = next[r];
            if next[l] < n {
                prev[next[l]] = l;
            }
            if prev[l] < n {
                push(&mut heap, prev[l], l, &id);
            }
            if next[l] < n {
                push(&mut heap, l, next[l], &id);
            }
        }
        (0..n).filter(|&i| alive[i]).map(|i| id[i]).collect()
    }

    /// The raw bytes of a token sequence. Control tokens are included only with `special`.
    pub fn decode_bytes(&self, ids: &[u32], special: bool) -> Vec<u8> {
        let mut out = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if !special && self.is_control(id) {
                continue;
            }
            if let Some(b) = self.token_bytes(id) {
                out.extend_from_slice(b);
            }
        }
        out
    }

    /// Decodes to text; invalid UTF-8 becomes U+FFFD.
    pub fn decode(&self, ids: &[u32], special: bool) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids, special)).into_owned()
    }
}

enum Fragment<'t> {
    Text(&'t str),
    Token(u32),
}
