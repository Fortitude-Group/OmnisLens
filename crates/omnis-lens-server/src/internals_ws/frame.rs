//! Binary `TokenTrace` frames (`OILT`), contracts/internals-stream.md.
//!
//! Layout, all little-endian: a 32 byte header, then `n_sections` sections of
//! `u16 kind, u16 layer, u32 byte_len` followed by `byte_len` bytes of data. Sections are packed
//! with no alignment padding.
//!
//! Two points the contract leaves open are fixed here:
//! * a `(u32, f16)` pair is stored in 8 bytes, with 2 bytes of zero padding after the f16, so
//!   every entry is 4-byte aligned. Unused top-k slots hold position `0xFFFF_FFFF` and weight 0.
//! * the request id in the header is the FNV-1a 64 bit hash of the request id string.

use super::f16::{f16_to_f32, f32_to_f16};

pub const MAGIC: [u8; 4] = *b"OILT";
pub const HEADER_LEN: usize = 32;
pub const ATTN_TOPK: usize = 32;
pub const FINAL_TOPK: usize = 16;
pub const LENS_IDS: usize = 16;
pub const MEMORY_VALUES: usize = 6;
pub const EMPTY_POS: u32 = u32::MAX;

pub const KIND_ATTN_TOPK: u16 = 1;
pub const KIND_ATTN_GATE: u16 = 2;
pub const KIND_MEMORY: u16 = 3;
pub const KIND_LENS: u16 = 4;
pub const KIND_FINAL_TOPK: u16 = 5;
pub const KIND_TEXT: u16 = 6;

/// FNV-1a, 64 bit. Both ends compute it from the `request_id` string in `request_start`.
pub fn request_hash(request_id: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in request_id.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// One section of a trace. A model without the data simply omits the section.
#[derive(Debug, Clone, PartialEq)]
pub enum Section {
    /// Per head, up to 32 `(position, weight)` pairs, strongest first.
    AttnTopk {
        layer: u16,
        heads: Vec<Vec<(u32, f32)>>,
    },
    /// Per head gate value.
    AttnGate {
        layer: u16,
        gates: Vec<f32>,
    },
    /// Per v-head: decay, write, surprise, write_norm, state_norm, out_gate.
    Memory {
        layer: u16,
        heads: Vec<[f32; MEMORY_VALUES]>,
    },
    /// The final top-16 ids, then each layer's logits for those ids.
    Lens {
        ids: [u32; LENS_IDS],
        layers: Vec<[f32; LENS_IDS]>,
    },
    FinalTopk {
        entries: [(u32, f32); FINAL_TOPK],
    },
    Text(String),
}

impl Section {
    pub fn kind(&self) -> u16 {
        match self {
            Section::AttnTopk { .. } => KIND_ATTN_TOPK,
            Section::AttnGate { .. } => KIND_ATTN_GATE,
            Section::Memory { .. } => KIND_MEMORY,
            Section::Lens { .. } => KIND_LENS,
            Section::FinalTopk { .. } => KIND_FINAL_TOPK,
            Section::Text(_) => KIND_TEXT,
        }
    }

    /// The transformer layer the section belongs to; 0 where the section has no single layer.
    pub fn layer(&self) -> u16 {
        match self {
            Section::AttnTopk { layer, .. }
            | Section::AttnGate { layer, .. }
            | Section::Memory { layer, .. } => *layer,
            _ => 0,
        }
    }

    fn encode_data(&self, out: &mut Vec<u8>) {
        let put_f16 = |out: &mut Vec<u8>, v: f32| out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        match self {
            Section::AttnTopk { heads, .. } => {
                for head in heads {
                    for slot in 0..ATTN_TOPK {
                        let (pos, w) = head.get(slot).copied().unwrap_or((EMPTY_POS, 0.0));
                        out.extend_from_slice(&pos.to_le_bytes());
                        put_f16(out, w);
                        out.extend_from_slice(&[0, 0]);
                    }
                }
            }
            Section::AttnGate { gates, .. } => gates.iter().for_each(|g| put_f16(out, *g)),
            Section::Memory { heads, .. } => {
                heads.iter().flatten().for_each(|v| put_f16(out, *v));
            }
            Section::Lens { ids, layers } => {
                ids.iter().for_each(|id| out.extend_from_slice(&id.to_le_bytes()));
                layers.iter().flatten().for_each(|v| put_f16(out, *v));
            }
            Section::FinalTopk { entries } => {
                for (id, p) in entries {
                    out.extend_from_slice(&id.to_le_bytes());
                    put_f16(out, *p);
                    out.extend_from_slice(&[0, 0]);
                }
            }
            Section::Text(s) => out.extend_from_slice(s.as_bytes()),
        }
    }
}

/// The trace of one generated token.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenTrace {
    pub request_id: String,
    pub index: u32,
    pub token_id: u32,
    pub t_ms: f32,
    pub sections: Vec<Section>,
}

impl TokenTrace {
    /// Encode as one binary frame. Pass a filter to drop sections for one client.
    pub fn encode_with(&self, keep: impl Fn(&Section) -> bool) -> Vec<u8> {
        let kept: Vec<&Section> = self.sections.iter().filter(|s| keep(s)).collect();
        let mut out = Vec::with_capacity(HEADER_LEN + 1024);
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&super::wire::PROTOCOL_MAJOR.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&request_hash(&self.request_id).to_le_bytes());
        out.extend_from_slice(&self.index.to_le_bytes());
        out.extend_from_slice(&self.token_id.to_le_bytes());
        out.extend_from_slice(&self.t_ms.to_le_bytes());
        out.extend_from_slice(&(kept.len() as u32).to_le_bytes());
        for s in kept {
            let head = out.len();
            out.extend_from_slice(&s.kind().to_le_bytes());
            out.extend_from_slice(&s.layer().to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes()); // patched below
            let start = out.len();
            s.encode_data(&mut out);
            let len = (out.len() - start) as u32;
            out[head + 4..head + 8].copy_from_slice(&len.to_le_bytes());
        }
        out
    }

    pub fn encode(&self) -> Vec<u8> {
        self.encode_with(|_| true)
    }
}

/// A decoded frame, for tests and tools. The request is identified by hash only.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedTrace {
    pub major: u16,
    pub flags: u16,
    pub request_hash: u64,
    pub index: u32,
    pub token_id: u32,
    pub t_ms: f32,
    pub sections: Vec<Section>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FrameError {
    #[error("frame is too short")]
    Short,
    #[error("bad magic")]
    Magic,
    #[error("section kind {0} is unknown")]
    UnknownKind(u16),
    #[error("section of kind {0} has a bad length")]
    BadLength(u16),
    #[error("text section is not UTF-8")]
    Utf8,
}

struct Cursor<'a>(&'a [u8]);

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], FrameError> {
        if self.0.len() < n {
            return Err(FrameError::Short);
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn u16(&mut self) -> Result<u16, FrameError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap_or([0; 2])))
    }
    fn u32(&mut self) -> Result<u32, FrameError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap_or([0; 4])))
    }
    fn u64(&mut self) -> Result<u64, FrameError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap_or([0; 8])))
    }
    fn f16(&mut self) -> Result<f32, FrameError> {
        Ok(f16_to_f32(self.u16()?))
    }
}

pub fn decode(bytes: &[u8]) -> Result<DecodedTrace, FrameError> {
    let mut c = Cursor(bytes);
    if c.take(4)? != MAGIC {
        return Err(FrameError::Magic);
    }
    let major = c.u16()?;
    let flags = c.u16()?;
    let request_hash = c.u64()?;
    let index = c.u32()?;
    let token_id = c.u32()?;
    let t_ms = f32::from_bits(c.u32()?);
    let n = c.u32()?;
    let mut sections = Vec::new();
    for _ in 0..n {
        let kind = c.u16()?;
        let layer = c.u16()?;
        let len = c.u32()? as usize;
        sections.push(decode_section(kind, layer, c.take(len)?)?);
    }
    Ok(DecodedTrace {
        major,
        flags,
        request_hash,
        index,
        token_id,
        t_ms,
        sections,
    })
}

fn decode_section(kind: u16, layer: u16, data: &[u8]) -> Result<Section, FrameError> {
    let mut c = Cursor(data);
    let bad = FrameError::BadLength(kind);
    match kind {
        KIND_ATTN_TOPK => {
            if !data.len().is_multiple_of(ATTN_TOPK * 8) {
                return Err(bad);
            }
            let mut heads = Vec::new();
            for _ in 0..data.len() / (ATTN_TOPK * 8) {
                let mut head = Vec::new();
                for _ in 0..ATTN_TOPK {
                    let pos = c.u32()?;
                    let w = c.f16()?;
                    c.take(2)?;
                    if pos != EMPTY_POS {
                        head.push((pos, w));
                    }
                }
                heads.push(head);
            }
            Ok(Section::AttnTopk { layer, heads })
        }
        KIND_ATTN_GATE => {
            if !data.len().is_multiple_of(2) {
                return Err(bad);
            }
            let gates = (0..data.len() / 2).map(|_| c.f16()).collect::<Result<_, _>>()?;
            Ok(Section::AttnGate { layer, gates })
        }
        KIND_MEMORY => {
            if !data.len().is_multiple_of(MEMORY_VALUES * 2) {
                return Err(bad);
            }
            let mut heads = Vec::new();
            for _ in 0..data.len() / (MEMORY_VALUES * 2) {
                let mut h = [0.0; MEMORY_VALUES];
                for v in &mut h {
                    *v = c.f16()?;
                }
                heads.push(h);
            }
            Ok(Section::Memory { layer, heads })
        }
        KIND_LENS => {
            let ids_len = LENS_IDS * 4;
            if data.len() < ids_len || !(data.len() - ids_len).is_multiple_of(LENS_IDS * 2) {
                return Err(bad);
            }
            let mut ids = [0; LENS_IDS];
            for id in &mut ids {
                *id = c.u32()?;
            }
            let mut layers = Vec::new();
            for _ in 0..(data.len() - ids_len) / (LENS_IDS * 2) {
                let mut l = [0.0; LENS_IDS];
                for v in &mut l {
                    *v = c.f16()?;
                }
                layers.push(l);
            }
            Ok(Section::Lens { ids, layers })
        }
        KIND_FINAL_TOPK => {
            if data.len() != FINAL_TOPK * 8 {
                return Err(bad);
            }
            let mut entries = [(0, 0.0); FINAL_TOPK];
            for e in &mut entries {
                let id = c.u32()?;
                let p = c.f16()?;
                c.take(2)?;
                *e = (id, p);
            }
            Ok(Section::FinalTopk { entries })
        }
        KIND_TEXT => Ok(Section::Text(
            String::from_utf8(data.to_vec()).map_err(|_| FrameError::Utf8)?,
        )),
        other => Err(FrameError::UnknownKind(other)),
    }
}

/// Encode an f16 matrix payload (the binary frame that follows `prefill_attention`).
pub fn encode_matrix(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> TokenTrace {
        TokenTrace {
            request_id: "req-1".into(),
            index: 3,
            token_id: 42,
            t_ms: 12.5,
            sections: vec![
                Section::AttnTopk {
                    layer: 3,
                    heads: vec![vec![(0, 0.5), (2, 0.25)]],
                },
                Section::AttnGate {
                    layer: 3,
                    gates: vec![0.5, 0.25, 1.0],
                },
                Section::Memory {
                    layer: 0,
                    heads: vec![[0.5, 0.25, 1.0, 2.0, 4.0, 0.125]],
                },
                Section::Text("hi".into()),
            ],
        }
    }

    #[test]
    fn round_trips() {
        let t = sample();
        let d = decode(&t.encode()).unwrap();
        assert_eq!(d.index, 3);
        assert_eq!(d.request_hash, request_hash("req-1"));
        assert_eq!(d.sections, t.sections);
    }

    #[test]
    fn filter_drops_sections() {
        let t = sample();
        let d = decode(&t.encode_with(|s| !matches!(s, Section::AttnTopk { .. }))).unwrap();
        assert_eq!(d.sections.len(), 3);
    }

    #[test]
    fn rejects_truncated_and_bad_magic() {
        let b = sample().encode();
        assert_eq!(decode(&b[..40]), Err(FrameError::Short));
        let mut bad = b;
        bad[0] = b'X';
        assert_eq!(decode(&bad), Err(FrameError::Magic));
    }

    #[test]
    fn hash_is_fnv1a() {
        assert_eq!(request_hash(""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(request_hash("a"), 0xaf63_dc4c_8601_ec8c);
    }
}
