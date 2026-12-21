//! GGUF quant block types and CPU reference dequantisation (T018).
//!
//! [`GgmlType`] lists every ggml tensor type id with its block size and bytes per block, so the
//! reader can size any tensor. Dequantisation is implemented for the set the engine runs
//! (research D4): F32, F16, BF16, Q8_0, Q4_K, Q5_K and Q6_K. Layouts and arithmetic follow
//! `ggml-common.h` and `dequantize_row_*` in `ggml-quants.c`, including the order of the float
//! operations, so results match ggml bit for bit. This is the reference the GPU kernels are
//! tested against; it is not meant to be fast.

use half::{bf16, f16};

use crate::{Error, Result};

/// Weights per K-quant super-block (`QK_K`).
pub const QK_K: usize = 256;
/// Weights per Q8_0 block (`QK8_0`).
pub const QK8_0: usize = 32;
/// Bytes of packed 6-bit scales and mins in Q4_K/Q5_K (`K_SCALE_SIZE`).
pub const K_SCALE_SIZE: usize = 12;

macro_rules! ggml_types {
    ($($name:ident = $id:literal, $label:literal, $block:literal, $bytes:literal;)*) => {
        /// A ggml tensor type, numbered as `enum ggml_type` in ggml.h.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[allow(non_camel_case_types)]
        #[repr(u32)]
        pub enum GgmlType {
            $($name = $id,)*
        }

        impl GgmlType {
            /// The type for a ggml type id, or `None` for ids that ggml does not (or no longer)
            /// define.
            pub fn from_id(id: u32) -> Option<Self> {
                match id {
                    $($id => Some(GgmlType::$name),)*
                    _ => None,
                }
            }

            /// The name ggml prints, e.g. `Q4_K`.
            pub fn name(self) -> &'static str {
                match self {
                    $(GgmlType::$name => $label,)*
                }
            }

            /// Weights per block (1 for plain float and int types).
            pub fn block_size(self) -> usize {
                match self {
                    $(GgmlType::$name => $block,)*
                }
            }

            /// Bytes per block.
            pub fn bytes_per_block(self) -> usize {
                match self {
                    $(GgmlType::$name => $bytes,)*
                }
            }
        }
    };
}

ggml_types! {
    F32 = 0, "F32", 1, 4;
    F16 = 1, "F16", 1, 2;
    Q4_0 = 2, "Q4_0", 32, 18;
    Q4_1 = 3, "Q4_1", 32, 20;
    Q5_0 = 6, "Q5_0", 32, 22;
    Q5_1 = 7, "Q5_1", 32, 24;
    Q8_0 = 8, "Q8_0", 32, 34;
    Q8_1 = 9, "Q8_1", 32, 36;
    Q2_K = 10, "Q2_K", 256, 84;
    Q3_K = 11, "Q3_K", 256, 110;
    Q4_K = 12, "Q4_K", 256, 144;
    Q5_K = 13, "Q5_K", 256, 176;
    Q6_K = 14, "Q6_K", 256, 210;
    Q8_K = 15, "Q8_K", 256, 292;
    IQ2_XXS = 16, "IQ2_XXS", 256, 66;
    IQ2_XS = 17, "IQ2_XS", 256, 74;
    IQ3_XXS = 18, "IQ3_XXS", 256, 98;
    IQ1_S = 19, "IQ1_S", 256, 50;
    IQ4_NL = 20, "IQ4_NL", 32, 18;
    IQ3_S = 21, "IQ3_S", 256, 110;
    IQ2_S = 22, "IQ2_S", 256, 82;
    IQ4_XS = 23, "IQ4_XS", 256, 136;
    I8 = 24, "I8", 1, 1;
    I16 = 25, "I16", 1, 2;
    I32 = 26, "I32", 1, 4;
    I64 = 27, "I64", 1, 8;
    F64 = 28, "F64", 1, 8;
    IQ1_M = 29, "IQ1_M", 256, 56;
    BF16 = 30, "BF16", 1, 2;
    TQ1_0 = 34, "TQ1_0", 256, 54;
    TQ2_0 = 35, "TQ2_0", 256, 66;
    MXFP4 = 39, "MXFP4", 32, 17;
    NVFP4 = 40, "NVFP4", 64, 36;
    Q1_0 = 41, "Q1_0", 128, 18;
}

impl GgmlType {
    /// The ggml type id.
    pub fn id(self) -> u32 {
        self as u32
    }

    /// True for the types this engine dequantises and has kernels for (research D4).
    pub fn is_supported(self) -> bool {
        SUPPORTED.contains(&self)
    }

    /// Bytes in a row of `n` weights. `n` must be a multiple of the block size.
    pub fn row_bytes(self, n: u64) -> Result<u64> {
        row_bytes(self, n)
    }
}

/// The types the engine runs.
pub const SUPPORTED: [GgmlType; 7] = [
    GgmlType::F32,
    GgmlType::F16,
    GgmlType::BF16,
    GgmlType::Q8_0,
    GgmlType::Q4_K,
    GgmlType::Q5_K,
    GgmlType::Q6_K,
];

/// Bytes in a row of `n` weights of type `t` (`ggml_row_size`).
pub fn row_bytes(t: GgmlType, n: u64) -> Result<u64> {
    let block = t.block_size() as u64;
    if !n.is_multiple_of(block) {
        return Err(Error::Runtime(format!(
            "row of {n} weights is not a multiple of the {} block size {block}",
            t.name()
        )));
    }
    Ok(n / block * t.bytes_per_block() as u64)
}

/// Dequantises `src` (whole blocks of type `t`) into a new f32 vector.
pub fn dequantize(t: GgmlType, src: &[u8]) -> Result<Vec<f32>> {
    let bpb = t.bytes_per_block();
    if !src.len().is_multiple_of(bpb) {
        return Err(Error::Runtime(format!(
            "{} data of {} bytes is not a whole number of {bpb}-byte blocks",
            t.name(),
            src.len()
        )));
    }
    let mut out = vec![0.0f32; src.len() / bpb * t.block_size()];
    dequantize_into(t, src, &mut out)?;
    Ok(out)
}

/// Dequantises `src` into `dst`; `dst.len()` must be the number of weights in `src`.
pub fn dequantize_into(t: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    let (bpb, bs) = (t.bytes_per_block(), t.block_size());
    if !src.len().is_multiple_of(bpb) || src.len() / bpb * bs != dst.len() {
        return Err(Error::Runtime(format!(
            "{}: {} source bytes do not hold {} weights",
            t.name(),
            src.len(),
            dst.len()
        )));
    }
    let blocks = src.chunks_exact(bpb).zip(dst.chunks_exact_mut(bs));
    match t {
        GgmlType::F32 => blocks.for_each(|(s, d)| d[0] = f32::from_le_bytes([s[0], s[1], s[2], s[3]])),
        GgmlType::F16 => blocks.for_each(|(s, d)| d[0] = f16_at(s, 0)),
        GgmlType::BF16 => blocks.for_each(|(s, d)| d[0] = bf16::from_bits(u16_at(s, 0)).to_f32()),
        GgmlType::Q8_0 => blocks.for_each(|(s, d)| dequant_q8_0(s, d)),
        GgmlType::Q4_K => blocks.for_each(|(s, d)| dequant_q4_k(s, d)),
        GgmlType::Q5_K => blocks.for_each(|(s, d)| dequant_q5_k(s, d)),
        GgmlType::Q6_K => blocks.for_each(|(s, d)| dequant_q6_k(s, d)),
        other => {
            return Err(Error::Unsupported(format!(
                "quant type {} (id {}); supported: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K",
                other.name(),
                other.id()
            )));
        }
    }
    Ok(())
}

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

fn f16_at(b: &[u8], i: usize) -> f32 {
    f16::from_bits(u16_at(b, i)).to_f32()
}

/// `block_q8_0 { ggml_half d; int8_t qs[32]; }`, y = d·q.
fn dequant_q8_0(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    for (o, &q) in y.iter_mut().zip(&b[2..2 + QK8_0]) {
        *o = (q as i8) as f32 * d;
    }
}

/// Unpacks the 6-bit scale and min for sub-block `j` (0..8) from the 12 packed bytes `q`
/// (`get_scale_min_k4`): bytes 0-3 hold scales 0-3 in their low 6 bits, bytes 4-7 mins 0-3;
/// sub-blocks 4-7 take their low 4 bits from bytes 8-11 and their top 2 bits from the top two
/// bits of bytes 0-3 (scales) and 4-7 (mins).
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// `block_q4_K { half d; half dmin; uint8_t scales[12]; uint8_t qs[128]; }` (144 B).
fn dequant_q4_k(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let min = f16_at(b, 2);
    let scales = &b[4..4 + K_SCALE_SIZE];
    let qs = &b[4 + K_SCALE_SIZE..4 + K_SCALE_SIZE + QK_K / 2];
    for (j, (q, out)) in qs.chunks_exact(32).zip(y.chunks_exact_mut(64)).enumerate() {
        let (sc, m) = get_scale_min_k4(2 * j, scales);
        let (d1, m1) = (d * sc as f32, min * m as f32);
        let (sc, m) = get_scale_min_k4(2 * j + 1, scales);
        let (d2, m2) = (d * sc as f32, min * m as f32);
        for l in 0..32 {
            out[l] = d1 * (q[l] & 0x0F) as f32 - m1;
            out[l + 32] = d2 * (q[l] >> 4) as f32 - m2;
        }
    }
}

/// `block_q5_K { half d; half dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; }`
/// (176 B). Bit `2j` / `2j+1` of `qh[l]` is the fifth bit for the low / high nibble in chunk j.
fn dequant_q5_k(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let min = f16_at(b, 2);
    let scales = &b[4..4 + K_SCALE_SIZE];
    let qh = &b[4 + K_SCALE_SIZE..4 + K_SCALE_SIZE + QK_K / 8];
    let ql = &b[4 + K_SCALE_SIZE + QK_K / 8..4 + K_SCALE_SIZE + QK_K / 8 + QK_K / 2];
    for (j, (q, out)) in ql.chunks_exact(32).zip(y.chunks_exact_mut(64)).enumerate() {
        let (u1, u2) = (1u8 << (2 * j), 2u8 << (2 * j));
        let (sc, m) = get_scale_min_k4(2 * j, scales);
        let (d1, m1) = (d * sc as f32, min * m as f32);
        let (sc, m) = get_scale_min_k4(2 * j + 1, scales);
        let (d2, m2) = (d * sc as f32, min * m as f32);
        for l in 0..32 {
            let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
            let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
            out[l] = d1 * ((q[l] & 0x0F) + h1) as f32 - m1;
            out[l + 32] = d2 * ((q[l] >> 4) + h2) as f32 - m2;
        }
    }
}

/// `block_q6_K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; half d; }` (210 B).
fn dequant_q6_k(b: &[u8], y: &mut [f32]) {
    let ql_all = &b[..QK_K / 2];
    let qh_all = &b[QK_K / 2..QK_K / 2 + QK_K / 4];
    let sc_all = &b[QK_K / 2 + QK_K / 4..QK_K / 2 + QK_K / 4 + QK_K / 16];
    let d = f16_at(b, QK_K / 2 + QK_K / 4 + QK_K / 16);
    for (n, out) in y.chunks_exact_mut(128).enumerate() {
        let ql = &ql_all[n * 64..];
        let qh = &qh_all[n * 32..];
        let sc = &sc_all[n * 8..];
        let s = |i: usize| sc[i] as i8 as f32;
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i8 - 32;
            let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
            out[l] = d * s(is) * q1 as f32;
            out[l + 32] = d * s(is + 2) * q2 as f32;
            out[l + 64] = d * s(is + 4) * q3 as f32;
            out[l + 96] = d * s(is + 6) * q4 as f32;
        }
    }
}
