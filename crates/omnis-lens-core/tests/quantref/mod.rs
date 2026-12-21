//! Test-only CPU reference for GGUF quant blocks (Q4_K, Q5_K, Q6_K, Q8_0, F32, F16, BF16).
//!
//! The dequantisers follow ggml's `dequantize_row_*` (ggml-quants.c) line for line. Test weights
//! are random bytes with finite random f16 scales: a dequant-versus-GPU comparison doesn't need a
//! real quantiser, only blocks the formats can hold.
#![allow(dead_code)]

pub mod bench;
pub mod gemv;
pub mod harness;

use half::{bf16, f16};

/// A weight storage type the kernels support, with its define name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QType {
    Q4K,
    Q5K,
    Q6K,
    Q80,
    F32,
    F16,
    BF16,
}

impl QType {
    /// Weights per block.
    pub fn block_len(self) -> usize {
        match self {
            QType::Q4K | QType::Q5K | QType::Q6K => 256,
            QType::Q80 => 32,
            _ => 1,
        }
    }
    /// Bytes per block.
    pub fn block_bytes(self) -> usize {
        match self {
            QType::Q4K => 144,
            QType::Q5K => 176,
            QType::Q6K => 210,
            QType::Q80 => 34,
            QType::F32 => 4,
            QType::F16 | QType::BF16 => 2,
        }
    }
    pub fn row_bytes(self, k: usize) -> usize {
        k / self.block_len() * self.block_bytes()
    }
    /// The preprocessor define that selects this type in quant_dequant-based kernels.
    pub fn define(self) -> &'static str {
        match self {
            QType::Q4K => "Q4K",
            QType::Q5K => "Q5K",
            QType::Q6K => "Q6K",
            QType::Q80 => "Q80",
            QType::F32 => "WF32",
            QType::F16 => "WF16",
            QType::BF16 => "WBF16",
        }
    }
}

/// xorshift64 byte stream.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform in [-1, 1).
    pub fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
    pub fn fill(&mut self, out: &mut [u8]) {
        for b in out {
            *b = self.next() as u8;
        }
    }
}

fn put_f16(out: &mut [u8], v: f32) {
    out[..2].copy_from_slice(&f16::from_f32(v).to_le_bytes());
}

/// `rows` random rows of `k` weights in type `t`, as raw GGUF bytes.
pub fn random_weights(t: QType, rows: usize, k: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let nblocks = rows * (k / t.block_len());
    let bb = t.block_bytes();
    let mut out = vec![0u8; nblocks * bb];
    match t {
        QType::F32 => {
            for c in out.chunks_exact_mut(4) {
                c.copy_from_slice(&rng.unit().to_le_bytes());
            }
        }
        QType::F16 => {
            for c in out.chunks_exact_mut(2) {
                put_f16(c, rng.unit());
            }
        }
        QType::BF16 => {
            for c in out.chunks_exact_mut(2) {
                c.copy_from_slice(&bf16::from_f32(rng.unit()).to_le_bytes());
            }
        }
        _ => {
            rng.fill(&mut out);
            for blk in out.chunks_exact_mut(bb) {
                // Scales of the size real models carry, so sums stay in a sane range.
                match t {
                    QType::Q4K | QType::Q5K => {
                        put_f16(&mut blk[0..2], rng.unit() * 2e-3);
                        put_f16(&mut blk[2..4], rng.unit() * 2e-3);
                    }
                    QType::Q6K => put_f16(&mut blk[208..210], rng.unit() * 1e-3),
                    QType::Q80 => put_f16(&mut blk[0..2], rng.unit() * 1e-2),
                    _ => unreachable!(),
                }
            }
        }
    }
    out
}

fn rd_f16(b: &[u8]) -> f32 {
    f16::from_le_bytes([b[0], b[1]]).to_f32()
}

/// ggml get_scale_min_k4.
fn scale_min_k4(j: usize, q: &[u8]) -> (f32, f32) {
    if j < 4 {
        ((q[j] & 63) as f32, (q[j + 4] & 63) as f32)
    } else {
        let d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d as f32, m as f32)
    }
}

fn dequant_q4k(b: &[u8], y: &mut [f32]) {
    let (d, dmin) = (rd_f16(&b[0..]), rd_f16(&b[2..]));
    let (scales, qs) = (&b[4..16], &b[16..144]);
    for j in 0..4 {
        let (s1, m1) = scale_min_k4(2 * j, scales);
        let (s2, m2) = scale_min_k4(2 * j + 1, scales);
        let q = &qs[32 * j..32 * j + 32];
        for l in 0..32 {
            y[64 * j + l] = d * s1 * (q[l] & 0xF) as f32 - dmin * m1;
            y[64 * j + 32 + l] = d * s2 * (q[l] >> 4) as f32 - dmin * m2;
        }
    }
}

fn dequant_q5k(b: &[u8], y: &mut [f32]) {
    let (d, dmin) = (rd_f16(&b[0..]), rd_f16(&b[2..]));
    let (scales, qh, qs) = (&b[4..16], &b[16..48], &b[48..176]);
    for j in 0..4 {
        let (s1, m1) = scale_min_k4(2 * j, scales);
        let (s2, m2) = scale_min_k4(2 * j + 1, scales);
        let (u1, u2) = (1u8 << (2 * j), 2u8 << (2 * j));
        let ql = &qs[32 * j..32 * j + 32];
        for l in 0..32 {
            let h1 = if qh[l] & u1 != 0 { 16.0 } else { 0.0 };
            let h2 = if qh[l] & u2 != 0 { 16.0 } else { 0.0 };
            y[64 * j + l] = d * s1 * ((ql[l] & 0xF) as f32 + h1) - dmin * m1;
            y[64 * j + 32 + l] = d * s2 * ((ql[l] >> 4) as f32 + h2) - dmin * m2;
        }
    }
}

fn dequant_q6k(b: &[u8], y: &mut [f32]) {
    let d = rd_f16(&b[208..]);
    for n in 0..2 {
        let ql = &b[64 * n..];
        let qh = &b[128 + 32 * n..];
        let sc = &b[192 + 8 * n..];
        let yy = &mut y[128 * n..];
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
            let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
            yy[l] = d * (sc[is] as i8) as f32 * q1 as f32;
            yy[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
            yy[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
            yy[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
        }
    }
}

fn dequant_q80(b: &[u8], y: &mut [f32]) {
    let d = rd_f16(b);
    for l in 0..32 {
        y[l] = d * (b[2 + l] as i8) as f32;
    }
}

/// Dequantises one row of `k` weights.
pub fn dequant_row(t: QType, row: &[u8], k: usize) -> Vec<f32> {
    let mut y = vec![0f32; k];
    let (bl, bb) = (t.block_len(), t.block_bytes());
    for (i, blk) in row.chunks_exact(bb).enumerate().take(k / bl) {
        let out = &mut y[i * bl..(i + 1) * bl];
        match t {
            QType::Q4K => dequant_q4k(blk, out),
            QType::Q5K => dequant_q5k(blk, out),
            QType::Q6K => dequant_q6k(blk, out),
            QType::Q80 => dequant_q80(blk, out),
            QType::F32 => out[0] = f32::from_le_bytes(blk.try_into().unwrap()),
            QType::F16 => out[0] = rd_f16(blk),
            QType::BF16 => out[0] = bf16::from_le_bytes([blk[0], blk[1]]).to_f32(),
        }
    }
    y
}

/// Dequantises every row.
pub fn dequant_all(t: QType, w: &[u8], k: usize) -> Vec<Vec<f32>> {
    w.chunks_exact(t.row_bytes(k))
        .map(|r| dequant_row(t, r, k))
        .collect()
}

/// y[n] = sum_k w[n][k] * x[k], accumulated in f64.
pub fn gemv_ref(w: &[Vec<f32>], x: &[f32]) -> Vec<f32> {
    w.iter()
        .map(|row| row.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32)
        .collect()
}

/// RMSNorm reference: x * rsqrt(mean(x^2) + eps) * w.
pub fn rmsnorm_ref(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() / x.len() as f64;
    let s = 1.0 / (ms + eps as f64).sqrt();
    x.iter().zip(w).map(|(a, b)| (*a as f64 * s) as f32 * b).collect()
}

/// Rounds through f16 (for kernels that stage inputs in f16).
pub fn round_f16(v: f32) -> f32 {
    f16::from_f32(v).to_f32()
}

/// Error relative to the reference's scale: max|a-b| / max(|b_i|, floor), floor = 1% of max|b|.
/// Pure per-element relative error explodes where random-sign dot products cancel to ~0.
pub fn rel_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "length mismatch");
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs() / b.abs().max(scale * 1e-2))
        .fold(0.0, f32::max)
}

pub fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}
