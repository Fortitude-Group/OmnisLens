//! Fused q/k-norm + NeoX RoPE + KV append (T031): CPU references, the text-only MRoPE
//! equivalence proof for Qwen3.5, and the GPU kernel for Qwen3.5 (partial, normed, [q | gate]
//! interleave) and Qwen2.5 (full rotary) shapes.

mod common;

use bytemuck::{Pod, Zeroable};
use half::f16;
use omnis_lens_core::kernels::{Kernels, Variant};
use omnis_lens_core::plan::buffers;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RopeParams {
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    n_rot: u32,
    pos0: u32,
    max_ctx: u32,
    n_tokens: u32,
    eps: f32,
    q_off: u32,
    q_tok_stride: u32,
    q_head_stride: u32,
    k_off: u32,
    k_tok_stride: u32,
    v_off: u32,
    v_tok_stride: u32,
    _p0: u32,
}

/// The cos/sin table the plan uploads: entry pos * n_rot/2 + j = angle pos * theta^(-2j/n_rot).
fn rope_table(theta: f64, n_rot: usize, max_pos: usize) -> Vec<[f32; 2]> {
    let half = n_rot / 2;
    let mut t = Vec::with_capacity(max_pos * half);
    for p in 0..max_pos {
        for j in 0..half {
            let a = p as f64 * theta.powf(-2.0 * j as f64 / n_rot as f64);
            t.push([a.cos() as f32, a.sin() as f32]);
        }
    }
    t
}

/// Plain partial NeoX rotation of the first n_rot dims (pairs (j, j + n_rot/2)), in f64.
fn neox(x: &[f64], pos: u32, n_rot: usize, theta: f64) -> Vec<f64> {
    let half = n_rot / 2;
    let mut y = x.to_vec();
    for j in 0..half {
        let a = pos as f64 * theta.powf(-2.0 * j as f64 / n_rot as f64);
        let (c, s) = (a.cos(), a.sin());
        y[j] = x[j] * c - x[j + half] * s;
        y[j + half] = x[j + half] * c + x[j] * s;
    }
    y
}

/// Hugging Face Qwen3.5 interleaved MRoPE (`recomposition_frequencies` + `apply_rotary_pos_emb`)
/// for positions (t, h, w) and mrope_section `sec`.
fn mrope_hf(x: &[f64], thw: [u32; 3], sec: [usize; 3], n_rot: usize, theta: f64) -> Vec<f64> {
    let half = n_rot / 2;
    let inv: Vec<f64> = (0..half)
        .map(|j| theta.powf(-2.0 * j as f64 / n_rot as f64))
        .collect();
    let freq = |d: usize| -> Vec<f64> { inv.iter().map(|f| thw[d] as f64 * f).collect() };
    let mut f = freq(0);
    for (dim, offset) in [(1usize, 1usize), (2, 2)] {
        let fd = freq(dim);
        let length = sec[dim] * 3;
        let mut i = offset;
        while i < length {
            f[i] = fd[i];
            i += 3;
        }
    }
    let emb: Vec<f64> = f.iter().chain(f.iter()).cloned().collect(); // cat(freqs, freqs)
    let rot = &x[..n_rot];
    let rotate_half: Vec<f64> = (0..n_rot)
        .map(|i| if i < half { -rot[i + half] } else { rot[i - half] })
        .collect();
    let mut y: Vec<f64> = (0..n_rot)
        .map(|i| rot[i] * emb[i].cos() + rotate_half[i] * emb[i].sin())
        .collect();
    y.extend_from_slice(&x[n_rot..]);
    y
}

#[test]
fn text_only_mrope_is_plain_partial_neox() {
    // Qwen3.5: head_dim 256, partial_rotary_factor 0.25 -> 64 rotated dims, theta 1e7,
    // mrope_section [11, 11, 10] (sums to 32 = n_rot / 2), mrope_interleaved.
    let (hd, n_rot, theta, sec) = (256, 64, 1e7, [11, 11, 10]);
    let x: Vec<f64> = common::rand_f32(hd, 1, 1.0).into_iter().map(f64::from).collect();
    for pos in [0u32, 1, 7, 100, 4095, 32767] {
        let a = mrope_hf(&x, [pos, pos, pos], sec, n_rot, theta);
        let b = neox(&x, pos, n_rot, theta);
        assert_eq!(a, b, "text-only MRoPE must equal plain partial NeoX at pos {pos}");
        assert_eq!(&a[n_rot..], &x[n_rot..], "dims past n_rot pass through");
    }
    // The comparison is sensitive: different h/w positions do change the result.
    let a = mrope_hf(&x, [10, 13, 17], sec, n_rot, theta);
    assert_ne!(a, neox(&x, 10, n_rot, theta));
}

fn norm(x: &[f64], w: &[f32], eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, w)| v * inv * *w as f64).collect()
}

fn unpack(u: u32) -> [f32; 2] {
    [
        f16::from_bits(u as u16).to_f32(),
        f16::from_bits((u >> 16) as u16).to_f32(),
    ]
}

#[allow(clippy::too_many_arguments)]
fn check(
    hq: usize,
    hkv: usize,
    hd: usize,
    n_rot: usize,
    theta: f64,
    qk_norm: bool,
    gate_pairs: bool,
    t: usize,
    pos0: u32,
) {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let max_ctx = 64usize;
    let eps = 1e-6f32;
    let q_head_stride = if gate_pairs { 2 * hd } else { hd };
    // One fused projection row per token: [q heads (maybe with gates) | k heads | v heads].
    let tok = hq * q_head_stride + 2 * hkv * hd;
    let src = common::rand_f32(t * tok, 2, 2.0);
    let qnw = common::rand_f32(hd, 3, 1.5);
    let knw = common::rand_f32(hd, 4, 1.5);
    let p = RopeParams {
        n_q_heads: hq as u32,
        n_kv_heads: hkv as u32,
        head_dim: hd as u32,
        n_rot: n_rot as u32,
        pos0,
        max_ctx: max_ctx as u32,
        n_tokens: t as u32,
        eps,
        q_off: 0,
        q_tok_stride: tok as u32,
        q_head_stride: q_head_stride as u32,
        k_off: (hq * q_head_stride) as u32,
        k_tok_stride: tok as u32,
        v_off: (hq * q_head_stride + hkv * hd) as u32,
        v_tok_stride: tok as u32,
        _p0: 0,
    };
    let ks = Kernels::new(&gpu);
    let mut v = Variant::new("rope", "main");
    if qk_norm {
        v = v.define("QK_NORM");
    }
    let k = ks.get(&v).unwrap();
    let dev = &gpu.device;
    let params = buffers::Params::new(dev, "p", 64);
    params.write(&gpu.queue, &p);
    let table: Vec<f32> = rope_table(theta, n_rot, max_ctx).into_iter().flatten().collect();
    let cs = buffers::upload_f32(dev, "cs", &table);
    let sb = buffers::upload_f32(dev, "src", &src);
    let qout = buffers::storage(dev, "q", (t * hq * hd * 4) as u64);
    let kc = buffers::storage(dev, "kc", (hkv * max_ctx * hd * 2) as u64);
    let vc = buffers::storage(dev, "vc", (hkv * max_ctx * hd * 2) as u64);
    let qw = buffers::upload_f32(dev, "qnw", &qnw);
    let kw = buffers::upload_f32(dev, "knw", &knw);
    let mut b: Vec<&wgpu::Buffer> = vec![&params.buffer, &cs, &sb, &sb, &sb, &qout, &kc, &vc];
    if qk_norm {
        b.extend([&qw, &kw]);
    }
    let mut enc = dev.create_command_encoder(&Default::default());
    buffers::dispatch_once(dev, &mut enc, &k, &b, [(hq + 2 * hkv) as u32, t as u32, 1]);
    gpu.queue.submit([enc.finish()]);
    let gq = buffers::read_f32_blocking(dev, &gpu.queue, &qout);
    let gk = buffers::read_u32_blocking(dev, &gpu.queue, &kc);
    let gv = buffers::read_u32_blocking(dev, &gpu.queue, &vc);

    let (nb, np) = (hd / 8, hd / 2);
    let mut qerr = 0f64;
    for ti in 0..t {
        let pos = pos0 + ti as u32;
        let row = &src[ti * tok..(ti + 1) * tok];
        for h in 0..hq + 2 * hkv {
            let (off, w) = if h < hq {
                (h * q_head_stride, &qnw)
            } else if h < hq + hkv {
                (p.k_off as usize + (h - hq) * hd, &knw)
            } else {
                (p.v_off as usize + (h - hq - hkv) * hd, &knw)
            };
            let x: Vec<f64> = row[off..off + hd].iter().map(|v| *v as f64).collect();
            if h >= hq + hkv {
                let kvh = h - hq - hkv;
                for i in 0..np {
                    let got = unpack(gv[(kvh * max_ctx + pos as usize) * np + i]);
                    let want = [
                        f16::from_f64(x[2 * i]).to_f32(),
                        f16::from_f64(x[2 * i + 1]).to_f32(),
                    ];
                    assert_eq!(got, want, "v cache t{ti} h{kvh} pair {i}");
                }
                continue;
            }
            let xn = if qk_norm { norm(&x, w, eps as f64) } else { x };
            let y = neox(&xn, pos, n_rot, theta);
            if h < hq {
                for (d, want) in y.iter().enumerate() {
                    let g = gq[(ti * hq + h) * hd + d] as f64;
                    qerr = qerr.max((g - want).abs() / want.abs().max(0.1));
                }
            } else {
                let kvh = h - hq;
                for d in 0..hd {
                    let (blk, w4) = (d / 8, (d % 8) / 2);
                    let pair = unpack(gk[((kvh * nb + blk) * max_ctx + pos as usize) * 4 + w4]);
                    let got = pair[d % 2] as f64;
                    let tol = 1e-3 * y[d].abs().max(0.05);
                    assert!(
                        (got - y[d]).abs() <= tol,
                        "k cache t{ti} h{kvh} d{d}: {got} vs {}",
                        y[d]
                    );
                }
            }
        }
    }
    eprintln!("rope hq{hq} hkv{hkv} hd{hd} n_rot{n_rot}: q max rel err {qerr:.2e}");
    assert!(qerr < 1e-4, "q max rel err {qerr}");
}

#[test]
fn qwen35_partial_rope_with_qk_norm_and_gate_interleave() {
    check(8, 2, 256, 64, 1e7, true, true, 3, 5);
}

#[test]
fn qwen35_4b_shape_at_high_position() {
    check(16, 4, 256, 64, 1e7, true, true, 2, 60);
}

#[test]
fn qwen2_full_rope_no_norm() {
    check(14, 2, 64, 64, 1e6, false, false, 4, 0);
}
