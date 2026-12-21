//! Unit tests of the reference ops against hand-computed values.

use super::ops::*;
use super::qwen35::{GdnState, gdn};
use super::weights::GdnWeights;
use super::{Rec, step};
use crate::model::config::{Arch, LayerKind, LinearAttnConfig, ModelConfig, TensorNaming};

fn close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len(), "length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol, "index {i}: {x} vs {y}\n  {a:?}\n  {b:?}");
    }
}

/// Deterministic values in [-scale, scale].
fn rand(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

#[test]
fn rmsnorm_matches_hand_value() {
    let y = rmsnorm(&[1.0, 2.0, 3.0, 4.0], &[1.0, 1.0, 1.0, 2.0], 0.0);
    let s = 1.0 / 7.5f32.sqrt();
    close(&y, &[s, 2.0 * s, 3.0 * s, 8.0 * s], 1e-6);
    // eps sits inside the square root.
    let y = rmsnorm(&[0.0, 0.0], &[1.0, 1.0], 1e-6);
    close(&y, &[0.0, 0.0], 0.0);
}

#[test]
fn l2norm_and_softplus() {
    let mut x = [3.0, 4.0];
    l2norm(&mut x, 1e-6);
    close(&x, &[0.6, 0.8], 1e-7);
    let mut z = [0.0, 0.0];
    l2norm(&mut z, 1e-6);
    close(&z, &[0.0, 0.0], 0.0);
    close(
        &[softplus(0.0), softplus(30.0), softplus(-30.0)],
        &[2f32.ln(), 30.0, 0.0],
        1e-6,
    );
}

#[test]
fn partial_rope_turns_only_the_first_n_rot_dims_neox_style() {
    // Two heads of 8 dims, 4 rotated: pairs (0,2) and (1,3), frequencies 1 and 10000^-0.5.
    let x0: Vec<f32> = (1..=16).map(|v| v as f32).collect();
    let mut x = x0.clone();
    rope_neox(&mut x, 8, 4, 0, 10_000.0);
    close(&x, &x0, 0.0);
    rope_neox(&mut x, 8, 4, 3, 10_000.0);
    for h in 0..2 {
        let b = h * 8;
        let (a0, a1) = (3.0f32, 3.0f32 * 0.01);
        let want = [
            x0[b] * a0.cos() - x0[b + 2] * a0.sin(),
            x0[b + 1] * a1.cos() - x0[b + 3] * a1.sin(),
            x0[b] * a0.sin() + x0[b + 2] * a0.cos(),
            x0[b + 1] * a1.sin() + x0[b + 3] * a1.cos(),
        ];
        close(&x[b..b + 4], &want, 1e-5);
        close(&x[b + 4..b + 8], &x0[b + 4..b + 8], 0.0);
    }
}

#[test]
fn conv_step_is_causal_and_uses_the_last_tap_for_the_current_input() {
    let w = [0.5, -1.0, 2.0];
    let mut state = vec![0.0; 2];
    let o1 = conv1d_silu_step(&mut state, &[1.0], &w, 3);
    let o2 = conv1d_silu_step(&mut state, &[2.0], &w, 3);
    let o3 = conv1d_silu_step(&mut state, &[3.0], &w, 3);
    close(&o1, &[silu(2.0)], 1e-7);
    close(&o2, &[silu(-1.0 + 4.0)], 1e-7);
    close(&o3, &[silu(0.5 - 2.0 + 6.0)], 1e-7);
    close(&state, &[2.0, 3.0], 0.0);
}

#[test]
fn gated_delta_step_hand_case() {
    // d_k = d_v = 2, scale 1.
    let mut s = vec![0.0; 4];
    // Step 1: g = 1, beta = 0.5, k = q = e0, v = (2, 3): u = (1, 1.5), S = k u^T.
    let o = gated_delta_step(&mut s, &[1.0, 0.0], &[1.0, 0.0], &[2.0, 3.0], 0.0, 0.5, 1.0);
    close(&o, &[1.0, 1.5], 1e-7);
    close(&s, &[1.0, 0.0, 1.5, 0.0], 1e-7);
    // Step 2: g = 0.5, beta = 1, k = e1, q = (1, 1), v = (1, 1).
    let o = gated_delta_step(
        &mut s,
        &[1.0, 1.0],
        &[0.0, 1.0],
        &[1.0, 1.0],
        0.5f32.ln(),
        1.0,
        1.0,
    );
    close(&s, &[0.5, 1.0, 0.75, 1.0], 1e-6);
    close(&o, &[1.5, 1.75], 1e-6);
}

/// The delta rule in the paper's / HF's orientation: S is d_k x d_v.
fn delta_rule_hf(
    s: &mut [Vec<f32>],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: f32,
    beta: f32,
    scale: f32,
) -> Vec<f32> {
    let g = gate.exp();
    for row in s.iter_mut() {
        for x in row.iter_mut() {
            *x *= g;
        }
    }
    let dv = v.len();
    let kv: Vec<f32> = (0..dv)
        .map(|j| (0..k.len()).map(|i| s[i][j] * k[i]).sum())
        .collect();
    let u: Vec<f32> = (0..dv).map(|j| (v[j] - kv[j]) * beta).collect();
    for i in 0..k.len() {
        for j in 0..dv {
            s[i][j] += k[i] * u[j];
        }
    }
    (0..dv)
        .map(|j| (0..k.len()).map(|i| s[i][j] * q[i]).sum::<f32>() * scale)
        .collect()
}

#[test]
fn gated_delta_step_matches_the_hf_recurrence() {
    let (dk, dv) = (5, 3);
    let mut s = vec![0.0; dk * dv];
    let mut s_hf = vec![vec![0.0; dv]; dk];
    for t in 0..6u64 {
        let q = rand(dk, 10 + t, 1.0);
        let k = rand(dk, 20 + t, 1.0);
        let v = rand(dv, 30 + t, 2.0);
        let gate = -0.3 * (t as f32 + 1.0);
        let beta = 0.2 + 0.1 * t as f32;
        let o = gated_delta_step(&mut s, &q, &k, &v, gate, beta, 0.7);
        let o_hf = delta_rule_hf(&mut s_hf, &q, &k, &v, gate, beta, 0.7);
        close(&o, &o_hf, 1e-5);
    }
    for i in 0..dk {
        for j in 0..dv {
            assert!((s[j * dk + i] - s_hf[i][j]).abs() < 1e-5, "S[{i}][{j}]");
        }
    }
}

#[test]
fn value_heads_are_tiled_over_key_heads() {
    let l = LinearAttnConfig {
        n_k_heads: 16,
        n_v_heads: 32,
        d_k: 128,
        d_v: 128,
        conv_k: 4,
    };
    assert_eq!(l.k_head_for(0), 0);
    assert_eq!(l.k_head_for(1), 1);
    assert_eq!(l.k_head_for(15), 15);
    assert_eq!(l.k_head_for(16), 0);
    assert_eq!(l.k_head_for(17), 1);
}

fn tiny_cfg(lin: LinearAttnConfig, hidden: u32) -> ModelConfig {
    ModelConfig {
        arch: Arch::Qwen35,
        n_layers: 1,
        hidden,
        ffn: 8,
        n_head: 1,
        n_head_kv: 1,
        head_dim: 4,
        head_dim_v: 4,
        rope_theta: 1e7,
        n_rot: 2,
        rope_sections: None,
        rms_eps: 1e-6,
        layer_kind: vec![LayerKind::Linear],
        full_attn_interval: Some(4),
        linear: Some(lin),
        vocab: 4,
        tied: true,
        context_max: 64,
        tensor_naming: TensorNaming::Split,
        file_type: None,
    }
}

/// A whole GDN block on a tiny model, checked step by step against the ops with the tiled
/// mapping spelled out: value head h reads key head h % n_k_heads, not h / (n_v / n_k).
#[test]
fn gdn_block_reads_key_head_v_mod_nk() {
    let lin = LinearAttnConfig {
        n_k_heads: 2,
        n_v_heads: 4,
        d_k: 3,
        d_v: 2,
        conv_k: 2,
    };
    let hid = 6usize;
    let cfg = tiny_cfg(lin, hid as u32);
    let (nk, nv, dk, dv) = (2, 4, 3, 2);
    let cd = lin.conv_dim() as usize;
    let w = GdnWeights {
        qkv: Mat::new(cd, hid, rand(cd * hid, 1, 0.5)),
        z: Mat::new(nv * dv, hid, rand(nv * dv * hid, 2, 0.5)),
        beta: Mat::new(nv, hid, rand(nv * hid, 3, 0.5)),
        alpha: Mat::new(nv, hid, rand(nv * hid, 4, 0.5)),
        conv: rand(2 * cd, 5, 1.0),
        dt_bias: rand(nv, 6, 1.0),
        a: rand(nv, 7, 1.0).iter().map(|v| -v.abs() - 0.1).collect(),
        norm: rand(dv, 8, 1.0),
        out: Mat::new(hid, nv * dv, rand(hid * nv * dv, 9, 0.5)),
    };
    let mut st = GdnState::new(&cfg);
    let mut s_manual = vec![0.0f32; nv * dv * dk];
    let mut conv_state = vec![0.0f32; cd];
    for t in 0..3u64 {
        let x = rand(hid, 100 + t, 1.0);
        let mut lt = super::LayerTrace {
            layer: 0,
            kind: LayerKind::Linear,
            steps: Vec::new(),
        };
        let got = gdn(&cfg, &w, &x, &mut st, &mut Rec(Some(&mut lt)));

        let qkv = w.qkv.matvec(&x);
        let conv = conv1d_silu_step(&mut conv_state, &qkv, &w.conv, 2);
        let mut q = conv[..nk * dk].to_vec();
        let mut k = conv[nk * dk..2 * nk * dk].to_vec();
        q.chunks_exact_mut(dk).for_each(|h| l2norm(h, 1e-6));
        k.chunks_exact_mut(dk).for_each(|h| l2norm(h, 1e-6));
        let beta = w.beta.matvec(&x);
        let alpha = w.alpha.matvec(&x);
        let z = w.z.matvec(&x);
        let mut normed = Vec::new();
        for h in 0..nv {
            let kh = h % nk;
            let gate = softplus(alpha[h] + w.dt_bias[h]) * w.a[h];
            let o = gated_delta_step(
                &mut s_manual[h * dv * dk..(h + 1) * dv * dk],
                &q[kh * dk..(kh + 1) * dk],
                &k[kh * dk..(kh + 1) * dk],
                &conv[2 * nk * dk + h * dv..2 * nk * dk + (h + 1) * dv],
                gate,
                sigmoid(beta[h]),
                1.0 / (dk as f32).sqrt(),
            );
            let n = rmsnorm(&o, &w.norm, 1e-6);
            normed.extend(n.iter().zip(&z[h * dv..(h + 1) * dv]).map(|(a, g)| a * silu(*g)));
        }
        close(lt.get(step::GDN_NORMED).unwrap(), &normed, 1e-6);
        close(&got, &w.out.matvec(&normed), 1e-6);
    }
    close(&st.s, &s_manual, 1e-6);
}

#[test]
fn grouped_attention_maps_consecutive_query_heads_to_one_kv_head() {
    // 4 query heads over 2 KV heads, head_dim 2, a single cached position: the output of each
    // query head is its KV head's value whatever the scores.
    let keys = vec![vec![1.0, 0.0, 0.0, 1.0]];
    let values = vec![vec![10.0, 11.0, 20.0, 21.0]];
    let shape = AttnShape {
        n_head: 4,
        n_head_kv: 2,
        head_dim: 2,
        head_dim_v: 2,
        scale: 1.0,
    };
    let o = attention(&rand(8, 1, 1.0), &keys, &values, &shape);
    close(&o, &[10.0, 11.0, 10.0, 11.0, 20.0, 21.0, 20.0, 21.0], 1e-6);
    // Two positions: softmax weights from q.k.
    let keys = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let values = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let shape = AttnShape {
        n_head: 1,
        n_head_kv: 1,
        head_dim: 2,
        head_dim_v: 2,
        scale: 0.5,
    };
    let o = attention(&[2.0, 0.0], &keys, &values, &shape);
    let p = 1.0 / (1.0 + (-1.0f32).exp());
    close(&o, &[p, 1.0 - p], 1e-6);
}

#[test]
fn threaded_matvec_equals_the_plain_loop() {
    let (rows, cols) = (1000, 300);
    let m = Mat::new(rows, cols, rand(rows * cols, 42, 1.0));
    let x = rand(cols, 43, 1.0);
    let y = m.matvec(&x);
    for r in [0, 1, 63, 64, 500, 999] {
        let want: f64 = m.row(r).iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
        assert!((y[r] as f64 - want).abs() < 1e-4, "row {r}");
    }
}

#[test]
fn top_n_orders_largest_first() {
    assert_eq!(top_n(&[0.1, 3.0, -1.0, 2.0], 2), vec![1, 3]);
    assert_eq!(argmax(&[0.1, 3.0, -1.0, 3.0]), 1);
    let ls = log_softmax(&[0.0, 0.0]);
    close(&ls, &[-(2f32.ln()), -(2f32.ln())], 1e-6);
}
