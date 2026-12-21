//! Qwen3.5's two mixers, as llama.cpp b13435 builds them (`src/models/qwen35.cpp`):
//! gated softmax attention on the full layers and Gated DeltaNet on the linear ones.

use super::ops::{
    AttnShape, add_into, attention, conv1d_silu_step, gated_delta_step, l2norm, rmsnorm, rmsnorm_heads,
    rope_neox, sigmoid, silu, softplus,
};
use super::weights::{AttnWeights, GdnWeights};
use super::{Rec, step};
use crate::model::config::ModelConfig;

/// Gated full attention (`build_layer_attn`).
///
/// `attn_q` yields `[q_h | gate_h]` for each head h in turn (`2 * head_dim` per head). q and k are
/// RMS-normed per head (`attn_q_norm`, `attn_k_norm`), RoPE'd NeoX-style on the first `n_rot`
/// dims, attended with scale `1/sqrt(head_dim)`, and the result is multiplied by `sigmoid(gate)`
/// before `attn_output`.
pub fn full_attn(
    cfg: &ModelConfig,
    w: &AttnWeights,
    x: &[f32],
    pos: usize,
    keys: &mut Vec<Vec<f32>>,
    values: &mut Vec<Vec<f32>>,
    rec: &mut Rec,
) -> Vec<f32> {
    let (hd, nh) = (cfg.head_dim as usize, cfg.n_head as usize);
    let mut qg = w.q.matvec(x);
    if let Some(b) = &w.q_bias {
        add_into(&mut qg, b);
    }
    rec.put(step::Q_FULL, &qg);
    let mut q = Vec::with_capacity(nh * hd);
    let mut gate = Vec::with_capacity(nh * hd);
    for head in qg.chunks_exact(2 * hd) {
        q.extend_from_slice(&head[..hd]);
        gate.extend_from_slice(&head[hd..]);
    }
    let mut k = w.k.matvec(x);
    if let Some(b) = &w.k_bias {
        add_into(&mut k, b);
    }
    let mut v = w.v.matvec(x);
    if let Some(b) = &w.v_bias {
        add_into(&mut v, b);
    }
    if let Some(n) = &w.q_norm {
        rmsnorm_heads(&mut q, hd, n, cfg.rms_eps);
    }
    if let Some(n) = &w.k_norm {
        rmsnorm_heads(&mut k, hd, n, cfg.rms_eps);
    }
    rope_neox(&mut q, hd, cfg.n_rot as usize, pos, cfg.rope_theta);
    rope_neox(&mut k, hd, cfg.n_rot as usize, pos, cfg.rope_theta);
    rec.put(step::Q, &q);
    rec.put(step::K, &k);
    rec.put(step::V, &v);
    rec.put(step::GATE, &gate);
    keys.push(k);
    values.push(v);
    let shape = AttnShape {
        n_head: nh,
        n_head_kv: cfg.n_head_kv as usize,
        head_dim: hd,
        head_dim_v: cfg.head_dim_v as usize,
        scale: 1.0 / (hd as f32).sqrt(),
    };
    let mut a = attention(&q, keys, values, &shape);
    rec.put(step::ATTN, &a);
    for (o, &g) in a.iter_mut().zip(&gate) {
        *o *= sigmoid(g);
    }
    rec.put(step::ATTN_GATED, &a);
    w.o.matvec(&a)
}

/// Recurrent state of one Gated DeltaNet layer.
#[derive(Debug, Clone)]
pub struct GdnState {
    /// The last `conv_k - 1` pre-conv `qkv` vectors, oldest first, `conv_dim` each.
    pub conv: Vec<f32>,
    /// `n_v_heads` states of `d_v x d_k`, laid out as [`gated_delta_step`] describes.
    pub s: Vec<f32>,
}

impl GdnState {
    pub fn new(cfg: &ModelConfig) -> Self {
        let l = cfg.linear.expect("qwen35 has a linear config");
        GdnState {
            conv: vec![0.0; (l.conv_k as usize - 1) * l.conv_dim() as usize],
            s: vec![0.0; (l.n_v_heads * l.d_v * l.d_k) as usize],
        }
    }
}

/// Gated DeltaNet (`build_layer_attn_linear`) for one token.
///
/// qkv = attn_qkv x, z = attn_gate x, beta = sigmoid(ssm_beta x),
/// gate = ssm_a * softplus(ssm_alpha x + ssm_dt.bias) (log of the decay), conv1d + SiLU over qkv,
/// split into q, k (n_k_heads x d_k) and v (n_v_heads x d_v), L2-norm q and k per head (eps =
/// rms_eps), then the delta rule per value head h reading key head `h % n_k_heads` (the GGUF
/// tiles value heads), output scaled by `1/sqrt(d_k)`. Each head's output is RMS-normed with
/// `ssm_norm`, multiplied by `silu(z)` and projected by `ssm_out`.
pub fn gdn(cfg: &ModelConfig, w: &GdnWeights, x: &[f32], st: &mut GdnState, rec: &mut Rec) -> Vec<f32> {
    let l = cfg.linear.expect("qwen35 has a linear config");
    let (nk, nv, dk, dv) = (
        l.n_k_heads as usize,
        l.n_v_heads as usize,
        l.d_k as usize,
        l.d_v as usize,
    );
    let qkv = w.qkv.matvec(x);
    let z = w.z.matvec(x);
    let beta: Vec<f32> = w.beta.matvec(x).into_iter().map(sigmoid).collect();
    let alpha = w.alpha.matvec(x);
    let gate: Vec<f32> = alpha
        .iter()
        .zip(&w.dt_bias)
        .zip(&w.a)
        .map(|((&al, &dt), &a)| softplus(al + dt) * a)
        .collect();
    rec.put(step::QKV, &qkv);
    rec.put(step::Z, &z);
    rec.put(step::BETA, &beta);
    rec.put(step::DECAY, &gate);

    let conv = conv1d_silu_step(&mut st.conv, &qkv, &w.conv, l.conv_k as usize);
    rec.put(step::CONV, &conv);
    let mut q = conv[..nk * dk].to_vec();
    let mut k = conv[nk * dk..2 * nk * dk].to_vec();
    let v = &conv[2 * nk * dk..];
    for head in q.chunks_exact_mut(dk) {
        l2norm(head, cfg.rms_eps);
    }
    for head in k.chunks_exact_mut(dk) {
        l2norm(head, cfg.rms_eps);
    }
    rec.put(step::Q, &q);
    rec.put(step::K, &k);
    rec.put(step::V, v);

    let scale = 1.0 / (dk as f32).sqrt();
    let mut out = Vec::with_capacity(nv * dv);
    for h in 0..nv {
        let kh = l.k_head_for(h as u32) as usize;
        let o = gated_delta_step(
            &mut st.s[h * dv * dk..(h + 1) * dv * dk],
            &q[kh * dk..(kh + 1) * dk],
            &k[kh * dk..(kh + 1) * dk],
            &v[h * dv..(h + 1) * dv],
            gate[h],
            beta[h],
            scale,
        );
        out.extend_from_slice(&o);
    }
    rec.put(step::GDN_OUT, &out);

    let mut normed = Vec::with_capacity(nv * dv);
    for (o, zh) in out.chunks_exact(dv).zip(z.chunks_exact(dv)) {
        let n = rmsnorm(o, &w.norm, cfg.rms_eps);
        normed.extend(n.iter().zip(zh).map(|(&a, &g)| a * silu(g)));
    }
    rec.put(step::GDN_NORMED, &normed);
    w.out.matvec(&normed)
}
