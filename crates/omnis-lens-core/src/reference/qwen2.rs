//! Qwen2 / Qwen2.5 softmax attention: q/k/v projections with biases, NeoX RoPE over the whole
//! head, grouped-query attention, output projection (llama.cpp `src/models/qwen2.cpp`).

use super::ops::{AttnShape, add_into, attention, rope_neox};
use super::weights::AttnWeights;
use super::{Rec, step};
use crate::model::config::ModelConfig;

/// Runs one token through a qwen2 attention block. `x` is the normed input; the new key and value
/// are appended to the caches. Returns the block output (after `attn_output`).
pub fn attn(
    cfg: &ModelConfig,
    w: &AttnWeights,
    x: &[f32],
    pos: usize,
    keys: &mut Vec<Vec<f32>>,
    values: &mut Vec<Vec<f32>>,
    rec: &mut Rec,
) -> Vec<f32> {
    let hd = cfg.head_dim as usize;
    let mut q = w.q.matvec(x);
    let mut k = w.k.matvec(x);
    let mut v = w.v.matvec(x);
    for (t, b) in [(&mut q, &w.q_bias), (&mut k, &w.k_bias), (&mut v, &w.v_bias)] {
        if let Some(b) = b {
            add_into(t, b);
        }
    }
    rope_neox(&mut q, hd, cfg.n_rot as usize, pos, cfg.rope_theta);
    rope_neox(&mut k, hd, cfg.n_rot as usize, pos, cfg.rope_theta);
    rec.put(step::Q, &q);
    rec.put(step::K, &k);
    rec.put(step::V, &v);
    keys.push(k);
    values.push(v);
    let shape = AttnShape {
        n_head: cfg.n_head as usize,
        n_head_kv: cfg.n_head_kv as usize,
        head_dim: hd,
        head_dim_v: cfg.head_dim_v as usize,
        scale: 1.0 / (hd as f32).sqrt(),
    };
    let a = attention(&q, keys, values, &shape);
    rec.put(step::ATTN, &a);
    w.o.matvec(&a)
}
