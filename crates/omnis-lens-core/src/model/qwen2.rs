//! Qwen2 / Qwen2.5 graph builder (T039): q/k/v projections with biases, NeoX RoPE over the
//! whole head, grouped-query attention without an output gate, SwiGLU FFN, tied LM head
//! (llama.cpp `src/models/qwen2.cpp`, `reference::qwen2`).
//!
//! Decode per layer: GEMV `[q, k, v]` over `attn_norm(x)` (norm fused), one residual-add of the
//! packed biases, RoPE + KV append, split-KV attention (+ combine past 256 positions),
//! `attn_output` added onto the residual, then the FFN (3 dispatches).
//!
//! Prefill runs the same layers on up to `prefill_rows` tokens at once: a separate RMSNorm, the
//! tiled matmul with the q/k/v biases fused (`BIAS`), RoPE + KV append, causal tiled attention,
//! `attn_output` added onto the residual, and the shared prefill FFN.

use super::config::ModelConfig;
use super::qwen35::prefill_ffn;
use super::{Built, DecodeScratch, State, capture_layer, decode_ffn, head_and_sampler, pack};
use crate::device::Gpu;
use crate::kernels::Kernels;
use crate::plan::buffers::storage;
use crate::plan::graph::{Bind, Graph};
use crate::plan::ops::{Emit, Seg};
use crate::plan::ops_mixer::{AttnIo, MatmulExtra};
use crate::plan::weights::{GpuWeights, WTensor};
use crate::{Error, Result};

pub fn build(ks: &Kernels, gpu: &Gpu, cfg: &ModelConfig, w: &GpuWeights, st: &State) -> Result<Built> {
    if cfg.head_dim != cfg.head_dim_v || ![64, 128, 256].contains(&cfg.head_dim) {
        return Err(Error::Unsupported(format!(
            "qwen2 with head_dim {}",
            cfg.head_dim
        )));
    }
    Ok(Built {
        decode: decode(ks, gpu, cfg, w, st)?,
        prefill: Some(prefill(ks, gpu, cfg, w, st)?),
    })
}

/// The one-token graph.
pub fn decode(ks: &Kernels, gpu: &Gpu, cfg: &ModelConfig, w: &GpuWeights, st: &State) -> Result<Graph> {
    let (hd, nq, nkv) = (cfg.head_dim, cfg.n_head, cfg.n_head_kv);
    let (off, len) = pack(&[nq * hd, nkv * hd, nkv * hd]);
    let s = DecodeScratch::new(&gpu.device, cfg, len, st.max_ctx);
    let cs = st
        .cs
        .as_ref()
        .ok_or_else(|| Error::Runtime("no RoPE table".into()))?;
    let mut e = Emit::new(ks);
    e.embed(w.get("token_embd.weight")?, &st.sampler.out_id, &st.x, false)?;
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    for i in 0..cfg.n_layers {
        e.layer = Some(i);
        let t = |n: &str| format!("blk.{i}.{n}");
        let segs = [
            Seg::all(w.get(&t("attn_q.weight"))?, off[0]),
            Seg::all(w.get(&t("attn_k.weight"))?, off[1]),
            Seg::all(w.get(&t("attn_v.weight"))?, off[2]),
        ];
        let norm = Some((w.vec(&t("attn_norm.weight"))?, cfg.rms_eps));
        e.gemv("q_k_v", &st.x, &s.proj, &segs, norm, false)?;
        // The three biases packed like `proj` (zeros in the padding), added in one pass.
        let bias = storage(&gpu.device, &format!("L{i} qkv bias"), len as u64 * 4);
        let mut any = false;
        for (name, o, n) in [
            ("attn_q.bias", off[0], nq * hd),
            ("attn_k.bias", off[1], nkv * hd),
            ("attn_v.bias", off[2], nkv * hd),
        ] {
            if w.has(&t(name)) {
                enc.copy_buffer_to_buffer(w.vec(&t(name))?, 0, &bias, o as u64 * 4, n as u64 * 4);
                any = true;
            }
        }
        if any {
            e.residual_add("qkv bias", Bind::whole(&bias), Bind::whole(&s.proj), len)?;
        }
        let (kc, vc) = &st.layers[i as usize];
        let io = AttnIo {
            n_q: nq,
            n_kv: nkv,
            head_dim: hd,
            n_rot: cfg.n_rot,
            max_ctx: st.max_ctx,
            eps: cfg.rms_eps,
            cs,
            q: (&s.proj, off[0], 0),
            q_head_stride: hd,
            k: (&s.proj, off[1], 0),
            v: (&s.proj, off[2], 0),
            qk_norm: None,
            gate_off: None,
            q_rot: &s.q_rot,
            kcache: kc,
            vcache: vc,
            out: &s.attn_o,
            part_o: &s.part_o,
            part_ml: &s.part_ml,
        };
        e.attention(&io, false)?;
        let o = [Seg::all(w.get(&t("attn_output.weight"))?, 0)];
        e.gemv("attn_output", &s.attn_o, &st.x, &o, None, true)?;
        decode_ffn(&mut e, w, cfg, st, &s, i)?;
        capture_layer(&mut e.g, st, cfg, i);
    }
    gpu.queue.submit([enc.finish()]);
    head_and_sampler(&mut e, w, cfg, st, &st.x)?;
    e.g.reset = st.reset_buffers(cfg);
    Ok(e.g)
}

/// Prefill matmul `Y[t, :] = X[t, :] · W^T + bias` (bias fused into the matmul when present).
fn matmul_bias(
    e: &mut Emit,
    what: &str,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    wt: &WTensor,
    bias: Option<&wgpu::Buffer>,
) -> Result<()> {
    let extra = bias.map_or(MatmulExtra::None, MatmulExtra::Bias);
    e.matmul_ex(
        what,
        Bind::whole(x),
        Bind::whole(y),
        Seg::all(wt, 0),
        false,
        extra,
    )
    .map(|_| ())
}

/// The prompt graph over up to `st.prefill_rows` tokens.
pub fn prefill(ks: &Kernels, gpu: &Gpu, cfg: &ModelConfig, w: &GpuWeights, st: &State) -> Result<Graph> {
    let device = &gpu.device;
    let rows = st.prefill_rows as u64;
    let buf = |name: &str, per_row: u32| storage(device, name, rows * per_row as u64 * 4);
    let (hd, nq, nkv, hidden, ffn) = (cfg.head_dim, cfg.n_head, cfg.n_head_kv, cfg.hidden, cfg.ffn);
    let xs = buf("p xs", hidden);
    let xn = buf("p xn", hidden);
    let qb = buf("p q", nq * hd);
    let kb = buf("p k", nkv * hd);
    let vb = buf("p v", nkv * hd);
    let q_rot = buf("p q_rot", nq * hd);
    let attn_o = buf("p attn_o", nq * hd);
    let gu = buf("p gu", 2 * ffn);
    let act = buf("p act", ffn);
    let up_off = rows * ffn as u64 * 4;
    let cs = st
        .cs
        .as_ref()
        .ok_or_else(|| Error::Runtime("no RoPE table".into()))?;
    let mut e = Emit::new(ks);
    e.embed(w.get("token_embd.weight")?, &st.tokens, &xs, true)?;
    for i in 0..cfg.n_layers {
        e.layer = Some(i);
        let t = |n: &str| format!("blk.{i}.{n}");
        let norm = w.vec(&t("attn_norm.weight"))?;
        e.rmsnorm(
            "attn_norm",
            Bind::whole(&xs),
            norm,
            Bind::whole(&xn),
            hidden,
            1,
            None,
            cfg.rms_eps,
            true,
        )?;
        for (what, name, out) in [("q", "attn_q", &qb), ("k", "attn_k", &kb), ("v", "attn_v", &vb)] {
            let bias = format!("{name}.bias");
            let bias = if w.has(&t(&bias)) {
                Some(w.vec(&t(&bias))?)
            } else {
                None
            };
            matmul_bias(
                &mut e,
                what,
                &xn,
                out,
                w.get(&t(&format!("{name}.weight")))?,
                bias,
            )?;
        }
        let (kc, vc) = &st.layers[i as usize];
        let io = AttnIo {
            n_q: nq,
            n_kv: nkv,
            head_dim: hd,
            n_rot: cfg.n_rot,
            max_ctx: st.max_ctx,
            eps: cfg.rms_eps,
            cs,
            q: (&qb, 0, nq * hd),
            q_head_stride: hd,
            k: (&kb, 0, nkv * hd),
            v: (&vb, 0, nkv * hd),
            qk_norm: None,
            gate_off: None,
            q_rot: &q_rot,
            kcache: kc,
            vcache: vc,
            out: &attn_o,
            part_o: &attn_o,
            part_ml: &attn_o,
        };
        e.attention(&io, true)?;
        let o = Seg::all(w.get(&t("attn_output.weight"))?, 0);
        e.matmul("attn_output", Bind::whole(&attn_o), Bind::whole(&xs), o, true)?;
        prefill_ffn(&mut e, w, cfg, i, [&xs, &xn, &gu, &act], up_off)?;
    }
    e.layer = None;
    let row = hidden as u64 * 4;
    e.g.copy(
        &xs,
        Box::new(move |s| (s.n_tokens.max(1) - 1) as u64 * row),
        &st.x,
        0,
        row,
    );
    head_and_sampler(&mut e, w, cfg, st, &st.x)?;
    e.g.reset = st.reset_buffers(cfg);
    Ok(e.g)
}
