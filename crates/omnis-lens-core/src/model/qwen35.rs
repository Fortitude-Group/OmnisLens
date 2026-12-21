//! Qwen3.5 hybrid graph builder (T038): Gated DeltaNet layers with full gated attention on
//! every fourth layer, as llama.cpp b13435 builds them (`src/models/qwen35.cpp`) and the CPU
//! reference (`reference::qwen35`) computes them.
//!
//! Decode, per linear layer (3 dispatches + FFN 2, T085):
//! 1. one GEMV over `attn_norm(x)` (norm fused) writing `[qkv | z | beta | alpha]` into `proj`,
//!    with conv1d + SiLU over the qkv rows fused into its store (each thread rolls the conv
//!    state of the channel it writes). Merged files read row ranges of `attn_qkv_gate` and
//!    `ssm_beta_alpha_cat`; Q4_K qkv/z with Q8_0 beta/alpha still share the dispatch (TAIL_Q80),
//!    other type mixes take one dispatch per type and a separate conv;
//! 2. the delta-rule recurrence (q/k L2 norm, decay and beta fused) into `gdn_o`;
//! 3. `ssm_out` GEMV added onto the residual, reading the gated per-head RMSNorm
//!    `norm(gdn_o) * silu(z)` on the fly.
//!
//! Per full layer (4 or 5 dispatches + FFN 2): GEMV `[q|gate, k, v]` over `attn_norm(x)`, RoPE
//! with the per-head q/k norm and the f16 KV append, split-KV attention with the sigmoid gate
//! (plus a combine pass past 256 positions), `attn_output` added onto the residual.
//!
//! FFN: gate/up GEMV over `post_attention_norm(x)` with SwiGLU in its epilogue, then `ffn_down`
//! added onto the residual. `OIL_NO_FUSE` (kernels::fusion_off) brings back any unfused step.
//!
//! Trace stages in the fused decode list (the wire lane inserts its dispatches there; the
//! `[Stage: ...]` comments in [`decode`] mark the spots): AfterMixer(l) any time after linear
//! layer l's first GEMV (z sits in `proj` until layer l+1's); AfterAttention(l) after full layer
//! l's `attention_decode` partial/combine; AfterLayer(l) after `ffn_down`; Final after `lm_head`.
//!
//! Prefill runs the same sequence on up to `prefill_rows` tokens at once with the tiled matmul,
//! a separate RMSNorm (the matmul has no fused norm), the conv/delta-net kernels walking the
//! tokens, and causal tiled attention.

use super::config::{LayerKind, ModelConfig, TensorNaming};
use super::{Built, DecodeScratch, State, capture_layer, decode_ffn, head_and_sampler, pack};
use crate::kernels::{Kernels, fusion_off};
use crate::plan::buffers::storage;
use crate::plan::graph::{Bind, Graph};
use crate::plan::ops::{Emit, Fuse, Seg};
use crate::plan::ops_mixer::AttnIo;
use crate::plan::prefill_plan::linear_projections;
use crate::plan::weights::{GpuWeights, WTensor};
use crate::{Error, Result};

/// Row ranges of the linear layer's input projections: (qkv, z, beta, alpha).
fn linear_segs<'w>(w: &'w GpuWeights, cfg: &ModelConfig, i: u32) -> Result<[(&'w WTensor, u64, u64); 4]> {
    let l = cfg.linear.expect("qwen35 linear config");
    let t = |n: &str| format!("blk.{i}.{n}");
    let (conv, vd, nv) = (
        l.conv_dim() as u64,
        (l.n_v_heads * l.d_v) as u64,
        l.n_v_heads as u64,
    );
    Ok(match cfg.tensor_naming {
        TensorNaming::Split => [
            (w.get(&t("attn_qkv.weight"))?, 0, conv),
            (w.get(&t("attn_gate.weight"))?, 0, vd),
            (w.get(&t("ssm_beta.weight"))?, 0, nv),
            (w.get(&t("ssm_alpha.weight"))?, 0, nv),
        ],
        TensorNaming::Merged => {
            let qz = w.get(&t("attn_qkv_gate.weight"))?;
            let ba = w.get(&t("ssm_beta_alpha_cat.weight"))?;
            [(qz, 0, conv), (qz, conv, vd), (ba, 0, nv), (ba, nv, nv)]
        }
    })
}

/// Decode `proj` layout of a linear layer: offsets of qkv, z, beta, alpha.
fn linear_layout(cfg: &ModelConfig) -> (Vec<u32>, u32) {
    let l = cfg.linear.expect("qwen35 linear config");
    pack(&[l.conv_dim(), l.n_v_heads * l.d_v, l.n_v_heads, l.n_v_heads])
}

/// Decode `proj` layout of a full layer: offsets of q|gate, k, v.
fn full_layout(cfg: &ModelConfig) -> (Vec<u32>, u32) {
    let kv = cfg.n_head_kv * cfg.head_dim;
    pack(&[2 * cfg.n_head * cfg.head_dim, kv, cfg.n_head_kv * cfg.head_dim_v])
}

fn check(cfg: &ModelConfig) -> Result<()> {
    let l = cfg.linear.expect("qwen35 linear config");
    if l.d_k != 128 || l.d_v != 128 || l.conv_k != 4 {
        return Err(Error::Unsupported(format!(
            "qwen35 linear attention with d_k {} d_v {} conv {}: the kernels are built for 128/128/4",
            l.d_k, l.d_v, l.conv_k
        )));
    }
    if cfg.head_dim != cfg.head_dim_v || ![64, 128, 256].contains(&cfg.head_dim) {
        return Err(Error::Unsupported(format!(
            "qwen35 full attention with head_dim {}/{}",
            cfg.head_dim, cfg.head_dim_v
        )));
    }
    Ok(())
}

pub fn build(
    ks: &Kernels,
    device: &wgpu::Device,
    cfg: &ModelConfig,
    w: &GpuWeights,
    st: &State,
) -> Result<Built> {
    check(cfg)?;
    Ok(Built {
        decode: decode(ks, device, cfg, w, st)?,
        prefill: Some(prefill(ks, device, cfg, w, st)?),
    })
}

/// Where the glass-box trace reads a decode graph's internals: the `proj` scratch every
/// layer's first GEMV writes, and the element offsets of the linear layers' z gate and of the
/// full layers' output gate (head 0; heads are `gate_head_stride` apart) inside it.
pub struct TraceTaps {
    pub proj: wgpu::Buffer,
    pub z_off: u32,
    pub gate_off: u32,
    pub gate_head_stride: u32,
}

/// The one-token graph.
pub fn decode(
    ks: &Kernels,
    device: &wgpu::Device,
    cfg: &ModelConfig,
    w: &GpuWeights,
    st: &State,
) -> Result<Graph> {
    decode_with_taps(ks, device, cfg, w, st).map(|(g, _)| g)
}

/// [`decode`], plus where the trace reads it.
pub fn decode_with_taps(
    ks: &Kernels,
    device: &wgpu::Device,
    cfg: &ModelConfig,
    w: &GpuWeights,
    st: &State,
) -> Result<(Graph, TraceTaps)> {
    let l = cfg.linear.expect("qwen35 linear config");
    let (lin_off, lin_len) = linear_layout(cfg);
    let (full_off, full_len) = full_layout(cfg);
    let s = DecodeScratch::new(device, cfg, lin_len.max(full_len), st.max_ctx);
    let vd = l.n_v_heads * l.d_v;
    let conv_o = storage(device, "conv_o", l.conv_dim() as u64 * 4);
    let gdn_o = storage(device, "gdn_o", vd as u64 * 4);
    let normed = storage(device, "gdn_normed", vd as u64 * 4);
    let cs = st
        .cs
        .as_ref()
        .ok_or_else(|| Error::Runtime("no RoPE table".into()))?;

    let mut e = Emit::new(ks);
    e.embed(w.get("token_embd.weight")?, &st.sampler.out_id, &st.x, false)?;
    for i in 0..cfg.n_layers {
        e.layer = Some(i);
        let t = |n: &str| format!("blk.{i}.{n}");
        let norm = Some((w.vec(&t("attn_norm.weight"))?, cfg.rms_eps));
        match cfg.layer_kind[i as usize] {
            LayerKind::Linear => {
                let segs: Vec<Seg> = linear_segs(w, cfg, i)?
                    .iter()
                    .zip(&lin_off)
                    .map(|(&(w, row0, rows), &o)| Seg {
                        w,
                        row0,
                        rows,
                        out_off: o,
                    })
                    .collect();
                let (cstate, sstate) = &st.layers[i as usize];
                let conv = w.vec(&t("ssm_conv1d.weight"))?;
                let fuse = Fuse::Conv {
                    channels: l.conv_dim(),
                    taps: conv,
                    state: cstate,
                };
                // The conv epilogue leaves silu(conv) where qkv was: proj[0..conv_dim].
                let conv_fused = !fusion_off("conv")
                    && e.gemv_fused("qkv_z_beta_alpha", &st.x, &s.proj, &segs, norm, false, fuse)?;
                if !conv_fused {
                    e.gemv("qkv_z_beta_alpha", &st.x, &s.proj, &segs, norm, false)?;
                    let (x_off, n) = (lin_off[0], l.conv_dim());
                    e.conv1d(&s.proj, x_off, n, conv, cstate, &conv_o, n, false)?;
                }
                let qkv = if conv_fused { &s.proj } else { &conv_o };
                let hk_dk = l.n_k_heads * l.d_k;
                let layout = [
                    l.conv_dim(),
                    0,
                    hk_dk,
                    2 * hk_dk,
                    0,
                    lin_off[2],
                    0,
                    lin_off[3],
                    vd,
                ];
                let (a, dt) = (w.vec(&t("ssm_a"))?, w.vec(&t("ssm_dt.bias"))?);
                let (hv, hk, dk) = (l.n_v_heads, l.n_k_heads, l.d_k);
                let eps = cfg.rms_eps;
                e.gdn(
                    qkv, &s.proj, &s.proj, a, dt, sstate, &gdn_o, hv, hk, dk, layout, eps, false,
                )?;
                // [AfterMixer: z is in proj from the first GEMV until the next layer's.]
                let z = Bind::at(&s.proj, lin_off[1] as u64 * 4);
                let ssm_norm = w.vec(&t("ssm_norm.weight"))?;
                let out = [Seg::all(w.get(&t("ssm_out.weight"))?, 0)];
                let gn = Fuse::GatedNorm {
                    z: z.clone(),
                    w: ssm_norm,
                    head_dim: l.d_v,
                    eps,
                };
                let gn_fused =
                    !fusion_off("gnorm") && e.gemv_fused("ssm_out", &gdn_o, &st.x, &out, None, true, gn)?;
                if !gn_fused {
                    let (gdn, nb) = (Bind::whole(&gdn_o), Bind::whole(&normed));
                    let gate = Some((z, l.d_v));
                    e.rmsnorm("ssm_norm gated", gdn, ssm_norm, nb, l.d_v, hv, gate, eps, false)?;
                    e.gemv("ssm_out", &normed, &st.x, &out, None, true)?;
                }
            }
            LayerKind::Full => {
                let segs = [
                    Seg::all(w.get(&t("attn_q.weight"))?, full_off[0]),
                    Seg::all(w.get(&t("attn_k.weight"))?, full_off[1]),
                    Seg::all(w.get(&t("attn_v.weight"))?, full_off[2]),
                ];
                e.gemv("q_gate_k_v", &st.x, &s.proj, &segs, norm, false)?;
                let (kc, vc) = &st.layers[i as usize];
                let hd = cfg.head_dim;
                let io = AttnIo {
                    n_q: cfg.n_head,
                    n_kv: cfg.n_head_kv,
                    head_dim: hd,
                    n_rot: cfg.n_rot,
                    max_ctx: st.max_ctx,
                    eps: cfg.rms_eps,
                    cs,
                    q: (&s.proj, full_off[0], 0),
                    q_head_stride: 2 * hd,
                    k: (&s.proj, full_off[1], 0),
                    v: (&s.proj, full_off[2], 0),
                    qk_norm: Some((w.vec(&t("attn_q_norm.weight"))?, w.vec(&t("attn_k_norm.weight"))?)),
                    gate_off: Some(full_off[0] + hd),
                    q_rot: &s.q_rot,
                    kcache: kc,
                    vcache: vc,
                    out: &s.attn_o,
                    part_o: &s.part_o,
                    part_ml: &s.part_ml,
                };
                e.attention(&io, false)?;
                // [AfterAttention: after `attention_decode` partial/combine, q|gate still layer i's.]
                let o = [Seg::all(w.get(&t("attn_output.weight"))?, 0)];
                e.gemv("attn_output", &s.attn_o, &st.x, &o, None, true)?;
            }
        }
        decode_ffn_fused(&mut e, w, cfg, st, &s, i)?;
        // [AfterLayer: after `ffn_down`, x holds layer i's output.]
        capture_layer(&mut e.g, st, cfg, i);
    }
    // [Final: after `lm_head`, the logits are written.]
    head_and_sampler(&mut e, w, cfg, st, &st.x)?;
    e.g.reset = st.reset_buffers(cfg);
    let taps = TraceTaps {
        proj: s.proj.clone(),
        z_off: lin_off[1],
        gate_off: full_off[0] + cfg.head_dim,
        gate_head_stride: 2 * cfg.head_dim,
    };
    Ok((e.g, taps))
}

/// Decode FFN with SwiGLU fused into the gate/up GEMV (2 dispatches), or the plain 3 when the
/// gate and up weights differ in type.
fn decode_ffn_fused(
    e: &mut Emit,
    w: &GpuWeights,
    cfg: &ModelConfig,
    st: &State,
    s: &DecodeScratch,
    i: u32,
) -> Result<()> {
    let t = |n: &str| format!("blk.{i}.{n}");
    let segs = [
        Seg::all(w.get(&t("ffn_gate.weight"))?, 0),
        Seg::all(w.get(&t("ffn_up.weight"))?, cfg.ffn),
    ];
    let norm = Some((w.vec(&t("post_attention_norm.weight"))?, cfg.rms_eps));
    if fusion_off("swiglu")
        || !e.gemv_fused("ffn_gate_up", &st.x, &s.act, &segs, norm, false, Fuse::SwiGlu)?
    {
        return decode_ffn(e, w, cfg, st, s, i);
    }
    let down = [Seg::all(w.get(&t("ffn_down.weight"))?, 0)];
    e.gemv("ffn_down", &s.act, &st.x, &down, None, true)
}

/// The prompt graph over up to `st.prefill_rows` tokens.
pub fn prefill(
    ks: &Kernels,
    device: &wgpu::Device,
    cfg: &ModelConfig,
    w: &GpuWeights,
    st: &State,
) -> Result<Graph> {
    let l = cfg.linear.expect("qwen35 linear config");
    let rows = st.prefill_rows;
    let buf = |name: &str, per_row: u32| storage(device, name, rows as u64 * per_row as u64 * 4);
    let (hidden, ffn) = (cfg.hidden, cfg.ffn);
    let (conv_dim, vd, nv) = (l.conv_dim(), l.n_v_heads * l.d_v, l.n_v_heads);
    let (hd, nq, nkv) = (cfg.head_dim, cfg.n_head, cfg.n_head_kv);
    let xs = buf("p xs", hidden);
    let xn = buf("p xn", hidden);
    let qkv = buf("p qkv", conv_dim + 2 * nv); // room for beta and alpha (linear_projections)
    let z = buf("p z", vd);
    let b = buf("p beta", nv);
    let a = buf("p alpha", nv);
    let conv_o = buf("p conv_o", conv_dim);
    let gdn_o = buf("p gdn_o", vd);
    let normed = buf("p normed", vd);
    let qg = buf("p q_gate", 2 * nq * hd);
    let kb = buf("p k", nkv * hd);
    let vb = buf("p v", nkv * hd);
    let q_rot = buf("p q_rot", nq * hd);
    let attn_o = buf("p attn_o", nq * hd);
    let gu = buf("p gu", 2 * ffn);
    let act = buf("p act", ffn);
    let cs = st
        .cs
        .as_ref()
        .ok_or_else(|| Error::Runtime("no RoPE table".into()))?;
    let up_off = rows as u64 * ffn as u64 * 4;

    let mut e = Emit::new(ks);
    e.embed(w.get("token_embd.weight")?, &st.tokens, &xs, true)?;
    let whole = Bind::whole;
    for i in 0..cfg.n_layers {
        e.layer = Some(i);
        let t = |n: &str| format!("blk.{i}.{n}");
        e.rmsnorm(
            "attn_norm",
            whole(&xs),
            w.vec(&t("attn_norm.weight"))?,
            whole(&xn),
            hidden,
            1,
            None,
            cfg.rms_eps,
            true,
        )?;
        match cfg.layer_kind[i as usize] {
            LayerKind::Linear => {
                let segs = linear_segs(w, cfg, i)?;
                let p = linear_projections(&mut e, &xn, segs, [&qkv, &z, &b, &a])?;
                let (cstate, sstate) = &st.layers[i as usize];
                let conv = w.vec(&t("ssm_conv1d.weight"))?;
                e.conv1d(&qkv, 0, p.qkv_stride, conv, cstate, &conv_o, conv_dim, true)?;
                let hk_dk = l.n_k_heads * l.d_k;
                let (b_, a_) = (p.beta, p.alpha);
                let layout = [conv_dim, 0, hk_dk, 2 * hk_dk, b_.2, b_.1, a_.2, a_.1, vd];
                let (sa_, dt) = (w.vec(&t("ssm_a"))?, w.vec(&t("ssm_dt.bias"))?);
                e.gdn(
                    &conv_o,
                    b_.0,
                    a_.0,
                    sa_,
                    dt,
                    sstate,
                    &gdn_o,
                    nv,
                    l.n_k_heads,
                    l.d_k,
                    layout,
                    cfg.rms_eps,
                    true,
                )?;
                e.rmsnorm(
                    "ssm_norm gated",
                    whole(&gdn_o),
                    w.vec(&t("ssm_norm.weight"))?,
                    whole(&normed),
                    l.d_v,
                    nv,
                    Some((whole(&z), l.d_v)),
                    cfg.rms_eps,
                    true,
                )?;
                e.matmul(
                    "ssm_out",
                    whole(&normed),
                    whole(&xs),
                    Seg::all(w.get(&t("ssm_out.weight"))?, 0),
                    true,
                )?;
            }
            LayerKind::Full => {
                for (what, name, out) in [
                    ("q_gate", "attn_q.weight", &qg),
                    ("k", "attn_k.weight", &kb),
                    ("v", "attn_v.weight", &vb),
                ] {
                    e.matmul(what, whole(&xn), whole(out), Seg::all(w.get(&t(name))?, 0), false)?;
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
                    q: (&qg, 0, 2 * nq * hd),
                    q_head_stride: 2 * hd,
                    k: (&kb, 0, nkv * hd),
                    v: (&vb, 0, nkv * hd),
                    qk_norm: Some((w.vec(&t("attn_q_norm.weight"))?, w.vec(&t("attn_k_norm.weight"))?)),
                    gate_off: Some(hd),
                    q_rot: &q_rot,
                    kcache: kc,
                    vcache: vc,
                    out: &attn_o,
                    part_o: &attn_o,
                    part_ml: &attn_o,
                };
                e.attention(&io, true)?;
                let o = Seg::all(w.get(&t("attn_output.weight"))?, 0);
                e.matmul("attn_output", whole(&attn_o), whole(&xs), o, true)?;
            }
        }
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

/// Prefill FFN over the step's rows: `xs += down(silu(gate(norm xs)) * up(norm xs))`.
/// Gate rows go to `gu[0..]` and up rows to `gu[up_off..]`, so one swiglu over the whole
/// `prefill_rows * ffn` span pairs them.
pub fn prefill_ffn(
    e: &mut Emit,
    w: &GpuWeights,
    cfg: &ModelConfig,
    i: u32,
    bufs: [&wgpu::Buffer; 4],
    up_off: u64,
) -> Result<()> {
    let [xs, xn, gu, act] = bufs;
    let t = |n: &str| format!("blk.{i}.{n}");
    let norm = match cfg.arch {
        super::config::Arch::Qwen2 => t("ffn_norm.weight"),
        super::config::Arch::Qwen35 => t("post_attention_norm.weight"),
    };
    let whole = Bind::whole;
    e.rmsnorm(
        "ffn_norm",
        whole(xs),
        w.vec(&norm)?,
        whole(xn),
        cfg.hidden,
        1,
        None,
        cfg.rms_eps,
        true,
    )?;
    e.matmul(
        "ffn_gate",
        whole(xn),
        whole(gu),
        Seg::all(w.get(&t("ffn_gate.weight"))?, 0),
        false,
    )?;
    e.matmul(
        "ffn_up",
        whole(xn),
        Bind::at(gu, up_off),
        Seg::all(w.get(&t("ffn_up.weight"))?, 0),
        false,
    )?;
    let span = (up_off / 4) as u32;
    e.swiglu(Bind::whole(gu), act, span, Some(1))?;
    e.matmul(
        "ffn_down",
        whole(act),
        whole(xs),
        Seg::all(w.get(&t("ffn_down.weight"))?, 0),
        true,
    )
}
