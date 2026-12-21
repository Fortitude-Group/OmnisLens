//! The full-attention emitter: RoPE + KV append, the prefill kernel, and split-KV decode
//! (partial + combine) with its chunk policy.

use super::super::graph::{Bind, Grid, Node, Params, Step, pod_bytes};
use super::super::ops::Emit;
use crate::Result;
use crate::kernels::{Variant, fusion_off};

/// Shapes and buffers of one full-attention layer's RoPE + attention.
pub struct AttnIo<'a> {
    pub n_q: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    pub n_rot: u32,
    pub max_ctx: u32,
    pub eps: f32,
    /// `[cos, sin]` table, `max_ctx * n_rot / 2` pairs.
    pub cs: &'a wgpu::Buffer,
    /// Where q, k and v come from: (buffer, element offset of head 0 of token 0, per-token
    /// stride). q heads are `q_head_stride` apart, k and v heads `head_dim` apart.
    pub q: (&'a wgpu::Buffer, u32, u32),
    pub q_head_stride: u32,
    pub k: (&'a wgpu::Buffer, u32, u32),
    pub v: (&'a wgpu::Buffer, u32, u32),
    /// Qwen3.5's per-head q/k norm weights.
    pub qk_norm: Option<(&'a wgpu::Buffer, &'a wgpu::Buffer)>,
    /// Output gate: element offset of head 0's gate in the q buffer (same strides as q).
    pub gate_off: Option<u32>,
    pub q_rot: &'a wgpu::Buffer,
    pub kcache: &'a wgpu::Buffer,
    pub vcache: &'a wgpu::Buffer,
    pub out: &'a wgpu::Buffer,
    /// Decode split-KV partials (`n_q * max_chunks * head_dim` f32 and `n_q * max_chunks` vec2).
    pub part_o: &'a wgpu::Buffer,
    pub part_ml: &'a wgpu::Buffer,
}

/// Positions per decode chunk at context `ctx` of a `max_ctx` cache: the largest of 256, 128,
/// 64 and 32 that still gives `target` workgroups, never more chunks than the partial buffers
/// hold ([`max_chunks`]). Short contexts split too: one 256-position pass left the 0.8B with 2
/// workgroups. (16-position chunks cut the timed partial but not the untimed rate, and cost
/// more in the combine: decode-rest.md.)
pub fn chunk_for(ctx: u32, max_ctx: u32, wg_per_chunk: u32, target: u32) -> u32 {
    let fits = |c: u32| ctx.div_ceil(c) <= max_chunks(max_ctx);
    [256, 128, 64, 32]
        .into_iter()
        .filter(|c| fits(*c))
        .find(|c| ctx.div_ceil(*c) * wg_per_chunk >= target)
        .unwrap_or(if fits(32) { 32 } else { 64 })
}

/// Most chunks a decode step can use at `max_ctx`: 32-position chunks up to 256 of them, then
/// 64-position chunks at full context.
pub fn max_chunks(max_ctx: u32) -> u32 {
    max_ctx.div_ceil(32).min(256).max(max_ctx.div_ceil(64)).max(1)
}

/// Workgroups the decode policy aims for (128 beat 64 on the 4B at depth 2560 and tied
/// elsewhere: decode-rest.md).
const ATTN_TARGET_WG: u32 = 128;

/// The same for the V16 partial, whose longer chunks cost little more than short ones: 32 gave
/// 256-position chunks on the 4B and 128 on the 0.8B at depth 2560, about 50 µs a token faster
/// than 128 on both, and tied at depth 576 (decode-round2-depth.md).
const ATTN_TARGET_WG_V16: u32 = 32;

/// Whether the decode partial takes its V16 path (16-byte value loads summed with subgroup
/// shuffles): head dim 256 on a device with subgroups. `OIL_NO_FUSE=attn_v16` turns it off.
pub fn v16(ks: &crate::kernels::Kernels, head_dim: u32) -> bool {
    head_dim == 256 && ks.base_defines().contains("SUBGROUPS") && !fusion_off("attn_v16")
}

/// The V16 chunk target: [`ATTN_TARGET_WG_V16`], or `OIL_ATTN_TARGET` for sweeps
/// (decode-round4-attn.md).
fn target_v16() -> u32 {
    std::env::var("OIL_ATTN_TARGET")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .filter(|t| *t > 0)
        .unwrap_or(ATTN_TARGET_WG_V16)
}

/// The `[cos, sin]` RoPE table for positions `0..max_ctx`: `pos * theta^(-2j / n_rot)`.
pub fn rope_table(theta: f32, n_rot: u32, max_ctx: u32) -> Vec<f32> {
    let half = n_rot / 2;
    let mut t = Vec::with_capacity((max_ctx * n_rot) as usize);
    for p in 0..max_ctx {
        for j in 0..half {
            let a = p as f64 * (theta as f64).powf(-2.0 * j as f64 / n_rot as f64);
            t.push(a.cos() as f32);
            t.push(a.sin() as f32);
        }
    }
    t
}

impl Emit<'_> {
    /// Per-head q/k norm (optional) + RoPE + f16 KV append for the step's tokens, then attention.
    pub fn attention(&mut self, a: &AttnIo, batched: bool) -> Result<()> {
        let mut v = Variant::new("rope", "main");
        if a.qk_norm.is_some() {
            v = v.define("QK_NORM");
        }
        let mut binds = vec![
            (1, Bind::whole(a.cs)),
            (2, Bind::whole(a.q.0)),
            (3, Bind::whole(a.k.0)),
            (4, Bind::whole(a.v.0)),
            (5, Bind::whole(a.q_rot)),
            (6, Bind::whole(a.kcache)),
            (7, Bind::whole(a.vcache)),
        ];
        if let Some((qn, kn)) = a.qk_norm {
            binds.push((8, Bind::whole(qn)));
            binds.push((9, Bind::whole(kn)));
        }
        let (nq, nkv, hd, n_rot, max_ctx, eps) = (a.n_q, a.n_kv, a.head_dim, a.n_rot, a.max_ctx, a.eps);
        let (q_off, qts, qhs) = (a.q.1, a.q.2, a.q_head_stride);
        let (k_off, kts, v_off, vts) = (a.k.1, a.k.2, a.v.1, a.v.2);
        let rope_p = move |s: &Step| {
            let w = [
                nq,
                nkv,
                hd,
                n_rot,
                s.pos0,
                max_ctx,
                s.n_tokens,
                eps.to_bits(),
                q_off,
                qts,
                qhs,
                k_off,
                kts,
                v_off,
                vts,
                0,
            ];
            pod_bytes(&w)
        };
        // Decode folds the rope into the attention partial when q, k, v and the gate all live in
        // one projection buffer (`OIL_NO_FUSE=rope` keeps the separate dispatch).
        let one_buf = a.k.0 == a.q.0 && a.v.0 == a.q.0;
        let rope_fused = !batched && one_buf && !fusion_off("rope");
        let heads = nq + 2 * nkv;
        if !rope_fused {
            self.raw(
                "rope",
                v,
                Params::Dynamic(Box::new(rope_p)),
                binds,
                Grid::Dynamic(Box::new(move |s: &Step| Some([heads, s.n_tokens, 1]))),
            )?;
        }
        let gate = a.gate_off;
        let gbuf = a.q.0;
        let scale = (1.0 / (hd as f32).sqrt()).to_bits();
        if batched {
            // attention_prefill_coop8 (8 x 8 matrix units, Apple) where it fits: head dim 256,
            // query heads in fours, and room for one 8-position block.
            let coop8 = self.ks.base_defines().contains("COOPMAT8")
                && hd == 256
                && nq.is_multiple_of(4)
                && max_ctx >= 8;
            let (name, v, heads_per_wg) = if coop8 {
                let name = "attention_prefill_coop8";
                (name, Variant::new(name, "main"), 4)
            } else {
                let name = "attention_prefill";
                (name, Variant::new(name, "main").constant("HD", hd as f64), 1)
            };
            let (goff, gts, ghs) = (gate.unwrap_or(0), qts, qhs);
            let has = gate.is_some() as u32;
            let p = move |s: &Step| {
                pod_bytes(&[
                    s.n_tokens, s.pos0, max_ctx, nq, nkv, goff, gts, ghs, has, scale, 0, 0,
                ])
            };
            let binds = vec![
                (1, Bind::whole(a.q_rot)),
                (2, Bind::whole(a.kcache)),
                (3, Bind::whole(a.vcache)),
                (4, Bind::whole(gbuf)),
                (5, Bind::whole(a.out)),
            ];
            return self.raw(
                name,
                v,
                Params::Dynamic(Box::new(p)),
                binds,
                Grid::Dynamic(Box::new(move |s: &Step| {
                    Some([s.n_tokens.div_ceil(8), nq / heads_per_wg, 1])
                })),
            );
        }
        let g = nq / nkv;
        let wg_y = nkv * g.div_ceil(4);
        let consts = |v: Variant| v.constant("HD", hd as f64).constant("G", g as f64);
        let (goff, ghs, has) = (gate.unwrap_or(0), qhs, gate.is_some() as u32);
        let tgt = if v16(self.ks, hd) {
            target_v16()
        } else {
            ATTN_TARGET_WG
        };
        let dec_p = move |s: &Step| {
            let ctx = s.pos0 + 1;
            let chunk = chunk_for(ctx, max_ctx, wg_y, tgt);
            let n_chunks = ctx.div_ceil(chunk);
            let single = (n_chunks == 1) as u32;
            let mut w = vec![
                ctx, max_ctx, chunk, n_chunks, nq, goff, ghs, has, single, scale, 0, 0,
            ];
            if rope_fused {
                w.extend([q_off, qhs, k_off, v_off, n_rot, eps.to_bits(), 0, 0]);
            }
            bytemuck::cast_slice::<u32, u8>(&w).to_vec()
        };
        let n_chunks = move |s: &Step| {
            let ctx = s.pos0 + 1;
            ctx.div_ceil(chunk_for(ctx, max_ctx, wg_y, tgt))
        };
        let mut pv = consts(Variant::new("attention_decode", "partial"));
        if v16(self.ks, hd) {
            pv = pv.define("V16");
        }
        let mut binds = vec![
            (2, Bind::whole(a.kcache)),
            (3, Bind::whole(a.vcache)),
            (5, Bind::whole(a.out)),
            (6, Bind::whole(a.part_o)),
            (7, Bind::whole(a.part_ml)),
        ];
        if rope_fused {
            // The gate is read from `q` (the same buffer), so binding 4 goes.
            pv = pv.define("ROPE");
            binds.push((1, Bind::whole(a.q.0)));
            binds.push((9, Bind::whole(a.cs)));
            if let Some((qn, kn)) = a.qk_norm {
                pv = pv.define("QK_NORM");
                binds.push((10, Bind::whole(qn)));
                binds.push((11, Bind::whole(kn)));
            }
        } else {
            binds.push((1, Bind::whole(a.q_rot)));
            binds.push((4, Bind::whole(gbuf)));
        }
        let label = if rope_fused {
            "attention_decode partial rope"
        } else {
            "attention_decode partial"
        };
        self.raw(
            label,
            pv,
            Params::Dynamic(Box::new(dec_p)),
            binds,
            Grid::Dynamic(Box::new(move |s: &Step| Some([n_chunks(s), wg_y, 1]))),
        )?;
        let binds = vec![
            (4, Bind::whole(gbuf)),
            (5, Bind::whole(a.out)),
            (6, Bind::whole(a.part_o)),
            (7, Bind::whole(a.part_ml)),
        ];
        self.raw(
            "attention_decode combine",
            consts(Variant::new("attention_decode", "combine")),
            Params::Dynamic(Box::new(dec_p)),
            binds,
            Grid::Dynamic(Box::new(move |s: &Step| {
                (n_chunks(s) > 1).then_some([nq, hd / 64, 1])
            })),
        )?;
        // The combine folded into quantize_x of the output, offered to the GEMV that reads it.
        self.attn_qx = None;
        let k = nq * hd;
        let qx_vec = self.ks.base_defines().contains("SUBGROUPS")
            && std::env::var("OIL_QX_VEC").map_or(true, |v| v.trim() != "0");
        if !qx_vec || fusion_off("attn_qx") || !k.is_multiple_of(256) || !hd.is_multiple_of(4) {
            return Ok(());
        }
        let combine_at = self.g.nodes.len() - 1;
        let qx_p = move |s: &Step| {
            let ctx = s.pos0 + 1;
            let n_chunks = ctx.div_ceil(chunk_for(ctx, max_ctx, wg_y, tgt));
            pod_bytes(&[k, 0, hd, 0, n_chunks, goff, ghs, has])
        };
        let binds = vec![
            (1, Bind::whole(a.out)),
            (3, Bind::whole(a.part_o)),
            (4, Bind::whole(a.part_ml)),
            (5, Bind::whole(gbuf)),
        ];
        let v = Variant::new("quantize_x", "main")
            .define("QX_VEC")
            .define("COMBINE");
        let grid = Grid::Fixed([k.div_ceil(1024), 1, 1]);
        self.raw(
            "quantize_x attn_output",
            v,
            Params::Dynamic(Box::new(qx_p)),
            binds,
            grid,
        )?;
        if let Some(Node::Dispatch(d)) = self.g.nodes.pop() {
            self.attn_qx = Some((a.out.clone(), combine_at, d));
        }
        Ok(())
    }

    /// Folds the decode attention combine just emitted into quantize_x of its output `x`
    /// (quantize_x COMBINE): pushes the fused dispatch writing `xq` and turns the combine off.
    /// False, with nothing emitted, when `x` isn't that output or there is no combine to fold.
    /// A traced token still runs the combine (`swap_trace_kernels` fixes its grid) for the
    /// attention weights; the fused kernel then redoes its arithmetic term for term, so `x` and
    /// `xq` carry the same bits either way.
    pub fn fold_attn_combine(&mut self, x: &wgpu::Buffer, xq: &wgpu::Buffer) -> bool {
        let Some((out, at, mut d)) = self.attn_qx.take() else {
            return false;
        };
        if out != *x {
            return false;
        }
        let Some(Node::Dispatch(c)) = self.g.nodes.get_mut(at) else {
            return false;
        };
        c.grid = Grid::Dynamic(Box::new(|_: &Step| None));
        d.binds.push((2, Bind::whole(xq)));
        self.g.push(d);
        true
    }
}
