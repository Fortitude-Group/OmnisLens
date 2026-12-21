//! The trace on the GPU (T054, T055, T057, T058): buffers, the extra dispatches the traced decode
//! list appends, and the per-token readback.
//!
//! Wiring into the decode plan:
//! 1. Build [`TraceGpu`] once at load with [`ModelBindings`] naming the plan's buffers.
//! 2. Build the traced dispatch list once: the plain list with `attention_decode` and
//!    `gated_delta_net` swapped for their TRACE variants (binding 8 = [`TraceGpu::attention_scores`]
//!    / [`TraceGpu::gdn_trace`] for that layer; attention always runs `combine` when tracing), and
//!    the trace dispatches ([`TraceGpu::graph_dispatches`]) merged in after the point their
//!    [`Stage`] names. The plan compiles it into one program, so a traced token is still one
//!    uniform write, one compute pass and one submit.
//! 3. Per token: `if config.enabled()` (the only branch), record the traced list, then
//!    [`TraceGpu::encode_readback`] after the pass and [`TraceGpu::request`] after the submit. A
//!    token later, [`TraceGpu::try_take`] gives the [`TokenSections`].
//!
//! What a traced token costs is mostly CPU time in wgpu's `CommandEncoder::finish`, which grows
//! with every pass, dispatch and copy (T091). So each layer gets one trace dispatch (its attention
//! top-k or z-gate mean, with the residual capture folded in), and every per-layer section lives
//! in one arena buffer: the readback is three copies (arena, final top-k, lens), not one per
//! section. [`TraceGpu::encode_stage`] records the same dispatches from prebuilt bind groups, a
//! stage at a time, for tests; it needs [`TraceGpu::begin_token`] first.

use bytemuck::{Pod, Zeroable};

use super::lens::{TopK, lm_head_kernels, uniform};
use super::memory;
use super::node::range;
pub use super::node::{Dispatch, NodeSpec, TraceDispatch};
use super::readback::{Part, Readback, TokenSections};
use super::{ATTN_K, LENS_K, TraceShape};
use crate::gguf::quant::GgmlType;
use crate::kernels::{Kernels, Variant};
use crate::plan::buffers::{self, GpuTensor};
use crate::plan::graph::{self, Bind};
use crate::{Error, Result};

/// Where in the decode list a trace dispatch goes: right after...
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    /// ...full layer l's attention (after `combine`), while its q/gate buffer still holds layer l.
    /// Nothing is placed here now: the layer's dispatch runs at `AfterLayer(l)`, where the scores
    /// and the gate still hold layer l.
    AfterAttention(u32),
    /// ...linear layer l's z projection is written (any time before it is overwritten). Empty for
    /// the same reason.
    AfterMixer(u32),
    /// ...layer l's output (reference step `out`, the residual after its FFN) is in the residual
    /// buffer. One dispatch per layer: attention top-k and gate (full layers) or the z-gate mean
    /// (linear layers), plus the residual capture.
    AfterLayer(u32),
    /// ...the final logits are written.
    Final,
}

/// A full layer's output gate in the plan's buffers.
pub struct GateSource<'a> {
    pub buffer: &'a wgpu::Buffer,
    /// Element offset of head 0's gate (head_dim for Qwen3.5's `[q | gate]` pairs).
    pub offset: u32,
    /// Elements between heads' gates (2 * head_dim for `[q | gate]` pairs).
    pub head_stride: u32,
    /// Gate elements per head (head_dim).
    pub width: u32,
}

pub enum LayerSource<'a> {
    Full {
        gate: Option<GateSource<'a>>,
    },
    /// The z gate, `[n_v_heads, d_v]` f32 from element `z_off` (the decode plan reads it in
    /// place in its projection buffer, before the next linear layer overwrites it).
    Linear {
        z: &'a wgpu::Buffer,
        z_off: u32,
    },
}

/// The plan's buffers the trace reads.
pub struct ModelBindings<'a> {
    /// The residual stream (f32), with layer outputs at `residual_offset` elements.
    pub residual: &'a wgpu::Buffer,
    pub residual_offset: u32,
    /// The final logits (`vocab` f32).
    pub logits: &'a wgpu::Buffer,
    /// `output_norm.weight` (`hidden` f32).
    pub output_norm: &'a wgpu::Buffer,
    pub lm_head: &'a GpuTensor,
    pub lm_head_type: GgmlType,
    /// One per layer, matching `TraceShape::layer_kind`.
    pub layers: Vec<LayerSource<'a>>,
}

/// `attention_topk.wgsl` under CAPTURE.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LayerParams {
    ctx_len: u32,
    max_ctx: u32,
    k: u32,
    hd: u32,
    gate_off: u32,
    gate_head_stride: u32,
    has_gate: u32,
    _p: u32,
    cap_n: u32,
    cap_src: u32,
    cap_dst: u32,
    cap_wg0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LensTopkParams {
    hidden: u32,
    n_ids: u32,
    id_stride: u32,
    row_base: u32,
    rows: u32,
    layer_stride: u32,
    eps: f32,
    _p: u32,
}

pub struct TraceGpu {
    attn_scores: wgpu::Buffer,
    gdn: Vec<(u32, Bind)>,
    /// Every full layer's prebuilt uniform (word 0 = ctx_len), for [`TraceGpu::begin_token`].
    attn_params: Vec<wgpu::Buffer>,
    dispatches: Vec<TraceDispatch>,
    readback: Readback,
    _topk: TopK,
    _keep: Vec<wgpu::Buffer>,
}

impl TraceGpu {
    pub fn new(
        device: &wgpu::Device,
        kernels: &Kernels,
        shape: &TraceShape,
        m: &ModelBindings,
        staging_slots: usize,
    ) -> Result<Self> {
        let s = shape;
        if m.layers.len() != s.n_layers as usize {
            return Err(Error::Runtime(format!(
                "trace: {} layer sources for {} layers",
                m.layers.len(),
                s.n_layers
            )));
        }
        let (h, nl) = (s.hidden, s.n_layers);
        let cap_wgs = h.div_ceil(256);
        // Every per-layer section in one arena, each at a bindable offset.
        let align = (device.limits().min_storage_buffer_offset_alignment as u64).max(4);
        let mut size = 0u64;
        let mut place = |bytes: u64| {
            let at = size;
            size = (at + bytes).next_multiple_of(align);
            (at, bytes)
        };
        let resid_r = place(nl as u64 * h as u64 * 4);
        let layer_r: Vec<[(u64, u64); 2]> = m
            .layers
            .iter()
            .map(|src| match src {
                LayerSource::Full { .. } => [
                    place(s.n_head as u64 * ATTN_K as u64 * 8),
                    place(s.n_head as u64 * 4),
                ],
                LayerSource::Linear { .. } => [
                    place(s.n_v_heads as u64 * memory::GDN_RECORD as u64 * 4),
                    place(s.n_v_heads as u64 * 4),
                ],
            })
            .collect();
        let arena = buffers::storage(device, "trace arena", size);
        let at = |(o, b): (u64, u64)| range(&arena, o, b);
        let resid = at(resid_r);
        let mut parts: Vec<(Part, u64, u64)> = vec![(Part::Residuals, resid_r.0, resid_r.1)];
        let mut keep = Vec::new();
        let mut dispatches = Vec::new();
        let dummy = buffers::storage(device, "trace dummy", 16);

        let attn_scores = buffers::storage(
            device,
            "trace attn scores",
            s.n_head as u64 * s.max_ctx as u64 * 4,
        );
        let gate0 = m.layers.iter().find_map(|l| match l {
            LayerSource::Full { gate: Some(g) } => Some((g.offset, g.head_stride, g.width)),
            _ => None,
        });
        let (goff, gstride, gwidth) = gate0.unwrap_or((0, 0, 0));
        let atk = kernels.get(&Variant::new("attention_topk", "main").define("CAPTURE"))?;
        let zg = kernels.get(&Variant::new("attention_topk", "gate_mean_only").define("CAPTURE"))?;
        let mut gdn = Vec::new();
        let mut attn_params = Vec::new();
        for ((l, src), [r0, r1]) in (0u32..).zip(&m.layers).zip(layer_r) {
            let cap = (5, Bind::whole(m.residual));
            let cap_out = (6, resid.clone());
            let (node, ubytes) = match src {
                LayerSource::Full { gate } => {
                    if let Some(g) = gate
                        && (g.offset, g.head_stride, g.width) != (goff, gstride, gwidth)
                    {
                        return Err(Error::Runtime(
                            "trace: every full layer's gate needs the same layout".into(),
                        ));
                    }
                    let p = LayerParams {
                        ctx_len: 1,
                        max_ctx: s.max_ctx,
                        k: ATTN_K,
                        hd: gwidth,
                        gate_off: goff,
                        gate_head_stride: gstride,
                        has_gate: gate.is_some() as u32,
                        _p: 0,
                        cap_n: h,
                        cap_src: m.residual_offset,
                        cap_dst: l * h,
                        cap_wg0: s.n_head,
                    };
                    parts.push((Part::AttnTopk(l), r0.0, r0.1));
                    if gate.is_some() {
                        parts.push((Part::AttnGate(l), r1.0, r1.1));
                    }
                    let gbuf = gate.as_ref().map_or(&dummy, |g| g.buffer);
                    let node = NodeSpec {
                        label: "attention_topk",
                        kernel: atk.clone(),
                        uniform: graph::pod_bytes(&p),
                        ctx_len_word: true,
                        binds: vec![
                            (1, Bind::whole(&attn_scores)),
                            (2, Bind::whole(gbuf)),
                            (3, at(r0)),
                            (4, at(r1)),
                            cap,
                            cap_out,
                        ],
                        workgroups: [s.n_head + cap_wgs, 1, 1],
                    };
                    (node, p)
                }
                LayerSource::Linear { z, z_off } => {
                    let p = LayerParams {
                        ctx_len: 0,
                        max_ctx: 0,
                        k: 0,
                        hd: s.d_v,
                        gate_off: *z_off,
                        gate_head_stride: s.d_v,
                        has_gate: 1,
                        _p: 0,
                        cap_n: h,
                        cap_src: m.residual_offset,
                        cap_dst: l * h,
                        cap_wg0: s.n_v_heads,
                    };
                    parts.push((Part::Gdn(l), r0.0, r0.1));
                    parts.push((Part::ZGate(l), r1.0, r1.1));
                    gdn.push((l, at(r0)));
                    let node = NodeSpec {
                        label: "z gate_mean",
                        kernel: zg.clone(),
                        uniform: graph::pod_bytes(&p),
                        ctx_len_word: false,
                        binds: vec![(2, Bind::whole(z)), (4, at(r1)), cap, cap_out],
                        workgroups: [s.n_v_heads + cap_wgs, 1, 1],
                    };
                    (node, p)
                }
            };
            let ubuf = uniform(device, "layer trace params", &ubytes);
            dispatches.push(TraceDispatch::new(device, Stage::AfterLayer(l), node, &ubuf));
            if matches!(src, LayerSource::Full { .. }) {
                attn_params.push(ubuf);
            } else {
                keep.push(ubuf);
            }
        }

        // Final top-16, then the live lens over every layer.
        let topk = TopK::new(device, kernels, m.logits, s.vocab, LENS_K)?;
        for (d, node) in topk.dispatches().into_iter().zip(topk.nodes()) {
            dispatches.push(TraceDispatch {
                stage: Stage::Final,
                dispatch: Dispatch {
                    kernel: d.kernel.clone(),
                    bind_group: d.bind_group.clone(),
                    workgroups: d.workgroups,
                },
                node,
            });
        }
        // Outside the arena: lens_topk reads the residuals as read-only storage while it writes
        // here, and one buffer can't be both in a dispatch.
        let lens_out = buffers::storage(device, "trace lens", nl as u64 * LENS_K as u64 * 4);
        let lk = lm_head_kernels(m.lm_head_type)?;
        let lens = kernels.get(&Variant::new("lens_topk", "main").define(lk.dequant_define))?;
        for (i, slice) in m.lm_head.slices.iter().enumerate() {
            let base = i as u64 * m.lm_head.rows_per_slice;
            let rows = m.lm_head.rows_per_slice.min(m.lm_head.rows - base);
            let lp = LensTopkParams {
                hidden: h,
                n_ids: LENS_K,
                id_stride: 2,
                row_base: base as u32,
                rows: rows as u32,
                layer_stride: h,
                eps: s.rms_eps,
                _p: 0,
            };
            let p = uniform(device, "lens params", &lp);
            let node = NodeSpec {
                label: "lens_topk",
                kernel: lens.clone(),
                uniform: graph::pod_bytes(&lp),
                ctx_len_word: false,
                binds: vec![
                    (1, resid.clone()),
                    (2, Bind::whole(m.output_norm)),
                    (3, Bind::whole(&topk.out)),
                    (4, Bind::whole(slice)),
                    (5, Bind::whole(&lens_out)),
                ],
                workgroups: [LENS_K, nl, 1],
            };
            dispatches.push(TraceDispatch::new(device, Stage::Final, node, &p));
            keep.push(p);
        }
        // Staging layout: the arena, then the final top-k, then the lens.
        let final_bytes = topk.out.size();
        parts.push((Part::FinalTopk, size, final_bytes));
        parts.push((Part::Lens, size + final_bytes, lens_out.size()));
        let copies = vec![
            (arena.clone(), size),
            (topk.out.clone(), final_bytes),
            (lens_out.clone(), lens_out.size()),
        ];
        keep.extend([arena, lens_out, dummy]);
        let readback = Readback::new(device, copies, parts, nl, staging_slots);
        Ok(TraceGpu {
            attn_scores,
            gdn,
            attn_params,
            dispatches,
            readback,
            _topk: topk,
            _keep: keep,
        })
    }

    /// The trace dispatches, each tagged with the stage it follows.
    pub fn dispatches(&self) -> &[TraceDispatch] {
        &self.dispatches
    }

    /// The dispatches for `stage` as graph nodes tagged with `layer`, in order.
    pub fn graph_dispatches(&self, stage: Stage, layer: Option<u32>) -> Vec<graph::Dispatch> {
        self.dispatches
            .iter()
            .filter(|d| d.stage == stage)
            .map(|d| d.node.to_graph(layer))
            .collect()
    }

    /// Records every dispatch for `stage`, in order.
    pub fn encode_stage(&self, pass: &mut wgpu::ComputePass, stage: Stage) {
        for d in self.dispatches.iter().filter(|d| d.stage == stage) {
            d.dispatch.encode(pass);
        }
    }

    /// Binding 8 of the TRACE variant of `attention_decode` (`[n_head, max_ctx]` f32), shared by
    /// every full layer: each layer's top-k runs before the next layer overwrites it.
    pub fn attention_scores(&self) -> &wgpu::Buffer {
        &self.attn_scores
    }

    /// Binding 8 of the TRACE variant of `gated_delta_net` for linear layer `layer` (one token):
    /// its section of the arena.
    pub fn gdn_trace(&self, layer: u32) -> Option<&Bind> {
        self.gdn.iter().find(|(l, _)| *l == layer).map(|(_, b)| b)
    }

    /// Per-token parameters for [`TraceGpu::encode_stage`]: the context length the attention trace
    /// covers (pos + 1). The graph nodes compute it from the step instead.
    pub fn begin_token(&self, queue: &wgpu::Queue, ctx_len: u32) {
        for p in &self.attn_params {
            queue.write_buffer(p, 0, bytemuck::bytes_of(&ctx_len));
        }
    }

    /// Bytes read back per token.
    pub fn readback_bytes(&self) -> u64 {
        self.readback.total()
    }

    /// Copies this token's trace into the next staging slot (after the compute pass).
    pub fn encode_readback(&mut self, enc: &mut wgpu::CommandEncoder) -> Result<usize> {
        self.readback.encode(enc)
    }

    /// Starts mapping a slot after the submit that filled it.
    pub fn request(&mut self, slot: usize) {
        self.readback.request(slot)
    }

    /// Frees any readback slot a previous request left pending. Only call it between requests.
    pub fn drain_readback(&mut self, device: &wgpu::Device) {
        self.readback.drain(device)
    }

    /// The slot's sections once its map has completed (`device.poll` makes progress).
    pub fn try_take(&mut self, slot: usize) -> Option<Result<TokenSections>> {
        self.readback.try_take(slot)
    }

    /// Splits one token's readback bytes into sections.
    pub fn parse(&self, bytes: &[u8]) -> Result<TokenSections> {
        self.readback.parse(bytes)
    }
}
