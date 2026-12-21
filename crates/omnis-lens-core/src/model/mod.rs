//! Model configs and graph builders.
//!
//! A builder turns a [`ModelConfig`] and the uploaded weights into two [`Graph`]s: the decode
//! graph (one token, every activation a single row) and the prefill graph (up to
//! [`State::prefill_rows`] prompt tokens at once). Both read and write the same per-sequence
//! [`State`]: the KV caches, the recurrent states and the sampler.

pub mod config;
pub mod qwen2;
pub mod qwen35;

use config::{Arch, LayerKind, ModelConfig};

use crate::Result;
use crate::device::Gpu;
use crate::kernels::Kernels;
use crate::plan::buffers::{storage, upload_f32};
use crate::plan::graph::{Bind, Graph, Grid, Node, Step};
use crate::plan::ops::{Emit, Seg};
use crate::plan::ops_mixer::{SamplerBufs, max_chunks, rope_table};
use crate::plan::weights::GpuWeights;

/// Activation segments start on 64-element (256-byte) boundaries, the largest storage offset
/// alignment WebGPU allows, so any segment can be bound on its own.
pub const SEG_ALIGN: u32 = 64;

/// Packs segments of the given lengths, each aligned to [`SEG_ALIGN`]; returns their offsets and
/// the total length.
pub fn pack(lens: &[u32]) -> (Vec<u32>, u32) {
    let mut offs = Vec::with_capacity(lens.len());
    let mut at = 0;
    for &l in lens {
        offs.push(at);
        at = (at + l).next_multiple_of(SEG_ALIGN);
    }
    (offs, at.max(SEG_ALIGN))
}

/// Per-sequence state shared by the decode and prefill graphs.
pub struct State {
    pub max_ctx: u32,
    /// Most prompt tokens one prefill step takes.
    pub prefill_rows: u32,
    /// `[cos, sin]` RoPE table for `0..max_ctx`.
    pub cs: Option<wgpu::Buffer>,
    /// Per layer: (K cache, V cache) for full layers, (conv state, delta-rule state) for linear.
    pub layers: Vec<(wgpu::Buffer, wgpu::Buffer)>,
    pub sampler: SamplerBufs,
    pub logits: wgpu::Buffer,
    /// The residual stream of the decode graph (one row), and the prefill graph's last row.
    pub x: wgpu::Buffer,
    /// Prompt token ids for prefill (`prefill_rows` u32).
    pub tokens: wgpu::Buffer,
    /// Every layer's output for one token (`n_layers * hidden` f32), when capturing.
    pub capture: Option<wgpu::Buffer>,
}

/// Bytes [`State::new`] allocates (KV caches, recurrent state, sampler, logits), for the memory check.
pub fn state_bytes(cfg: &ModelConfig, max_ctx: u32) -> u64 {
    let mut b = 0u64;
    for k in &cfg.layer_kind {
        b += match k {
            LayerKind::Full => 2 * (cfg.n_head_kv * cfg.head_dim) as u64 * max_ctx as u64 * 2,
            LayerKind::Linear => {
                let l = cfg.linear.expect("linear config");
                ((l.conv_k - 1) * l.conv_dim() + l.n_v_heads * l.d_k * l.d_v) as u64 * 4
            }
        };
    }
    b + cfg.vocab as u64 * 12
}

impl State {
    pub fn new(
        device: &wgpu::Device,
        cfg: &ModelConfig,
        max_ctx: u32,
        prefill_rows: u32,
        capture: bool,
    ) -> Self {
        let mut layers = Vec::new();
        for (i, k) in cfg.layer_kind.iter().enumerate() {
            layers.push(match k {
                LayerKind::Full => {
                    let bytes = (cfg.n_head_kv * cfg.head_dim) as u64 * max_ctx as u64 * 2;
                    (
                        storage(device, &format!("L{i} kcache"), bytes),
                        storage(device, &format!("L{i} vcache"), bytes),
                    )
                }
                LayerKind::Linear => {
                    let l = cfg.linear.expect("linear config");
                    (
                        storage(
                            device,
                            &format!("L{i} conv state"),
                            ((l.conv_k - 1) * l.conv_dim()) as u64 * 4,
                        ),
                        storage(
                            device,
                            &format!("L{i} gdn state"),
                            (l.n_v_heads * l.d_k * l.d_v) as u64 * 4,
                        ),
                    )
                }
            });
        }
        let has_full = cfg.layer_kind.contains(&LayerKind::Full);
        let cs =
            has_full.then(|| upload_f32(device, "rope cs", &rope_table(cfg.rope_theta, cfg.n_rot, max_ctx)));
        State {
            max_ctx,
            prefill_rows,
            cs,
            layers,
            sampler: SamplerBufs::new(device, cfg.vocab),
            logits: storage(device, "logits", cfg.vocab as u64 * 4),
            x: storage(device, "x", cfg.hidden as u64 * 4),
            tokens: storage(device, "prompt tokens", prefill_rows as u64 * 4),
            capture: capture.then(|| storage(device, "capture", (cfg.n_layers * cfg.hidden) as u64 * 4)),
        }
    }

    /// Buffers cleared before each request: recurrent states and the sampler's counters.
    /// (KV caches need no clearing: attention reads only positions already written.)
    pub fn reset_buffers(&self, cfg: &ModelConfig) -> Vec<wgpu::Buffer> {
        let mut v: Vec<wgpu::Buffer> = cfg
            .layer_kind
            .iter()
            .zip(&self.layers)
            .filter(|(k, _)| **k == LayerKind::Linear)
            .flat_map(|(_, (a, b))| [a.clone(), b.clone()])
            .collect();
        v.push(self.sampler.counts.clone());
        v.push(self.sampler.state.clone());
        v
    }
}

/// Scratch buffers of the decode graph that every architecture uses.
pub struct DecodeScratch {
    pub proj: wgpu::Buffer,
    pub q_rot: wgpu::Buffer,
    pub attn_o: wgpu::Buffer,
    pub part_o: wgpu::Buffer,
    pub part_ml: wgpu::Buffer,
    pub gu: wgpu::Buffer,
    pub act: wgpu::Buffer,
}

impl DecodeScratch {
    pub fn new(device: &wgpu::Device, cfg: &ModelConfig, proj_len: u32, max_ctx: u32) -> Self {
        let f = |n: u32| n as u64 * 4;
        let qd = cfg.n_head * cfg.head_dim.max(cfg.head_dim_v);
        let ch = max_chunks(max_ctx);
        DecodeScratch {
            proj: storage(device, "proj", f(proj_len)),
            q_rot: storage(device, "q_rot", f(qd)),
            attn_o: storage(device, "attn_o", f(qd)),
            part_o: storage(device, "part_o", f(qd * ch)),
            part_ml: storage(device, "part_ml", f(cfg.n_head * ch * 2)),
            gu: storage(device, "gu", f(2 * cfg.ffn)),
            act: storage(device, "act", f(cfg.ffn)),
        }
    }
}

/// Decode FFN: `x += down(silu(gate(norm x)) * up(norm x))`, norm fused into the gate/up GEMV.
pub fn decode_ffn(
    e: &mut Emit,
    w: &GpuWeights,
    cfg: &ModelConfig,
    st: &State,
    s: &DecodeScratch,
    i: u32,
) -> Result<()> {
    let t = |n: &str| format!("blk.{i}.{n}");
    let norm = match cfg.arch {
        Arch::Qwen2 => t("ffn_norm.weight"),
        Arch::Qwen35 => t("post_attention_norm.weight"),
    };
    let segs = [
        Seg::all(w.get(&t("ffn_gate.weight"))?, 0),
        Seg::all(w.get(&t("ffn_up.weight"))?, cfg.ffn),
    ];
    e.gemv(
        "ffn_gate_up",
        &st.x,
        &s.gu,
        &segs,
        Some((w.vec(&norm)?, cfg.rms_eps)),
        false,
    )?;
    e.swiglu(Bind::whole(&s.gu), &s.act, cfg.ffn, Some(1))?;
    let down = [Seg::all(w.get(&t("ffn_down.weight"))?, 0)];
    e.gemv("ffn_down", &s.act, &st.x, &down, None, true)
}

/// The LM head on `x` (norm fused) into the logits, then the sampler; both only on sampling steps.
pub fn head_and_sampler(
    e: &mut Emit,
    w: &GpuWeights,
    cfg: &ModelConfig,
    st: &State,
    x: &wgpu::Buffer,
) -> Result<()> {
    e.layer = None;
    let first = e.g.nodes.len();
    let out = if cfg.tied {
        "token_embd.weight"
    } else {
        "output.weight"
    };
    let segs = [Seg::all(w.get(out)?, 0)];
    e.gemv(
        "lm_head",
        x,
        &st.logits,
        &segs,
        Some((w.vec("output_norm.weight")?, cfg.rms_eps)),
        false,
    )?;
    only_when_sampling(&mut e.g, first);
    e.sampler(&st.sampler, &st.logits, cfg.vocab)
}

/// Makes every dispatch from node `first` on run only on sampling steps.
pub fn only_when_sampling(g: &mut Graph, first: usize) {
    for n in &mut g.nodes[first..] {
        if let Node::Dispatch(d) = n {
            let grid = std::mem::replace(&mut d.grid, Grid::Fixed([0; 3]));
            d.grid = Grid::Dynamic(Box::new(
                move |s: &Step| if s.sample { grid.eval(s) } else { None },
            ));
        }
    }
}

/// After layer `i`, copies the residual stream into the capture buffer (decode graphs only).
pub fn capture_layer(g: &mut Graph, st: &State, cfg: &ModelConfig, i: u32) {
    if let Some(c) = &st.capture {
        let bytes = cfg.hidden as u64 * 4;
        g.copy(&st.x, Box::new(|_| 0), c, i as u64 * bytes, bytes);
    }
}

/// What a builder produces.
pub struct Built {
    pub decode: Graph,
    /// `None` when the architecture prefills token by token through the decode graph.
    pub prefill: Option<Graph>,
}

/// Builds the graphs for whichever architecture `cfg` names.
pub fn build(ks: &Kernels, gpu: &Gpu, cfg: &ModelConfig, w: &GpuWeights, st: &State) -> Result<Built> {
    match cfg.arch {
        Arch::Qwen35 => qwen35::build(ks, &gpu.device, cfg, w, st),
        Arch::Qwen2 => qwen2::build(ks, gpu, cfg, w, st),
    }
}
