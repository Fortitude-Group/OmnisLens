//! The decode plan (T040): one token per submit, recorded from prebuilt bind groups.
//!
//! Each token is one command buffer and one `queue.submit`. The sampled id never visits the
//! CPU on its way to the next token: the sampler writes it to a GPU buffer that the next
//! token's embedding reads. The CPU only needs the id for text, so it is copied into a
//! [`ReadbackRing`] slot and collected later, while the GPU already runs the next ones (the
//! session keeps two tokens queued beyond the one it reads; one is drawn here):
//!
//! ```text
//! CPU: record+submit N | record+submit N+1 | take N | record+submit N+2 | take N+1 | ...
//! GPU:        [ token N ][ token N+1 ][ token N+2 ] ...
//! ```

use super::buffers::ReadbackRing;
use super::graph::{Bind, Dispatch, Graph, Grid, Node, Params, Step};
use super::program::{Program, wait_for};
use super::weights::WTensor;
use crate::kernels::{Kernels, Variant};
use crate::model::config::{LayerKind, ModelConfig};
use crate::model::qwen35::TraceTaps;
use crate::trace::TraceShape;
use crate::trace::gpu::{GateSource, LayerSource, ModelBindings, Stage, TraceGpu};
use crate::{Error, Result};

/// A submitted token whose id has not been read yet.
pub struct InFlight {
    /// `None` on the web, which has no submission indices: there the ring slot is polled.
    pub index: Option<wgpu::SubmissionIndex>,
    pub slot: usize,
    /// Dispatches recorded for it.
    pub dispatches: u32,
}

pub struct DecodePlan {
    pub prog: Program,
    out_id: wgpu::Buffer,
}

impl DecodePlan {
    /// Builds pipelines' bind groups and the uniform buffer once. `out_id` is the sampler's
    /// output (the buffer the embedding reads).
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        graph: Graph,
        out_id: &wgpu::Buffer,
    ) -> Result<Self> {
        Ok(DecodePlan {
            prog: Program::new(device, queue, graph)?,
            out_id: out_id.clone(),
        })
    }

    /// Most dispatches a token may record.
    pub fn budget(&self) -> u32 {
        self.prog.budget
    }

    /// Records and submits one step. With `feed = Some(id)` the step embeds `id` (a prompt
    /// token) instead of the last sampled one. Sampling steps copy the new id into a ring slot.
    pub fn submit(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ring: &mut ReadbackRing,
        step: Step,
        feed: Option<u32>,
        pre: Option<wgpu::CommandBuffer>,
    ) -> Result<Option<InFlight>> {
        if let Some(id) = feed {
            queue.write_buffer(&self.out_id, 0, bytemuck::bytes_of(&id));
        }
        self.prog.write_params(queue, &step);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("token") });
        let dispatches = self.prog.record(&mut enc, &step);
        if dispatches > self.prog.budget {
            return Err(Error::Runtime(format!(
                "decode recorded {dispatches} dispatches, over its budget of {}",
                self.prog.budget
            )));
        }
        let slot = if step.sample {
            Some(ring.encode_copy(&mut enc, &self.out_id)?)
        } else {
            None
        };
        tracing::trace!(pos = step.pos0, dispatches, "decode step");
        let index = super::program::submitted(queue.submit(pre.into_iter().chain([enc.finish()])))?;
        Ok(slot.map(|slot| {
            ring.request(slot);
            InFlight {
                index,
                slot,
                dispatches,
            }
        }))
    }
}

/// Waits (bounded) for an in-flight token and returns its id.
pub fn take(device: &wgpu::Device, ring: &mut ReadbackRing, f: &InFlight) -> Result<u32> {
    if let Some(index) = f.index.clone() {
        wait_for(device, index)?;
    }
    // The map callback runs during the poll above; poll once more in case it was queued after.
    let _ = device.poll(wgpu::PollType::Poll);
    let bytes = ring
        .try_take(f.slot)
        .ok_or_else(|| Error::Runtime("token readback did not map".into()))?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Inserts each `(layer, dispatch)` right after the last dispatch of that layer (steering adds,
/// which act on the layer's output in the residual stream).
pub fn insert_after_layers(g: &mut Graph, adds: Vec<(u32, Dispatch)>) {
    for (layer, d) in adds {
        let at = g
            .nodes
            .iter()
            .rposition(|n| matches!(n, Node::Dispatch(x) if x.layer == Some(layer)))
            .map_or(g.nodes.len(), |i| i + 1);
        g.nodes.insert(at, Node::Dispatch(d));
    }
}

/// What the traced decode list reads besides the graph.
pub struct TraceInputs<'a> {
    pub cfg: &'a ModelConfig,
    pub max_ctx: u32,
    pub taps: &'a TraceTaps,
    /// The residual stream (layer outputs at offset 0).
    pub residual: &'a wgpu::Buffer,
    pub logits: &'a wgpu::Buffer,
    pub output_norm: &'a wgpu::Buffer,
    pub lm_head: &'a WTensor,
}

/// The traced decode list (T054): the plain graph with the TRACE variants of `attention_decode`
/// and `gated_delta_net`, and the trace dispatches merged in after every layer end. Built once at
/// load into a single [`Program`], so a traced token is one uniform write, one compute pass and
/// one submit like a plain one (T091: a program per layer, with a pass and a z-gate copy each,
/// doubled the CPU time `CommandEncoder::finish` takes per token). The plain [`DecodePlan`] is
/// untouched: a token records this list only inside the single `if trace.enabled()` branch of the
/// generate loop.
pub struct TracedPlan {
    prog: Program,
    pub trace: TraceGpu,
    out_id: wgpu::Buffer,
    pub budget: u32,
}

/// A traced token in flight: the id slot and the trace staging slot.
pub struct TracedInFlight {
    pub token: InFlight,
    pub trace_slot: usize,
}

impl TracedPlan {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        kernels: &Kernels,
        graph: Graph,
        t: &TraceInputs,
        out_id: &wgpu::Buffer,
    ) -> Result<Self> {
        let cfg = t.cfg;
        let shape = TraceShape::from_config(cfg, t.max_ctx);
        let layers = (0..cfg.n_layers)
            .map(|l| match cfg.layer_kind[l as usize] {
                LayerKind::Full => LayerSource::Full {
                    gate: Some(GateSource {
                        buffer: &t.taps.proj,
                        offset: t.taps.gate_off,
                        head_stride: t.taps.gate_head_stride,
                        width: cfg.head_dim,
                    }),
                },
                // z is read in place: it stays in `proj` until the next linear layer's projection.
                LayerKind::Linear => LayerSource::Linear {
                    z: &t.taps.proj,
                    z_off: t.taps.z_off,
                },
            })
            .collect();
        let m = ModelBindings {
            residual: t.residual,
            residual_offset: 0,
            logits: t.logits,
            output_norm: t.output_norm,
            lm_head: &t.lm_head.t,
            lm_head_type: t.lm_head.ty,
            layers,
        };
        let trace = TraceGpu::new(device, kernels, &shape, &m, 4)?;
        let graph = swap_trace_kernels(graph, kernels, cfg, &trace)?;
        let graph = merge_trace(graph, &trace);
        let budget = graph.dispatch_count() as u32;
        Ok(TracedPlan {
            prog: Program::new(device, queue, graph)?,
            trace,
            out_id: out_id.clone(),
            budget,
        })
    }

    /// Records and submits one traced sampling step (generated tokens only).
    pub fn submit(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ring: &mut ReadbackRing,
        step: Step,
    ) -> Result<TracedInFlight> {
        self.prog.write_params(queue, &step);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("token traced"),
        });
        let dispatches = self.prog.record(&mut enc, &step);
        let slot = ring.encode_copy(&mut enc, &self.out_id)?;
        let trace_slot = self.trace.encode_readback(&mut enc)?;
        let index = crate::plan::program::submitted(queue.submit([enc.finish()]))?;
        ring.request(slot);
        self.trace.request(trace_slot);
        Ok(TracedInFlight {
            token: InFlight {
                index,
                slot,
                dispatches,
            },
            trace_slot,
        })
    }

    /// Dispatch labels in order (tests check where the trace dispatches land).
    pub fn labels(&self) -> Vec<&str> {
        self.prog.labels()
    }
}

/// The graph with each layer's trace dispatches after its last node and the final stage at the
/// end: the places the trace dispatches always ran, now in the same pass as the graph.
fn merge_trace(g: Graph, trace: &TraceGpu) -> Graph {
    let mut nodes = Vec::with_capacity(g.nodes.len() + trace.dispatches().len());
    for (seg, ends_layer) in split_at_layer_ends(g.nodes) {
        nodes.extend(seg);
        if let Some(l) = ends_layer {
            for st in [
                Stage::AfterAttention(l),
                Stage::AfterMixer(l),
                Stage::AfterLayer(l),
            ] {
                nodes.extend(
                    trace
                        .graph_dispatches(st, Some(l))
                        .into_iter()
                        .map(Node::Dispatch),
                );
            }
        }
    }
    nodes.extend(
        trace
            .graph_dispatches(Stage::Final, None)
            .into_iter()
            .map(Node::Dispatch),
    );
    Graph {
        nodes,
        reset: g.reset,
    }
}

/// The plain graph with `attention_decode` and `gated_delta_net` swapped for their TRACE
/// variants. Attention always runs `combine` when tracing (it turns the scores into weights), so
/// `partial` never writes the final output itself.
fn swap_trace_kernels(mut g: Graph, kernels: &Kernels, cfg: &ModelConfig, trace: &TraceGpu) -> Result<Graph> {
    let (hd, grp, nq) = (cfg.head_dim, cfg.n_head / cfg.n_head_kv.max(1), cfg.n_head);
    for n in &mut g.nodes {
        let Node::Dispatch(d) = n else { continue };
        let label = d.label.clone();
        let rope = label.ends_with("attention_decode partial rope");
        if rope || label.ends_with("attention_decode partial") || label.ends_with("attention_decode combine")
        {
            let entry = if label.ends_with("combine") {
                "combine"
            } else {
                "partial"
            };
            let mut v = Variant::new("attention_decode", entry)
                .define("TRACE")
                .constant("HD", hd as f64)
                .constant("G", grp as f64);
            if rope {
                // The rope is folded into the partial (qwen35 always norms q and k).
                v = v.define("ROPE").define("QK_NORM");
            }
            if entry == "partial" && super::ops_mixer::v16(kernels, hd) {
                v = v.define("V16");
            }
            d.kernel = kernels.get(&v)?;
            d.binds.push((8, Bind::whole(trace.attention_scores())));
            if let Params::Dynamic(_) = &d.params {
                let Params::Dynamic(f) = std::mem::replace(&mut d.params, Params::Static(Vec::new())) else {
                    unreachable!()
                };
                d.params = Params::Dynamic(Box::new(move |s: &Step| {
                    let mut b = f(s);
                    // Word 8 is `write_final`.
                    if b.len() >= 36 {
                        b[32..36].copy_from_slice(&0u32.to_le_bytes());
                    }
                    b
                }));
            }
            if entry == "combine" {
                d.grid = Grid::Fixed([nq, hd / 64, 1]);
            }
        } else if label.ends_with("gated_delta_net") {
            let l = d
                .layer
                .ok_or_else(|| Error::Runtime("gated_delta_net without a layer".into()))?;
            let buf = trace
                .gdn_trace(l)
                .ok_or_else(|| Error::Runtime(format!("no gdn trace buffer for layer {l}")))?;
            d.kernel = kernels.get(&Variant::new("gated_delta_net", "main").define("TRACE"))?;
            d.binds.push((8, buf.clone()));
            // `main` tiles each head's columns 4 ways (the trace record has 4 tile slots); the
            // plain list's `decode` entry uses more tiles.
            let hv = cfg.linear.map_or(0, |l| l.n_v_heads);
            d.grid = Grid::Fixed([hv, 4, 1]);
        }
    }
    Ok(g)
}

/// Cuts the node list after the last node of every layer (copies stay with their layer).
fn split_at_layer_ends(nodes: Vec<Node>) -> Vec<(Vec<Node>, Option<u32>)> {
    let mut out = Vec::new();
    let mut cur = Vec::new();
    let mut layer: Option<u32> = None;
    for n in nodes {
        if let Node::Dispatch(d) = &n
            && d.layer != layer
        {
            if !cur.is_empty() {
                out.push((std::mem::take(&mut cur), layer));
            }
            layer = d.layer;
        }
        cur.push(n);
    }
    if !cur.is_empty() {
        out.push((cur, layer));
    }
    out
}
