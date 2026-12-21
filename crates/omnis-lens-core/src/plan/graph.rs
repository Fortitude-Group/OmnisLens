//! The graph a model builder emits: an ordered list of kernel dispatches (and the odd buffer
//! copy), each with its buffers already chosen.
//!
//! A builder (`model::qwen35`, `model::qwen2`) knows the model; a plan (`decode_plan`,
//! `prefill_plan`) knows how to run a graph fast. Between them sits this list. Every dispatch
//! names its pipeline, the buffers at bindings 1.. and how to compute its uniform (binding 0)
//! and its grid for a given [`Step`]. Most uniforms never change, so the plan writes them once;
//! the few that depend on the position are marked dynamic and rewritten per token.

use std::sync::Arc;

use crate::kernels::Kernel;

/// What one execution of a graph covers: `n_tokens` tokens starting at position `pos0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    pub pos0: u32,
    pub n_tokens: u32,
    /// Run the LM head and the sampler (false for prompt tokens whose logits nobody reads).
    pub sample: bool,
}

impl Step {
    pub fn decode(pos: u32) -> Self {
        Step {
            pos0: pos,
            n_tokens: 1,
            sample: true,
        }
    }
}

/// A buffer range bound to one binding.
#[derive(Clone, Debug)]
pub struct Bind {
    pub buf: wgpu::Buffer,
    /// Byte offset; must be a multiple of the device's storage offset alignment.
    pub offset: u64,
    /// Bytes from `offset`, or the rest of the buffer.
    pub size: Option<u64>,
}

impl Bind {
    pub fn whole(buf: &wgpu::Buffer) -> Self {
        Bind {
            buf: buf.clone(),
            offset: 0,
            size: None,
        }
    }

    pub fn at(buf: &wgpu::Buffer, offset: u64) -> Self {
        Bind {
            buf: buf.clone(),
            offset,
            size: None,
        }
    }

    pub fn resource(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.buf,
            offset: self.offset,
            size: self.size.and_then(wgpu::BufferSize::new),
        })
    }
}

pub type ParamFn = Box<dyn Fn(&Step) -> Vec<u8> + Send + Sync>;
pub type GridFn = Box<dyn Fn(&Step) -> Option<[u32; 3]> + Send + Sync>;
pub type OffsetFn = Box<dyn Fn(&Step) -> u64 + Send + Sync>;

/// Where a dispatch's uniform comes from.
pub enum Params {
    /// Fixed for the life of the plan.
    Static(Vec<u8>),
    /// Recomputed for every step (position-dependent).
    Dynamic(ParamFn),
    /// A uniform buffer someone else writes (the sampler settings, written per request).
    External(wgpu::Buffer),
}

/// The workgroup grid of a dispatch.
pub enum Grid {
    Fixed([u32; 3]),
    /// Per step; `None` skips the dispatch for that step.
    Dynamic(GridFn),
}

impl Grid {
    pub fn eval(&self, s: &Step) -> Option<[u32; 3]> {
        match self {
            Grid::Fixed(g) => Some(*g),
            Grid::Dynamic(f) => f(s),
        }
    }

    pub fn is_dynamic(&self) -> bool {
        matches!(self, Grid::Dynamic(_))
    }
}

/// One kernel dispatch.
pub struct Dispatch {
    /// Kernel name and what it computes, e.g. `"L3 gemv attn_qkv"`; shown in traces and logs.
    pub label: String,
    /// The layer this dispatch belongs to, `None` for embedding, head and sampler.
    pub layer: Option<u32>,
    pub kernel: Arc<Kernel>,
    pub params: Params,
    /// Bindings 1 and up (binding 0 is always the uniform).
    pub binds: Vec<(u32, Bind)>,
    pub grid: Grid,
}

/// A graph node.
pub enum Node {
    Dispatch(Dispatch),
    /// A buffer-to-buffer copy (ends the current compute pass). Used for captures.
    Copy {
        src: wgpu::Buffer,
        /// Per step, so prefill can pick out the last token's row.
        src_offset: OffsetFn,
        dst: wgpu::Buffer,
        dst_offset: u64,
        size: u64,
    },
}

/// What a builder hands to a plan.
#[derive(Default)]
pub struct Graph {
    pub nodes: Vec<Node>,
    /// Buffers cleared at the start of every request (recurrent state, sampler counters).
    pub reset: Vec<wgpu::Buffer>,
}

impl Graph {
    pub fn push(&mut self, d: Dispatch) {
        self.nodes.push(Node::Dispatch(d));
    }

    pub fn copy(
        &mut self,
        src: &wgpu::Buffer,
        src_offset: OffsetFn,
        dst: &wgpu::Buffer,
        dst_offset: u64,
        size: u64,
    ) {
        self.nodes.push(Node::Copy {
            src: src.clone(),
            src_offset,
            dst: dst.clone(),
            dst_offset,
            size,
        });
    }

    /// Dispatches in the graph (an upper bound on the per-step count: dynamic grids may skip some).
    pub fn dispatch_count(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| matches!(n, Node::Dispatch(_)))
            .count()
    }

    pub fn dispatches(&self) -> impl Iterator<Item = &Dispatch> {
        self.nodes.iter().filter_map(|n| match n {
            Node::Dispatch(d) => Some(d),
            Node::Copy { .. } => None,
        })
    }
}

/// Plain-old-data uniform to bytes, padded to a multiple of 16 as uniform bindings require.
pub fn pod_bytes<T: bytemuck::Pod>(v: &T) -> Vec<u8> {
    let mut b = bytemuck::bytes_of(v).to_vec();
    b.resize(b.len().next_multiple_of(16), 0);
    b
}
