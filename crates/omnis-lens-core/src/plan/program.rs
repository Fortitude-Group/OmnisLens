//! A [`Graph`] made runnable: pipelines and bind groups created once, every uniform packed into
//! one buffer, and the per-step recording loop.
//!
//! Uniform layout: static uniforms first, written once at build; the position-dependent ones
//! after them in one contiguous range, so a step costs a single `queue.write_buffer`. The
//! kernels read their scalars from a uniform at binding 0 (none declares `var<immediate>`), so
//! the per-token scalars travel in this range rather than in immediates.

use std::sync::Arc;

use super::buffers::GPU_WAIT_LIMIT;
use super::graph::{Graph, Grid, Node, OffsetFn, ParamFn, Params, Step};
use crate::kernels::Kernel;
use crate::{Error, Result};

enum CNode {
    Dispatch {
        label: String,
        kernel: Arc<Kernel>,
        bg: wgpu::BindGroup,
        grid: Grid,
    },
    Copy {
        src: wgpu::Buffer,
        src_offset: OffsetFn,
        dst: wgpu::Buffer,
        dst_offset: u64,
        size: u64,
    },
}

/// A compiled graph.
pub struct Program {
    nodes: Vec<CNode>,
    params: Option<wgpu::Buffer>,
    /// Byte range of the dynamic uniforms inside `params`.
    dyn_start: u64,
    dyn_len: u64,
    /// (offset inside the dynamic range, producer).
    dyn_ops: Vec<(u64, ParamFn)>,
    pub reset: Vec<wgpu::Buffer>,
    /// Dispatches in the graph: the per-step budget.
    pub budget: u32,
}

impl Program {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, graph: Graph) -> Result<Self> {
        let align = device.limits().min_uniform_buffer_offset_alignment.max(16) as u64;
        let probe = Step::decode(0);
        let budget = graph.dispatch_count() as u32;
        // Pass 1: lay out the uniforms.
        let mut statics: Vec<u8> = Vec::new();
        let mut dyn_len = 0u64;
        // Per dispatch: Some((is_dynamic, offset, size)) for packed uniforms.
        let mut slots: Vec<Option<(bool, u64, u64)>> = Vec::new();
        for n in &graph.nodes {
            if let Node::Dispatch(d) = n {
                slots.push(match &d.params {
                    Params::Static(b) => {
                        let off = statics.len() as u64;
                        statics.extend_from_slice(b);
                        statics.resize((statics.len() as u64).next_multiple_of(align) as usize, 0);
                        Some((false, off, b.len() as u64))
                    }
                    Params::Dynamic(f) => {
                        let size = f(&probe).len() as u64;
                        let off = dyn_len;
                        dyn_len = (dyn_len + size).next_multiple_of(align);
                        Some((true, off, size))
                    }
                    Params::External(_) => None,
                });
            }
        }
        let dyn_start = (statics.len() as u64).next_multiple_of(align);
        let total = dyn_start + dyn_len;
        let params = (total > 0).then(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("plan uniforms"),
                size: total,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        if let (Some(p), false) = (&params, statics.is_empty()) {
            queue.write_buffer(p, 0, &statics);
        }
        // Pass 2: bind groups.
        let mut nodes = Vec::with_capacity(graph.nodes.len());
        let mut dyn_ops = Vec::new();
        let mut si = 0;
        for n in graph.nodes {
            match n {
                Node::Copy {
                    src,
                    src_offset,
                    dst,
                    dst_offset,
                    size,
                } => nodes.push(CNode::Copy {
                    src,
                    src_offset,
                    dst,
                    dst_offset,
                    size,
                }),
                Node::Dispatch(d) => {
                    let slot = slots[si];
                    si += 1;
                    let pbuf = match (&d.params, &params) {
                        (Params::External(b), _) => (b.clone(), 0, None),
                        (_, Some(p)) => {
                            let (dynamic, off, size) = slot.expect("packed uniform");
                            let base = if dynamic { dyn_start } else { 0 };
                            (p.clone(), base + off, wgpu::BufferSize::new(size))
                        }
                        _ => unreachable!("packed uniform without a buffer"),
                    };
                    let mut entries = vec![wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &pbuf.0,
                            offset: pbuf.1,
                            size: pbuf.2,
                        }),
                    }];
                    for (b, bind) in &d.binds {
                        entries.push(wgpu::BindGroupEntry {
                            binding: *b,
                            resource: bind.resource(),
                        });
                    }
                    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(&d.label),
                        layout: &d.kernel.layout,
                        entries: &entries,
                    });
                    #[cfg(not(target_arch = "wasm32"))]
                    if let Some(e) = pollster::block_on(scope.pop()) {
                        return Err(Error::Runtime(format!("bind group for {}: {e}", d.label)));
                    }
                    #[cfg(target_arch = "wasm32")]
                    drop(scope);
                    if let (Params::Dynamic(f), Some((_, off, _))) = (d.params, slot) {
                        dyn_ops.push((off, f));
                    }
                    nodes.push(CNode::Dispatch {
                        label: d.label,
                        kernel: d.kernel,
                        bg,
                        grid: d.grid,
                    });
                }
            }
        }
        Ok(Program {
            nodes,
            params,
            dyn_start,
            dyn_len,
            dyn_ops,
            reset: graph.reset,
            budget,
        })
    }

    /// Writes this step's position-dependent uniforms (one `write_buffer`).
    pub fn write_params(&self, queue: &wgpu::Queue, step: &Step) {
        let Some(p) = &self.params else { return };
        if self.dyn_ops.is_empty() {
            return;
        }
        let mut bytes = vec![0u8; self.dyn_len as usize];
        for (off, f) in &self.dyn_ops {
            let b = f(step);
            bytes[*off as usize..*off as usize + b.len()].copy_from_slice(&b);
        }
        queue.write_buffer(p, self.dyn_start, &bytes);
    }

    /// Records the step's dispatches into `enc` and returns how many it recorded.
    pub fn record(&self, enc: &mut wgpu::CommandEncoder, step: &Step) -> u32 {
        let mut count = 0;
        let mut pass: Option<wgpu::ComputePass<'static>> = None;
        for n in &self.nodes {
            match n {
                CNode::Dispatch { kernel, bg, grid, .. } => {
                    let Some(g) = grid.eval(step) else { continue };
                    let p = pass.get_or_insert_with(|| {
                        enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("plan"),
                            timestamp_writes: None,
                        })
                        .forget_lifetime()
                    });
                    p.set_pipeline(&kernel.pipeline);
                    p.set_bind_group(0, bg, &[]);
                    p.dispatch_workgroups(g[0], g[1], g[2]);
                    count += 1;
                }
                CNode::Copy {
                    src,
                    src_offset,
                    dst,
                    dst_offset,
                    size,
                } => {
                    drop(pass.take());
                    enc.copy_buffer_to_buffer(src, src_offset(step), dst, *dst_offset, *size);
                }
            }
        }
        drop(pass);
        count
    }

    /// Like [`Program::record`], with GPU timestamps around every dispatch for the profiler
    /// (`plan::profile`). Dispatch `j` of the step writes queries `2j` and `2j + 1`: inside one
    /// pass when `in_pass` (TIMESTAMP_QUERY_INSIDE_PASSES), else one pass per dispatch with
    /// pass timestamps. Returns the graph index of every dispatch it recorded, in order.
    pub fn record_timed(
        &self,
        enc: &mut wgpu::CommandEncoder,
        step: &Step,
        qs: &wgpu::QuerySet,
        in_pass: bool,
    ) -> Vec<usize> {
        let mut done = Vec::new();
        let mut pass: Option<wgpu::ComputePass<'static>> = None;
        let mut di = 0;
        for n in &self.nodes {
            match n {
                CNode::Dispatch { kernel, bg, grid, .. } => {
                    let index = di;
                    di += 1;
                    let Some(g) = grid.eval(step) else { continue };
                    let q = 2 * done.len() as u32;
                    if !in_pass {
                        drop(pass.take());
                    }
                    let p = pass.get_or_insert_with(|| {
                        let tw = (!in_pass).then(|| wgpu::ComputePassTimestampWrites {
                            query_set: qs,
                            beginning_of_pass_write_index: Some(q),
                            end_of_pass_write_index: Some(q + 1),
                        });
                        enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("profile"),
                            timestamp_writes: tw,
                        })
                        .forget_lifetime()
                    });
                    if in_pass {
                        p.write_timestamp(qs, q);
                    }
                    p.set_pipeline(&kernel.pipeline);
                    p.set_bind_group(0, bg, &[]);
                    p.dispatch_workgroups(g[0], g[1], g[2]);
                    if in_pass {
                        p.write_timestamp(qs, q + 1);
                    }
                    done.push(index);
                }
                CNode::Copy {
                    src,
                    src_offset,
                    dst,
                    dst_offset,
                    size,
                } => {
                    drop(pass.take());
                    enc.copy_buffer_to_buffer(src, src_offset(step), dst, *dst_offset, *size);
                }
            }
        }
        drop(pass);
        done
    }

    /// Dispatch labels in order (for logs and the dispatch-budget test).
    pub fn labels(&self) -> Vec<&str> {
        self.nodes
            .iter()
            .filter_map(|n| match n {
                CNode::Dispatch { label, .. } => Some(label.as_str()),
                CNode::Copy { .. } => None,
            })
            .collect()
    }
}

/// Clears `bufs` (recurrent state, sampler counters) at the start of a request.
pub fn encode_reset(enc: &mut wgpu::CommandEncoder, bufs: &[wgpu::Buffer]) {
    for b in bufs {
        enc.clear_buffer(b, 0, None);
    }
}

/// A submit's index. Native backends always return one, so a missing index is an error there;
/// the web backend never does (WebGPU has no submission indices), so it is `None`.
pub fn submitted(index: Option<wgpu::SubmissionIndex>) -> Result<Option<wgpu::SubmissionIndex>> {
    if cfg!(target_arch = "wasm32") {
        return Ok(index);
    }
    index
        .map(Some)
        .ok_or_else(|| Error::Runtime("the GPU queue returned no submission index".into()))
}

/// Blocks until submission `idx` has finished, or fails after [`GPU_WAIT_LIMIT`]
/// (Constitution XIII: every wait is bounded).
pub fn wait_for(device: &wgpu::Device, idx: wgpu::SubmissionIndex) -> Result<()> {
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(idx),
            timeout: Some(GPU_WAIT_LIMIT),
        })
        .map(|_| ())
        .map_err(|e| match e {
            wgpu::PollError::Timeout => Error::Timeout {
                what: "waiting for a token from the GPU".into(),
                seconds: GPU_WAIT_LIMIT.as_secs(),
            },
            other => Error::Runtime(format!("GPU wait failed: {other}")),
        })
}
