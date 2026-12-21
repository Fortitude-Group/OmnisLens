//! A trace dispatch in its two forms: a node for the decode plan's graph (how the traced list
//! runs it) and a prebuilt bind group (how [`super::gpu::TraceGpu::encode_stage`] and the full
//! lens run it).

use std::sync::Arc;

use super::gpu::Stage;
use crate::kernels::Kernel;
use crate::plan::graph::{self, Bind, Grid, Params, Step};

/// One prebuilt compute dispatch.
pub struct Dispatch {
    pub kernel: Arc<Kernel>,
    pub bind_group: wgpu::BindGroup,
    pub workgroups: [u32; 3],
}

impl Dispatch {
    pub fn encode(&self, pass: &mut wgpu::ComputePass) {
        pass.set_pipeline(&self.kernel.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        let [x, y, z] = self.workgroups;
        pass.dispatch_workgroups(x, y, z);
    }
}

/// A trace dispatch as data, for the decode plan's graph.
#[derive(Clone)]
pub struct NodeSpec {
    pub label: &'static str,
    pub kernel: Arc<Kernel>,
    /// Binding 0's contents.
    pub uniform: Vec<u8>,
    /// Word 0 of the uniform is the attention context length, `pos0 + 1` for each step.
    pub ctx_len_word: bool,
    /// Bindings 1 and up.
    pub binds: Vec<(u32, Bind)>,
    pub workgroups: [u32; 3],
}

impl NodeSpec {
    /// The graph node, tagged with `layer` (its label too).
    pub fn to_graph(&self, layer: Option<u32>) -> graph::Dispatch {
        let params = if self.ctx_len_word {
            let base = self.uniform.clone();
            Params::Dynamic(Box::new(move |s: &Step| {
                let mut b = base.clone();
                b[0..4].copy_from_slice(&(s.pos0 + 1).to_le_bytes());
                b
            }))
        } else {
            Params::Static(self.uniform.clone())
        };
        graph::Dispatch {
            label: match layer {
                Some(l) => format!("L{l} trace {}", self.label),
                None => format!("trace {}", self.label),
            },
            layer,
            kernel: self.kernel.clone(),
            params,
            binds: self.binds.clone(),
            grid: Grid::Fixed(self.workgroups),
        }
    }

    /// The prebuilt twin, with `ubuf` (holding [`NodeSpec::uniform`]) at binding 0.
    pub fn prebuild(&self, device: &wgpu::Device, ubuf: &wgpu::Buffer) -> Dispatch {
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: ubuf.as_entire_binding(),
        }];
        entries.extend(self.binds.iter().map(|(i, b)| wgpu::BindGroupEntry {
            binding: *i,
            resource: b.resource(),
        }));
        Dispatch {
            bind_group: device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(self.label),
                layout: &self.kernel.layout,
                entries: &entries,
            }),
            kernel: self.kernel.clone(),
            workgroups: self.workgroups,
        }
    }
}

pub struct TraceDispatch {
    pub stage: Stage,
    /// Prebuilt, for [`super::gpu::TraceGpu::encode_stage`].
    pub dispatch: Dispatch,
    pub node: NodeSpec,
}

impl TraceDispatch {
    pub fn new(device: &wgpu::Device, stage: Stage, node: NodeSpec, ubuf: &wgpu::Buffer) -> Self {
        TraceDispatch {
            stage,
            dispatch: node.prebuild(device, ubuf),
            node,
        }
    }
}

/// A range of `bytes` bytes in a buffer, bound with its size.
pub fn range(buf: &wgpu::Buffer, offset: u64, bytes: u64) -> Bind {
    Bind {
        buf: buf.clone(),
        offset,
        size: Some(bytes),
    }
}
