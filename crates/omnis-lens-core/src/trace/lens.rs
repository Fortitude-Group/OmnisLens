//! The logit lens on the GPU (T055 wiring, T056).
//!
//! - [`TopK`]: `lens_full.wgsl`'s two-dispatch top-k with softmax probabilities over any logits
//!   buffer. The traced decode list runs it on the final logits every token (the final top-16 the
//!   live lens projects onto); [`FullLens`] runs it on one layer's logits on demand.
//! - [`FullLens`]: final norm and full LM-head GEMV (the existing `gemv_*` kernel for the head's
//!   type, with FUSED_NORM) on one stored residual, then [`TopK`] (FR-019).

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use super::gpu::{Dispatch, NodeSpec};
use crate::gguf::quant::GgmlType;
use crate::kernels::{Kernel, Kernels, Variant};
use crate::plan::buffers::{self, GpuTensor};
use crate::plan::graph::Bind;
use crate::{Error, Result};

/// Logits per `topk_slices` workgroup (SLICE in lens_full.wgsl).
pub const TOPK_SLICE: u32 = 4096;
/// Id of an empty top-k slot.
pub const NO_ID: u32 = u32::MAX;

/// The kernels that read an LM head of a given storage type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmHeadKernels {
    /// GEMV kernel file.
    pub gemv: &'static str,
    /// Extra define the GEMV kernel needs for this type, if any.
    pub gemv_define: Option<&'static str>,
    /// The quant_dequant define (for lens_topk).
    pub dequant_define: &'static str,
}

pub fn lm_head_kernels(t: GgmlType) -> Result<LmHeadKernels> {
    let (gemv, gemv_define, dequant_define) = match t {
        GgmlType::Q4_K => ("gemv_q4k", None, "Q4K"),
        GgmlType::Q5_K => ("gemv_q5k", None, "Q5K"),
        GgmlType::Q6_K => ("gemv_q6k", None, "Q6K"),
        GgmlType::Q8_0 => ("gemv_q8_0", None, "Q80"),
        GgmlType::F32 => ("gemv_float", Some("WF32"), "WF32"),
        GgmlType::F16 => ("gemv_float", None, "WF16"),
        GgmlType::BF16 => ("gemv_float", Some("WBF16"), "WBF16"),
        other => {
            return Err(Error::Unsupported(format!(
                "LM head of type {} (the lens supports Q4_K, Q5_K, Q6_K, Q8_0, F32, F16, BF16)",
                other.name()
            )));
        }
    };
    Ok(LmHeadKernels {
        gemv,
        gemv_define,
        dequant_define,
    })
}

/// The quant_gemv.wgsl Params block.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GemvParams {
    pub k: u32,
    pub rows: u32,
    pub eps: f32,
    pub pad: u32,
    pub seg_end: [u32; 4],
    pub out_off: [u32; 4],
    pub w_row: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct TopkParams {
    n: u32,
    k: u32,
    n_wg: u32,
    _p: u32,
}

/// A uniform buffer holding `value`.
pub(crate) fn uniform<T: Pod>(device: &wgpu::Device, label: &str, value: &T) -> wgpu::Buffer {
    let mut bytes = bytemuck::bytes_of(value).to_vec();
    bytes.resize(bytes.len().next_multiple_of(16), 0);
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: &bytes,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    })
}

/// A bind group with binding i = the given buffer.
pub(crate) fn bind(device: &wgpu::Device, k: &Kernel, entries: &[(u32, &wgpu::Buffer)]) -> wgpu::BindGroup {
    let entries: Vec<_> = entries
        .iter()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: *i,
            resource: b.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &k.layout,
        entries: &entries,
    })
}

/// Top-k (k <= 32) with softmax probabilities over a logits buffer.
pub struct TopK {
    /// `[k]` of (id, f32 prob bits), sorted; empty slots hold ([`NO_ID`], 0).
    pub out: wgpu::Buffer,
    pub k: u32,
    slices: Dispatch,
    finish: Dispatch,
    nodes: [NodeSpec; 2],
    _bufs: [wgpu::Buffer; 3],
}

impl TopK {
    pub fn new(
        device: &wgpu::Device,
        kernels: &Kernels,
        logits: &wgpu::Buffer,
        n: u32,
        k: u32,
    ) -> Result<Self> {
        if !(1..=32).contains(&k) || n == 0 {
            return Err(Error::Runtime(format!(
                "top-k needs 1 <= k <= 32 and n > 0, got k={k} n={n}"
            )));
        }
        let n_wg = n.div_ceil(TOPK_SLICE);
        let tp = TopkParams { n, k, n_wg, _p: 0 };
        let params = uniform(device, "topk params", &tp);
        let cand = buffers::storage(device, "topk cand", n_wg as u64 * k as u64 * 8);
        let ml = buffers::storage(device, "topk ml", n_wg as u64 * 8);
        let out = buffers::storage(device, "topk out", k as u64 * 8);
        let ks = kernels.get(&Variant::new("lens_full", "topk_slices"))?;
        let kf = kernels.get(&Variant::new("lens_full", "topk_finish"))?;
        let slices = Dispatch {
            bind_group: bind(device, &ks, &[(0, &params), (1, logits), (2, &cand), (3, &ml)]),
            kernel: ks,
            workgroups: [n_wg, 1, 1],
        };
        let finish = Dispatch {
            bind_group: bind(
                device,
                &kf,
                &[(0, &params), (1, logits), (2, &cand), (3, &ml), (4, &out)],
            ),
            kernel: kf,
            workgroups: [1, 1, 1],
        };
        let node = |label, kernel: &Arc<Kernel>, binds: Vec<(u32, Bind)>, workgroups| NodeSpec {
            label,
            kernel: kernel.clone(),
            uniform: crate::plan::graph::pod_bytes(&tp),
            ctx_len_word: false,
            binds,
            workgroups,
        };
        let nodes = [
            node(
                "topk_slices",
                &slices.kernel,
                vec![
                    (1, Bind::whole(logits)),
                    (2, Bind::whole(&cand)),
                    (3, Bind::whole(&ml)),
                ],
                [n_wg, 1, 1],
            ),
            node(
                "topk_finish",
                &finish.kernel,
                vec![
                    (1, Bind::whole(logits)),
                    (2, Bind::whole(&cand)),
                    (3, Bind::whole(&ml)),
                    (4, Bind::whole(&out)),
                ],
                [1, 1, 1],
            ),
        ];
        Ok(TopK {
            out,
            k,
            slices,
            finish,
            nodes,
            _bufs: [params, cand, ml],
        })
    }

    /// The two dispatches, in order.
    pub fn dispatches(&self) -> [&Dispatch; 2] {
        [&self.slices, &self.finish]
    }

    /// The same two dispatches as graph-node specs.
    pub fn nodes(&self) -> [NodeSpec; 2] {
        self.nodes.clone()
    }
}

/// Reads a top-k output buffer's bytes as (id, prob), dropping empty slots.
pub fn parse_topk(bytes: &[u8]) -> Vec<(u32, f32)> {
    bytes
        .chunks_exact(8)
        .map(|c| {
            let id = u32::from_le_bytes(c[0..4].try_into().unwrap());
            (id, f32::from_le_bytes(c[4..8].try_into().unwrap()))
        })
        .filter(|(id, _)| *id != NO_ID)
        .collect()
}

/// GEMV dispatch over a sliced LM head with the final norm fused in: `y = W rmsnorm(x) nw`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lm_head_gemv(
    device: &wgpu::Device,
    kernels: &Kernels,
    head: &GpuTensor,
    ty: GgmlType,
    x: &wgpu::Buffer,
    norm: &wgpu::Buffer,
    y: &wgpu::Buffer,
    hidden: u32,
    eps: f32,
) -> Result<(Dispatch, wgpu::Buffer)> {
    let lk = lm_head_kernels(ty)?;
    let n_slices = head.slices.len();
    if n_slices == 0 || n_slices > 4 {
        return Err(Error::Runtime(format!(
            "{}: {n_slices} weight slices; the GEMV binds 1 to 4",
            head.name
        )));
    }
    let mut v = Variant::new(lk.gemv, "main").define("FUSED_NORM");
    if let Some(d) = lk.gemv_define {
        v = v.define(d);
    }
    if n_slices > 1 {
        v = v.define("MULTI");
    }
    let kernel: Arc<Kernel> = kernels.get(&v)?;
    let rows = head.rows as u32;
    let mut p = GemvParams {
        k: hidden,
        rows,
        eps,
        pad: 0,
        seg_end: [u32::MAX; 4],
        out_off: [0; 4],
        w_row: [0; 4],
    };
    for s in 0..n_slices {
        let start = s as u64 * head.rows_per_slice;
        p.out_off[s] = start as u32;
        p.seg_end[s] = (start + head.rows_per_slice).min(head.rows) as u32;
    }
    let params = uniform(device, "lens gemv params", &p);
    let mut entries = vec![(0, &params), (1, x), (2, y), (3, &head.slices[0])];
    if n_slices > 1 {
        for b in 4..7u32 {
            let s = ((b - 3) as usize).min(n_slices - 1);
            entries.push((b, &head.slices[s]));
        }
    }
    entries.push((7, norm));
    let groups = rows.div_ceil(4);
    let gx = groups.min(65535);
    let d = Dispatch {
        bind_group: bind(device, &kernel, &entries),
        kernel,
        workgroups: [gx, groups.div_ceil(gx), 1],
    };
    Ok((d, params))
}

/// The on-demand full-vocabulary lens for one stored residual (FR-019).
pub struct FullLens {
    resid: wgpu::Buffer,
    gemv: Dispatch,
    topk: TopK,
    _bufs: [wgpu::Buffer; 2],
}

impl FullLens {
    /// `output_norm` is the final norm weight (`hidden` f32) already on the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        kernels: &Kernels,
        lm_head: &GpuTensor,
        lm_head_type: GgmlType,
        output_norm: &wgpu::Buffer,
        hidden: u32,
        eps: f32,
        k: u32,
    ) -> Result<Self> {
        let vocab = lm_head.rows as u32;
        let resid = buffers::storage(device, "lens resid", hidden as u64 * 4);
        let logits = buffers::storage(device, "lens logits", vocab as u64 * 4);
        let (gemv, params) = lm_head_gemv(
            device,
            kernels,
            lm_head,
            lm_head_type,
            &resid,
            output_norm,
            &logits,
            hidden,
            eps,
        )?;
        let topk = TopK::new(device, kernels, &logits, vocab, k)?;
        Ok(FullLens {
            resid,
            gemv,
            topk,
            _bufs: [logits, params],
        })
    }

    /// Uploads `residual` and records norm, GEMV and top-k into `enc`.
    pub fn encode(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, residual: &[f32]) {
        queue.write_buffer(&self.resid, 0, bytemuck::cast_slice(residual));
        let mut pass = enc.begin_compute_pass(&Default::default());
        self.gemv.encode(&mut pass);
        for d in self.topk.dispatches() {
            d.encode(&mut pass);
        }
    }

    /// The `[k]` (id, prob bits) output buffer.
    pub fn output(&self) -> &wgpu::Buffer {
        &self.topk.out
    }

    /// Runs the lens and waits (bounded) for the top-k. On demand only, never per token.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn run_blocking(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        residual: &[f32],
    ) -> Result<Vec<(u32, f32)>> {
        let size = self.topk.out.size();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lens readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        self.encode(queue, &mut enc, residual);
        enc.copy_buffer_to_buffer(&self.topk.out, 0, &staging, 0, size);
        queue.submit([enc.finish()]);
        staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        buffers::wait_bounded(device)?;
        let bytes = staging
            .slice(..)
            .get_mapped_range()
            .map_err(|e| Error::Runtime(format!("lens readback: {e}")))?
            .to_vec();
        staging.unmap();
        Ok(parse_topk(&bytes))
    }
}
