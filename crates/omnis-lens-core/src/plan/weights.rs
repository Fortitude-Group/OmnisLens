//! The model's tensors on the GPU, uploaded once at load.
//!
//! Matrices keep their raw GGUF blocks (the GEMV and matmul kernels dequantise on the fly) in
//! row-aligned slices of at most 1 GiB. Vectors (norm weights, biases, `ssm_a`, `ssm_dt`) and the
//! conv taps are uploaded as f32, dequantised first if the file stores them otherwise.
//! Q6_K matrices are repacked into word-aligned block pairs on the way up when every one of them
//! can be (`plan::repack`); [`GpuWeights::q6_repacked`] says so, and the kernels then take `Q6P`.

use std::collections::HashMap;

use super::buffers::{GpuTensor, try_storage_init};
use super::repack;
use crate::gguf::quant::{GgmlType, dequantize, row_bytes};
use crate::gguf::reader::{GgufFile, TensorInfo};
use crate::{Error, Result};

/// One tensor on the GPU.
pub struct WTensor {
    pub name: String,
    /// The stored type; `F32` for tensors uploaded as f32 vectors.
    pub ty: GgmlType,
    /// ggml order: `shape[0]` is the row length.
    pub shape: Vec<u64>,
    pub t: GpuTensor,
}

impl WTensor {
    /// Weights per row (the dot-product length K).
    pub fn cols(&self) -> u64 {
        self.shape[0]
    }

    /// Rows (outputs) of a 2-D tensor; 1 for a vector.
    pub fn rows(&self) -> u64 {
        self.shape.iter().skip(1).product::<u64>().max(1)
    }

    /// The single buffer holding the whole tensor (vectors, and matrices under 1 GiB).
    pub fn single(&self) -> Result<&wgpu::Buffer> {
        if self.t.slices.len() != 1 {
            return Err(Error::Unsupported(format!(
                "tensor {} needs one binding but is {} slices",
                self.name,
                self.t.slices.len()
            )));
        }
        Ok(&self.t.slices[0])
    }

    /// Splits rows `[row0, row0 + rows)` into (slice buffer, first row inside it, row count).
    pub fn pieces(&self, row0: u64, rows: u64) -> Vec<(wgpu::Buffer, u64, u64)> {
        let mut out = Vec::new();
        let (mut r, end) = (row0, row0 + rows);
        while r < end {
            let s = (r / self.t.rows_per_slice) as usize;
            let in_slice = r - s as u64 * self.t.rows_per_slice;
            let n = (self.t.rows_per_slice - in_slice).min(end - r);
            out.push((self.t.slices[s].clone(), in_slice, n));
            r += n;
        }
        out
    }
}

/// Every tensor the graph reads.
pub struct GpuWeights {
    map: HashMap<String, WTensor>,
    pub bytes: u64,
    /// Every Q6_K matrix is in the repacked pair layout (kernels need the `Q6P` define).
    pub q6_repacked: bool,
}

/// Tensors uploaded as f32 vectors rather than raw blocks.
fn as_f32(t: &TensorInfo) -> bool {
    t.shape.len() == 1 || t.name.ends_with("ssm_conv1d.weight")
}

/// Bytes a tensor takes on the GPU.
pub fn gpu_bytes(t: &TensorInfo) -> u64 {
    if as_f32(t) { t.n_elements() * 4 } else { t.n_bytes }
}

impl GpuWeights {
    /// Uploads every tensor `keep` accepts.
    pub fn load(device: &wgpu::Device, file: &GgufFile, keep: impl Fn(&str) -> bool) -> Result<Self> {
        let mut map = HashMap::new();
        let mut bytes = 0;
        // One layout for all Q6_K matrices, since the kernels take it as one define.
        let q6: Vec<&TensorInfo> = file
            .header
            .tensors
            .iter()
            .filter(|t| keep(&t.name) && t.ggml_type == GgmlType::Q6_K && !as_f32(t))
            .collect();
        let q6_repacked = repack::enabled() && !q6.is_empty() && q6.iter().all(|t| repack::fits(t.shape[0]));
        for info in file.header.tensors.iter().filter(|t| keep(&t.name)) {
            let data = file.tensor_data(&info.name)?;
            let (ty, t) = if as_f32(info) {
                let v = if info.ggml_type == GgmlType::F32 {
                    bytemuck::pod_collect_to_vec::<u8, f32>(data)
                } else {
                    dequantize(info.ggml_type, data)?
                };
                let buf = try_storage_init(device, &info.name, bytemuck::cast_slice(&v))?;
                let n = v.len() as u64 * 4;
                let t = GpuTensor {
                    name: info.name.clone(),
                    slices: vec![buf],
                    rows_per_slice: 1,
                    row_bytes: n,
                    rows: 1,
                };
                (GgmlType::F32, t)
            } else {
                let rb = row_bytes(info.ggml_type, info.shape[0])?;
                let t = if q6_repacked && info.ggml_type == GgmlType::Q6_K {
                    GpuTensor::upload_with(device, &info.name, data, rb, Some(&repack::PACK))?
                } else {
                    GpuTensor::upload(device, &info.name, data, rb)?
                };
                (info.ggml_type, t)
            };
            bytes += gpu_bytes(info);
            map.insert(
                info.name.clone(),
                WTensor {
                    name: info.name.clone(),
                    ty,
                    shape: info.shape.clone(),
                    t,
                },
            );
        }
        Ok(GpuWeights {
            map,
            bytes,
            q6_repacked,
        })
    }

    pub fn get(&self, name: &str) -> Result<&WTensor> {
        self.map
            .get(name)
            .ok_or_else(|| Error::Runtime(format!("tensor {name} was not uploaded")))
    }

    pub fn has(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }

    /// The f32 buffer of a vector tensor.
    pub fn vec(&self, name: &str) -> Result<&wgpu::Buffer> {
        self.get(name)?.single()
    }
}
