//! Steering vectors: loading, fingerprint checks, residual injection (T059).
//!
//! A vector is a file pair in `steering/<model-slug>/` (contracts/steering-vector.md):
//! `<name>.safetensors` with one f32 tensor `vector` of shape `[hidden]`, and `<name>.json` with
//! the control's id, layer, range and the model it was computed on. At inference the decode plan
//! adds `strength * v` to the residual stream output of `layer` (reference step `out`, the same
//! point `oil steer compute` captures) for generated positions only. Strength 0 skips the dispatch,
//! so steering off is exactly the unsteered model (FR-016).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use bytemuck::{Pod, Zeroable};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::kernels::{Kernel, Kernels, Variant};
use crate::plan::buffers;
use crate::plan::graph::{Bind, Dispatch, Grid, Params, Step, pod_bytes};
use crate::{Error, Result};

pub const SCHEMA: &str = "omnis-lens/steering@1.0.0";
/// The tensor name inside the `.safetensors` file.
pub const TENSOR: &str = "vector";

/// The model a vector was computed on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSignature {
    pub arch: String,
    pub hidden: u32,
    pub n_layers: u32,
    /// `sha256:<hex>`, see [`fingerprint`].
    pub fingerprint: String,
}

/// The `<name>.json` sidecar.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SteeringMeta {
    pub schema: String,
    pub id: String,
    pub name: String,
    pub description: String,
    pub layer: u32,
    pub range: [f32; 2],
    pub recommended: f32,
    pub model: ModelSignature,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pairs_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pairs: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_by: Option<String>,
}

/// A loaded, validated steering vector.
#[derive(Debug, Clone, PartialEq)]
pub struct SteeringVector {
    pub meta: SteeringMeta,
    pub vector: Vec<f32>,
}

/// The model fingerprint: sha256 over a version tag, the architecture name, hidden size and layer
/// count (u32 LE), the `token_embd` ggml type id (u32 LE) and the raw `token_embd` bytes.
pub fn fingerprint(
    arch: &str,
    hidden: u32,
    n_layers: u32,
    token_embd_type: u32,
    token_embd: &[u8],
) -> String {
    let mut h = Sha256::new();
    h.update(b"omnis-lens/fingerprint@1\0");
    h.update(arch.as_bytes());
    h.update([0u8]);
    h.update(hidden.to_le_bytes());
    h.update(n_layers.to_le_bytes());
    h.update(token_embd_type.to_le_bytes());
    h.update(token_embd);
    let d = h.finalize();
    let mut s = String::with_capacity(7 + 64);
    s.push_str("sha256:");
    for b in d.iter() {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// The fingerprint of a loaded GGUF model.
pub fn model_signature(file: &crate::gguf::reader::GgufFile) -> Result<ModelSignature> {
    let cfg = crate::model::config::ModelConfig::from_gguf(&file.header)?;
    let t = file
        .header
        .tensor("token_embd.weight")
        .ok_or_else(|| Error::Unsupported("no token_embd.weight to fingerprint".into()))?;
    let bytes = file.tensor_data("token_embd.weight")?;
    let arch = cfg.arch.gguf_name().to_string();
    Ok(ModelSignature {
        fingerprint: fingerprint(&arch, cfg.hidden, cfg.n_layers, t.ggml_type.id(), bytes),
        arch,
        hidden: cfg.hidden,
        n_layers: cfg.n_layers,
    })
}

fn bad(path: &Path, why: impl std::fmt::Display) -> Error {
    Error::Usage(format!("steering file {}: {why}", path.display()))
}

impl SteeringVector {
    /// Loads `<dir>/<name>.json` and `<dir>/<name>.safetensors` and checks them against each other.
    pub fn load(dir: &Path, name: &str) -> Result<Self> {
        let jp = dir.join(format!("{name}.json"));
        let sp = dir.join(format!("{name}.safetensors"));
        let meta: SteeringMeta = serde_json::from_slice(&std::fs::read(&jp)?).map_err(|e| bad(&jp, e))?;
        let raw = std::fs::read(&sp)?;
        let st = SafeTensors::deserialize(&raw).map_err(|e| bad(&sp, e))?;
        let t = st.tensor(TENSOR).map_err(|e| bad(&sp, e))?;
        if t.dtype() != Dtype::F32 {
            return Err(bad(&sp, format!("`vector` is {:?}, expected F32", t.dtype())));
        }
        if t.shape() != [meta.model.hidden as usize] {
            return Err(bad(
                &sp,
                format!(
                    "`vector` has shape {:?}, expected [{}]",
                    t.shape(),
                    meta.model.hidden
                ),
            ));
        }
        let vector = t
            .data()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let v = SteeringVector { meta, vector };
        v.validate().map_err(|e| bad(&jp, e))?;
        Ok(v)
    }

    fn validate(&self) -> std::result::Result<(), String> {
        let m = &self.meta;
        if m.schema != SCHEMA {
            return Err(format!("schema {:?}, expected {SCHEMA:?}", m.schema));
        }
        if m.id.is_empty() {
            return Err("empty id".into());
        }
        if m.layer >= m.model.n_layers {
            return Err(format!("layer {} >= n_layers {}", m.layer, m.model.n_layers));
        }
        let [lo, hi] = m.range;
        if !(lo.is_finite() && hi.is_finite() && lo <= 0.0 && 0.0 <= hi && lo < hi) {
            return Err(format!(
                "range {:?} must be finite, ordered and contain 0",
                m.range
            ));
        }
        if !(lo..=hi).contains(&m.recommended) {
            return Err(format!(
                "recommended {} is outside range {:?}",
                m.recommended, m.range
            ));
        }
        if self.vector.iter().any(|x| !x.is_finite()) {
            return Err("vector has non-finite values".into());
        }
        Ok(())
    }

    /// Writes the file pair (for `oil steer compute` and tests).
    pub fn save(&self, dir: &Path, name: &str) -> Result<()> {
        self.validate()
            .map_err(|e| Error::Usage(format!("steering vector {name}: {e}")))?;
        std::fs::create_dir_all(dir)?;
        let bytes: Vec<u8> = self.vector.iter().flat_map(|x| x.to_le_bytes()).collect();
        let view = safetensors::tensor::TensorView::new(Dtype::F32, vec![self.vector.len()], &bytes)
            .map_err(|e| Error::Runtime(format!("steering vector {name}: {e}")))?;
        let st = safetensors::serialize([(TENSOR, view)], None)
            .map_err(|e| Error::Runtime(format!("steering vector {name}: {e}")))?;
        std::fs::write(dir.join(format!("{name}.safetensors")), st)?;
        let json = serde_json::to_vec_pretty(&self.meta)
            .map_err(|e| Error::Runtime(format!("steering vector {name}: {e}")))?;
        std::fs::write(dir.join(format!("{name}.json")), json)?;
        Ok(())
    }

    /// Refuses a vector made for another model (data-model SteeringControl).
    pub fn check_model(&self, model: &ModelSignature) -> Result<()> {
        let m = &self.meta.model;
        if m != model {
            return Err(Error::Usage(format!(
                "steering vector {:?} was computed on a different model ({} hidden {} layers {} {}), \
                 not the loaded one ({} hidden {} layers {} {}); recompute it with `oil steer compute`",
                self.meta.id,
                m.arch,
                m.hidden,
                m.n_layers,
                m.fingerprint,
                model.arch,
                model.hidden,
                model.n_layers,
                model.fingerprint
            )));
        }
        Ok(())
    }
}

/// Every `<name>.json` with a matching `.safetensors` in `dir`, sorted by name.
pub fn list(dir: &Path) -> Result<Vec<String>> {
    let mut names: Vec<String> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .filter(|p| p.with_extension("safetensors").is_file())
        .filter_map(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned()))
        .collect();
    names.sort();
    Ok(names)
}

/// `steering/<model-slug>/` under `root`.
pub fn model_dir(root: &Path, model_slug: &str) -> PathBuf {
    root.join(model_slug)
}

/// A control the server exposes: a vector plus its current strength (default 0).
#[derive(Debug, Clone)]
pub struct SteeringControl {
    pub vector: SteeringVector,
    strength: f32,
}

impl SteeringControl {
    pub fn new(vector: SteeringVector) -> Self {
        SteeringControl {
            vector,
            strength: 0.0,
        }
    }

    pub fn id(&self) -> &str {
        &self.vector.meta.id
    }

    pub fn strength(&self) -> f32 {
        self.strength
    }

    /// Clamps to the control's range and returns the value applied. NaN counts as 0.
    pub fn set_strength(&mut self, s: f32) -> f32 {
        let [lo, hi] = self.vector.meta.range;
        self.strength = if s.is_nan() { 0.0 } else { s.clamp(lo, hi) };
        self.strength
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SteerParams {
    n: u32,
    x_off: u32,
    strength: f32,
    _p: u32,
}

/// The `steer_add` dispatches for a set of controls, prebuilt; only nonzero strengths dispatch.
pub struct SteerGpu {
    kernel: Arc<Kernel>,
    hidden: u32,
    x_off: u32,
    /// (layer, strength, params, vector, bind group) per control, in control order.
    controls: Vec<(u32, f32, wgpu::Buffer, wgpu::Buffer, wgpu::BindGroup)>,
}

impl SteerGpu {
    /// `residual` is the plan's residual stream; layer outputs sit at `x_off` elements.
    pub fn new(
        device: &wgpu::Device,
        kernels: &Kernels,
        controls: &[SteeringControl],
        residual: &wgpu::Buffer,
        hidden: u32,
        x_off: u32,
    ) -> Result<Self> {
        let kernel = kernels.get(&Variant::new("steer_add", "main"))?;
        let mut out = Vec::new();
        for c in controls {
            if c.vector.vector.len() != hidden as usize {
                return Err(Error::Usage(format!(
                    "steering vector {:?} has {} values, the model's hidden size is {hidden}",
                    c.id(),
                    c.vector.vector.len()
                )));
            }
            let params = buffers::Params::new(device, "steer params", 16).buffer;
            let v = buffers::upload_f32(device, "steer vector", &c.vector.vector);
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("steer_add"),
                layout: &kernel.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: v.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: residual.as_entire_binding(),
                    },
                ],
            });
            out.push((c.vector.meta.layer, 0.0, params, v, bg));
        }
        Ok(SteerGpu {
            kernel,
            hidden,
            x_off,
            controls: out,
        })
    }

    /// Writes the controls' current strengths (call before the token's submit when they change).
    pub fn update(&mut self, queue: &wgpu::Queue, controls: &[SteeringControl]) {
        for (slot, c) in self.controls.iter_mut().zip(controls) {
            slot.1 = c.strength();
            let p = SteerParams {
                n: self.hidden,
                x_off: self.x_off,
                strength: slot.1,
                _p: 0,
            };
            queue.write_buffer(&slot.2, 0, bytemuck::bytes_of(&p));
        }
    }

    /// Whether any control adds at `layer` (strength != 0).
    pub fn active_at(&self, layer: u32) -> bool {
        self.controls.iter().any(|c| c.0 == layer && c.1 != 0.0)
    }

    /// Records the adds for `layer`; controls at strength 0 record nothing.
    pub fn encode_layer(&self, pass: &mut wgpu::ComputePass, layer: u32) {
        for (l, s, _, _, bg) in &self.controls {
            if *l == layer && *s != 0.0 {
                pass.set_pipeline(&self.kernel.pipeline);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(self.hidden.div_ceil(256), 1, 1);
            }
        }
    }
}

/// A strength shared between whoever sets it (the server) and the decode graph, as f32 bits.
#[derive(Debug, Clone, Default)]
pub struct Strength(Arc<AtomicU32>);

impl Strength {
    pub fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Acquire))
    }

    pub fn set(&self, s: f32) {
        self.0.store(s.to_bits(), Ordering::Release);
    }
}

/// The decode-graph dispatch for one control: `x[x_off..] += strength * v` after the control's
/// layer, on sampling steps only (generated positions). The uniform is rewritten every step from
/// `strength`, and at strength 0 the grid is empty, so the dispatch isn't recorded at all and the
/// output is exactly the unsteered model's (FR-016). Returns the layer it belongs after.
pub fn graph_dispatch(
    device: &wgpu::Device,
    kernels: &Kernels,
    vector: &SteeringVector,
    strength: Strength,
    residual: &wgpu::Buffer,
    hidden: u32,
    x_off: u32,
) -> Result<(u32, Dispatch)> {
    if vector.vector.len() != hidden as usize {
        return Err(Error::Usage(format!(
            "steering vector {:?} has {} values, the model's hidden size is {hidden}",
            vector.meta.id,
            vector.vector.len()
        )));
    }
    let kernel = kernels.get(&Variant::new("steer_add", "main"))?;
    let v = buffers::upload_f32(device, "steer vector", &vector.vector);
    let layer = vector.meta.layer;
    let (s1, s2) = (strength.clone(), strength);
    let params = move |_: &Step| {
        pod_bytes(&SteerParams {
            n: hidden,
            x_off,
            strength: s1.get(),
            _p: 0,
        })
    };
    let grid = move |s: &Step| (s.sample && s2.get() != 0.0).then_some([hidden.div_ceil(256), 1, 1]);
    Ok((
        layer,
        Dispatch {
            label: format!("L{layer} steer_add {}", vector.meta.id),
            layer: Some(layer),
            kernel,
            params: Params::Dynamic(Box::new(params)),
            binds: vec![(1, Bind::whole(&v)), (2, Bind::whole(residual))],
            grid: Grid::Dynamic(Box::new(grid)),
        },
    ))
}
