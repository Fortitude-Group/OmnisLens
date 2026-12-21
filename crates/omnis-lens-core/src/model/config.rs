//! ModelConfig from GGUF metadata (T019).
//!
//! Everything comes from the file, never from a table of known models: sizes from
//! `<arch>.*` keys, the layer pattern from `<arch>.attention.recurrent_layers` (a bool per layer,
//! true = linear attention) or else `<arch>.full_attention_interval` (layer i is full attention
//! when `(i + 1) % interval == 0`, as llama.cpp does), vocab from the `token_embd` shape and tied
//! output from the absence of `output.weight`. The config is then checked against the tensors
//! the graph will need, so a mismatched file fails here, naming the tensor.

use crate::gguf::quant::GgmlType;
use crate::gguf::reader::{GgufHeader, TensorInfo};
use crate::{Error, Result};

/// Architectures this engine runs.
pub const SUPPORTED_ARCHS: [&str; 2] = ["qwen35", "qwen2"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    /// Qwen3.5 hybrid: Gated DeltaNet linear attention plus every-4th-layer full attention.
    Qwen35,
    /// Qwen2 / Qwen2.5 dense transformer.
    Qwen2,
}

impl Arch {
    pub fn gguf_name(self) -> &'static str {
        match self {
            Arch::Qwen35 => "qwen35",
            Arch::Qwen2 => "qwen2",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated DeltaNet linear attention (recurrent state, no KV cache).
    Linear,
    /// Softmax attention with a KV cache.
    Full,
}

/// How the converter laid out the linear-attention input projections (research D3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorNaming {
    /// `attn_qkv` + `attn_gate`, `ssm_beta` + `ssm_alpha` (also used for models with no linear
    /// layers, such as qwen2).
    Split,
    /// `attn_qkv_gate` and `ssm_beta_alpha_cat`.
    Merged,
}

/// Gated DeltaNet sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearAttnConfig {
    /// `ssm.group_count`.
    pub n_k_heads: u32,
    /// `ssm.time_step_rank`. Value head h uses key head `h % n_k_heads` (GGUF tiles them).
    pub n_v_heads: u32,
    /// `ssm.state_size`.
    pub d_k: u32,
    /// `ssm.inner_size / n_v_heads`.
    pub d_v: u32,
    /// `ssm.conv_kernel`.
    pub conv_k: u32,
}

impl LinearAttnConfig {
    /// Channels through the causal conv1d: q, k and v together.
    pub fn conv_dim(&self) -> u32 {
        2 * self.n_k_heads * self.d_k + self.n_v_heads * self.d_v
    }

    /// The key head that value head `v_head` reads (tiled layout).
    pub fn k_head_for(&self, v_head: u32) -> u32 {
        v_head % self.n_k_heads
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub arch: Arch,
    pub n_layers: u32,
    pub hidden: u32,
    pub ffn: u32,
    /// Full-attention query heads.
    pub n_head: u32,
    pub n_head_kv: u32,
    /// Per-head key/query width (`attention.key_length`, else hidden / n_head).
    pub head_dim: u32,
    /// Per-head value width (`attention.value_length`, else head_dim).
    pub head_dim_v: u32,
    pub rope_theta: f32,
    /// Rotated dims per head (`rope.dimension_count`, else head_dim).
    pub n_rot: u32,
    /// `rope.dimension_sections` (MRoPE), when present.
    pub rope_sections: Option<Vec<i64>>,
    pub rms_eps: f32,
    pub layer_kind: Vec<LayerKind>,
    pub full_attn_interval: Option<u32>,
    /// Present for architectures with linear-attention layers.
    pub linear: Option<LinearAttnConfig>,
    pub vocab: u32,
    /// True when `output.weight` is absent and the LM head reuses `token_embd`.
    pub tied: bool,
    pub context_max: u32,
    pub tensor_naming: TensorNaming,
    /// `general.file_type` (llama_ftype number), when present.
    pub file_type: Option<u32>,
}

/// Most transformer blocks a model may declare.
pub const MAX_BLOCKS: u32 = 1024;
/// Most heads, and the widest head, a model may declare. Real models sit far below both, and
/// together they keep every u32 product of a head count and a head width (and `conv_dim`) from
/// wrapping, which would let zero-sized tensors pass the shape checks.
pub const MAX_HEADS: u32 = 1024;
pub const MAX_HEAD_DIM: u32 = 4096;

impl ModelConfig {
    /// Builds and checks the config. Unsupported architectures and tensor types give
    /// [`Error::Unsupported`] naming them; missing keys, bad shapes and missing tensors give
    /// [`Error::BadFile`].
    pub fn from_gguf(h: &GgufHeader) -> Result<Self> {
        let arch_name = h
            .architecture()
            .ok_or_else(|| bad(h, "general.architecture is missing".into()))?;
        let arch = match arch_name {
            "qwen35" => Arch::Qwen35,
            "qwen2" => Arch::Qwen2,
            other => {
                return Err(Error::Unsupported(format!(
                    "architecture {other}; supported: {}",
                    SUPPORTED_ARCHS.join(", ")
                )));
            }
        };
        check_tensor_types(h)?;
        let k = Keys { h, arch: arch_name };

        // Multi-token-prediction blocks (`nextn_predict_layers`) sit after the trunk; skip them.
        let blocks = k.u32("block_count")?;
        // Checked before anything is sized by it: the largest real models have under 200.
        if blocks > MAX_BLOCKS {
            return Err(bad(
                h,
                format!("{arch_name}.block_count {blocks} is more than the {MAX_BLOCKS} this reader accepts"),
            ));
        }
        let n_layers = blocks
            .checked_sub(k.opt_u32("nextn_predict_layers")?.unwrap_or(0))
            .filter(|&n| n > 0)
            .ok_or_else(|| bad(h, format!("{}.block_count {blocks} leaves no layers", arch_name)))?;
        let hidden = k.u32("embedding_length")?;
        let n_head = k.u32("attention.head_count")?;
        let n_head_kv = k.opt_u32("attention.head_count_kv")?.unwrap_or(n_head);
        if n_head == 0 || n_head_kv == 0 || !n_head.is_multiple_of(n_head_kv) {
            return Err(bad(
                h,
                format!("{n_head} attention heads do not group over {n_head_kv} KV heads"),
            ));
        }
        let head_dim = match k.opt_u32("attention.key_length")? {
            Some(d) => d,
            None => hidden / n_head,
        };
        let embd = need_tensor(h, "token_embd.weight")?;
        if embd.shape.len() != 2 || embd.shape[0] != hidden as u64 {
            return Err(bad(
                h,
                format!(
                    "token_embd.weight shape {:?} does not match hidden {hidden}",
                    embd.shape
                ),
            ));
        }
        let vocab = to_u32(h, "token_embd vocab", embd.shape[1])?;
        let tied = h.tensor("output.weight").is_none();

        let (layer_kind, full_attn_interval) = match arch {
            Arch::Qwen35 => layer_pattern(&k, n_layers)?,
            Arch::Qwen2 => (vec![LayerKind::Full; n_layers as usize], None),
        };
        let linear = match arch {
            Arch::Qwen35 => Some(linear_config(&k)?),
            Arch::Qwen2 => None,
        };

        let cfg = ModelConfig {
            arch,
            n_layers,
            hidden,
            ffn: k.u32("feed_forward_length")?,
            n_head,
            n_head_kv,
            head_dim,
            head_dim_v: k.opt_u32("attention.value_length")?.unwrap_or(head_dim),
            rope_theta: k.opt_f64("rope.freq_base")?.unwrap_or(10_000.0) as f32,
            n_rot: k.opt_u32("rope.dimension_count")?.unwrap_or(head_dim),
            rope_sections: k.int_array("rope.dimension_sections")?,
            rms_eps: k.f64("attention.layer_norm_rms_epsilon")? as f32,
            layer_kind,
            full_attn_interval,
            linear,
            vocab,
            tied,
            context_max: k.u32("context_length")?,
            tensor_naming: detect_naming(h, n_layers),
            file_type: h.get_u64("general.file_type").map(|v| v as u32),
        };
        cfg.check_dims(h)?;
        cfg.check_tensors(h)?;
        Ok(cfg)
    }

    /// Indices of the full-attention layers (the ones with a KV cache).
    pub fn full_layers(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.n_layers).filter(|&i| self.layer_kind[i as usize] == LayerKind::Full)
    }

    /// Refuses head counts and widths past [`MAX_HEADS`] and [`MAX_HEAD_DIM`] before anything
    /// multiplies them.
    fn check_dims(&self, h: &GgufHeader) -> Result<()> {
        let l = self.linear.as_ref();
        let heads = [("head_count", self.n_head), ("head_count_kv", self.n_head_kv)]
            .into_iter()
            .chain(l.map(|l| ("ssm.group_count", l.n_k_heads)))
            .chain(l.map(|l| ("ssm.time_step_rank", l.n_v_heads)));
        let dims = [("key_length", self.head_dim), ("value_length", self.head_dim_v)]
            .into_iter()
            .chain(l.map(|l| ("ssm.state_size", l.d_k)))
            .chain(l.map(|l| ("ssm inner size per head", l.d_v)))
            .chain(l.map(|l| ("ssm.conv_kernel", l.conv_k)));
        let over = heads
            .map(|(n, v)| (n, v, MAX_HEADS))
            .chain(dims.map(|(n, v)| (n, v, MAX_HEAD_DIM)))
            .find(|&(_, v, max)| v > max);
        match over {
            Some((name, v, max)) => Err(bad(
                h,
                format!("{name} {v} is more than the {max} this reader accepts"),
            )),
            None => Ok(()),
        }
    }

    /// Checks the tensors each layer kind needs exist with the expected shapes.
    fn check_tensors(&self, h: &GgufHeader) -> Result<()> {
        let hd = self.hidden as u64;
        expect_shape(h, "output_norm.weight", &[hd])?;
        if !self.tied {
            expect_shape(h, "output.weight", &[hd, self.vocab as u64])?;
        }
        for (i, kind) in self.layer_kind.iter().enumerate() {
            let t = |s: &str| format!("blk.{i}.{s}");
            expect_shape(h, &t("attn_norm.weight"), &[hd])?;
            expect_shape(h, &t("ffn_gate.weight"), &[hd, self.ffn as u64])?;
            expect_shape(h, &t("ffn_up.weight"), &[hd, self.ffn as u64])?;
            expect_shape(h, &t("ffn_down.weight"), &[self.ffn as u64, hd])?;
            let (q, kv) = (
                (self.n_head * self.head_dim) as u64,
                (self.n_head_kv * self.head_dim) as u64,
            );
            match (self.arch, kind) {
                (Arch::Qwen2, _) => {
                    expect_shape(h, &t("ffn_norm.weight"), &[hd])?;
                    expect_shape(h, &t("attn_q.weight"), &[hd, q])?;
                    expect_shape(h, &t("attn_k.weight"), &[hd, kv])?;
                    expect_shape(
                        h,
                        &t("attn_v.weight"),
                        &[hd, (self.n_head_kv * self.head_dim_v) as u64],
                    )?;
                    expect_shape(h, &t("attn_output.weight"), &[q, hd])?;
                }
                (Arch::Qwen35, LayerKind::Full) => {
                    expect_shape(h, &t("post_attention_norm.weight"), &[hd])?;
                    // attn_q holds [q | gate] per head.
                    expect_shape(h, &t("attn_q.weight"), &[hd, 2 * q])?;
                    expect_shape(h, &t("attn_k.weight"), &[hd, kv])?;
                    expect_shape(
                        h,
                        &t("attn_v.weight"),
                        &[hd, (self.n_head_kv * self.head_dim_v) as u64],
                    )?;
                    expect_shape(h, &t("attn_output.weight"), &[q, hd])?;
                    expect_shape(h, &t("attn_q_norm.weight"), &[self.head_dim as u64])?;
                    expect_shape(h, &t("attn_k_norm.weight"), &[self.head_dim as u64])?;
                }
                (Arch::Qwen35, LayerKind::Linear) => {
                    let l = self.linear.expect("qwen35 has a linear config");
                    let (nv, vd) = (l.n_v_heads as u64, (l.n_v_heads * l.d_v) as u64);
                    let conv = l.conv_dim() as u64;
                    expect_shape(h, &t("post_attention_norm.weight"), &[hd])?;
                    match self.tensor_naming {
                        TensorNaming::Split => {
                            expect_shape(h, &t("attn_qkv.weight"), &[hd, conv])?;
                            expect_shape(h, &t("attn_gate.weight"), &[hd, vd])?;
                            expect_shape(h, &t("ssm_beta.weight"), &[hd, nv])?;
                            expect_shape(h, &t("ssm_alpha.weight"), &[hd, nv])?;
                        }
                        TensorNaming::Merged => {
                            expect_shape(h, &t("attn_qkv_gate.weight"), &[hd, conv + vd])?;
                            expect_shape(h, &t("ssm_beta_alpha_cat.weight"), &[hd, 2 * nv])?;
                        }
                    }
                    expect_shape(h, &t("ssm_conv1d.weight"), &[l.conv_k as u64, conv])?;
                    expect_shape(h, &t("ssm_dt.bias"), &[nv])?;
                    expect_shape(h, &t("ssm_a"), &[nv])?;
                    expect_shape(h, &t("ssm_norm.weight"), &[l.d_v as u64])?;
                    expect_shape(h, &t("ssm_out.weight"), &[vd, hd])?;
                }
            }
        }
        Ok(())
    }
}

/// `<arch>.<key>` lookups with errors that name the key.
struct Keys<'a> {
    h: &'a GgufHeader,
    arch: &'a str,
}

impl Keys<'_> {
    fn name(&self, key: &str) -> String {
        format!("{}.{key}", self.arch)
    }

    fn opt_u32(&self, key: &str) -> Result<Option<u32>> {
        let name = self.name(key);
        match self.h.get(&name) {
            None => Ok(None),
            Some(v) => match v.as_u64().and_then(|v| u32::try_from(v).ok()) {
                Some(v) => Ok(Some(v)),
                None => Err(bad(
                    self.h,
                    format!("{name} is {v:?}, expected an unsigned integer"),
                )),
            },
        }
    }

    fn u32(&self, key: &str) -> Result<u32> {
        self.opt_u32(key)?
            .ok_or_else(|| bad(self.h, format!("{} is missing", self.name(key))))
    }

    fn opt_f64(&self, key: &str) -> Result<Option<f64>> {
        let name = self.name(key);
        match self.h.get(&name) {
            None => Ok(None),
            Some(v) => v
                .as_f64()
                .map(Some)
                .ok_or_else(|| bad(self.h, format!("{name} is {v:?}, expected a number"))),
        }
    }

    fn f64(&self, key: &str) -> Result<f64> {
        self.opt_f64(key)?
            .ok_or_else(|| bad(self.h, format!("{} is missing", self.name(key))))
    }

    fn int_array(&self, key: &str) -> Result<Option<Vec<i64>>> {
        let name = self.name(key);
        let Some(v) = self.h.get(&name) else {
            return Ok(None);
        };
        let arr = v
            .as_array()
            .ok_or_else(|| bad(self.h, format!("{name} is not an array")))?;
        arr.iter()
            .map(|x| {
                x.as_i64()
                    .ok_or_else(|| bad(self.h, format!("{name} holds {x:?}, expected integers")))
            })
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }
}

/// Linear/full layer pattern: the per-layer bool array if present, else the interval.
fn layer_pattern(k: &Keys, n_layers: u32) -> Result<(Vec<LayerKind>, Option<u32>)> {
    let interval = k.opt_u32("full_attention_interval")?;
    if interval == Some(0) {
        return Err(bad(k.h, format!("{} is 0", k.name("full_attention_interval"))));
    }
    let name = k.name("attention.recurrent_layers");
    let kinds = match k.h.get(&name) {
        Some(v) => {
            let arr = v
                .as_array()
                .ok_or_else(|| bad(k.h, format!("{name} is not an array")))?;
            if arr.len() < n_layers as usize {
                return Err(bad(
                    k.h,
                    format!("{name} has {} entries for {n_layers} layers", arr.len()),
                ));
            }
            arr[..n_layers as usize]
                .iter()
                .map(|x| match x.as_bool().or_else(|| x.as_u64().map(|v| v != 0)) {
                    Some(true) => Ok(LayerKind::Linear),
                    Some(false) => Ok(LayerKind::Full),
                    None => Err(bad(k.h, format!("{name} holds {x:?}, expected bools"))),
                })
                .collect::<Result<Vec<_>>>()?
        }
        None => {
            let every = interval.unwrap_or(4);
            (0..n_layers)
                .map(|i| {
                    if (i + 1).is_multiple_of(every) {
                        LayerKind::Full
                    } else {
                        LayerKind::Linear
                    }
                })
                .collect()
        }
    };
    Ok((kinds, interval))
}

fn linear_config(k: &Keys) -> Result<LinearAttnConfig> {
    let n_k_heads = k.u32("ssm.group_count")?;
    let n_v_heads = k.u32("ssm.time_step_rank")?;
    if n_k_heads == 0 || n_v_heads == 0 || !n_v_heads.is_multiple_of(n_k_heads) {
        return Err(bad(
            k.h,
            format!(
                "linear attention needs n_v_heads % n_k_heads == 0, got {n_v_heads} value heads over {n_k_heads} key heads"
            ),
        ));
    }
    let inner = k.u32("ssm.inner_size")?;
    if !inner.is_multiple_of(n_v_heads) {
        return Err(bad(
            k.h,
            format!("ssm.inner_size {inner} does not split over {n_v_heads} value heads"),
        ));
    }
    Ok(LinearAttnConfig {
        n_k_heads,
        n_v_heads,
        d_k: k.u32("ssm.state_size")?,
        d_v: inner / n_v_heads,
        conv_k: k.u32("ssm.conv_kernel")?,
    })
}

/// Merged when any layer carries the merged projections, else Split.
fn detect_naming(h: &GgufHeader, n_layers: u32) -> TensorNaming {
    let merged = (0..n_layers).any(|i| {
        h.tensor(&format!("blk.{i}.attn_qkv_gate.weight")).is_some()
            || h.tensor(&format!("blk.{i}.ssm_beta_alpha_cat.weight")).is_some()
    });
    if merged {
        TensorNaming::Merged
    } else {
        TensorNaming::Split
    }
}

/// Rejects the file if any tensor has a type the engine has no kernel for.
fn check_tensor_types(h: &GgufHeader) -> Result<()> {
    match h.tensors.iter().find(|t| !t.ggml_type.is_supported()) {
        None => Ok(()),
        Some(t) => Err(Error::Unsupported(format!(
            "tensor {} has quant type {}; supported: {}",
            t.name,
            t.ggml_type.name(),
            crate::gguf::quant::SUPPORTED.map(GgmlType::name).join(", ")
        ))),
    }
}

fn need_tensor<'a>(h: &'a GgufHeader, name: &str) -> Result<&'a TensorInfo> {
    h.tensor(name)
        .ok_or_else(|| bad(h, format!("tensor {name} is missing")))
}

fn expect_shape(h: &GgufHeader, name: &str, shape: &[u64]) -> Result<()> {
    let t = need_tensor(h, name)?;
    if t.shape != shape {
        return Err(bad(
            h,
            format!("tensor {name} has shape {:?}, expected {shape:?}", t.shape),
        ));
    }
    Ok(())
}

fn to_u32(h: &GgufHeader, what: &str, v: u64) -> Result<u32> {
    u32::try_from(v).map_err(|_| bad(h, format!("{what} {v} is too large")))
}

fn bad(h: &GgufHeader, problem: String) -> Error {
    Error::BadFile {
        path: h.path.clone(),
        problem,
    }
}
