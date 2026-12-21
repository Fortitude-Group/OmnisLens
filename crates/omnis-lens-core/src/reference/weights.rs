//! Every tensor of the model, dequantised to f32 once at load.

use super::ops::Mat;
use crate::gguf::quant::dequantize;
use crate::gguf::reader::GgufFile;
use crate::model::config::{Arch, LayerKind, ModelConfig, TensorNaming};
use crate::{Error, Result};

/// Softmax-attention weights. Qwen3.5's `q` holds `[q | gate]` per head (`2 * head_dim` rows per
/// head); qwen2's is plain and carries biases.
#[derive(Debug)]
pub struct AttnWeights {
    pub q: Mat,
    pub k: Mat,
    pub v: Mat,
    pub o: Mat,
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    /// Per-head RMSNorm weights (Qwen3.5 only).
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
}

/// Gated DeltaNet weights (merged GGUF projections are split back into their parts at load).
#[derive(Debug)]
pub struct GdnWeights {
    /// `attn_qkv`: `conv_dim` rows, `[q (nk*dk) | k (nk*dk) | v (nv*dv)]`.
    pub qkv: Mat,
    /// `attn_gate`: `nv*dv` rows, the output gate `z`.
    pub z: Mat,
    pub beta: Mat,
    pub alpha: Mat,
    /// `ssm_conv1d` as stored, `[ne0 = conv_k, ne1 = conv_dim]`.
    pub conv: Vec<f32>,
    pub dt_bias: Vec<f32>,
    /// `ssm_a` = `-exp(A_log)` (the converter stores it negated and exponentiated).
    pub a: Vec<f32>,
    /// `ssm_norm`, `d_v` wide, shared by all value heads. Stored without the +1 because HF's
    /// gated norm multiplies by the raw weight.
    pub norm: Vec<f32>,
    pub out: Mat,
}

#[derive(Debug)]
pub enum Mixer {
    Attn(AttnWeights),
    Gdn(GdnWeights),
}

#[derive(Debug)]
pub struct LayerWeights {
    pub attn_norm: Vec<f32>,
    /// `post_attention_norm` (qwen35) or `ffn_norm` (qwen2): the norm before the FFN.
    pub ffn_norm: Vec<f32>,
    pub mixer: Mixer,
    pub ffn_gate: Mat,
    pub ffn_up: Mat,
    pub ffn_down: Mat,
}

#[derive(Debug)]
pub struct Weights {
    /// `token_embd`, one row per token.
    pub embd: Mat,
    /// `output`, or `None` when the LM head is tied to `embd`.
    pub output: Option<Mat>,
    pub output_norm: Vec<f32>,
    pub layers: Vec<LayerWeights>,
}

struct Loader<'a> {
    f: &'a GgufFile,
}

impl Loader<'_> {
    fn has(&self, name: &str) -> bool {
        self.f.header.tensor(name).is_some()
    }

    fn vec(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.f.header.tensor(name).ok_or_else(|| Error::BadFile {
            path: self.f.header.path.clone(),
            problem: format!("tensor {name} is missing"),
        })?;
        let data = dequantize(info.ggml_type, self.f.tensor_data(name)?)?;
        if data.len() as u64 != info.n_elements() {
            return Err(Error::BadFile {
                path: self.f.header.path.clone(),
                problem: format!(
                    "tensor {name} dequantised to {} values, expected {}",
                    data.len(),
                    info.n_elements()
                ),
            });
        }
        Ok(data)
    }

    fn opt_vec(&self, name: &str) -> Result<Option<Vec<f32>>> {
        if self.has(name) {
            self.vec(name).map(Some)
        } else {
            Ok(None)
        }
    }

    /// A 2-D weight `[ne0 = in, ne1 = out]` as a row-per-output matrix.
    fn mat(&self, name: &str) -> Result<Mat> {
        let shape = self
            .f
            .header
            .tensor(name)
            .map(|t| t.shape.clone())
            .unwrap_or_default();
        if shape.len() != 2 {
            return Err(Error::BadFile {
                path: self.f.header.path.clone(),
                problem: format!("tensor {name} has shape {shape:?}, expected 2-D"),
            });
        }
        let data = self.vec(name)?;
        Ok(Mat::new(shape[1] as usize, shape[0] as usize, data))
    }
}

impl Weights {
    pub fn load(f: &GgufFile, cfg: &ModelConfig) -> Result<Self> {
        let l = Loader { f };
        let embd = l.mat("token_embd.weight")?;
        let output = if cfg.tied {
            None
        } else {
            Some(l.mat("output.weight")?)
        };
        let output_norm = l.vec("output_norm.weight")?;
        let layers = (0..cfg.n_layers as usize)
            .map(|i| load_layer(&l, cfg, i))
            .collect::<Result<Vec<_>>>()?;
        Ok(Weights {
            embd,
            output,
            output_norm,
            layers,
        })
    }
}

fn load_layer(l: &Loader, cfg: &ModelConfig, i: usize) -> Result<LayerWeights> {
    let t = |s: &str| format!("blk.{i}.{s}");
    let ffn_norm = match cfg.arch {
        Arch::Qwen2 => l.vec(&t("ffn_norm.weight"))?,
        Arch::Qwen35 => l.vec(&t("post_attention_norm.weight"))?,
    };
    let mixer = match cfg.layer_kind[i] {
        LayerKind::Full => Mixer::Attn(AttnWeights {
            q: l.mat(&t("attn_q.weight"))?,
            k: l.mat(&t("attn_k.weight"))?,
            v: l.mat(&t("attn_v.weight"))?,
            o: l.mat(&t("attn_output.weight"))?,
            q_bias: l.opt_vec(&t("attn_q.bias"))?,
            k_bias: l.opt_vec(&t("attn_k.bias"))?,
            v_bias: l.opt_vec(&t("attn_v.bias"))?,
            q_norm: l.opt_vec(&t("attn_q_norm.weight"))?,
            k_norm: l.opt_vec(&t("attn_k_norm.weight"))?,
        }),
        LayerKind::Linear => {
            let lin = cfg.linear.expect("linear layers come with a linear config");
            let nv = lin.n_v_heads as usize;
            let conv_dim = lin.conv_dim() as usize;
            let (qkv, z) = match cfg.tensor_naming {
                TensorNaming::Split => (l.mat(&t("attn_qkv.weight"))?, l.mat(&t("attn_gate.weight"))?),
                TensorNaming::Merged => {
                    let m = l.mat(&t("attn_qkv_gate.weight"))?;
                    (
                        m.slice_rows(0, conv_dim),
                        m.slice_rows(conv_dim, m.rows - conv_dim),
                    )
                }
            };
            let (beta, alpha) = match cfg.tensor_naming {
                TensorNaming::Split => (l.mat(&t("ssm_beta.weight"))?, l.mat(&t("ssm_alpha.weight"))?),
                TensorNaming::Merged => {
                    // llama.cpp views beta at offset 0 and alpha at offset n_v_heads.
                    let m = l.mat(&t("ssm_beta_alpha_cat.weight"))?;
                    (m.slice_rows(0, nv), m.slice_rows(nv, nv))
                }
            };
            Mixer::Gdn(GdnWeights {
                qkv,
                z,
                beta,
                alpha,
                conv: l.vec(&t("ssm_conv1d.weight"))?,
                dt_bias: l.vec(&t("ssm_dt.bias"))?,
                a: l.vec(&t("ssm_a"))?,
                norm: l.vec(&t("ssm_norm.weight"))?,
                out: l.mat(&t("ssm_out.weight"))?,
            })
        }
    };
    Ok(LayerWeights {
        attn_norm: l.vec(&t("attn_norm.weight"))?,
        ffn_norm,
        mixer,
        ffn_gate: l.mat(&t("ffn_gate.weight"))?,
        ffn_up: l.mat(&t("ffn_up.weight"))?,
        ffn_down: l.mat(&t("ffn_down.weight"))?,
    })
}
