//! CPU f32 reference forward pass (T037): the ground truth every GPU kernel and the GPU graph are
//! compared against, layer by layer.
//!
//! Clarity beats speed here: one token at a time, every tensor dequantised to f32 at load, one
//! plain function per op ([`ops`]). Only the big matrix-vector products are spread over threads.
//! It follows llama.cpp b13435's graphs (`src/models/qwen35.cpp`, `qwen2.cpp`, and
//! `delta-net-base.cpp`), and `tests/reference_parity.rs` checks it against llama.cpp's own
//! greedy output on the real models.
//!
//! ```ignore
//! let file = GgufFile::open(path)?;
//! let model = RefModel::load(&file)?;
//! let mut state = model.new_state();
//! for (pos, &tok) in prompt.iter().enumerate() {
//!     logits = model.forward(&mut state, tok, pos);
//! }
//! ```

pub mod ops;
pub mod qwen2;
pub mod qwen35;
pub mod weights;

#[cfg(test)]
mod tests;

use crate::gguf::reader::GgufFile;
use crate::model::config::{Arch, LayerKind, ModelConfig};
use crate::{Error, Result};
pub use qwen35::GdnState;
use weights::{Mixer, Weights};

/// Names of the per-layer intermediates in a [`LayerTrace`].
pub mod step {
    /// Input of the layer after `attn_norm`.
    pub const ATTN_NORM: &str = "attn_norm";
    /// Qwen3.5 full attention: the raw `attn_q` output, `[q_h | gate_h]` per head.
    pub const Q_FULL: &str = "q_full";
    /// Full attention: q after the per-head norm (qwen35) and RoPE. Linear: q after conv, SiLU
    /// and L2 norm (`n_k_heads * d_k`).
    pub const Q: &str = "q";
    /// As [`Q`], for k.
    pub const K: &str = "k";
    /// Full attention: the value projection. Linear: v after conv and SiLU.
    pub const V: &str = "v";
    /// Qwen3.5 full attention: the output gate before the sigmoid.
    pub const GATE: &str = "gate";
    /// Full attention: softmax attention output, before the gate and `attn_output`.
    pub const ATTN: &str = "attn";
    /// Qwen3.5 full attention: [`ATTN`] times `sigmoid(gate)`.
    pub const ATTN_GATED: &str = "attn_gated";
    /// Linear: `attn_qkv` output before the conv.
    pub const QKV: &str = "qkv";
    /// Linear: `attn_gate` output (the gated norm's gate).
    pub const Z: &str = "z";
    /// Linear: `sigmoid(ssm_beta x)` per value head.
    pub const BETA: &str = "beta";
    /// Linear: log decay `ssm_a * softplus(ssm_alpha x + dt_bias)` per value head.
    pub const DECAY: &str = "decay";
    /// Linear: conv1d + SiLU output over all `conv_dim` channels.
    pub const CONV: &str = "conv";
    /// Linear: delta-rule output, `n_v_heads * d_v`, before the gated norm.
    pub const GDN_OUT: &str = "gdn_out";
    /// Linear: `rmsnorm(gdn_out, ssm_norm) * silu(z)`, the input of `ssm_out`.
    pub const GDN_NORMED: &str = "gdn_normed";
    /// The mixer's output (after `attn_output` / `ssm_out`), before the residual add.
    pub const MIXER_OUT: &str = "mixer_out";
    /// Residual after the mixer.
    pub const ATTN_RESIDUAL: &str = "attn_residual";
    /// [`ATTN_RESIDUAL`] after `post_attention_norm` / `ffn_norm`.
    pub const FFN_NORM: &str = "ffn_norm";
    /// SwiGLU output before the residual add.
    pub const FFN_OUT: &str = "ffn_out";
    /// The layer's output (the residual stream after the FFN).
    pub const OUT: &str = "out";
}

/// The intermediates of one layer for one token, in the order they were computed.
#[derive(Debug, Clone)]
pub struct LayerTrace {
    pub layer: usize,
    pub kind: LayerKind,
    pub steps: Vec<(&'static str, Vec<f32>)>,
}

impl LayerTrace {
    /// The named intermediate (see [`step`]), if this layer kind has it.
    pub fn get(&self, name: &str) -> Option<&[f32]> {
        self.steps
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, v)| v.as_slice())
    }
}

/// Everything one token's forward pass computed.
#[derive(Debug, Clone)]
pub struct Trace {
    pub token: u32,
    pub pos: usize,
    /// The token's embedding row.
    pub embed: Vec<f32>,
    pub layers: Vec<LayerTrace>,
    /// The final residual after `output_norm`.
    pub final_norm: Vec<f32>,
}

/// Records intermediates when tracing; does nothing (and copies nothing) otherwise.
pub struct Rec<'a>(Option<&'a mut LayerTrace>);

impl Rec<'_> {
    pub fn put(&mut self, name: &'static str, v: &[f32]) {
        if let Some(t) = self.0.as_deref_mut() {
            t.steps.push((name, v.to_vec()));
        }
    }
}

/// One layer's cache: keys and values for a full layer, conv and delta-rule state for a linear one.
#[derive(Debug, Clone)]
pub enum LayerState {
    Kv {
        keys: Vec<Vec<f32>>,
        values: Vec<Vec<f32>>,
    },
    Gdn(GdnState),
}

/// Per-sequence state: the position reached and every layer's cache.
#[derive(Debug, Clone)]
pub struct RefState {
    /// Tokens processed so far (the next token's position).
    pub pos: usize,
    pub layers: Vec<LayerState>,
}

impl RefState {
    pub fn new(cfg: &ModelConfig) -> Self {
        let layers = cfg
            .layer_kind
            .iter()
            .map(|k| match k {
                LayerKind::Full => LayerState::Kv {
                    keys: Vec::new(),
                    values: Vec::new(),
                },
                LayerKind::Linear => LayerState::Gdn(GdnState::new(cfg)),
            })
            .collect();
        RefState { pos: 0, layers }
    }
}

/// A model held entirely as f32 on the CPU.
#[derive(Debug)]
pub struct RefModel {
    pub cfg: ModelConfig,
    pub weights: Weights,
}

impl RefModel {
    /// Reads the config and dequantises every tensor the forward pass uses.
    pub fn load(file: &GgufFile) -> Result<Self> {
        let cfg = ModelConfig::from_gguf(&file.header)?;
        Self::from_parts(file, cfg)
    }

    fn from_parts(file: &GgufFile, cfg: ModelConfig) -> Result<Self> {
        if cfg.arch == Arch::Qwen35 && cfg.head_dim != cfg.head_dim_v {
            return Err(Error::Unsupported(format!(
                "qwen35 with key width {} != value width {}",
                cfg.head_dim, cfg.head_dim_v
            )));
        }
        let weights = Weights::load(file, &cfg)?;
        Ok(RefModel { cfg, weights })
    }

    pub fn new_state(&self) -> RefState {
        RefState::new(&self.cfg)
    }

    /// Runs `token` at position `pos` (which must be `state.pos`) and returns the logits.
    pub fn forward(&self, state: &mut RefState, token: u32, pos: usize) -> Vec<f32> {
        self.run(state, token, pos, None)
    }

    /// As [`forward`](Self::forward), also returning every layer's intermediates.
    pub fn forward_traced(&self, state: &mut RefState, token: u32, pos: usize) -> (Vec<f32>, Trace) {
        let mut trace = Trace {
            token,
            pos,
            embed: Vec::new(),
            layers: Vec::new(),
            final_norm: Vec::new(),
        };
        let logits = self.run(state, token, pos, Some(&mut trace));
        (logits, trace)
    }

    /// The hidden state after `output_norm` mapped to logits (LM head, tied or not).
    pub fn lm_head(&self, normed: &[f32]) -> Vec<f32> {
        self.weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.embd)
            .matvec(normed)
    }

    fn run(&self, st: &mut RefState, token: u32, pos: usize, mut trace: Option<&mut Trace>) -> Vec<f32> {
        assert_eq!(
            pos, st.pos,
            "the reference runs tokens in order: expected position {}",
            st.pos
        );
        assert!(
            (token as usize) < self.weights.embd.rows,
            "token {token} is outside the vocab"
        );
        let cfg = &self.cfg;
        let mut x = self.weights.embd.row(token as usize).to_vec();
        if let Some(t) = trace.as_deref_mut() {
            t.embed = x.clone();
        }
        for (i, (w, ls)) in self.weights.layers.iter().zip(st.layers.iter_mut()).enumerate() {
            let mut lt = trace.as_ref().map(|_| LayerTrace {
                layer: i,
                kind: cfg.layer_kind[i],
                steps: Vec::new(),
            });
            let mut rec = Rec(lt.as_mut());
            let h = ops::rmsnorm(&x, &w.attn_norm, cfg.rms_eps);
            rec.put(step::ATTN_NORM, &h);
            let mixed = match (&w.mixer, ls, cfg.arch) {
                (Mixer::Attn(a), LayerState::Kv { keys, values }, Arch::Qwen2) => {
                    qwen2::attn(cfg, a, &h, pos, keys, values, &mut rec)
                }
                (Mixer::Attn(a), LayerState::Kv { keys, values }, Arch::Qwen35) => {
                    qwen35::full_attn(cfg, a, &h, pos, keys, values, &mut rec)
                }
                (Mixer::Gdn(g), LayerState::Gdn(s), _) => qwen35::gdn(cfg, g, &h, s, &mut rec),
                _ => unreachable!("layer {i}: weights and state disagree on the layer kind"),
            };
            rec.put(step::MIXER_OUT, &mixed);
            ops::add_into(&mut x, &mixed);
            rec.put(step::ATTN_RESIDUAL, &x);
            let h = ops::rmsnorm(&x, &w.ffn_norm, cfg.rms_eps);
            rec.put(step::FFN_NORM, &h);
            let f = ops::swiglu(&h, &w.ffn_gate, &w.ffn_up, &w.ffn_down);
            rec.put(step::FFN_OUT, &f);
            ops::add_into(&mut x, &f);
            rec.put(step::OUT, &x);
            if let (Some(t), Some(lt)) = (trace.as_deref_mut(), lt) {
                t.layers.push(lt);
            }
        }
        st.pos += 1;
        let normed = ops::rmsnorm(&x, &self.weights.output_norm, cfg.rms_eps);
        if let Some(t) = trace {
            t.final_norm = normed.clone();
        }
        self.lm_head(&normed)
    }
}
