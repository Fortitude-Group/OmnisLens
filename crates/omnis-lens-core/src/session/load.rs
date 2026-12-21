//! `Session::load`: config, memory check, weight upload, state, graphs and plans.

use super::{DEFAULT_CTX, LoadedControl, Session, SessionOptions, SessionState};
use crate::device::Gpu;
use crate::gguf::reader::{GgufFile, GgufHeader};
use crate::kernels::Kernels;
use crate::model::config::{Arch, ModelConfig};
use crate::model::{self, State, state_bytes};
use crate::plan::buffers::{ReadbackRing, wait_bounded};
use crate::plan::decode_plan::{DecodePlan, TraceInputs, TracedPlan, insert_after_layers};
use crate::plan::prefill_plan::PrefillPlan;
use crate::plan::weights::{GpuWeights, gpu_bytes};
use crate::steer::{self, Strength};
use crate::tokenizer::{Tokenizer, TokenizerConfig};
use crate::trace::lens::FullLens;
use crate::trace::ring::TraceRing;
use crate::trace::{LENS_K, RESIDUAL_BUDGET_BYTES, RING_TOKENS, TraceConfig};
use crate::{Error, Result};

const MB: u64 = 1 << 20;

fn strings(h: &GgufHeader, key: &str) -> Vec<String> {
    h.get(key)
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_owned)).collect())
        .unwrap_or_default()
}

/// The byte-level BPE tokenizer described by a GGUF header.
pub fn tokenizer_from_gguf(h: &GgufHeader) -> Result<Tokenizer> {
    Tokenizer::new(TokenizerConfig {
        tokens: strings(h, "tokenizer.ggml.tokens"),
        merges: strings(h, "tokenizer.ggml.merges"),
        token_types: h
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_i64()).map(|x| x as i32).collect())
            .unwrap_or_default(),
        pre: h.get_str("tokenizer.ggml.pre").unwrap_or_default().to_owned(),
        eos_token_id: h.get_u64("tokenizer.ggml.eos_token_id").map(|v| v as u32),
    })
}

/// Tensors the graphs read: the trunk only (multi-token-prediction blocks are skipped).
fn wanted(cfg: &ModelConfig, name: &str) -> bool {
    match name.strip_prefix("blk.") {
        Some(rest) => rest
            .split('.')
            .next()
            .and_then(|n| n.parse::<u32>().ok())
            .is_some_and(|i| i < cfg.n_layers),
        None => true,
    }
}

/// Activation bytes of the decode and prefill graphs (an upper estimate).
fn activation_bytes(cfg: &ModelConfig, rows: u32, max_ctx: u32) -> u64 {
    let (lin_q, lin_v) = cfg
        .linear
        .map(|l| (l.conv_dim(), l.n_v_heads * l.d_v))
        .unwrap_or((0, 0));
    let q = cfg.n_head * cfg.head_dim;
    let per_row = 3 * cfg.hidden + 3 * lin_q + 4 * lin_v + 7 * q + 3 * cfg.ffn;
    let chunks = max_ctx.div_ceil(64) as u64;
    (per_row as u64 * (rows as u64 + 1) + q as u64 * chunks * 2) * 4
}

fn budget_mb(opts: &SessionOptions) -> Option<u64> {
    opts.memory_budget_mb.or_else(|| {
        std::env::var("OIL_GPU_MEMORY_MB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    })
}

impl Session {
    /// Loads a GGUF onto `gpu`. Fails with [`Error::OutOfMemory`] (exit 5) when the model,
    /// its KV cache and its activations don't fit the memory budget or the driver refuses them.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load(gpu: Gpu, path: impl AsRef<std::path::Path>, opts: &SessionOptions) -> Result<Session> {
        Self::load_file(gpu, GgufFile::open(path.as_ref())?, opts)
    }

    /// [`Session::load`] from a GGUF already open or in memory (the browser build reads bytes).
    pub fn load_file(gpu: Gpu, file: GgufFile, opts: &SessionOptions) -> Result<Session> {
        let _state = SessionState::Loading;
        let cfg = ModelConfig::from_gguf(&file.header)?;
        let max_ctx = opts
            .max_ctx
            .unwrap_or(DEFAULT_CTX.min(cfg.context_max))
            .clamp(16, cfg.context_max.max(16))
            .min(65536);
        let rows = opts.prefill_rows.clamp(1, 4096);
        let weights: u64 = file
            .header
            .tensors
            .iter()
            .filter(|t| wanted(&cfg, &t.name))
            .map(gpu_bytes)
            .sum();
        let needed = weights + state_bytes(&cfg, max_ctx) + activation_bytes(&cfg, rows, max_ctx);
        let hint = "Try a smaller model or quant (e.g. qwen3.5:0.8b), or a shorter context.".to_string();
        if let Some(free) = budget_mb(opts) {
            if needed.div_ceil(MB) > free {
                return Err(Error::OutOfMemory {
                    needed_mb: needed.div_ceil(MB),
                    free_mb: free,
                    hint,
                });
            }
        }
        let tokenizer = tokenizer_from_gguf(&file.header)?;
        let chat_template = file.header.get_str("tokenizer.chat_template").map(str::to_owned);
        let size_label = file.header.get_str("general.size_label").map(str::to_owned);
        let mut eos: Vec<u32> = tokenizer.special().eos.clone();
        if let Some(e) = file.header.get_u64("tokenizer.ggml.eos_token_id") {
            eos.push(e as u32);
        }
        eos.sort_unstable();
        eos.dedup();

        let oom = gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        // A refused weight buffer stops the load here with exit 5, not a panic in the upload.
        let w = GpuWeights::load(&gpu.device, &file, |n| wanted(&cfg, n)).map_err(|e| match e {
            Error::OutOfMemory { hint: why, .. } => Error::OutOfMemory {
                needed_mb: needed.div_ceil(MB),
                free_mb: 0,
                hint: format!("{why}. {hint}"),
            },
            e => e,
        })?;
        let st = State::new(&gpu.device, &cfg, max_ctx, rows, opts.capture);
        // The browser can't block on the scope; there a refused allocation reaches the device's
        // uncaptured-error handler instead.
        #[cfg(target_arch = "wasm32")]
        let oom_error: Option<wgpu::Error> = {
            drop(oom);
            None
        };
        #[cfg(not(target_arch = "wasm32"))]
        let oom_error = pollster::block_on(oom.pop());
        if let Some(e) = oom_error {
            return Err(Error::OutOfMemory {
                needed_mb: needed.div_ceil(MB),
                free_mb: 0,
                hint: format!("the driver refused an allocation ({e}). {hint}"),
            });
        }
        let signature = if opts.steering.is_empty() {
            None
        } else {
            Some(crate::steer::model_signature(&file)?)
        };
        drop(file);
        let mut ks = Kernels::new(&gpu);
        if w.q6_repacked {
            ks.add_base_define(crate::plan::repack::DEFINE);
        }
        if let Some(on) = opts.int8_activations {
            ks.tune.xq8 = on;
        }
        let built = model::build(&ks, &gpu, &cfg, &w, &st)?;
        let mut decode_graph = built.decode;
        let mut controls = Vec::new();
        for v in &opts.steering {
            if let Some(sig) = &signature {
                v.check_model(sig)?;
            }
            controls.push(LoadedControl {
                meta: v.meta.clone(),
                strength: Strength::default(),
            });
        }
        insert_after_layers(
            &mut decode_graph,
            steer_adds(&gpu, &ks, &cfg, &st, opts, &controls)?,
        );
        let decode = DecodePlan::new(&gpu.device, &gpu.queue, decode_graph, &st.sampler.out_id)?;
        let (traced, full_lens) = if opts.trace {
            match build_traced(&gpu, &ks, &cfg, &w, &st, opts, &controls, max_ctx) {
                Ok(t) => (Some(t.0), Some(t.1)),
                Err(e) => {
                    tracing::warn!(error = %e, "the glass-box trace is unavailable for this model");
                    (None, None)
                }
            }
        } else {
            (None, None)
        };
        let prefill = match (built.prefill, opts.batched_prefill) {
            (Some(g), true) => Some(PrefillPlan::new(
                &gpu.device,
                &gpu.queue,
                g,
                &st.tokens,
                &st.sampler.out_id,
                rows,
            )?),
            _ => None,
        };
        ks.save_pipeline_cache();
        wait_bounded(&gpu.device)?;
        tracing::info!(
            arch = cfg.arch.gguf_name(),
            layers = cfg.n_layers,
            weights_mb = w.bytes / MB,
            max_ctx,
            decode_dispatches = decode.budget(),
            "model loaded"
        );
        let ring = ReadbackRing::new(&gpu.device, 4, 4);
        let resid_bytes = cfg.n_layers as u64 * cfg.hidden as u64 * 4;
        let trace_ring = TraceRing::new(RING_TOKENS, resid_bytes, RESIDUAL_BUDGET_BYTES);
        Ok(Session {
            gpu,
            cfg,
            tokenizer,
            chat_template,
            size_label,
            eos,
            state: SessionState::Ready,
            _kernels: ks,
            weights: w,
            st,
            decode,
            prefill,
            ring,
            traced,
            trace_config: TraceConfig::default(),
            trace_ring,
            trace_request: 0,
            trace_sink: None,
            full_lens,
            controls,
        })
    }
}

/// The steering dispatches for `controls` (in `opts.steering` order), one set per decode list.
fn steer_adds(
    gpu: &Gpu,
    ks: &Kernels,
    cfg: &ModelConfig,
    st: &State,
    opts: &SessionOptions,
    controls: &[LoadedControl],
) -> Result<Vec<(u32, crate::plan::graph::Dispatch)>> {
    opts.steering
        .iter()
        .zip(controls)
        .map(|(v, c)| steer::graph_dispatch(&gpu.device, ks, v, c.strength.clone(), &st.x, cfg.hidden, 0))
        .collect()
}

/// The traced decode list and the full lens (qwen35 only; the trace taps come from its builder).
#[allow(clippy::too_many_arguments)]
fn build_traced(
    gpu: &Gpu,
    ks: &Kernels,
    cfg: &ModelConfig,
    w: &GpuWeights,
    st: &State,
    opts: &SessionOptions,
    controls: &[LoadedControl],
    max_ctx: u32,
) -> Result<(TracedPlan, FullLens)> {
    if cfg.arch != Arch::Qwen35 {
        return Err(Error::Unsupported(format!(
            "the trace needs a qwen35 model, not {}",
            cfg.arch.gguf_name()
        )));
    }
    let (mut graph, taps) = model::qwen35::decode_with_taps(ks, &gpu.device, cfg, w, st)?;
    insert_after_layers(&mut graph, steer_adds(gpu, ks, cfg, st, opts, controls)?);
    let lm_head = w.get(if cfg.tied {
        "token_embd.weight"
    } else {
        "output.weight"
    })?;
    let output_norm = w.vec("output_norm.weight")?;
    let inputs = TraceInputs {
        cfg,
        max_ctx,
        taps: &taps,
        residual: &st.x,
        logits: &st.logits,
        output_norm,
        lm_head,
    };
    let traced = TracedPlan::new(&gpu.device, &gpu.queue, ks, graph, &inputs, &st.sampler.out_id)?;
    let lens = FullLens::new(
        &gpu.device,
        ks,
        &lm_head.t,
        lm_head.ty,
        output_norm,
        cfg.hidden,
        cfg.rms_eps,
        LENS_K,
    )?;
    Ok((traced, lens))
}
