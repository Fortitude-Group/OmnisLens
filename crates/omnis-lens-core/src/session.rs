//! A loaded model on one GPU and the streaming generate API (T041).
//!
//! ```ignore
//! let mut s = Session::load(gpu, "model.gguf", &SessionOptions::default())?;
//! let req = GenerateRequest::greedy(prompt_ids, 64);
//! let finish = s.generate(&req, &Cancel::new(), &mut |ev| { if let Event::Token { text, .. } = ev { print!("{text}") } })?;
//! ```
//!
//! States: `Loading` (inside [`Session::load`]) → `Ready` → `Generating` (inside
//! [`Session::generate`]) → `Ready`. One generation at a time; the server queues the rest.

mod bench;
mod capture;
mod generate;
mod load;
mod score;
mod trace;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::device::Gpu;
use crate::kernels::Kernels;
use crate::model::State;
use crate::model::config::ModelConfig;
use crate::plan::buffers::ReadbackRing;
use crate::plan::decode_plan::{DecodePlan, TracedPlan};
use crate::plan::prefill_plan::PrefillPlan;
use crate::plan::weights::GpuWeights;
use crate::sampler::SamplingConfig;
use crate::tokenizer::Tokenizer;
use crate::trace::TraceConfig;
use crate::trace::lens::FullLens;
use crate::trace::ring::TraceRing;

pub use bench::BenchTimes;
pub use load::tokenizer_from_gguf;
pub use score::log_prob;
pub use trace::{LoadedControl, TraceSink};

/// How to load a model.
#[derive(Clone, Debug)]
pub struct SessionOptions {
    /// Context length; `None` takes the smaller of the model's and [`DEFAULT_CTX`].
    pub max_ctx: Option<u32>,
    /// Most prompt tokens one prefill submit takes.
    pub prefill_rows: u32,
    /// Use the batched prefill graph where the architecture has one (else token by token).
    pub batched_prefill: bool,
    /// Copy every layer's output after each decode token (layer-by-layer tests, the visualiser).
    pub capture: bool,
    /// GPU memory the model may use, in MB. `None` reads `OIL_GPU_MEMORY_MB`, and without that
    /// the load relies on the driver refusing an allocation.
    pub memory_budget_mb: Option<u64>,
    /// Also build the traced decode list for the glass box (`oil serve`). The plain list is
    /// the same either way; tokens use the traced one only while someone subscribes.
    pub trace: bool,
    /// Steering vectors to wire into the decode graph (checked against the model's fingerprint).
    pub steering: Vec<crate::steer::SteeringVector>,
    /// Decode GEMVs read int8 activations (quantize_x + integer dot products). `None` keeps the
    /// device's default (on for discrete GPUs, `OIL_XQ8` overrides); tests pin it either way.
    pub int8_activations: Option<bool>,
}

/// Context used when the caller doesn't choose one.
pub const DEFAULT_CTX: u32 = 4096;

impl Default for SessionOptions {
    fn default() -> Self {
        SessionOptions {
            max_ctx: None,
            prefill_rows: 512,
            batched_prefill: true,
            capture: false,
            memory_budget_mb: None,
            trace: false,
            steering: Vec::new(),
            int8_activations: None,
        }
    }
}

/// Session lifecycle (data-model.md).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionState {
    Loading,
    Ready,
    Generating,
}

/// Cancels a running generation within one token. Cheap to clone; all clones share the flag.
#[derive(Clone, Debug, Default)]
pub struct Cancel(Arc<AtomicBool>);

impl Cancel {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// One generation request (already templated and tokenised).
#[derive(Clone, Debug)]
pub struct GenerateRequest {
    pub prompt_ids: Vec<u32>,
    pub max_tokens: u32,
    pub sampling: SamplingConfig,
    /// Up to 4 strings; generation ends before the first one appears and it isn't emitted.
    pub stop: Vec<String>,
    /// Overrides `sampling.seed`.
    pub seed: Option<u64>,
}

impl GenerateRequest {
    pub fn greedy(prompt_ids: Vec<u32>, max_tokens: u32) -> Self {
        GenerateRequest {
            prompt_ids,
            max_tokens,
            sampling: SamplingConfig::default(),
            stop: Vec::new(),
            seed: None,
        }
    }
}

/// What `generate` streams.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// One generated token. `text` is the UTF-8 it completes (possibly empty: part of a
    /// character, or held back while it might start a stop string). `reasoning` is true inside
    /// `<think> … </think>`.
    Token { id: u32, text: String, reasoning: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// EOS or a stop string.
    Stop,
    /// `max_tokens` reached.
    Length,
    Cancelled,
    /// The context filled up.
    ContextFull,
}

#[derive(Clone, Debug)]
pub struct Finish {
    pub reason: FinishReason,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    /// Request start to the first generated token.
    pub ttft: Duration,
    /// Generated tokens after the first, per second of decoding.
    pub decode_tok_s: f64,
    /// Dispatches recorded per decode token (the last one).
    pub dispatches_per_token: u32,
}

/// A model loaded on a GPU.
pub struct Session {
    gpu: Gpu,
    pub cfg: ModelConfig,
    pub tokenizer: Tokenizer,
    /// `tokenizer.chat_template` from the file.
    pub chat_template: Option<String>,
    /// `general.size_label` from the file (`0.8B`, `4B`), used for thinking and sampling defaults.
    pub size_label: Option<String>,
    /// Ids that end a generation.
    pub eos: Vec<u32>,
    state: SessionState,
    // Kept alive for the plans' pipelines.
    _kernels: Kernels,
    weights: GpuWeights,
    st: State,
    decode: DecodePlan,
    prefill: Option<PrefillPlan>,
    ring: ReadbackRing,
    traced: Option<TracedPlan>,
    trace_config: TraceConfig,
    trace_ring: TraceRing,
    trace_request: u64,
    trace_sink: Option<TraceSink>,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))] // read by native-only methods
    full_lens: Option<FullLens>,
    controls: Vec<LoadedControl>,
}

impl Session {
    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    pub fn state(&self) -> SessionState {
        self.state
    }

    /// Context length in tokens.
    pub fn max_ctx(&self) -> u32 {
        self.st.max_ctx
    }

    /// Bytes of weights on the GPU.
    pub fn weight_bytes(&self) -> u64 {
        self.weights.bytes
    }

    /// Dispatches a decode token may record (the plan's budget).
    pub fn decode_budget(&self) -> u32 {
        self.decode.budget()
    }

    /// Dispatch labels of the decode plan, in order.
    pub fn decode_labels(&self) -> Vec<String> {
        self.decode.prog.labels().into_iter().map(String::from).collect()
    }

    /// The pieces the browser build's non-blocking decode loop drives (`crate::wasm`).
    #[cfg(all(feature = "wasm", target_arch = "wasm32"))]
    pub(crate) fn decode_parts(&mut self) -> (&Gpu, &DecodePlan, &mut ReadbackRing) {
        (&self.gpu, &self.decode, &mut self.ring)
    }

    /// The per-layer outputs captured by the last decode token (`SessionOptions::capture`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_capture(&self) -> Option<Vec<f32>> {
        let c = self.st.capture.as_ref()?;
        Some(crate::plan::buffers::read_f32_blocking(
            &self.gpu.device,
            &self.gpu.queue,
            c,
        ))
    }

    /// The logits of the last sampling step.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_logits(&self) -> Vec<f32> {
        crate::plan::buffers::read_f32_blocking(&self.gpu.device, &self.gpu.queue, &self.st.logits)
    }
}
