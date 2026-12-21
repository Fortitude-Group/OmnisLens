//! What the internals websocket needs from the engine side.
//!
//! The engine's trace capture is built in another lane. The adapter that connects it lives in
//! `oil serve`; this crate only sees the [`InternalsSource`] trait: a broadcast channel of
//! events going out, and a handful of commands coming in.

use std::sync::Arc;

use futures::future::BoxFuture;
use serde_json::{Map, Value};
use tokio::sync::broadcast;

use super::frame::TokenTrace;
use super::wire::{
    ContextToken, ControlState, FinishReason, HeadSel, Hello, RequestSource, ServerMsg, TopToken,
};
use crate::queue::CancelToken;

/// A request has started generating.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestStart {
    pub request_id: String,
    pub source: RequestSource,
    pub context_tokens: Vec<ContextToken>,
    pub prompt_len: u32,
}

/// The prompt-by-prompt attention matrix for one layer, as f16 bits, row-major `[query][key]`.
#[derive(Debug, Clone, PartialEq)]
pub struct PrefillMatrix {
    pub request_id: String,
    pub layer: u32,
    pub head: HeadSel,
    pub prompt_len: u32,
    pub f16: Vec<u16>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RequestEnd {
    pub request_id: String,
    pub finish_reason: FinishReason,
    pub tokens: u32,
    pub ttft_ms: f64,
    pub tok_per_s: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TraceEvent {
    RequestStart(RequestStart),
    Prefill(PrefillMatrix),
    Token(TokenTrace),
    RequestEnd(RequestEnd),
}

/// Events are shared between every client, so they travel as `Arc`s.
pub type SharedEvent = Arc<TraceEvent>;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SourceError {
    /// The token's trace has left the ring (FR-019).
    #[error("trace evicted")]
    TraceEvicted,
    #[error("unknown request {0}")]
    UnknownRequest(String),
    #[error("unknown steering control {0}")]
    UnknownControl(String),
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    Failed(String),
    /// The generation queue is full (the API answers 503 for the same thing).
    #[error("{0}")]
    Busy(String),
}

impl SourceError {
    /// The `code` of the `error` message this becomes.
    pub fn code(&self) -> &'static str {
        match self {
            SourceError::TraceEvicted => "trace_evicted",
            SourceError::UnknownRequest(_) => "unknown_request",
            SourceError::UnknownControl(_) => "unknown_control",
            SourceError::Invalid(_) => "invalid_request",
            SourceError::Failed(_) => "failed",
            SourceError::Busy(_) => "server_busy",
        }
    }
}

/// The full-vocabulary top-k at one layer for one stored token (`lens_request`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LensQuery<'a> {
    pub request_id: &'a str,
    pub index: u32,
    pub layer: u32,
}

/// Token ids of a finished request, for the ablation analysis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AblationInputs {
    /// The prompt (context) token ids, in order.
    pub context_ids: Vec<u32>,
    /// The generated answer's token ids.
    pub answer_ids: Vec<u32>,
    pub eos_id: u32,
    /// The request's token limit. An answer shorter than this ended naturally, so the stop
    /// token is scored as part of it.
    pub max_new_tokens: u32,
}

/// The engine side of the glass box.
pub trait InternalsSource: Send + Sync + 'static {
    /// The `hello` message for a new client, current steering strengths included.
    fn hello(&self) -> Hello;

    /// A new receiver of trace events. A client that falls behind gets `Lagged`, and the
    /// server turns that into `frames_dropped`. Sending never blocks generation.
    fn events(&self) -> broadcast::Receiver<SharedEvent>;

    /// Tracing is wanted (`active`) or not. Called when the first client subscribes, when the
    /// union of wanted layers changes, and when the last subscriber leaves. With `active ==
    /// false` the engine must run exactly as it does without the glass box (FR-018).
    fn tracing_changed(&self, active: bool, attention_layers: &[u32], full_rows: bool);

    /// Apply a steering strength (already clamped to the control's range). Applies from the
    /// next token. Returns the strengths of all controls afterwards.
    fn steer(&self, id: &str, strength: f32) -> Result<Vec<ControlState>, SourceError>;

    /// Run a request from the visualiser. `body` is a chat-completions body. The request must
    /// wait in the same queue as API requests, and a full queue is [`SourceError::Busy`]. The
    /// future resolves when the request has finished; once `cancel` is cancelled (the client's
    /// connection closed) the request is cancelled and the future resolves soon after. The
    /// reply reaches clients through the trace events, not through this future.
    fn chat(&self, body: Map<String, Value>, cancel: CancelToken) -> BoxFuture<'_, Result<(), SourceError>>;

    /// Full-vocabulary top-k for a stored token. [`SourceError::TraceEvicted`] if it is gone.
    fn lens<'a>(&'a self, q: LensQuery<'a>) -> BoxFuture<'a, Result<Vec<TopToken>, SourceError>>;

    /// What `ablate` needs to know about a request, or `None` if it is unknown.
    fn ablation_inputs(&self, request_id: &str) -> Option<AblationInputs>;

    /// Teacher-forced total log-probability of `answer_ids` given `context_ids`. Returns 0 if
    /// either is empty (same as the TypeScript engine's `scoreAnswer`).
    fn score_answer(
        &self,
        context_ids: Vec<u32>,
        answer_ids: Vec<u32>,
    ) -> BoxFuture<'_, Result<f64, SourceError>>;
}

impl From<SourceError> for ServerMsg {
    fn from(e: SourceError) -> Self {
        ServerMsg::error(e.code(), e.to_string())
    }
}
