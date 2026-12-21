//! The seam between the HTTP layer and the inference session.
//!
//! The server never talks to `core::session` directly. It talks to an [`Engine`], and the
//! binary supplies an adapter that templates the chat, tokenises it and drives the real
//! session. [`MockEngine`] is a deterministic stand-in for tests and the SDK contract suite.
//!
//! `generate` is blocking and runs on a worker thread. It reports each token through
//! `on_event` and must check the [`CancelToken`] before every token, so a cancelled request
//! stops within one token.

use std::time::Duration;

use thiserror::Error;

pub use crate::internals_ws::wire::RequestSource;
pub use crate::queue::CancelToken;

/// One chat message. `role` is `system`, `user` or `assistant` (the API's `developer`
/// role is mapped to `system` before it gets here).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// What to generate from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Prompt {
    /// Messages for the adapter to run through the model's chat template.
    Chat(Vec<ChatMessage>),
    /// A raw prompt, no template (`/v1/completions`).
    Raw(String),
}

/// Sampling controls. `None` means "the engine's default".
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Sampling {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    /// 0 disables top-k.
    pub top_k: Option<u32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub seed: Option<u64>,
}

/// One `oil.steering` entry: a control id from the model's steering pack and a strength.
#[derive(Debug, Clone, PartialEq)]
pub struct SteeringControl {
    pub id: String,
    pub strength: f32,
}

/// A validated generation request.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateRequest {
    pub prompt: Prompt,
    /// Upper bound on generated tokens; `None` runs to the end of the context.
    pub max_tokens: Option<u32>,
    pub sampling: Sampling,
    /// At most four stop strings. The engine ends generation just before the first match.
    pub stop: Vec<String>,
    /// `chat_template_kwargs.enable_thinking`.
    pub enable_thinking: Option<bool>,
    pub steering: Vec<SteeringControl>,
}

/// What [`Engine::prepare`] learned about a request before it is queued.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Prepared {
    pub prompt_tokens: usize,
}

/// One step of generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// The next piece of output. `piece` is raw UTF-8 bytes and may end part-way through a
    /// code point; the server holds the tail back until it is complete. `reasoning` is true
    /// when the engine already knows this text is reasoning (otherwise the server also
    /// splits `<think>…</think>` out of the text).
    Token { piece: Vec<u8>, reasoning: bool },
}

/// Why generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    /// The client went away or the request was cancelled.
    Cancelled,
    /// The context window filled up.
    ContextFull,
}

/// How generation ended, with the numbers for `usage`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Finish {
    pub reason: FinishReason,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub ttft: Duration,
    pub decode_tok_s: f32,
}

#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum EngineError {
    /// The prompt does not fit. Maps to 409 `context_length_exceeded`.
    #[error("this model's maximum context length is {limit} tokens, but the request has {prompt} tokens")]
    ContextLengthExceeded { prompt: usize, limit: usize },
    /// The request is understood but the engine will not run it (for example an unknown
    /// steering id). Maps to 400 `invalid_request_error`; `param` names the field.
    #[error("{message}")]
    Invalid { param: String, message: String },
    /// Anything else. Maps to 500 `server_error`.
    #[error("{0}")]
    Failed(String),
}

/// An inference backend the server can drive. One generation runs at a time (the queue
/// guarantees it), but `prepare` may be called concurrently from request handlers.
pub trait Engine: Send + Sync + 'static {
    /// The id reported by `/v1/models` and accepted as `model`.
    fn model_id(&self) -> &str;
    /// Other names accepted as `model`.
    fn aliases(&self) -> Vec<String> {
        Vec::new()
    }
    /// The context window in tokens.
    fn context_length(&self) -> usize;
    /// Template and count the prompt, and reject what can never run (too long, bad steering
    /// id). Called before the request is queued so errors arrive as plain HTTP statuses.
    fn prepare(&self, req: &GenerateRequest) -> Result<Prepared, EngineError>;
    /// Generate, reporting every token to `on_event`. Check `cancel` before each token.
    fn generate(
        &self,
        req: GenerateRequest,
        cancel: &CancelToken,
        on_event: &mut dyn FnMut(Event),
    ) -> Result<Finish, EngineError>;
    /// [`Engine::generate`] for a request that came from `source` (the visualiser's own chats
    /// run through the same queue as the API). Engines that don't report the source ignore it.
    fn generate_as(
        &self,
        req: GenerateRequest,
        cancel: &CancelToken,
        on_event: &mut dyn FnMut(Event),
        source: RequestSource,
    ) -> Result<Finish, EngineError> {
        let _ = source;
        self.generate(req, cancel, on_event)
    }
}

mod mock;
pub use mock::MockEngine;
