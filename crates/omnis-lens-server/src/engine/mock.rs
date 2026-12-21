//! A deterministic engine for tests and the SDK contract suite. No model, no GPU.
//!
//! By default it "thinks" (`<think>plan</think>`), says `Hello ` and then echoes the last
//! user message (or the raw prompt) in pieces of at most four bytes. The cut can fall inside
//! a multi-byte character, which is exactly what the server's UTF-8 holdback has to handle.
//! [`MockEngine::with_script`] replaces all of that with fixed pieces.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::{
    CancelToken, Engine, EngineError, Event, Finish, FinishReason, GenerateRequest, Prepared, Prompt,
};

/// Counters tests can read while a generation is running.
#[derive(Debug, Default)]
pub struct MockStats {
    /// Tokens handed to `on_event`.
    pub emitted: AtomicUsize,
    /// Generations that ran to the end (any reason).
    pub finished: AtomicUsize,
    /// Generations that ended because the cancel flag was set.
    pub cancelled: AtomicUsize,
}

/// See the module docs.
pub struct MockEngine {
    id: String,
    aliases: Vec<String>,
    context: usize,
    script: Option<Vec<Vec<u8>>>,
    delay: Duration,
    fail_after: Option<usize>,
    known_steering: Option<Vec<String>>,
    stats: Arc<MockStats>,
    last: Mutex<Option<GenerateRequest>>,
}

impl Default for MockEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl MockEngine {
    pub fn new() -> Self {
        Self {
            id: "mock-model".into(),
            aliases: Vec::new(),
            context: 4096,
            script: None,
            delay: Duration::ZERO,
            fail_after: None,
            known_steering: None,
            stats: Arc::new(MockStats::default()),
            last: Mutex::new(None),
        }
    }

    pub fn with_id(mut self, id: &str) -> Self {
        self.id = id.into();
        self
    }

    pub fn with_alias(mut self, alias: &str) -> Self {
        self.aliases.push(alias.into());
        self
    }

    pub fn with_context_length(mut self, tokens: usize) -> Self {
        self.context = tokens;
        self
    }

    /// Emit exactly these pieces (one token each), whatever the request says.
    pub fn with_script<I, P>(mut self, pieces: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: AsRef<[u8]>,
    {
        self.script = Some(pieces.into_iter().map(|p| p.as_ref().to_vec()).collect());
        self
    }

    /// Sleep this long before each token.
    pub fn with_delay(mut self, delay: Duration) -> Self {
        self.delay = delay;
        self
    }

    /// Fail with an engine error after this many tokens.
    pub fn with_failure_after(mut self, tokens: usize) -> Self {
        self.fail_after = Some(tokens);
        self
    }

    /// Only these steering ids are valid; others are rejected by `prepare`.
    pub fn with_steering_ids(mut self, ids: &[&str]) -> Self {
        self.known_steering = Some(ids.iter().map(|s| (*s).to_string()).collect());
        self
    }

    pub fn stats(&self) -> Arc<MockStats> {
        Arc::clone(&self.stats)
    }

    /// The last request `generate` was given.
    pub fn last_request(&self) -> Option<GenerateRequest> {
        self.last.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn pieces_for(&self, req: &GenerateRequest) -> Vec<Vec<u8>> {
        if let Some(script) = &self.script {
            return script.clone();
        }
        let mut out: Vec<Vec<u8>> = Vec::new();
        if req.enable_thinking != Some(false) {
            out.extend([b"<think>".to_vec(), b"plan".to_vec(), b"</think>".to_vec()]);
        }
        out.push(b"Hello ".to_vec());
        let echo = match &req.prompt {
            Prompt::Raw(text) => text.clone(),
            Prompt::Chat(messages) => messages
                .iter()
                .rev()
                .find(|m| m.role == "user")
                .map(|m| m.content.clone())
                .unwrap_or_default(),
        };
        out.extend(echo.as_bytes().chunks(4).map(<[u8]>::to_vec));
        out
    }
}

fn prompt_tokens(req: &GenerateRequest) -> usize {
    match &req.prompt {
        Prompt::Raw(text) => text.len().div_ceil(4).max(1),
        Prompt::Chat(messages) => messages.iter().map(|m| 4 + m.content.len().div_ceil(4)).sum(),
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

impl Engine for MockEngine {
    fn model_id(&self) -> &str {
        &self.id
    }

    fn aliases(&self) -> Vec<String> {
        self.aliases.clone()
    }

    fn context_length(&self) -> usize {
        self.context
    }

    fn prepare(&self, req: &GenerateRequest) -> Result<Prepared, EngineError> {
        if let Some(known) = &self.known_steering {
            for (i, control) in req.steering.iter().enumerate() {
                if !known.contains(&control.id) {
                    return Err(EngineError::Invalid {
                        param: format!("oil.steering[{i}].id"),
                        message: format!("unknown steering control '{}'", control.id),
                    });
                }
            }
        }
        let prompt = prompt_tokens(req);
        if prompt >= self.context {
            return Err(EngineError::ContextLengthExceeded {
                prompt,
                limit: self.context,
            });
        }
        Ok(Prepared {
            prompt_tokens: prompt,
        })
    }

    fn generate(
        &self,
        req: GenerateRequest,
        cancel: &CancelToken,
        on_event: &mut dyn FnMut(Event),
    ) -> Result<Finish, EngineError> {
        *self.last.lock().unwrap_or_else(|e| e.into_inner()) = Some(req.clone());
        let prompt = self.prepare(&req)?.prompt_tokens;
        let budget = req
            .max_tokens
            .map_or(usize::MAX, |m| m as usize)
            .min(self.context - prompt);
        let context_bound = (self.context - prompt) < req.max_tokens.map_or(usize::MAX, |m| m as usize);
        let started = Instant::now();
        let mut first = None;
        let mut sent: Vec<u8> = Vec::new();
        let mut count = 0usize;
        let mut reason = FinishReason::Stop;

        'pieces: for piece in self.pieces_for(&req) {
            if cancel.is_cancelled() {
                reason = FinishReason::Cancelled;
                self.stats.cancelled.fetch_add(1, Ordering::SeqCst);
                break;
            }
            if count >= budget {
                reason = if context_bound {
                    FinishReason::ContextFull
                } else {
                    FinishReason::Length
                };
                break;
            }
            if self.fail_after == Some(count) {
                self.stats.finished.fetch_add(1, Ordering::SeqCst);
                return Err(EngineError::Failed("mock engine failure".into()));
            }
            if !self.delay.is_zero() {
                std::thread::sleep(self.delay);
            }
            let mut piece = piece;
            // Stop strings: cut just before the first match in the text so far.
            let mut stopped = false;
            let before = sent.len();
            sent.extend_from_slice(&piece);
            for stop in &req.stop {
                if let Some(at) = find(&sent, stop.as_bytes()) {
                    piece.truncate(at.saturating_sub(before));
                    stopped = true;
                    break;
                }
            }
            if !piece.is_empty() {
                first.get_or_insert_with(|| started.elapsed());
                // The mock never sets the reasoning flag: the server splits the tags itself.
                on_event(Event::Token {
                    piece,
                    reasoning: false,
                });
                self.stats.emitted.fetch_add(1, Ordering::SeqCst);
                count += 1;
            }
            if stopped {
                break 'pieces;
            }
        }
        self.stats.finished.fetch_add(1, Ordering::SeqCst);
        let secs = started.elapsed().as_secs_f32().max(1e-6);
        Ok(Finish {
            reason,
            prompt_tokens: prompt,
            completion_tokens: count,
            ttft: first.unwrap_or_default(),
            decode_tok_s: count as f32 / secs,
        })
    }
}
