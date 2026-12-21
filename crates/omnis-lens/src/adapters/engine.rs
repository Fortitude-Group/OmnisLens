//! The server's [`Engine`] over a real model: templating, tokenising and driving the core
//! session. One generation runs at a time; the session sits behind a mutex and `prepare` uses
//! its own copy of the tokenizer so it never waits for a running generation.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use omnis_lens_core::Error as CoreError;
use omnis_lens_core::gguf::reader::GgufFile;
use omnis_lens_core::session::{self, Cancel, Session, tokenizer_from_gguf};
use omnis_lens_core::steer::{SteeringMeta, Strength};
use omnis_lens_core::tokenizer::{ChatMessage, Tokenizer};
use omnis_lens_core::trace::ring::Lookup;
use omnis_lens_core::trace::{Subscription, TraceConfig};
use omnis_lens_server::engine::{
    CancelToken, Engine, EngineError, Event, Finish, FinishReason, GenerateRequest, Prepared, Prompt,
};
use omnis_lens_server::internals_ws::frame::request_hash;
use omnis_lens_server::internals_ws::source::{
    AblationInputs, RequestEnd, RequestStart, SourceError, TraceEvent,
};
use omnis_lens_server::internals_ws::wire::{self, ContextToken, RequestSource, TopToken};

use super::content::ContentGuard;
use super::internals::Bridge;
use super::trace_frames;
use crate::chat::{Chat, SamplingOverrides};

/// A model loaded for the server.
pub struct SessionEngine {
    session: Mutex<Session>,
    tokenizer: Tokenizer,
    guard: ContentGuard,
    chat: Chat,
    model_id: String,
    aliases: Vec<String>,
    ctx: usize,
    bridge: Arc<Bridge>,
    can_trace: bool,
    trace_cfg: TraceConfig,
    subscription: Mutex<Option<Subscription>>,
    controls: Vec<(SteeringMeta, Strength)>,
}

impl SessionEngine {
    /// `path` is the GGUF the session was loaded from (read again for a second tokenizer).
    pub fn new(
        session: Session,
        path: &Path,
        model_id: String,
        aliases: Vec<String>,
        bridge: Arc<Bridge>,
    ) -> Result<Self, CoreError> {
        let file = GgufFile::open(path)?;
        let tokenizer = tokenizer_from_gguf(&file.header)?;
        drop(file);
        let chat = Chat::new(session.chat_template.as_deref(), session.size_label.as_deref())
            .map_err(|f| CoreError::Runtime(f.message))?;
        let ctx = session.max_ctx() as usize;
        let (can_trace, trace_cfg) = (session.can_trace(), session.trace_config().clone());
        let controls = session.steering_handles();
        Ok(SessionEngine {
            can_trace,
            trace_cfg,
            subscription: Mutex::new(None),
            controls,
            session: Mutex::new(session),
            guard: ContentGuard::new(&tokenizer),
            tokenizer,
            chat,
            model_id,
            aliases,
            ctx,
            bridge,
        })
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Session>, EngineError> {
        self.session
            .lock()
            .map_err(|_| EngineError::Failed("the engine stopped after an earlier failure".into()))
    }

    fn thinking(&self, req: &GenerateRequest) -> bool {
        req.enable_thinking
            .unwrap_or_else(|| self.chat.default_thinking())
    }

    /// The prompt token ids for a request. In a chat, control token text inside a message is
    /// tokenised as plain text (see [`ContentGuard`]); a raw prompt is taken as written.
    fn prompt_ids(&self, req: &GenerateRequest) -> Result<Vec<u32>, EngineError> {
        let ids = match &req.prompt {
            Prompt::Chat(msgs) => {
                let msgs: Vec<ChatMessage> = msgs
                    .iter()
                    .map(|m| ChatMessage::new(m.role.clone(), m.content.clone()))
                    .collect();
                let text = self
                    .chat
                    .render(&self.guard.shield(&msgs), self.thinking(req))
                    .map_err(|f| EngineError::Failed(f.message))?;
                self.guard.encode(&self.tokenizer, &text)
            }
            Prompt::Raw(s) => self.tokenizer.encode(s, true),
        };
        ids.map_err(|e| EngineError::Failed(e.to_string()))
    }

    fn check_steering(&self, req: &GenerateRequest) -> Result<(), EngineError> {
        for (i, c) in req.steering.iter().enumerate() {
            if !self.controls.iter().any(|(m, _)| m.id == c.id) {
                return Err(EngineError::Invalid {
                    param: format!("oil.steering[{i}].id"),
                    message: format!(
                        "no steering control '{}' for this model (see `oil steer list`)",
                        c.id
                    ),
                });
            }
        }
        Ok(())
    }

    /// `prepare`, returning the ids as well.
    pub fn prepare_checked(&self, req: &GenerateRequest) -> Result<Vec<u32>, EngineError> {
        self.check_steering(req)?;
        let ids = self.prompt_ids(req)?;
        // Only the prompt has to fit. max_tokens is a ceiling, and generation stops at the end
        // of the context with finish_reason "length", as llama.cpp and LM Studio do. Clients
        // such as Continue send max_tokens 4096 whatever the model's context is.
        let need = ids.len() + 1;
        if ids.is_empty() {
            return Err(EngineError::Invalid {
                param: "messages".into(),
                message: "the prompt is empty".into(),
            });
        }
        if need > self.ctx {
            return Err(EngineError::ContextLengthExceeded {
                prompt: need,
                limit: self.ctx,
            });
        }
        Ok(ids)
    }

    /// Turns tracing on or off for the next tokens (the internals hub calls this).
    pub fn set_tracing(&self, active: bool, attention_layers: &[u32]) {
        tracing::debug!(active, ?attention_layers, "internals tracing changed");
        if let Ok(mut g) = self.subscription.lock() {
            *g = (active && self.can_trace).then(|| self.trace_cfg.subscribe());
        }
    }

    /// Sets a steering control's live strength (from the next token).
    pub fn steer(&self, id: &str, strength: f32) -> bool {
        match self.controls.iter().find(|(m, _)| m.id == id) {
            Some((_, s)) => {
                s.set(strength);
                true
            }
            None => false,
        }
    }

    /// Generates and reports every token to `on_event` and to the internals stream.
    pub fn generate_from(
        &self,
        req: GenerateRequest,
        cancel: &CancelToken,
        on_event: &mut dyn FnMut(Event),
        source: RequestSource,
    ) -> Result<Finish, EngineError> {
        let ids = self.prepare_checked(&req)?;
        let thinking = self.thinking(&req);
        let s = &req.sampling;
        let overrides = SamplingOverrides {
            temperature: s.temperature,
            top_p: s.top_p,
            top_k: s.top_k,
            presence_penalty: s.presence_penalty,
            frequency_penalty: s.frequency_penalty,
            seed: s.seed,
        };
        let core_req = session::GenerateRequest {
            max_tokens: generation_budget(ids.len(), self.ctx, req.max_tokens),
            sampling: self.chat.sampling(thinking, &overrides),
            stop: req.stop.clone(),
            seed: None,
            prompt_ids: ids.clone(),
        };
        let core_cancel = Cancel::new();
        if cancel.is_cancelled() {
            core_cancel.cancel();
        }
        let request_id = self.bridge.new_request_id();
        let watched = self.bridge.has_listeners();
        if watched {
            self.bridge.start(RequestStart {
                request_id: request_id.clone(),
                source,
                context_tokens: context_tokens(&self.tokenizer, &ids),
                prompt_len: ids.len() as u32,
            });
        }
        let t0 = Instant::now();
        let mut answer = Vec::new();
        let mut sess = self.lock()?;
        // Steering asked for by this request applies to it alone.
        let saved: Vec<(Strength, f32)> = req
            .steering
            .iter()
            .filter_map(|c| {
                let (m, s) = self.controls.iter().find(|(m, _)| m.id == c.id)?;
                let old = s.get();
                s.set(c.strength.clamp(m.range[0], m.range[1]));
                Some((s.clone(), old))
            })
            .collect();
        let gpu_traced = watched && self.can_trace && self.trace_cfg.enabled();
        if gpu_traced {
            let (bridge, rid) = (self.bridge.clone(), request_id.clone());
            sess.set_trace_request(request_hash(&request_id));
            sess.set_trace_sink(Some(Box::new(move |t| {
                bridge.emit(TraceEvent::Token(trace_frames::from_core(&rid, t)));
            })));
        }
        let r = sess.generate(
            &core_req,
            &core_cancel,
            &mut |session::Event::Token { id, text, reasoning }| {
                if cancel.is_cancelled() {
                    core_cancel.cancel();
                }
                // The first token comes from the prompt pass and has no GPU trace; untraced
                // runs still show the text.
                if watched && self.bridge.tracing() && (!gpu_traced || answer.is_empty()) {
                    let frame = trace_frames::text_only(&request_id, answer.len() as u32, id, t0, &text);
                    self.bridge.emit(TraceEvent::Token(frame));
                }
                answer.push(id);
                on_event(Event::Token {
                    piece: text.into_bytes(),
                    reasoning,
                });
            },
        );
        sess.set_trace_sink(None);
        drop(sess);
        for (s, old) in saved {
            s.set(old);
        }
        let f = match r {
            Ok(f) => f,
            Err(CoreError::ContextLength {
                prompt,
                max_tokens,
                context,
            }) => {
                return Err(EngineError::ContextLengthExceeded {
                    prompt: (prompt + max_tokens) as usize,
                    limit: context as usize,
                });
            }
            Err(e) => return Err(EngineError::Failed(e.to_string())),
        };
        let reason = match f.reason {
            session::FinishReason::Stop => FinishReason::Stop,
            session::FinishReason::Length => FinishReason::Length,
            session::FinishReason::Cancelled => FinishReason::Cancelled,
            session::FinishReason::ContextFull => FinishReason::ContextFull,
        };
        if watched {
            self.bridge.end(
                RequestEnd {
                    request_id,
                    finish_reason: match reason {
                        FinishReason::Stop => wire::FinishReason::Stop,
                        FinishReason::Length => wire::FinishReason::Length,
                        FinishReason::Cancelled => wire::FinishReason::Cancelled,
                        FinishReason::ContextFull => wire::FinishReason::ContextFull,
                    },
                    tokens: f.completion_tokens,
                    ttft_ms: f.ttft.as_secs_f64() * 1000.0,
                    tok_per_s: f.decode_tok_s,
                },
                AblationInputs {
                    context_ids: ids,
                    answer_ids: answer,
                    eos_id: self.tokenizer.special().im_end.unwrap_or(0),
                    max_new_tokens: core_req.max_tokens,
                },
            );
        }
        Ok(Finish {
            reason,
            prompt_tokens: f.prompt_tokens as usize,
            completion_tokens: f.completion_tokens as usize,
            ttft: f.ttft,
            decode_tok_s: f.decode_tok_s as f32,
        })
    }

    /// Full-vocabulary top-k at one layer for a stored token.
    pub fn full_lens(&self, request_id: &str, index: u32, layer: u32) -> Result<Vec<TopToken>, SourceError> {
        let s = self
            .session
            .lock()
            .map_err(|_| SourceError::Failed("the engine is unavailable".into()))?;
        match s.full_lens(request_hash(request_id), index, layer) {
            Ok(Lookup::Present(top)) => Ok(top
                .into_iter()
                .map(|(id, prob)| TopToken {
                    id,
                    text: String::from_utf8_lossy(&self.tokenizer.decode_bytes(&[id], true)).into_owned(),
                    prob,
                })
                .collect()),
            Ok(Lookup::Evicted) => Err(SourceError::TraceEvicted),
            Ok(Lookup::Unknown) => Err(SourceError::UnknownRequest(request_id.into())),
            Err(e) => Err(SourceError::Failed(e.to_string())),
        }
    }

    /// Teacher-forced log-probability of `answer` after `context`.
    pub fn score_answer(&self, context: &[u32], answer: &[u32]) -> Result<f64, SourceError> {
        let mut s = self
            .session
            .lock()
            .map_err(|_| SourceError::Failed("the engine is unavailable".into()))?;
        s.score_answer(context, answer)
            .map_err(|e| SourceError::Failed(e.to_string()))
    }
}

fn context_tokens(tok: &Tokenizer, ids: &[u32]) -> Vec<ContextToken> {
    ids.iter()
        .map(|&id| ContextToken {
            id,
            text: String::from_utf8_lossy(&tok.decode_bytes(&[id], true)).into_owned(),
            special: tok.is_control(id),
        })
        .collect()
}

impl Engine for SessionEngine {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn aliases(&self) -> Vec<String> {
        self.aliases.clone()
    }

    fn context_length(&self) -> usize {
        self.ctx
    }

    fn prepare(&self, req: &GenerateRequest) -> Result<Prepared, EngineError> {
        let ids = self.prepare_checked(req)?;
        Ok(Prepared {
            prompt_tokens: ids.len(),
        })
    }

    fn generate(
        &self,
        req: GenerateRequest,
        cancel: &CancelToken,
        on_event: &mut dyn FnMut(Event),
    ) -> Result<Finish, EngineError> {
        self.generate_from(req, cancel, on_event, RequestSource::Api)
    }

    fn generate_as(
        &self,
        req: GenerateRequest,
        cancel: &CancelToken,
        on_event: &mut dyn FnMut(Event),
        source: RequestSource,
    ) -> Result<Finish, EngineError> {
        self.generate_from(req, cancel, on_event, source)
    }
}

/// Tokens a request may generate: what it asked for, cut to the context left after the prompt.
/// The caller has already checked that the prompt fits.
fn generation_budget(prompt: usize, ctx: usize, requested: Option<u32>) -> u32 {
    let left = ctx.saturating_sub(prompt);
    requested.map_or(left, |m| (m as usize).min(left)).max(1) as u32
}

#[cfg(test)]
mod tests {
    use super::generation_budget;

    #[test]
    fn max_tokens_past_the_context_is_cut_to_what_is_left() {
        // Continue sends max_tokens 4096 against a 4096 context.
        assert_eq!(generation_budget(12, 4096, Some(4096)), 4084);
        assert_eq!(generation_budget(12, 4096, Some(100)), 100);
        assert_eq!(generation_budget(12, 4096, None), 4084);
        assert_eq!(generation_budget(4095, 4096, Some(50)), 1);
    }
}
