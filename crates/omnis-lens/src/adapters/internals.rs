//! The engine side of the internals websocket (`/v1/internals`) for `oil serve`.
//!
//! [`Bridge`] is what the engine adapter writes to while it generates: request start and end,
//! and one `TokenTrace` per generated token. [`InternalsAdapter`] is the
//! [`InternalsSource`] the hub reads: the broadcast channel, steering, visualiser chats (queued
//! with the API's requests), the on-demand lens and the ablation scores. Sending never blocks generation: a client that
//! falls behind loses frames and the hub tells it so.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use futures::future::BoxFuture;
use omnis_lens_server::engine::{CancelToken, EngineError};
use omnis_lens_server::internals_ws::source::{
    AblationInputs, InternalsSource, LensQuery, RequestEnd, RequestStart, SharedEvent, SourceError,
    TraceEvent,
};
use omnis_lens_server::internals_ws::wire::{ControlState, Hello, RequestSource, TopToken};
use omnis_lens_server::openai::request::parse_chat;
use omnis_lens_server::openai::{Api, JobMsg, Submitted};
use serde_json::{Map, Value};
use tokio::sync::broadcast;

use super::engine::SessionEngine;

/// Requests kept for `ablate` (their token ids only).
const KEEP_REQUESTS: usize = 64;
/// Events buffered per client before the slowest one starts losing frames.
const CHANNEL: usize = 4096;

/// Shared between the engine adapter (writer) and the internals source (reader).
pub struct Bridge {
    tx: broadcast::Sender<SharedEvent>,
    hello: Hello,
    strengths: Mutex<Vec<ControlState>>,
    tracing: AtomicBool,
    requests: Mutex<VecDeque<(String, AblationInputs)>>,
    next_id: AtomicU64,
}

impl Bridge {
    pub fn new(hello: Hello) -> Arc<Self> {
        let (tx, _) = broadcast::channel(CHANNEL);
        let strengths = hello
            .steering_controls
            .iter()
            .map(|c| ControlState {
                id: c.id.clone(),
                strength: c.strength,
            })
            .collect();
        Arc::new(Bridge {
            tx,
            hello,
            strengths: Mutex::new(strengths),
            tracing: AtomicBool::new(false),
            requests: Mutex::new(VecDeque::new()),
            next_id: AtomicU64::new(1),
        })
    }

    /// A fresh request id (`req-1`, `req-2`, ...).
    pub fn new_request_id(&self) -> String {
        format!("req-{}", self.next_id.fetch_add(1, Ordering::Relaxed))
    }

    /// Whether any client is subscribed to token frames.
    pub fn tracing(&self) -> bool {
        self.tracing.load(Ordering::Acquire)
    }

    /// Whether anyone is connected at all (events are only built when someone may read them).
    pub fn has_listeners(&self) -> bool {
        self.tx.receiver_count() > 0
    }

    pub fn emit(&self, ev: TraceEvent) {
        // An error only means nobody is listening right now.
        let _ = self.tx.send(Arc::new(ev));
    }

    pub fn strengths(&self) -> Vec<ControlState> {
        self.strengths.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn start(&self, start: RequestStart) {
        self.emit(TraceEvent::RequestStart(start));
    }

    /// Ends a request and keeps its ids for a later `ablate`.
    pub fn end(&self, end: RequestEnd, inputs: AblationInputs) {
        if let Ok(mut g) = self.requests.lock() {
            g.push_back((end.request_id.clone(), inputs));
            while g.len() > KEEP_REQUESTS {
                g.pop_front();
            }
        }
        self.emit(TraceEvent::RequestEnd(end));
    }

    fn ablation_inputs(&self, request_id: &str) -> Option<AblationInputs> {
        let g = self.requests.lock().ok()?;
        g.iter().find(|(id, _)| id == request_id).map(|(_, i)| i.clone())
    }
}

/// The [`InternalsSource`] for a real model.
pub struct InternalsAdapter {
    bridge: Arc<Bridge>,
    engine: Arc<SessionEngine>,
    /// The API whose queue visualiser chats wait in.
    api: Arc<Api>,
}

impl InternalsAdapter {
    pub fn new(bridge: Arc<Bridge>, engine: Arc<SessionEngine>, api: Arc<Api>) -> Arc<Self> {
        Arc::new(InternalsAdapter { bridge, engine, api })
    }
}

/// The visualiser talks to the one model it is attached to, so its chats may leave `model` out
/// (the API itself still requires it). A model the caller did name is kept as given.
fn with_model(mut body: Map<String, Value>, loaded: &str) -> Map<String, Value> {
    body.entry("model")
        .or_insert_with(|| Value::String(loaded.to_string()));
    body
}

/// Wait for a queued request's final message.
async fn finished(sub: &mut Submitted) -> Result<(), EngineError> {
    while let Some(msg) = sub.rx.recv().await {
        if let JobMsg::Done(r) = msg {
            return r.map(|_| ());
        }
    }
    Err(EngineError::Failed("the generation worker stopped".into()))
}

impl InternalsSource for InternalsAdapter {
    fn hello(&self) -> Hello {
        let mut h = self.bridge.hello.clone();
        let now = self.bridge.strengths();
        for c in &mut h.steering_controls {
            if let Some(s) = now.iter().find(|s| s.id == c.id) {
                c.strength = s.strength;
            }
        }
        h
    }

    fn events(&self) -> broadcast::Receiver<SharedEvent> {
        self.bridge.tx.subscribe()
    }

    fn tracing_changed(&self, active: bool, attention_layers: &[u32], _full_rows: bool) {
        self.bridge.tracing.store(active, Ordering::Release);
        self.engine.set_tracing(active, attention_layers);
    }

    fn steer(&self, id: &str, strength: f32) -> Result<Vec<ControlState>, SourceError> {
        let mut g = self
            .bridge
            .strengths
            .lock()
            .map_err(|_| SourceError::Failed("steering state is unavailable".into()))?;
        let c = g
            .iter_mut()
            .find(|c| c.id == id)
            .ok_or_else(|| SourceError::UnknownControl(id.into()))?;
        c.strength = strength;
        self.engine.steer(id, strength);
        Ok(g.clone())
    }

    fn chat(&self, body: Map<String, Value>, cancel: CancelToken) -> BoxFuture<'_, Result<(), SourceError>> {
        let body = with_model(body, &self.bridge.hello.model.id);
        Box::pin(async move {
            let bytes =
                serde_json::to_vec(&Value::Object(body)).map_err(|e| SourceError::Invalid(e.to_string()))?;
            let parsed = parse_chat(&bytes).map_err(|e| SourceError::Invalid(format!("{e:?}")))?;
            let req = parsed.request;
            let (engine, checked) = (self.engine.clone(), req.clone());
            tokio::task::spawn_blocking(move || engine.prepare_checked(&checked))
                .await
                .map_err(|e| SourceError::Failed(e.to_string()))?
                .map_err(|e| SourceError::Invalid(e.to_string()))?;
            // The same queue as the API: it waits its turn, and a full queue refuses it.
            let mut sub = self
                .api
                .submit_as(req, RequestSource::Visualiser)
                .map_err(|busy| SourceError::Busy(busy.to_string()))?;
            // The reply reaches the visualiser through the trace events; this only waits so the
            // hub knows when the chat is over. Dropping `sub` cancels the request.
            tokio::select! {
                r = finished(&mut sub) => r.map_err(|e| {
                    tracing::warn!(error = %e, "visualiser chat failed");
                    SourceError::Failed(e.to_string())
                }),
                () = cancel.cancelled() => Ok(()),
            }
        })
    }

    fn lens<'a>(&'a self, q: LensQuery<'a>) -> BoxFuture<'a, Result<Vec<TopToken>, SourceError>> {
        Box::pin(async move {
            let engine = self.engine.clone();
            let (id, index, layer) = (q.request_id.to_string(), q.index, q.layer);
            tokio::task::spawn_blocking(move || engine.full_lens(&id, index, layer))
                .await
                .map_err(|e| SourceError::Failed(e.to_string()))?
        })
    }

    fn ablation_inputs(&self, request_id: &str) -> Option<AblationInputs> {
        self.bridge.ablation_inputs(request_id)
    }

    fn score_answer(
        &self,
        context_ids: Vec<u32>,
        answer_ids: Vec<u32>,
    ) -> BoxFuture<'_, Result<f64, SourceError>> {
        Box::pin(async move {
            if context_ids.is_empty() || answer_ids.is_empty() {
                return Ok(0.0);
            }
            let engine = self.engine.clone();
            tokio::task::spawn_blocking(move || engine.score_answer(&context_ids, &answer_ids))
                .await
                .map_err(|e| SourceError::Failed(e.to_string()))?
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn obj(v: Value) -> Map<String, Value> {
        v.as_object().cloned().unwrap()
    }

    #[test]
    fn a_visualiser_chat_without_a_model_is_sent_to_the_loaded_one() {
        let body = obj(json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}));
        let filled = with_model(body, "qwen3.5:4b");
        assert_eq!(filled["model"], json!("qwen3.5:4b"));
        let parsed = parse_chat(&serde_json::to_vec(&Value::Object(filled)).unwrap());
        assert!(parsed.is_ok(), "{:?}", parsed.err());
    }

    #[test]
    fn a_model_the_caller_named_is_left_alone() {
        let body = obj(json!({"model": "other", "messages": []}));
        assert_eq!(with_model(body, "qwen3.5:4b")["model"], json!("other"));
    }
}
