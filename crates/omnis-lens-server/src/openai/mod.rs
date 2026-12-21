//! OpenAI-style endpoints, contracts/openai-api.md (T071, T072).
//!
//! `/v1/models`, `/v1/chat/completions` and `/v1/completions`. Handlers validate the request
//! ([`request`]), ask the [`Engine`] to check it, queue it, and then stream or collect what
//! the worker sends back.

pub mod error;
pub mod request;
pub mod response;

use std::fmt;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::extract::rejection::BytesRejection;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::sse::{KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use omnis_lens_core::log::{new_request_id, request_span};
use serde_json::json;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tracing::Instrument;

use crate::AppState;
use crate::engine::{Engine, EngineError, Event, Finish, GenerateRequest, RequestSource};
use crate::net::MAX_BODY_BYTES;
use crate::queue::{Busy, Handle, Queue};
use crate::sse;
use error::ApiError;
use request::Parsed;
use response::{Kind, Shape};

/// What the worker sends back for one request.
#[derive(Debug)]
pub enum JobMsg {
    Token { piece: Vec<u8>, reasoning: bool },
    Done(Result<Finish, EngineError>),
}

/// A queued request.
pub struct Job {
    request: GenerateRequest,
    source: RequestSource,
    tx: UnboundedSender<JobMsg>,
    span: tracing::Span,
}

/// A request placed in the queue by [`Api::submit_as`]: drop `guard` to cancel it, read `rx`
/// for its tokens and the final [`JobMsg::Done`].
pub struct Submitted {
    pub guard: CancelOnDrop,
    pub rx: UnboundedReceiver<JobMsg>,
}

/// Cancels the job when dropped. Held by the response (stream or future), so a client that
/// goes away stops generation within one token.
pub struct CancelOnDrop(Handle<Job>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// The API's engine, queue and worker.
pub struct Api {
    engine: Arc<dyn Engine>,
    queue: Queue<Job>,
    started: u64,
}

impl fmt::Debug for Api {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Api")
            .field("model", &self.engine.model_id())
            .finish_non_exhaustive()
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

impl Api {
    /// Start the worker task. Must be called inside a Tokio runtime. `queue_capacity` is the
    /// most requests held at once (running one included); beyond that clients get 503.
    pub fn start(engine: Arc<dyn Engine>, queue_capacity: usize) -> Arc<Self> {
        let queue = Queue::new(queue_capacity);
        tokio::spawn(worker(engine.clone(), queue.clone()));
        Arc::new(Self {
            engine,
            queue,
            started: unix_now(),
        })
    }

    pub fn engine(&self) -> &Arc<dyn Engine> {
        &self.engine
    }

    /// Queue a request that has already been checked with [`Engine::prepare`], as coming from
    /// `source`. It shares the API's queue, so it waits its turn and a full queue refuses it.
    pub fn submit_as(&self, request: GenerateRequest, source: RequestSource) -> Result<Submitted, Busy> {
        let (tx, rx) = unbounded_channel();
        let span = request_span(&new_request_id());
        let handle = self.queue.submit(Job {
            request,
            source,
            tx,
            span,
        })?;
        Ok(Submitted {
            guard: CancelOnDrop(handle),
            rx,
        })
    }

    fn knows_model(&self, name: &str) -> bool {
        self.engine.model_id() == name || self.engine.aliases().iter().any(|a| a == name)
    }
}

/// Runs queued jobs one at a time on the blocking pool.
async fn worker(engine: Arc<dyn Engine>, queue: Queue<Job>) {
    loop {
        let mut running = queue.next().await;
        let Some(job) = running.take_job() else {
            continue;
        };
        let token = running.token();
        let engine = Arc::clone(&engine);
        let Job {
            request,
            source,
            tx,
            span,
        } = job;
        let sender = tx.clone();
        let result = tokio::task::spawn_blocking(move || {
            span.in_scope(|| {
                let cancel = token.clone();
                let mut on_event = |ev: Event| {
                    let Event::Token { piece, reasoning } = ev;
                    // A send fails only when the receiver is gone: stop at the next token.
                    if sender.send(JobMsg::Token { piece, reasoning }).is_err() {
                        cancel.cancel();
                    }
                };
                engine.generate_as(request, &token, &mut on_event, source)
            })
        })
        .await;
        let done = match result {
            Ok(r) => r,
            Err(e) => {
                tracing::error!(error = %e, "generation task panicked");
                Err(EngineError::Failed("the engine failed unexpectedly".into()))
            }
        };
        let _ = tx.send(JobMsg::Done(done));
        drop(running);
    }
}

/// The `/v1/*` routes.
pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
}

fn api(state: &AppState) -> Result<&Arc<Api>, ApiError> {
    state.api.as_ref().ok_or_else(ApiError::no_model)
}

async fn models(State(state): State<AppState>) -> Result<Json<serde_json::Value>, ApiError> {
    let api = api(&state)?;
    Ok(Json(json!({
        "object": "list",
        "data": [{
            "id": api.engine.model_id(),
            "object": "model",
            "created": api.started,
            "owned_by": "omnis-lens",
        }],
    })))
}

/// The body must be JSON. A charset or other parameter after the media type is fine.
fn require_json(headers: &HeaderMap) -> Result<(), ApiError> {
    let media = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(';').next())
        .map(str::trim)
        .unwrap_or("");
    if media.eq_ignore_ascii_case("application/json") {
        Ok(())
    } else {
        Err(ApiError::unsupported_media_type())
    }
}

async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Result<Response, ApiError> {
    require_json(&headers)?;
    let body = body.map_err(|_| ApiError::payload_too_large(MAX_BODY_BYTES))?;
    handle(&state, Kind::Chat, request::parse_chat(&body)?).await
}

async fn completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Result<Response, ApiError> {
    require_json(&headers)?;
    let body = body.map_err(|_| ApiError::payload_too_large(MAX_BODY_BYTES))?;
    handle(&state, Kind::Text, request::parse_completion(&body)?).await
}

async fn handle(state: &AppState, kind: Kind, parsed: Parsed) -> Result<Response, ApiError> {
    let request_id = new_request_id();
    let span = request_span(&request_id);
    run(state, kind, parsed, &request_id, span.clone())
        .instrument(span)
        .await
}

async fn run(
    state: &AppState,
    kind: Kind,
    parsed: Parsed,
    request_id: &str,
    span: tracing::Span,
) -> Result<Response, ApiError> {
    let api = api(state)?;
    if !api.knows_model(&parsed.model) {
        return Err(ApiError::model_not_found(&parsed.model));
    }
    let Parsed {
        model: _,
        stream,
        include_usage,
        request,
    } = parsed;

    // Let the engine reject what can never run before the request takes a queue slot.
    let engine = Arc::clone(&api.engine);
    let checked = request.clone();
    tokio::task::spawn_blocking(move || engine.prepare(&checked))
        .await
        .map_err(|_| ApiError::server("the engine failed unexpectedly"))??;

    let (tx, rx) = unbounded_channel();
    let handle = api
        .queue
        .submit(Job {
            request,
            source: RequestSource::Api,
            tx,
            span,
        })
        .map_err(|busy| ApiError::busy(busy.to_string()))?;
    let guard = CancelOnDrop(handle);
    tracing::info!(stream, kind = ?kind, "request queued");

    let shape = Shape::new(kind, request_id, unix_now(), api.engine.model_id());
    let mut resp = if stream {
        let events = sse::event_stream(rx, shape, include_usage, guard);
        Sse::new(events).keep_alive(KeepAlive::default()).into_response()
    } else {
        let done = sse::collect(rx, kind == Kind::Chat).await?;
        drop(guard);
        let body = shape.full(&done.content, &done.reasoning, &done.finish);
        (StatusCode::OK, Json(body)).into_response()
    };
    if let Ok(v) = HeaderValue::from_str(request_id) {
        resp.headers_mut().insert("x-request-id", v);
    }
    Ok(resp)
}
