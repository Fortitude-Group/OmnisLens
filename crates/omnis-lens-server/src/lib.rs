//! OmnisLens local server.
//!
//! An axum HTTP server that puts the engine behind an OpenAI-style API and streams the model's
//! internals to the visualiser. It does not know about GPUs: it talks to an
//! [`engine::Engine`], so tests and the SDK contract suite run it against a deterministic mock
//! ([`engine::MockEngine`]) with no model.
//!
//! # Surface
//!
//! - [`openai`]: `/v1/models`, chat and text completions, with streaming over server-sent events
//!   ([`sse`]). Request validation follows the honoured, rejected and ignored table in
//!   `contracts/openai-api.md`, and errors use the OpenAI error shape.
//! - [`internals_ws`]: the websocket at `/v1/internals`. JSON control messages and binary `OILT`
//!   token-trace frames, protocol 1.0.0 (`contracts/internals-stream.md`). Any number of clients
//!   can connect and each sees every request.
//! - [`assets`]: the visualiser, embedded in the binary and served at `/`. The assets are built by
//!   `pnpm build:visualiser` into the crate's `assets/` folder before `cargo build`.
//! - `/health`, and a [`queue`] that runs one generation at a time in arrival order, with
//!   cancellation. Phase one is single user; requests wait their turn and nothing is batched.
//!
//! # Network policy
//!
//! The API has no authentication, so [`net`] only lets [`ServerConfig`] listen on a loopback
//! address unless `allow_remote` is set (the `--allow-remote` flag). Requests whose `Host` header is
//! not a name the server answers to are refused, and so is any request whose `Origin` is not the
//! visualiser's own origin or one added with `cors_origins`.
//!
//! Build an [`AppState`], attach an engine with [`AppState::with_engine`], and pass it to
//! [`router`]. Errors from binding and serving are [`ServerError`], which maps to `oil` exit codes.

pub mod assets;
pub mod engine;
pub mod internals_ws;
pub mod net;
pub mod openai;
pub mod queue;
pub mod sse;

pub use net::{MAX_BODY_BYTES, bind};

use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, State};
use axum::http::Uri;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde_json::json;
use thiserror::Error;
use tokio::net::TcpListener;

/// Server settings. Defaults: loopback, port 8080, visualiser on.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    /// Allow a non-loopback `host`. Off by default: the API has no authentication.
    pub allow_remote: bool,
    /// Extra browser origins allowed by CORS, on top of localhost.
    pub cors_origins: Vec<String>,
    /// Extra host names the server answers to (`--allowed-host`), on top of loopback names,
    /// the listen host and, with `allow_remote`, IP literals.
    pub allowed_hosts: Vec<String>,
    /// Serve the embedded visualiser at `/`.
    pub visualiser: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 8080,
            allow_remote: false,
            cors_origins: Vec::new(),
            allowed_hosts: Vec::new(),
            visualiser: true,
        }
    }
}

/// Errors from binding and serving. [`ServerError::exit_code`] maps them to `oil` exit codes.
#[derive(Debug, Error)]
pub enum ServerError {
    #[error(
        "refusing to listen on {0}: it is not a loopback address. The API has no authentication; pass --allow-remote if you really want it reachable from the network"
    )]
    RemoteNotAllowed(String),
    #[error("invalid listen address {0}")]
    BadAddress(String),
    #[error("port {port} is already in use")]
    PortInUse { port: u16 },
    #[error("server i/o error: {0}")]
    Io(#[from] std::io::Error),
}

impl ServerError {
    /// 2 usage, 6 port in use, 1 otherwise (contracts/cli.md).
    pub fn exit_code(&self) -> i32 {
        match self {
            ServerError::RemoteNotAllowed(_) | ServerError::BadAddress(_) => 2,
            ServerError::PortInUse { .. } => 6,
            ServerError::Io(_) => 1,
        }
    }
}

/// Shared state for the handlers.
#[derive(Debug, Clone)]
pub struct AppState {
    pub model: Arc<str>,
    pub device: Arc<str>,
    pub config: Arc<ServerConfig>,
    /// The OpenAI-style API. `None` until an engine is attached with [`AppState::with_engine`].
    pub api: Option<Arc<openai::Api>>,
}

impl AppState {
    pub fn new(config: ServerConfig, model: impl Into<Arc<str>>, device: impl Into<Arc<str>>) -> Self {
        Self {
            model: model.into(),
            device: device.into(),
            config: Arc::new(config),
            api: None,
        }
    }

    /// Attach an engine and start its worker. Call inside a Tokio runtime. At most
    /// `queue_capacity` requests are held at once (running one included); more get 503.
    pub fn with_engine(mut self, engine: Arc<dyn engine::Engine>, queue_capacity: usize) -> Self {
        self.api = Some(openai::Api::start(engine, queue_capacity));
        self
    }
}

async fn health(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(json!({"status": "ok", "model": &*state.model, "device": &*state.device}))
}

async fn asset_fallback(uri: Uri) -> Response {
    assets::serve(&uri).into_response()
}

/// Build the router: `/health`, and the embedded visualiser when enabled.
pub fn router(state: AppState) -> Router {
    router_with(state, Router::new())
}

/// [`router`] plus `extra` routes (the internals websocket from `internals_ws::routes`). The
/// extra routes sit behind the same Host-header guard, CORS policy and body limit, so DNS
/// rebinding can't reach them either.
pub fn router_with(state: AppState, extra: Router) -> Router {
    let cors = net::cors_layer(&state.config);
    let mut app = Router::new()
        .route("/health", get(health))
        .merge(openai::routes())
        .merge(extra.with_state(()));
    if state.config.visualiser {
        app = app.fallback(get(asset_fallback));
    }
    let config = state.config.clone();
    app.layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(cors)
        .layer(axum::middleware::from_fn(
            move |req: axum::extract::Request, next: axum::middleware::Next| {
                net::host_guard(config.clone(), req, next)
            },
        ))
        .with_state(state)
}

/// Serve the router on an already-bound listener until the future is dropped.
pub async fn serve_listener(listener: TcpListener, state: AppState) -> Result<(), ServerError> {
    axum::serve(listener, router(state)).await?;
    Ok(())
}

/// Bind per `state.config` (loopback unless `allow_remote`) and serve.
pub async fn serve(state: AppState) -> Result<(), ServerError> {
    let listener = bind(&state.config).await?;
    tracing::info!(addr = ?listener.local_addr().ok(), "server listening");
    serve_listener(listener, state).await
}
