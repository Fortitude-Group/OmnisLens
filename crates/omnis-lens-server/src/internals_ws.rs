//! Internals websocket, contracts/internals-stream.md (T063).
//!
//! `routes(hub)` gives a router with `GET /v1/internals`; merge it into the server router.
//! The engine side plugs in through [`source::InternalsSource`]; the wire types, the binary
//! frame encoder and a fake source for tests live in the submodules.
//!
//! Rules this module keeps:
//! * every client sees every request (FR-015);
//! * a client only gets `OILT` token frames after it sends `subscribe`;
//! * the engine is told to trace only while at least one client is subscribed (FR-018);
//! * a slow client loses its oldest events and is told with `frames_dropped`, and never slows
//!   generation (events travel on a broadcast channel; sending never waits);
//! * browsers may connect only from the server's own origin or a `--cors` origin (the same rule
//!   as the HTTP API, port included), so a web page on another site cannot read the internals or
//!   steer the model;
//! * a client's `chat` waits in the API's queue, one at a time per connection, and is cancelled
//!   when the connection closes; see [`client`] for the other per-connection limits.

pub mod ablate;
mod client;
pub mod f16;
pub mod fake;
pub mod frame;
pub mod source;
pub mod wire;

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use tokio::sync::{broadcast, mpsc};

use self::client::Client;
use self::frame::{Section, encode_matrix};
use self::source::{InternalsSource, SharedEvent, SourceError, TraceEvent};
use self::wire::{ControlState, PROTOCOL_MAJOR, ServerMsg, SteeringControl};
use crate::ServerConfig;
use crate::net::request_origin_allowed;

/// Tunables. The defaults suit a local server.
#[derive(Debug, Clone)]
pub struct HubConfig {
    /// The server's settings. Browser origins are checked against them the way the HTTP API
    /// checks them: the server's own origin (host and port) and its `cors_origins`.
    pub server: ServerConfig,
    /// Largest text message a client may send.
    pub max_client_message: usize,
    /// A write that takes longer than this closes the connection.
    pub send_timeout: Duration,
    /// `lens_request`s one connection may have running at once.
    pub max_lens_in_flight: usize,
}

impl Default for HubConfig {
    fn default() -> Self {
        Self {
            server: ServerConfig::default(),
            max_client_message: 1 << 20,
            send_timeout: Duration::from_secs(10),
            max_lens_in_flight: 8,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Subscription {
    layers: HashSet<u32>,
    full_rows: bool,
}

struct HubInner {
    source: Arc<dyn InternalsSource>,
    cfg: HubConfig,
    controls: Vec<SteeringControl>,
    state_tx: broadcast::Sender<Vec<ControlState>>,
    subs: Mutex<HashMap<u64, Subscription>>,
    next_id: AtomicU64,
}

/// The shared state behind `/v1/internals`. Cheap to clone.
#[derive(Clone)]
pub struct InternalsHub(Arc<HubInner>);

impl InternalsHub {
    pub fn new(source: Arc<dyn InternalsSource>) -> Self {
        Self::with_config(source, HubConfig::default())
    }

    pub fn with_config(source: Arc<dyn InternalsSource>, cfg: HubConfig) -> Self {
        let controls = source.hello().steering_controls;
        let (state_tx, _) = broadcast::channel(16);
        Self(Arc::new(HubInner {
            source,
            cfg,
            controls,
            state_tx,
            subs: Mutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
        }))
    }

    /// Number of clients that have subscribed.
    pub fn subscriber_count(&self) -> usize {
        self.0.subs.lock().map(|s| s.len()).unwrap_or(0)
    }
}

impl HubInner {
    /// Record a client's subscription (or remove it) and tell the engine what changed.
    fn set_subscription(&self, id: u64, sub: Option<Subscription>) {
        let Ok(mut subs) = self.subs.lock() else { return };
        let before = Self::union(&subs);
        match sub {
            Some(s) => subs.insert(id, s),
            None => subs.remove(&id),
        };
        let after = Self::union(&subs);
        if before != after {
            self.source.tracing_changed(after.0, &after.1, after.2);
        }
    }

    /// `(any subscriber, sorted union of layers, any wants full rows)`.
    fn union(subs: &HashMap<u64, Subscription>) -> (bool, Vec<u32>, bool) {
        let mut layers: Vec<u32> = subs.values().flat_map(|s| s.layers.iter().copied()).collect();
        layers.sort_unstable();
        layers.dedup();
        (!subs.is_empty(), layers, subs.values().any(|s| s.full_rows))
    }

    fn clamp(&self, id: &str, strength: f32) -> Result<f32, SourceError> {
        let c = self
            .controls
            .iter()
            .find(|c| c.id == id)
            .ok_or_else(|| SourceError::UnknownControl(id.into()))?;
        if !strength.is_finite() {
            return Err(SourceError::Invalid("strength must be a finite number".into()));
        }
        Ok(strength.clamp(c.range[0], c.range[1]))
    }
}

/// `GET /v1/internals`.
pub fn routes(hub: InternalsHub) -> Router {
    Router::new().route("/v1/internals", get(upgrade)).with_state(hub)
}

/// Parse the `protocol` query value (`1` or `1.0.0`); a missing value is accepted.
fn protocol_ok(requested: Option<&str>) -> Result<(), String> {
    let Some(v) = requested else { return Ok(()) };
    let major = v.split('.').next().unwrap_or("").parse::<u16>().ok();
    match major {
        Some(m) if m == PROTOCOL_MAJOR => Ok(()),
        _ => Err(format!(
            "unsupported protocol {v}; this server speaks {}",
            wire::PROTOCOL_VERSION
        )),
    }
}

async fn upgrade(
    State(hub): State<InternalsHub>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    ws: WebSocketUpgrade,
) -> Response {
    if let Some(origin) = headers.get(header::ORIGIN) {
        let host = headers.get(header::HOST).and_then(|h| h.to_str().ok());
        let ok = origin
            .to_str()
            .is_ok_and(|o| request_origin_allowed(&hub.0.cfg.server, o, host));
        if !ok {
            return (StatusCode::FORBIDDEN, "origin not allowed").into_response();
        }
    }
    let proto = protocol_ok(q.get("protocol").map(String::as_str));
    let max = hub.0.cfg.max_client_message;
    ws.max_message_size(max)
        .on_upgrade(move |socket| connection(socket, hub.0, proto))
}

/// Write one message, closing the connection if the client will not take it in time.
async fn send(socket: &mut WebSocket, msg: Message, timeout: Duration) -> bool {
    matches!(tokio::time::timeout(timeout, socket.send(msg)).await, Ok(Ok(())))
}

async fn send_json(socket: &mut WebSocket, msg: &ServerMsg, timeout: Duration) -> bool {
    match serde_json::to_string(msg) {
        Ok(s) => send(socket, Message::Text(s.into()), timeout).await,
        Err(_) => true, // cannot happen for these types; nothing to send
    }
}

async fn connection(mut socket: WebSocket, hub: Arc<HubInner>, proto: Result<(), String>) {
    let timeout = hub.cfg.send_timeout;
    if let Err(message) = proto {
        send_json(
            &mut socket,
            &ServerMsg::error("unsupported_protocol", message),
            timeout,
        )
        .await;
        let close = CloseFrame {
            code: 1002,
            reason: "unsupported protocol".into(),
        };
        send(&mut socket, Message::Close(Some(close)), timeout).await;
        return;
    }
    let id = hub.next_id.fetch_add(1, Ordering::Relaxed);
    let mut events = hub.source.events();
    let mut states = hub.state_tx.subscribe();
    if !send_json(&mut socket, &hub.source.hello().into_message(), timeout).await {
        return;
    }
    let (out_tx, mut out_rx) = mpsc::channel::<ServerMsg>(64);
    let mut client = Client::new(id, out_tx);

    loop {
        let alive = tokio::select! {
            incoming = socket.recv() => match incoming {
                None | Some(Err(_)) | Some(Ok(Message::Close(_))) => false,
                Some(Ok(Message::Text(t))) => match client.handle(&hub, &t) {
                    Some(reply) => send_json(&mut socket, &reply, timeout).await,
                    None => true,
                },
                Some(Ok(_)) => true, // binary from a client is ignored; ping/pong is automatic
            },
            ev = events.recv() => match ev {
                Ok(e) => forward(&mut socket, &e, client.sub.as_ref(), timeout).await,
                Err(broadcast::error::RecvError::Lagged(n)) => {
                    send_json(&mut socket, &ServerMsg::FramesDropped { count: n }, timeout).await
                }
                Err(broadcast::error::RecvError::Closed) => false,
            },
            st = states.recv() => match st {
                Ok(controls) => send_json(&mut socket, &ServerMsg::SteeringState { controls }, timeout).await,
                Err(broadcast::error::RecvError::Lagged(_)) => true,
                Err(broadcast::error::RecvError::Closed) => false,
            },
            Some(msg) = out_rx.recv() => send_json(&mut socket, &msg, timeout).await,
        };
        if !alive {
            break;
        }
    }
    client.close();
    hub.set_subscription(id, None);
}

/// Send one event to one client, honouring its subscription.
async fn forward(
    socket: &mut WebSocket,
    ev: &SharedEvent,
    sub: Option<&Subscription>,
    timeout: Duration,
) -> bool {
    match &**ev {
        TraceEvent::RequestStart(s) => {
            let m = ServerMsg::RequestStart {
                request_id: s.request_id.clone(),
                source: s.source,
                context_tokens: s.context_tokens.clone(),
                prompt_len: s.prompt_len,
            };
            send_json(socket, &m, timeout).await
        }
        TraceEvent::RequestEnd(e) => {
            let m = ServerMsg::RequestEnd {
                request_id: e.request_id.clone(),
                finish_reason: e.finish_reason,
                tokens: e.tokens,
                ttft_ms: e.ttft_ms,
                tok_per_s: e.tok_per_s,
            };
            send_json(socket, &m, timeout).await
        }
        TraceEvent::Prefill(p) => {
            let wanted = sub.is_some_and(|s| s.full_rows && s.layers.contains(&p.layer));
            if !wanted {
                return true;
            }
            let m = ServerMsg::PrefillAttention {
                request_id: p.request_id.clone(),
                layer: p.layer,
                head: p.head.clone(),
            };
            send_json(socket, &m, timeout).await
                && send(socket, Message::Binary(encode_matrix(&p.f16).into()), timeout).await
        }
        TraceEvent::Token(t) => {
            let Some(s) = sub else { return true };
            let bytes = t.encode_with(|sec| match sec {
                Section::AttnTopk { layer, .. } | Section::AttnGate { layer, .. } => {
                    s.layers.contains(&u32::from(*layer))
                }
                _ => true,
            });
            send(socket, Message::Binary(bytes.into()), timeout).await
        }
    }
}
