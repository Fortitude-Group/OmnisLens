//! Per-connection limits on the internals websocket (security review T105): one chat at a time,
//! cancelled when the connection closes; a cap on lens requests in flight; replies the
//! connection writes itself never wait on its own channel. Plus the visualiser's chats sharing
//! the API's queue.

mod common;

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use futures::{SinkExt, StreamExt};
use omnis_lens_server::engine::{GenerateRequest, MockEngine, Prompt, RequestSource, Sampling};
use omnis_lens_server::internals_ws::fake::FakeSource;
use omnis_lens_server::internals_ws::wire::{ClientMsg, ServerMsg};
use omnis_lens_server::internals_ws::{HubConfig, InternalsHub, routes};
use omnis_lens_server::openai::JobMsg;
use omnis_lens_server::{AppState, ServerConfig, bind, serve_listener};
use serde_json::json;
use tokio::net::TcpStream;
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};

const T: Duration = Duration::from_secs(5);
type Ws = WebSocketStream<MaybeTlsStream<TcpStream>>;

async fn start(source: Arc<FakeSource>, cfg: HubConfig) -> SocketAddr {
    let hub = InternalsHub::with_config(source, cfg);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, routes(hub)).await;
    });
    addr
}

async fn connect(addr: SocketAddr) -> Ws {
    let mut ws = timeout(T, connect_async(format!("ws://{addr}/v1/internals")))
        .await
        .unwrap()
        .unwrap()
        .0;
    assert!(matches!(next_json(&mut ws).await, ServerMsg::Hello { .. }));
    ws
}

async fn next_json(ws: &mut Ws) -> ServerMsg {
    loop {
        match timeout(T, ws.next())
            .await
            .expect("timed out waiting for a frame")
        {
            Some(Ok(Message::Text(t))) => {
                return serde_json::from_str(&t).unwrap_or_else(|e| panic!("{e}: {t}"));
            }
            Some(Ok(Message::Ping(_) | Message::Pong(_))) => continue,
            other => panic!("expected text, got {other:?}"),
        }
    }
}

async fn send(ws: &mut Ws, v: serde_json::Value) {
    timeout(T, ws.send(Message::Text(v.to_string().into())))
        .await
        .unwrap()
        .unwrap();
}

async fn eventually(what: &str, f: impl Fn() -> bool) {
    for _ in 0..500 {
        if f() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("timed out waiting for {what}");
}

fn chat() -> serde_json::Value {
    json!({"type":"chat","messages":[{"role":"user","content":"hi"}],"max_tokens":8})
}

#[tokio::test]
async fn one_chat_per_connection_and_closing_cancels_it() {
    let src = FakeSource::new(64);
    src.hold_chats();
    let addr = start(src.clone(), HubConfig::default()).await;
    let mut ws = connect(addr).await;
    send(&mut ws, chat()).await;
    eventually("the first chat to start", || src.chats().len() == 1).await;
    send(&mut ws, chat()).await;
    match next_json(&mut ws).await {
        ServerMsg::Error { code, message, .. } => {
            assert_eq!(code, "busy");
            assert!(message.contains("already running"), "{message}");
        }
        other => panic!("expected a busy error, got {other:?}"),
    }
    assert_eq!(src.chats().len(), 1, "the second chat never reached the source");

    // Another connection has its own allowance.
    let mut other = connect(addr).await;
    send(&mut other, chat()).await;
    eventually("the other connection's chat", || src.chats().len() == 2).await;

    ws.close(None).await.unwrap();
    eventually("the closed connection's chat to be cancelled", || {
        src.chats_cancelled() == 1
    })
    .await;
    drop(other);
    eventually("both chats to be cancelled", || src.chats_cancelled() == 2).await;
}

#[tokio::test]
async fn lens_requests_in_flight_are_capped_per_connection() {
    let src = FakeSource::new(64);
    src.hold_lens();
    let cfg = HubConfig {
        max_lens_in_flight: 2,
        ..HubConfig::default()
    };
    let mut ws = connect(start(src, cfg).await).await;
    for index in 0..3 {
        let m = ClientMsg::LensRequest {
            request_id: "r1".into(),
            index,
            layer: 0,
        };
        send(&mut ws, serde_json::to_value(&m).unwrap()).await;
    }
    match next_json(&mut ws).await {
        ServerMsg::Error {
            code,
            request_id,
            index,
            ..
        } => {
            assert_eq!(code, "busy");
            assert_eq!(request_id.as_deref(), Some("r1"));
            assert_eq!(index, Some(2));
        }
        other => panic!("expected a busy error, got {other:?}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_flood_of_bad_messages_gets_every_reply_without_wedging() {
    // Each bad message is answered at once. These replies used to go through the connection's
    // own 64-slot channel from inside the loop that drains it, which could wedge the socket.
    const N: usize = 400;
    let mut ws = connect(start(FakeSource::new(64), HubConfig::default()).await).await;
    for _ in 0..N {
        ws.feed(Message::Text("{not json".into())).await.unwrap();
    }
    timeout(T, ws.flush()).await.unwrap().unwrap();
    for i in 0..N {
        match next_json(&mut ws).await {
            ServerMsg::Error { code, .. } => assert_eq!(code, "bad_message", "reply {i}"),
            other => panic!("reply {i}: {other:?}"),
        }
    }
}

fn request() -> GenerateRequest {
    GenerateRequest {
        prompt: Prompt::Raw("hello".into()),
        max_tokens: Some(4),
        sampling: Sampling::default(),
        stop: Vec::new(),
        enable_thinking: None,
        steering: Vec::new(),
    }
}

#[tokio::test]
async fn visualiser_chats_share_the_api_queue_and_its_limit() {
    let engine = Arc::new(MockEngine::new().with_delay(Duration::from_millis(30)));
    let config = ServerConfig {
        port: 0,
        ..ServerConfig::default()
    };
    let listener = bind(&config).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let state = AppState::new(config, "mock-model", "test-gpu").with_engine(engine, 1);
    let api = state.api.clone().unwrap();
    tokio::spawn(async move {
        let _ = serve_listener(listener, state).await;
    });

    // A visualiser chat holds the only slot, so the API is busy and so is a second chat.
    let mut first = api.submit_as(request(), RequestSource::Visualiser).unwrap();
    assert!(api.submit_as(request(), RequestSource::Visualiser).is_err());
    let mut r = common::Http::post(addr, "/v1/chat/completions", &common::chat("hi")).await;
    assert_eq!(r.status, 503);
    assert_eq!(r.json().await["error"]["code"], "server_busy");

    // It runs to the end, then the slot is free again.
    let done = timeout(T, async {
        while let Some(m) = first.rx.recv().await {
            if let JobMsg::Done(d) = m {
                return d;
            }
        }
        panic!("no Done");
    })
    .await
    .unwrap();
    assert!(done.is_ok(), "{done:?}");
    drop(first);
    let again = timeout(T, async {
        loop {
            if let Ok(s) = api.submit_as(request(), RequestSource::Visualiser) {
                return s;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    // Dropping the guard cancels the request and frees the slot.
    drop(again);
    timeout(T, async {
        while api.submit_as(request(), RequestSource::Api).is_err() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
}

/// Each ablated token is a forward pass outside the API queue, so one request may ask for at
/// most `MAX_ABLATED` of them.
#[tokio::test]
async fn an_ablation_past_the_cap_is_refused() {
    use omnis_lens_server::internals_ws::ablate::MAX_ABLATED;
    use omnis_lens_server::internals_ws::source::AblationInputs;
    let src = FakeSource::new(64);
    let n = MAX_ABLATED as u32 + 1;
    src.register_request(
        "big",
        AblationInputs {
            context_ids: (0..n).collect(),
            answer_ids: vec![9],
            eos_id: 1,
            max_new_tokens: 8,
        },
    );
    let mut ws = connect(start(src, HubConfig::default()).await).await;
    let all: Vec<u32> = (0..n).collect();
    send(
        &mut ws,
        json!({"type": "ablate", "request_id": "big", "token_indexes": all}),
    )
    .await;
    assert!(matches!(next_json(&mut ws).await, ServerMsg::Error { code, .. } if code == "invalid_request"));
}
