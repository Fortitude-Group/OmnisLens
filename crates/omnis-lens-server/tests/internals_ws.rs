//! Tests for the internals websocket (T063), through a real socket with a tokio-tungstenite
//! client. The golden frames under `web/visualiser/test/fixtures/` are the byte-exact wire
//! format the TypeScript client is tested against; regenerate them with `UPDATE_GOLDEN=1`.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use futures::{SinkExt, StreamExt};
use omnis_lens_server::ServerConfig;
use omnis_lens_server::internals_ws::fake::{FakeSource, fake_weight};
use omnis_lens_server::internals_ws::frame::{
    self, DecodedTrace, FINAL_TOPK, LENS_IDS, Section, TokenTrace, request_hash,
};
use omnis_lens_server::internals_ws::source::{AblationInputs, TraceEvent};
use omnis_lens_server::internals_ws::wire::{ClientMsg, ServerMsg};
use omnis_lens_server::internals_ws::{HubConfig, InternalsHub, routes};
use serde_json::{Value, json};
use tokio::net::TcpStream;
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::{self, Message};
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};

const T: Duration = Duration::from_secs(5);
type Ws = WebSocketStream<MaybeTlsStream<TcpStream>>;

async fn start(source: Arc<FakeSource>, cfg: HubConfig) -> SocketAddr {
    start_hub(source, cfg).await.0
}

async fn start_hub(source: Arc<FakeSource>, cfg: HubConfig) -> (SocketAddr, InternalsHub) {
    let hub = InternalsHub::with_config(source, cfg);
    let served = hub.clone();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, routes(served)).await;
    });
    (addr, hub)
}

async fn wait_subscribers(hub: &InternalsHub, n: usize) {
    for _ in 0..200 {
        if hub.subscriber_count() == n {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("expected {n} subscribers, saw {}", hub.subscriber_count());
}

async fn connect_with(addr: SocketAddr, query: &str, origin: Option<&str>) -> Result<Ws, tungstenite::Error> {
    let mut req = format!("ws://{addr}/v1/internals{query}")
        .into_client_request()
        .unwrap();
    if let Some(o) = origin {
        req.headers_mut().insert("origin", o.parse().unwrap());
    }
    Ok(timeout(T, connect_async(req))
        .await
        .expect("connect timed out")?
        .0)
}

async fn connect(addr: SocketAddr) -> Ws {
    connect_with(addr, "?protocol=1.0.0", None).await.unwrap()
}

async fn next(ws: &mut Ws) -> Message {
    loop {
        match timeout(T, ws.next())
            .await
            .expect("timed out waiting for a frame")
        {
            Some(Ok(Message::Ping(_) | Message::Pong(_))) => continue,
            Some(Ok(m)) => return m,
            other => panic!("socket ended: {other:?}"),
        }
    }
}

async fn next_json(ws: &mut Ws) -> ServerMsg {
    match next(ws).await {
        Message::Text(t) => serde_json::from_str(&t).unwrap_or_else(|e| panic!("{e}: {t}")),
        other => panic!("expected text, got {other:?}"),
    }
}

async fn next_binary(ws: &mut Ws) -> Vec<u8> {
    match next(ws).await {
        Message::Binary(b) => b.to_vec(),
        other => panic!("expected binary, got {other:?}"),
    }
}

async fn say(ws: &mut Ws, m: &ClientMsg) {
    let s = serde_json::to_string(m).unwrap();
    timeout(T, ws.send(Message::Text(s.into())))
        .await
        .unwrap()
        .unwrap();
}

async fn subscribe(ws: &mut Ws, layers: &[u32], full_rows: bool) {
    say(
        ws,
        &ClientMsg::Subscribe {
            attention_layers: layers.to_vec(),
            full_rows,
        },
    )
    .await;
}

/// Wait until the fake has seen `n` tracing calls (the server handles `subscribe` async).
async fn wait_calls(src: &FakeSource, n: usize) {
    for _ in 0..200 {
        if src.tracing_calls().len() >= n {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("expected {n} tracing calls, saw {:?}", src.tracing_calls());
}

// ------------------------------------------------------------------ golden frames

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../web/visualiser/test/fixtures")
}

fn golden_trace() -> TokenTrace {
    let mut ids = [0u32; LENS_IDS];
    for (i, id) in ids.iter_mut().enumerate() {
        *id = 100 + i as u32;
    }
    let layers = (0..2)
        .map(|l| std::array::from_fn(|k| (k as f32) * 0.5 - 2.0 + l as f32))
        .collect();
    let entries =
        std::array::from_fn::<_, FINAL_TOPK, _>(|k| (100 + k as u32, 1.0 / (1u32 << (k.min(8) + 1)) as f32));
    TokenTrace {
        request_id: "req-golden".into(),
        index: 7,
        token_id: 1234,
        t_ms: 12.5,
        sections: vec![
            Section::AttnTopk {
                layer: 3,
                heads: vec![vec![(0, 0.5), (4, 0.25)], vec![(1, 0.75)]],
            },
            Section::AttnGate {
                layer: 3,
                gates: vec![0.5, 0.25],
            },
            Section::Memory {
                layer: 0,
                heads: vec![[0.5, 0.25, 1.0, 2.0, 4.0, 0.125], [0.75, 0.0, 0.5, 1.5, 3.0, 1.0]],
            },
            Section::Lens { ids, layers },
            Section::FinalTopk { entries },
            Section::Text("Hello \u{e9}".into()),
        ],
    }
}

fn section_json(s: &Section) -> Value {
    match s {
        Section::AttnTopk { layer, heads } => json!({"kind":"attn_topk","layer":layer,
            "heads": heads.iter().map(|h| h.iter().map(|(p,w)| json!({"pos":p,"w":w})).collect::<Vec<_>>()).collect::<Vec<_>>()}),
        Section::AttnGate { layer, gates } => json!({"kind":"attn_gate","layer":layer,"gates":gates}),
        Section::Memory { layer, heads } => json!({"kind":"memory","layer":layer,
            "heads": heads.iter().map(|h| json!({"decay":h[0],"write":h[1],"surprise":h[2],"write_norm":h[3],"state_norm":h[4],"out_gate":h[5]})).collect::<Vec<_>>()}),
        Section::Lens { ids, layers } => json!({"kind":"lens","ids":ids,"layers":layers}),
        Section::FinalTopk { entries } => json!({"kind":"final_topk",
            "entries": entries.iter().map(|(id,p)| json!({"id":id,"prob":p})).collect::<Vec<_>>()}),
        Section::Text(t) => json!({"kind":"text","text":t}),
    }
}

fn expected_json(d: &DecodedTrace, request_id: &str) -> Value {
    json!({
        "request_id": request_id,
        "request_hash": format!("{:016x}", d.request_hash),
        "major": d.major, "flags": d.flags, "index": d.index, "token_id": d.token_id, "t_ms": d.t_ms,
        "sections": d.sections.iter().map(section_json).collect::<Vec<_>>(),
    })
}

fn matrix_f16() -> Vec<u16> {
    // 3 x 3 causal rows: row q spreads weight evenly over keys 0..=q.
    let mut v = Vec::new();
    for q in 0..3u32 {
        for k in 0..3u32 {
            v.push(if k <= q {
                frame_f16(1.0 / (q + 1) as f32)
            } else {
                0
            });
        }
    }
    v
}

fn frame_f16(v: f32) -> u16 {
    omnis_lens_server::internals_ws::f16::f32_to_f16(v)
}

fn check_golden(name: &str, bytes: &[u8]) {
    let path = fixtures().join(name);
    if std::env::var_os("UPDATE_GOLDEN").is_some() {
        std::fs::create_dir_all(fixtures()).unwrap();
        std::fs::write(&path, bytes).unwrap();
    }
    let want =
        std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e} (run with UPDATE_GOLDEN=1)", path.display()));
    // A Windows checkout may turn the JSON files' line endings into CRLF; the bytes still match.
    let norm = |b: &[u8]| -> Vec<u8> {
        if name.ends_with(".json") {
            b.iter().copied().filter(|c| *c != b'\r').collect()
        } else {
            b.to_vec()
        }
    };
    assert_eq!(norm(bytes), norm(&want), "{name} differs from the golden file");
}

#[test]
fn golden_frames_match_the_files_the_client_is_tested_with() {
    let trace = golden_trace();
    let bytes = trace.encode();
    check_golden("token_trace.bin", &bytes);
    let decoded = frame::decode(&bytes).unwrap();
    let expected = serde_json::to_vec_pretty(&expected_json(&decoded, "req-golden")).unwrap();
    check_golden("token_trace.expected.json", &expected);
    check_golden("prefill_matrix.bin", &frame::encode_matrix(&matrix_f16()));

    let hello = FakeSource::hello_message().into_message();
    check_golden(
        "hello.json",
        serde_json::to_string_pretty(&hello).unwrap().as_bytes(),
    );
    assert_eq!(decoded.request_hash, request_hash("req-golden"));
    assert_eq!(&bytes[0..4], b"OILT");
    assert_eq!(
        bytes.len(),
        32 + (8 + 2 * 256) + (8 + 4) + (8 + 24) + (8 + 64 + 2 * 32) + (8 + 128) + (8 + 8)
    );
}

// ------------------------------------------------------------------ behaviour

#[tokio::test]
async fn hello_first_with_protocol_model_and_controls() {
    let src = FakeSource::new(64);
    let mut ws = connect(start(src, HubConfig::default()).await).await;
    match next_json(&mut ws).await {
        ServerMsg::Hello {
            protocol,
            model,
            device,
            steering_controls,
        } => {
            assert_eq!(protocol, "1.0.0");
            assert_eq!(model.n_layers, 24);
            assert_eq!(model.layer_kinds.len(), 24);
            assert_eq!(model.layer_kinds[3], "full_attention");
            assert_eq!(device.backend, "fake");
            assert_eq!(steering_controls.len(), 2);
        }
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn unsupported_major_version_gets_an_error_then_close() {
    let src = FakeSource::new(64);
    let addr = start(src, HubConfig::default()).await;
    let mut ws = connect_with(addr, "?protocol=2.0.0", None).await.unwrap();
    match next_json(&mut ws).await {
        ServerMsg::Error { code, .. } => assert_eq!(code, "unsupported_protocol"),
        other => panic!("{other:?}"),
    }
    match timeout(T, ws.next()).await.unwrap() {
        Some(Ok(Message::Close(_))) | None | Some(Err(_)) => {}
        other => panic!("expected close, got {other:?}"),
    }
    // A matching major with a different minor is fine.
    let mut ok = connect_with(addr, "?protocol=1.7.3", None).await.unwrap();
    assert!(matches!(next_json(&mut ok).await, ServerMsg::Hello { .. }));
}

#[tokio::test]
async fn foreign_browser_origins_are_refused() {
    // The hub knows the server's port, so another local port is another origin.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let cfg = HubConfig {
        server: ServerConfig {
            port: addr.port(),
            cors_origins: vec!["https://lens.example".into()],
            ..ServerConfig::default()
        },
        ..HubConfig::default()
    };
    let hub = InternalsHub::with_config(FakeSource::new(64), cfg);
    tokio::spawn(async move {
        let _ = axum::serve(listener, routes(hub)).await;
    });
    for bad in [
        "https://evil.example",
        "http://localhost:3000",
        "http://localhost",
        "null",
    ] {
        let err = connect_with(addr, "", Some(bad)).await.unwrap_err();
        assert!(
            matches!(err, tungstenite::Error::Http(ref r) if r.status() == 403),
            "{bad}: {err:?}"
        );
    }
    let port = addr.port();
    for good in [
        format!("http://localhost:{port}"),
        format!("http://127.0.0.1:{port}"),
        "https://lens.example".to_string(),
    ] {
        let mut ok = connect_with(addr, "", Some(&good))
            .await
            .unwrap_or_else(|e| panic!("{good}: {e}"));
        assert!(matches!(next_json(&mut ok).await, ServerMsg::Hello { .. }));
    }
}

#[tokio::test]
async fn a_request_streams_in_order_and_every_client_sees_it() {
    let src = FakeSource::new(256);
    let (addr, hub) = start_hub(src.clone(), HubConfig::default()).await;
    let (mut a, mut b) = (connect(addr).await, connect(addr).await);
    next_json(&mut a).await;
    next_json(&mut b).await;
    subscribe(&mut a, &[11], true).await;
    subscribe(&mut b, &[], false).await; // b wants no attention layers and no matrices
    wait_subscribers(&hub, 2).await;

    let events = FakeSource::demo_request("r1", &["<|im_start|>", "Hi", "there"], &["Hello", " you"]);
    for e in events {
        src.emit(e);
    }

    // Client a: start, prefill (json + matrix), two token frames, end.
    assert!(matches!(
        next_json(&mut a).await,
        ServerMsg::RequestStart { prompt_len: 3, .. }
    ));
    match next_json(&mut a).await {
        ServerMsg::PrefillAttention {
            layer, request_id, ..
        } => {
            assert_eq!((layer, request_id.as_str()), (11, "r1"));
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(next_binary(&mut a).await.len(), 3 * 3 * 2);
    for want in [3u32, 4] {
        let d = frame::decode(&next_binary(&mut a).await).unwrap();
        assert_eq!((d.index, d.request_hash), (want, request_hash("r1")));
        let layers: Vec<u16> = d
            .sections
            .iter()
            .filter_map(|s| match s {
                Section::AttnTopk { layer, .. } => Some(*layer),
                _ => None,
            })
            .collect();
        assert_eq!(
            layers,
            vec![11],
            "only the subscribed full-attention layer is sent"
        );
        assert!(d.sections.iter().any(|s| matches!(s, Section::Memory { .. })));
    }
    assert!(matches!(
        next_json(&mut a).await,
        ServerMsg::RequestEnd { tokens: 2, .. }
    ));

    // Client b sees the request too, but no matrix and no attention sections.
    assert!(matches!(next_json(&mut b).await, ServerMsg::RequestStart { .. }));
    let d = frame::decode(&next_binary(&mut b).await).unwrap();
    assert!(
        !d.sections
            .iter()
            .any(|s| matches!(s, Section::AttnTopk { .. } | Section::AttnGate { .. }))
    );
    next_binary(&mut b).await;
    assert!(matches!(next_json(&mut b).await, ServerMsg::RequestEnd { .. }));
}

#[tokio::test]
async fn an_unsubscribed_client_gets_json_events_but_no_trace_frames() {
    let src = FakeSource::new(64);
    let mut ws = connect(start(src.clone(), HubConfig::default()).await).await;
    next_json(&mut ws).await;
    for e in FakeSource::demo_request("r2", &["a", "b"], &["x"]) {
        src.emit(e);
    }
    assert!(matches!(next_json(&mut ws).await, ServerMsg::RequestStart { .. }));
    assert!(matches!(next_json(&mut ws).await, ServerMsg::RequestEnd { .. }));
    assert!(src.tracing_calls().is_empty(), "no subscriber, no tracing");
}

#[tokio::test]
async fn tracing_runs_only_while_someone_is_subscribed() {
    let src = FakeSource::new(64);
    let addr = start(src.clone(), HubConfig::default()).await;
    let mut a = connect(addr).await;
    next_json(&mut a).await;
    subscribe(&mut a, &[7, 3], true).await;
    wait_calls(&src, 1).await;
    let mut b = connect(addr).await;
    next_json(&mut b).await;
    subscribe(&mut b, &[11], false).await;
    wait_calls(&src, 2).await;
    let calls = src.tracing_calls();
    assert_eq!(
        (calls[0].active, calls[0].layers.clone(), calls[0].full_rows),
        (true, vec![3, 7], true)
    );
    assert_eq!(calls[1].layers, vec![3, 7, 11]);
    a.close(None).await.ok();
    drop(a);
    wait_calls(&src, 3).await;
    assert_eq!(src.tracing_calls()[2].layers, vec![11]);
    drop(b);
    wait_calls(&src, 4).await;
    assert!(
        !src.tracing_active(),
        "the last subscriber leaving switches tracing off"
    );
}

#[tokio::test]
async fn steer_is_clamped_and_broadcast_to_every_client() {
    let src = FakeSource::new(64);
    let addr = start(src.clone(), HubConfig::default()).await;
    let (mut a, mut b) = (connect(addr).await, connect(addr).await);
    next_json(&mut a).await;
    next_json(&mut b).await;
    say(
        &mut a,
        &ClientMsg::Steer {
            id: "brevity".into(),
            strength: 99.0,
        },
    )
    .await;
    for ws in [&mut a, &mut b] {
        match next_json(ws).await {
            ServerMsg::SteeringState { controls } => {
                assert_eq!(controls[0].id, "brevity");
                assert_eq!(controls[0].strength, 4.0, "clamped to the range maximum");
            }
            other => panic!("{other:?}"),
        }
    }
    say(
        &mut b,
        &ClientMsg::Steer {
            id: "brevity".into(),
            strength: 0.0,
        },
    )
    .await;
    assert!(
        matches!(next_json(&mut a).await, ServerMsg::SteeringState { controls } if controls[0].strength == 0.0)
    );
    say(
        &mut a,
        &ClientMsg::Steer {
            id: "nope".into(),
            strength: 1.0,
        },
    )
    .await;
    assert!(matches!(next_json(&mut a).await, ServerMsg::Error { code, .. } if code == "unknown_control"));
    assert_eq!(src.strengths()[0].strength, 0.0);
}

#[tokio::test]
async fn lens_request_replies_or_reports_eviction() {
    let src = FakeSource::new(64);
    src.register_request(
        "r3",
        AblationInputs {
            context_ids: vec![1],
            answer_ids: vec![2],
            eos_id: 0,
            max_new_tokens: 8,
        },
    );
    src.evict("r3", 5);
    let mut ws = connect(start(src, HubConfig::default()).await).await;
    next_json(&mut ws).await;
    say(
        &mut ws,
        &ClientMsg::LensRequest {
            request_id: "r3".into(),
            index: 9,
            layer: 23,
        },
    )
    .await;
    match next_json(&mut ws).await {
        ServerMsg::LensFull {
            request_id,
            index,
            layer,
            top,
        } => {
            assert_eq!((request_id.as_str(), index, layer), ("r3", 9, 23));
            assert!(top[0].prob > top[1].prob);
        }
        other => panic!("{other:?}"),
    }
    say(
        &mut ws,
        &ClientMsg::LensRequest {
            request_id: "r3".into(),
            index: 5,
            layer: 10,
        },
    )
    .await;
    match next_json(&mut ws).await {
        ServerMsg::Error {
            code,
            request_id,
            index,
            ..
        } => {
            assert_eq!(code, "trace_evicted");
            assert_eq!((request_id.as_deref(), index), (Some("r3"), Some(5)));
        }
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn ablate_scores_each_prompt_token_like_the_typescript_engine() {
    let src = FakeSource::new(64);
    // Weights are id % 5 * 0.5: ids 3, 5, 7 weigh 1.5, 0.0, 1.0.
    src.register_request(
        "r4",
        AblationInputs {
            context_ids: vec![3, 5, 7],
            answer_ids: vec![9, 9],
            eos_id: 1,
            max_new_tokens: 8,
        },
    );
    let mut ws = connect(start(src, HubConfig::default()).await).await;
    next_json(&mut ws).await;
    say(
        &mut ws,
        &ClientMsg::Ablate {
            request_id: "r4".into(),
            token_indexes: vec![0, 1, 2, 2],
        },
    )
    .await;
    match next_json(&mut ws).await {
        ServerMsg::AblationResult {
            request_id,
            base_logp,
            tokens,
        } => {
            assert_eq!(request_id, "r4");
            // The answer is shorter than max_new_tokens, so the stop token is scored too.
            assert_eq!(
                base_logp,
                fake_weight(3) + fake_weight(5) + fake_weight(7) - 2.0 * 3.0
            );
            let drops: Vec<(u32, f64)> = tokens.iter().map(|t| (t.index, t.drop)).collect();
            assert_eq!(
                drops,
                vec![(0, 1.5), (1, 0.0), (2, 1.0)],
                "duplicates scored once"
            );
        }
        other => panic!("{other:?}"),
    }
    say(
        &mut ws,
        &ClientMsg::Ablate {
            request_id: "r4".into(),
            token_indexes: vec![9],
        },
    )
    .await;
    assert!(matches!(next_json(&mut ws).await, ServerMsg::Error { code, .. } if code == "invalid_request"));
    say(
        &mut ws,
        &ClientMsg::Ablate {
            request_id: "ghost".into(),
            token_indexes: vec![0],
        },
    )
    .await;
    assert!(matches!(next_json(&mut ws).await, ServerMsg::Error { code, .. } if code == "unknown_request"));
}

#[tokio::test]
async fn chat_goes_to_the_source_and_bad_input_is_an_error_not_a_crash() {
    let src = FakeSource::new(64);
    let mut ws = connect(start(src.clone(), HubConfig::default()).await).await;
    next_json(&mut ws).await;
    let chat = json!({"type":"chat","messages":[{"role":"user","content":"hi"}],"max_tokens":8});
    ws.send(Message::Text(chat.to_string().into())).await.unwrap();
    ws.send(Message::Text("{not json".into())).await.unwrap();
    assert!(matches!(next_json(&mut ws).await, ServerMsg::Error { code, .. } if code == "bad_message"));
    // One chat runs at a time per connection, so the bad one goes on its own connection.
    let mut other = connect(start(src.clone(), HubConfig::default()).await).await;
    next_json(&mut other).await;
    other
        .send(Message::Text(json!({"type":"chat"}).to_string().into()))
        .await
        .unwrap();
    assert!(
        matches!(next_json(&mut other).await, ServerMsg::Error { code, .. } if code == "invalid_request")
    );
    let chats = src.chats();
    assert_eq!(chats.len(), 1);
    assert_eq!(chats[0]["max_tokens"], 8);
    assert!(!chats[0].contains_key("type"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_slow_client_is_told_how_many_frames_it_missed() {
    const N: u64 = 3000;
    let src = FakeSource::new(4); // a tiny buffer, so a burst outruns the connection task
    let mut ws = connect(start(src.clone(), HubConfig::default()).await).await;
    next_json(&mut ws).await;
    subscribe(&mut ws, &[], false).await;
    wait_calls(&src, 1).await;
    let started = std::time::Instant::now();
    for i in 0..N {
        src.emit(TraceEvent::Token(TokenTrace {
            request_id: "burst".into(),
            index: i as u32,
            token_id: 1,
            t_ms: 0.0,
            sections: vec![Section::Text("x".into())],
        }));
    }
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "emitting must never wait on a client"
    );
    let (mut got, mut dropped) = (0u64, 0u64);
    while got + dropped < N {
        match next(&mut ws).await {
            Message::Binary(_) => got += 1,
            Message::Text(t) => match serde_json::from_str::<ServerMsg>(&t).unwrap() {
                ServerMsg::FramesDropped { count } => dropped += count,
                other => panic!("{other:?}"),
            },
            other => panic!("{other:?}"),
        }
    }
    assert_eq!(got + dropped, N);
    assert!(
        dropped > 0,
        "a buffer of 4 against a burst of {N} must drop frames"
    );
}

/// Not a test: serves the fake source so the visualiser can be developed against it.
/// `OIL_FAKE_PORT=8765 cargo test -p omnis-lens-server --test internals_ws serve_fake -- --ignored --nocapture`
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "long-running dev server"]
async fn serve_fake_for_the_visualiser() {
    let port: u16 = std::env::var("OIL_FAKE_PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(8765);
    let src = FakeSource::new(512);
    let hub = InternalsHub::new(src.clone());
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await.unwrap();
    println!("fake internals on ws://127.0.0.1:{port}/v1/internals");
    let feeder = src.clone();
    tokio::spawn(async move {
        let words = [
            "<|im_start|>",
            "user",
            "Explain",
            "why",
            "the",
            "sky",
            "is",
            "blue",
            "briefly",
            "<|im_end|>",
        ];
        let answer = [
            "Sunlight",
            " scatters",
            " off",
            " air",
            " molecules",
            ",",
            " and",
            " blue",
            " light",
            " scatters",
            " most",
            ".",
        ];
        let mut n = 0;
        loop {
            if feeder.tracing_active() {
                n += 1;
                let id = format!("demo-{n}");
                feeder.register_request(
                    &id,
                    AblationInputs {
                        context_ids: (0..10).map(|i| 1000 + i).collect(),
                        answer_ids: (0..12).map(|i| 2000 + i).collect(),
                        eos_id: 1,
                        max_new_tokens: 48,
                    },
                );
                for e in FakeSource::demo_request(&id, &words, &answer) {
                    let token = matches!(e, TraceEvent::Token(_));
                    feeder.emit(e);
                    if token {
                        tokio::time::sleep(Duration::from_millis(60)).await;
                    }
                }
                tokio::time::sleep(Duration::from_secs(6)).await;
            } else {
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
        }
    });
    let app = routes(hub);
    axum::serve(listener, app).await.unwrap();
}
