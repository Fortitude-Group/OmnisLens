//! `oil serve` composes the API router with the internals websocket. The internals route must
//! sit behind the same Host-header guard as the API, so a DNS-rebinding page can't open it.

use std::time::Duration;

use omnis_lens_server::internals_ws::fake::FakeSource;
use omnis_lens_server::internals_ws::{self, InternalsHub};
use omnis_lens_server::{AppState, ServerConfig, router_with};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

/// Sends a websocket upgrade for `/v1/internals` with the given Host and returns the status line.
async fn upgrade_status(port: u16, host: &str) -> String {
    let mut s = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    let req = format!(
        "GET /v1/internals HTTP/1.1\r\nHost: {host}\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n\
         Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
    );
    s.write_all(req.as_bytes()).await.unwrap();
    let mut buf = vec![0u8; 512];
    let n = tokio::time::timeout(Duration::from_secs(10), s.read(&mut buf))
        .await
        .expect("a reply within 10 s")
        .unwrap();
    String::from_utf8_lossy(&buf[..n])
        .lines()
        .next()
        .unwrap_or("")
        .to_string()
}

#[tokio::test]
async fn internals_route_refuses_a_foreign_host() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let config = ServerConfig {
        port,
        ..ServerConfig::default()
    };
    let hub = InternalsHub::new(FakeSource::new(64));
    let app = router_with(AppState::new(config, "m", "g"), internals_ws::routes(hub));
    let server = tokio::spawn(async move { axum::serve(listener, app).await });

    let foreign = upgrade_status(port, "evil.example").await;
    assert!(foreign.contains(" 403"), "foreign Host: {foreign}");
    let local = upgrade_status(port, &format!("127.0.0.1:{port}")).await;
    assert!(local.contains(" 101"), "loopback Host upgrades: {local}");
    server.abort();
}
