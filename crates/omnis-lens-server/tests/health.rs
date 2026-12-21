use std::time::Duration;

use omnis_lens_server::{AppState, ServerConfig, ServerError, bind, serve_listener};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

async fn start(config: ServerConfig) -> std::net::SocketAddr {
    let listener = bind(&config).await.expect("bind");
    let addr = listener.local_addr().unwrap();
    let state = AppState::new(config, "qwen-test", "test-gpu");
    tokio::spawn(async move {
        let _ = serve_listener(listener, state).await;
    });
    addr
}

async fn request(addr: std::net::SocketAddr, raw: &str) -> String {
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(raw.as_bytes()).await.unwrap();
    let mut out = Vec::new();
    tokio::time::timeout(Duration::from_secs(5), s.read_to_end(&mut out))
        .await
        .expect("response in time")
        .unwrap();
    String::from_utf8_lossy(&out).into_owned()
}

fn get(path: &str, extra: &str) -> String {
    format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n{extra}\r\n")
}

fn config0() -> ServerConfig {
    ServerConfig {
        port: 0,
        ..ServerConfig::default()
    }
}

#[tokio::test]
async fn health_returns_status_model_device() {
    let addr = start(config0()).await;
    let resp = request(addr, &get("/health", "")).await;
    assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
    let body = resp.split("\r\n\r\n").nth(1).unwrap();
    let json: serde_json::Value = serde_json::from_str(body.trim()).unwrap();
    assert_eq!(json["status"], "ok");
    assert_eq!(json["model"], "qwen-test");
    assert_eq!(json["device"], "test-gpu");
}

#[tokio::test]
async fn unknown_path_without_extension_falls_back_and_missing_file_is_404() {
    let addr = start(config0()).await;
    // No index.html is embedded yet, so even the fallback is a 404, never a filesystem read.
    let resp = request(addr, &get("/..%2f..%2fCargo.toml", "")).await;
    assert!(resp.starts_with("HTTP/1.1 404"), "{resp}");
    let resp = request(addr, &get("/app.js", "")).await;
    assert!(resp.starts_with("HTTP/1.1 404"), "{resp}");
}

#[tokio::test]
async fn visualiser_off_gives_404_at_root() {
    let addr = start(ServerConfig {
        visualiser: false,
        ..config0()
    })
    .await;
    let resp = request(addr, &get("/", "")).await;
    assert!(resp.starts_with("HTTP/1.1 404"), "{resp}");
}

#[tokio::test]
async fn cors_allows_localhost_and_configured_origins_only() {
    let addr = start(ServerConfig {
        cors_origins: vec!["https://example.test".into()],
        ..config0()
    })
    .await;
    let allow = |resp: &str| resp.to_ascii_lowercase().contains("access-control-allow-origin");
    let r = request(addr, &get("/health", "Origin: http://localhost:5173\r\n")).await;
    assert!(allow(&r), "{r}");
    let r = request(addr, &get("/health", "Origin: http://127.0.0.1:3000\r\n")).await;
    assert!(allow(&r), "{r}");
    let r = request(addr, &get("/health", "Origin: https://example.test\r\n")).await;
    assert!(allow(&r), "{r}");
    let r = request(addr, &get("/health", "Origin: https://evil.test\r\n")).await;
    assert!(!allow(&r), "{r}");
    let r = request(addr, &get("/health", "Origin: http://localhost.evil.test\r\n")).await;
    assert!(!allow(&r), "{r}");
}

#[tokio::test]
async fn non_loopback_host_is_refused_without_allow_remote() {
    let cfg = ServerConfig {
        host: "0.0.0.0".into(),
        port: 0,
        ..ServerConfig::default()
    };
    let err = bind(&cfg).await.unwrap_err();
    assert!(matches!(err, ServerError::RemoteNotAllowed(_)), "{err}");
    assert_eq!(err.exit_code(), 2);

    let allowed = ServerConfig {
        allow_remote: true,
        ..cfg
    };
    assert!(bind(&allowed).await.is_ok());
}

#[tokio::test]
async fn port_in_use_maps_to_exit_code_6() {
    let first = bind(&config0()).await.unwrap();
    let port = first.local_addr().unwrap().port();
    let err = bind(&ServerConfig {
        port,
        ..ServerConfig::default()
    })
    .await
    .unwrap_err();
    assert!(matches!(err, ServerError::PortInUse { .. }), "{err}");
    assert_eq!(err.exit_code(), 6);
}
