//! Network policy (T074): loopback-only unless `--allow-remote`, and CORS.

mod common;

use common::{Http, config0, start_with};
use omnis_lens_server::engine::MockEngine;
use omnis_lens_server::net::{check_host, is_own_origin, origin_allowed};
use omnis_lens_server::{AppState, ServerConfig, ServerError, bind, serve};

fn with_host(host: &str, allow_remote: bool) -> ServerConfig {
    ServerConfig {
        host: host.into(),
        port: 0,
        allow_remote,
        ..ServerConfig::default()
    }
}

#[tokio::test]
async fn a_non_loopback_bind_is_refused_without_the_flag() {
    for host in ["0.0.0.0", "::", "192.168.1.20", "10.0.0.5", "[::]"] {
        let err = bind(&with_host(host, false)).await.unwrap_err();
        assert!(matches!(err, ServerError::RemoteNotAllowed(_)), "{host}: {err}");
        assert_eq!(err.exit_code(), 2);
        assert!(err.to_string().contains("--allow-remote"), "{err}");
    }
}

#[tokio::test]
async fn serve_refuses_a_non_loopback_host_before_listening() {
    let state = AppState::new(with_host("0.0.0.0", false), "m", "d");
    let err = serve(state).await.unwrap_err();
    assert!(matches!(err, ServerError::RemoteNotAllowed(_)), "{err}");
}

#[tokio::test]
async fn the_flag_allows_a_non_loopback_bind() {
    let listener = bind(&with_host("0.0.0.0", true))
        .await
        .expect("bind with --allow-remote");
    assert!(!listener.local_addr().unwrap().ip().is_loopback());
}

#[tokio::test]
async fn loopback_names_bind_without_the_flag() {
    for host in ["127.0.0.1", "localhost", "LOCALHOST", "127.0.0.2"] {
        let l = bind(&with_host(host, false))
            .await
            .unwrap_or_else(|e| panic!("{host}: {e}"));
        assert!(l.local_addr().unwrap().ip().is_loopback());
    }
    // IPv6 loopback passes the policy even on machines that cannot bind it.
    assert!(check_host(&with_host("::1", false)).is_ok());
    assert!(check_host(&with_host("[::1]", false)).is_ok());
}

#[tokio::test]
async fn an_unparseable_host_is_a_usage_error() {
    let err = bind(&with_host("not an address", false)).await.unwrap_err();
    assert!(matches!(err, ServerError::BadAddress(_)), "{err}");
    assert_eq!(err.exit_code(), 2);
    // A hostname other than localhost is not resolved: it is not provably loopback.
    assert!(bind(&with_host("example.com", false)).await.is_err());
}

#[test]
fn own_origin_means_loopback_or_this_host_on_this_port() {
    let cfg = ServerConfig {
        port: 8080,
        ..ServerConfig::default()
    };
    assert!(is_own_origin(&cfg, "http://127.0.0.1:8080"));
    assert!(is_own_origin(&cfg, "http://localhost:8080"));
    assert!(is_own_origin(&cfg, "http://[::1]:8080"));
    // Another local port is another origin (a dev server needs --cors).
    assert!(!is_own_origin(&cfg, "http://localhost:5173"));
    assert!(!is_own_origin(&cfg, "http://localhost"));
    // Look-alikes and other hosts.
    assert!(!is_own_origin(&cfg, "http://localhost.evil.test:8080"));
    assert!(!is_own_origin(&cfg, "http://evil.test:8080"));
    assert!(!is_own_origin(&cfg, "null"));
    assert!(!is_own_origin(&cfg, "http://localhost:8080/path"));
}

#[test]
fn a_remote_host_is_its_own_origin_when_it_is_the_listen_host() {
    let cfg = ServerConfig {
        host: "192.168.1.20".into(),
        port: 9000,
        allow_remote: true,
        ..ServerConfig::default()
    };
    assert!(is_own_origin(&cfg, "http://192.168.1.20:9000"));
    assert!(!is_own_origin(&cfg, "http://192.168.1.21:9000"));
}

#[test]
fn cors_flag_values_are_allowed_exactly() {
    let cfg = ServerConfig {
        port: 8080,
        cors_origins: vec!["https://app.example.test".into(), "http://localhost:5173".into()],
        ..ServerConfig::default()
    };
    assert!(origin_allowed(&cfg, "https://app.example.test"));
    assert!(origin_allowed(&cfg, "http://localhost:5173"));
    assert!(!origin_allowed(&cfg, "https://app.example.test:444"));
    assert!(!origin_allowed(&cfg, "https://example.test"));
    assert!(!origin_allowed(&cfg, "http://localhost:5174"));
}

#[tokio::test]
async fn cors_headers_follow_the_policy_over_http() {
    // Pick a free port, so the server knows its own origin.
    let probe = bind(&config0()).await.unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);
    let cfg = ServerConfig {
        port,
        cors_origins: vec!["https://app.example.test".into()],
        ..ServerConfig::default()
    };
    let server = start_with(MockEngine::new(), 2, cfg).await;
    let allowed = |h: &Http| {
        h.head
            .to_ascii_lowercase()
            .contains("access-control-allow-origin")
    };

    for (origin, expect) in [
        (format!("http://localhost:{port}"), true),
        (format!("http://127.0.0.1:{port}"), true),
        ("https://app.example.test".to_string(), true),
        ("http://localhost:5173".to_string(), false),
        ("https://evil.test".to_string(), false),
    ] {
        let r = Http::get(server.addr, "/v1/models", &format!("Origin: {origin}\r\n")).await;
        assert_eq!(allowed(&r), expect, "{origin}\n{}", r.head);
    }

    // A preflight from an allowed origin is answered; from a stranger it carries no allow header.
    let pre = |origin: &str| {
        format!(
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nOrigin: {origin}\r\nAccess-Control-Request-Method: POST\r\nAccess-Control-Request-Headers: content-type,authorization\r\n\r\n"
        )
    };
    let r = Http::send(server.addr, pre("https://app.example.test").as_bytes()).await;
    assert!(allowed(&r), "{}", r.head);
    let r = Http::send(server.addr, pre("https://evil.test").as_bytes()).await;
    assert!(!allowed(&r), "{}", r.head);
}

#[tokio::test]
async fn the_body_limit_is_four_mib() {
    assert_eq!(omnis_lens_server::MAX_BODY_BYTES, 4 * 1024 * 1024);
    let server = start_with(MockEngine::new(), 2, config0()).await;
    let just_over = vec![b' '; 4 * 1024 * 1024 + 1];
    let r = Http::post_raw(server.addr, "/v1/chat/completions", &just_over, "").await;
    assert_eq!(r.status, 413);
}

#[tokio::test]
async fn a_foreign_host_header_is_refused_so_dns_rebinding_cannot_reach_the_api() {
    let server = common::start(MockEngine::default(), 4).await;
    let get = |host: &str| format!("GET /v1/models HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n");

    let mut r = Http::send(server.addr, get("evil.test").as_bytes()).await;
    assert_eq!(r.status, 403);
    assert_eq!(r.json().await["error"]["code"], "host_not_allowed");

    let own = format!("127.0.0.1:{}", server.addr.port());
    let r = Http::send(server.addr, get(&own).as_bytes()).await;
    assert_eq!(r.status, 200);
    let r = Http::send(
        server.addr,
        get(&format!("localhost:{}", server.addr.port())).as_bytes(),
    )
    .await;
    assert_eq!(r.status, 200);
}

fn raw_post(path: &str, content_type: &str, extra: &str, body: &str) -> String {
    format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{extra}\r\n{body}",
        body.len()
    )
}

#[tokio::test]
async fn a_post_that_is_not_json_gets_415() {
    let server = start_with(MockEngine::new(), 2, config0()).await;
    let body = common::chat("hi").to_string();
    for path in ["/v1/chat/completions", "/v1/completions"] {
        for ct in [
            "text/plain",
            "application/x-www-form-urlencoded",
            "multipart/form-data; boundary=x",
        ] {
            let mut r = Http::send(server.addr, raw_post(path, ct, "", &body).as_bytes()).await;
            assert_eq!(r.status, 415, "{path} {ct}");
            let v = r.json().await;
            assert_eq!(v["error"]["code"], "unsupported_media_type");
            assert_eq!(v["error"]["type"], "invalid_request_error");
        }
    }
    // No Content-Type at all is refused too.
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    assert_eq!(Http::send(server.addr, req.as_bytes()).await.status, 415);
    // A charset parameter is fine.
    for ct in ["application/json; charset=utf-8", "Application/JSON"] {
        let r = Http::send(
            server.addr,
            raw_post("/v1/chat/completions", ct, "", &body).as_bytes(),
        )
        .await;
        assert_eq!(r.status, 200, "{ct}");
    }
}

#[tokio::test]
async fn a_request_from_a_foreign_origin_is_refused_before_it_runs() {
    let probe = bind(&config0()).await.unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);
    let cfg = ServerConfig {
        port,
        ..ServerConfig::default()
    };
    let server = start_with(MockEngine::new(), 2, cfg).await;
    let body = common::chat("hi").to_string();
    let post = |extra: &str| raw_post("/v1/chat/completions", "application/json", extra, &body);

    let mut r = Http::send(server.addr, post("Origin: https://evil.test\r\n").as_bytes()).await;
    assert_eq!(r.status, 403);
    assert_eq!(r.json().await["error"]["code"], "origin_not_allowed");
    // A text/plain "simple" POST from a foreign page is refused on its origin.
    let simple = raw_post(
        "/v1/chat/completions",
        "text/plain",
        "Origin: https://evil.test\r\n",
        &body,
    );
    assert_eq!(Http::send(server.addr, simple.as_bytes()).await.status, 403);
    // Another local port is another origin.
    let other = post("Origin: http://localhost:3000\r\n");
    assert_eq!(Http::send(server.addr, other.as_bytes()).await.status, 403);
    assert!(
        server.engine.last_request().is_none(),
        "nothing reached the engine"
    );

    // No Origin (curl, SDKs) and the visualiser's own origin work.
    assert_eq!(Http::send(server.addr, post("").as_bytes()).await.status, 200);
    let own = post(&format!("Origin: http://localhost:{port}\r\n"));
    assert_eq!(Http::send(server.addr, own.as_bytes()).await.status, 200);
    let own = post(&format!("Origin: http://127.0.0.1:{port}\r\n"));
    assert_eq!(Http::send(server.addr, own.as_bytes()).await.status, 200);
}
