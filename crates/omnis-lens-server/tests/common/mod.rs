//! Test helpers: start a server on an ephemeral port and speak HTTP/1.1 over a raw socket.
//! Every wait is bounded.
#![allow(dead_code)]

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use omnis_lens_server::engine::MockEngine;
use omnis_lens_server::{AppState, ServerConfig, bind, serve_listener};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::time::timeout;

pub const WAIT: Duration = Duration::from_secs(10);

pub struct TestServer {
    pub addr: SocketAddr,
    pub engine: Arc<MockEngine>,
}

pub fn config0() -> ServerConfig {
    ServerConfig {
        port: 0,
        ..ServerConfig::default()
    }
}

/// Start a server around `engine` with room for `capacity` queued requests.
pub async fn start(engine: MockEngine, capacity: usize) -> TestServer {
    start_with(engine, capacity, config0()).await
}

pub async fn start_with(engine: MockEngine, capacity: usize, config: ServerConfig) -> TestServer {
    let engine = Arc::new(engine);
    let listener = bind(&config).await.expect("bind");
    let addr = listener.local_addr().unwrap();
    let state = AppState::new(config, "mock-model", "test-gpu").with_engine(engine.clone(), capacity);
    tokio::spawn(async move {
        let _ = serve_listener(listener, state).await;
    });
    TestServer { addr, engine }
}

/// Start a server with no engine attached.
pub async fn start_without_engine() -> SocketAddr {
    let config = config0();
    let listener = bind(&config).await.expect("bind");
    let addr = listener.local_addr().unwrap();
    let state = AppState::new(config, "none", "test-gpu");
    tokio::spawn(async move {
        let _ = serve_listener(listener, state).await;
    });
    addr
}

/// One HTTP/1.1 response being read.
pub struct Http {
    sock: TcpStream,
    raw: Vec<u8>,
    pub status: u16,
    pub head: String,
    chunked: bool,
    done: bool,
    text: String,
}

impl Http {
    pub async fn send(addr: SocketAddr, raw_request: &[u8]) -> Http {
        let mut sock = timeout(WAIT, TcpStream::connect(addr)).await.unwrap().unwrap();
        timeout(WAIT, sock.write_all(raw_request)).await.unwrap().unwrap();
        let mut http = Http {
            sock,
            raw: Vec::new(),
            status: 0,
            head: String::new(),
            chunked: false,
            done: false,
            text: String::new(),
        };
        http.read_head().await;
        http
    }

    pub async fn post(addr: SocketAddr, path: &str, body: &Value) -> Http {
        Self::post_raw(addr, path, body.to_string().as_bytes(), "").await
    }

    pub async fn post_raw(addr: SocketAddr, path: &str, body: &[u8], extra: &str) -> Http {
        let mut req = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{extra}\r\n",
            body.len()
        )
        .into_bytes();
        req.extend_from_slice(body);
        Self::send(addr, &req).await
    }

    pub async fn get(addr: SocketAddr, path: &str, extra: &str) -> Http {
        let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n{extra}\r\n");
        Self::send(addr, req.as_bytes()).await
    }

    pub fn header(&self, name: &str) -> Option<String> {
        self.head.lines().skip(1).find_map(|l| {
            let (k, v) = l.split_once(':')?;
            k.trim().eq_ignore_ascii_case(name).then(|| v.trim().to_string())
        })
    }

    async fn fill(&mut self) -> bool {
        let mut buf = [0u8; 4096];
        match timeout(WAIT, self.sock.read(&mut buf))
            .await
            .expect("read in time")
        {
            Ok(0) | Err(_) => false,
            Ok(n) => {
                self.raw.extend_from_slice(&buf[..n]);
                true
            }
        }
    }

    async fn read_head(&mut self) {
        loop {
            if let Some(end) = self.raw.windows(4).position(|w| w == b"\r\n\r\n") {
                self.head = String::from_utf8_lossy(&self.raw[..end]).into_owned();
                self.raw.drain(..end + 4);
                break;
            }
            assert!(self.fill().await, "connection closed before the response head");
        }
        self.status = self
            .head
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        self.chunked = self
            .header("transfer-encoding")
            .is_some_and(|v| v.contains("chunked"));
    }

    /// The next piece of the body, or `None` at the end.
    pub async fn body_chunk(&mut self) -> Option<Vec<u8>> {
        if self.done {
            return None;
        }
        if !self.chunked {
            while self.fill().await {}
            self.done = true;
            return Some(std::mem::take(&mut self.raw));
        }
        loop {
            if let Some(eol) = self.raw.windows(2).position(|w| w == b"\r\n") {
                let size_text = String::from_utf8_lossy(&self.raw[..eol]).into_owned();
                let size = usize::from_str_radix(size_text.split(';').next().unwrap().trim(), 16)
                    .expect("chunk size");
                if size == 0 {
                    self.done = true;
                    return None;
                }
                if self.raw.len() >= eol + 2 + size + 2 {
                    let data = self.raw[eol + 2..eol + 2 + size].to_vec();
                    self.raw.drain(..eol + 2 + size + 2);
                    return Some(data);
                }
            }
            if !self.fill().await {
                self.done = true;
                return None;
            }
        }
    }

    /// Read the whole body as text.
    pub async fn text(&mut self) -> String {
        let mut out = Vec::new();
        while let Some(c) = self.body_chunk().await {
            out.extend(c);
        }
        String::from_utf8(out).expect("utf-8 body")
    }

    pub async fn json(&mut self) -> Value {
        let text = self.text().await;
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("body is not JSON ({e}): {text}"))
    }

    /// The next SSE event's `data` payload; `None` when the stream ends. Comments
    /// (keep-alives) are skipped.
    pub async fn next_data(&mut self) -> Option<String> {
        loop {
            if let Some(end) = self.text.find("\n\n") {
                let event: String = self.text.drain(..end + 2).collect();
                let data: Vec<&str> = event
                    .lines()
                    .filter_map(|l| l.strip_prefix("data:"))
                    .map(|d| d.strip_prefix(' ').unwrap_or(d))
                    .collect();
                if data.is_empty() {
                    continue;
                }
                return Some(data.join("\n"));
            }
            let chunk = self.body_chunk().await?;
            self.text.push_str(&String::from_utf8(chunk).expect("utf-8 sse"));
        }
    }

    /// All remaining data payloads up to and including `[DONE]`.
    pub async fn all_data(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        while let Some(d) = self.next_data().await {
            let done = d == "[DONE]";
            out.push(d);
            if done {
                break;
            }
        }
        out
    }
}

/// Parse SSE payloads (all but `[DONE]`) as JSON.
pub fn parse_chunks(data: &[String]) -> Vec<Value> {
    data.iter()
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).unwrap_or_else(|e| panic!("chunk is not JSON ({e}): {d}")))
        .collect()
}

/// A minimal valid chat body.
pub fn chat(content: &str) -> Value {
    serde_json::json!({"model": "mock-model", "messages": [{"role": "user", "content": content}]})
}

/// `chat(content)` with extra top-level fields merged in.
pub fn chat_with(content: &str, extra: Value) -> Value {
    let mut body = chat(content);
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    body
}

// --- request validation helpers

use omnis_lens_server::engine::MockEngine as Mock;

pub async fn post(body: Value) -> (u16, Value) {
    let server = start(Mock::new(), 4).await;
    let mut r = Http::post(server.addr, "/v1/chat/completions", &body).await;
    (r.status, r.json().await)
}

/// The request is refused with 400 and the error names `param`.
pub async fn assert_rejected(body: Value, param: &str, code: &str) {
    let (status, json) = post(body.clone()).await;
    assert_eq!(status, 400, "{body} -> {json}");
    let err = &json["error"];
    assert_eq!(err["type"], "invalid_request_error", "{json}");
    assert_eq!(err["param"], param, "{json}");
    assert_eq!(err["code"], code, "{json}");
    assert!(err["message"].as_str().is_some_and(|m| !m.is_empty()), "{json}");
}

pub async fn assert_accepted(body: Value) {
    let (status, json) = post(body.clone()).await;
    assert_eq!(status, 200, "{body} -> {json}");
}
