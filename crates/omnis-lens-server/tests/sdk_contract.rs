//! The official OpenAI SDKs against the server, backed by the mock engine (T075).
//!
//! Drives `tests/sdk/python_contract.py` and `tests/sdk/js_contract.mjs`. Each test skips,
//! saying why, when the interpreter or the pinned package is missing; set
//! `OIL_REQUIRE_SDK=1` (CI) to turn a skip into a failure. Nothing here can reach a real API:
//! the SDKs get a dummy key and a loopback base URL, and OpenAI environment variables are
//! removed from the child process.

mod common;

use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use common::start;
use omnis_lens_server::engine::MockEngine;
use tokio::process::Command;
use tokio::time::timeout;

fn sdk_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/sdk")
}

fn skip(what: &str) {
    if std::env::var_os("OIL_REQUIRE_SDK").is_some() {
        panic!("SDK contract test cannot run and OIL_REQUIRE_SDK is set: {what}");
    }
    eprintln!("SKIPPED: {what} (set OIL_REQUIRE_SDK=1 to make this a failure)");
}

/// A command with a clean, local-only environment.
fn command(program: &str) -> Command {
    let mut c = Command::new(program);
    for var in [
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "OPENAI_ORG_ID",
        "OPENAI_PROJECT_ID",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ] {
        c.env_remove(var);
    }
    c.env("NO_PROXY", "127.0.0.1,localhost,::1")
        .stdin(Stdio::null())
        .kill_on_drop(true);
    c
}

async fn succeeds(mut c: Command) -> bool {
    c.stdout(Stdio::null()).stderr(Stdio::null());
    matches!(timeout(Duration::from_secs(60), c.status()).await, Ok(Ok(s)) if s.success())
}

/// The first interpreter that can import the pinned `openai` package.
async fn find_python() -> Option<String> {
    let mut candidates: Vec<String> = Vec::new();
    if let Ok(p) = std::env::var("OIL_SDK_PYTHON") {
        candidates.push(p);
    }
    candidates.extend(["python", "python3", "py"].map(String::from));
    for py in candidates {
        let mut c = command(&py);
        // find_spec only looks for the package; importing it is slow on some machines.
        c.args([
            "-c",
            "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec(\"openai\") else 1)",
        ]);
        if succeeds(c).await {
            return Some(py);
        }
    }
    None
}

/// Run a contract script against a fresh mock-engine server; its output must end in "OK".
async fn run_against_server(mut c: Command) {
    let server = start(MockEngine::new(), 8).await;
    c.arg(format!("http://{}", server.addr));
    c.stdout(Stdio::piped()).stderr(Stdio::piped());
    let out = timeout(Duration::from_secs(120), c.output())
        .await
        .expect("SDK script finished in time")
        .expect("SDK script started");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stdout.contains("OK "),
        "SDK contract failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    eprintln!("{}", stdout.trim());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn python_sdk_contract() {
    let Some(py) = find_python().await else {
        return skip("no python with the `openai` package (pip install -r tests/sdk/requirements.txt)");
    };
    let mut c = command(&py);
    c.args(["-X", "utf8"]).arg(sdk_dir().join("python_contract.py"));
    run_against_server(c).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn js_sdk_contract() {
    let mut node = command("node");
    node.arg("--version");
    if !succeeds(node).await {
        return skip("node is not installed");
    }
    if !sdk_dir().join("node_modules/openai/package.json").exists() {
        return skip("the `openai` npm package is missing (npm ci in tests/sdk)");
    }
    let mut c = command("node");
    c.arg(sdk_dir().join("js_contract.mjs"));
    run_against_server(c).await;
}
