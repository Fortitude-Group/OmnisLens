//! One generation at a time, FIFO for the rest, and a disconnect frees the engine (T073).

mod common;

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use common::{Http, WAIT, chat_with, start};
use omnis_lens_server::engine::MockEngine;
use serde_json::{Value, json};
use tokio::time::{sleep, timeout};

const CHAT: &str = "/v1/chat/completions";

fn streaming(content: &str) -> Value {
    chat_with(content, json!({"stream": true}))
}

fn text_of(chunks: &[Value]) -> String {
    chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect()
}

/// Read a stream to the end, noting when its first content chunk and its `[DONE]` arrived.
async fn drain(mut r: Http) -> (String, Instant, Instant) {
    let mut first_content = None;
    let mut chunks = Vec::new();
    let mut done_at = Instant::now();
    while let Some(d) = r.next_data().await {
        if d == "[DONE]" {
            done_at = Instant::now();
            break;
        }
        let v: Value = serde_json::from_str(&d).unwrap();
        if first_content.is_none()
            && v["choices"][0]["delta"]["content"]
                .as_str()
                .is_some_and(|c| !c.is_empty())
        {
            first_content = Some(Instant::now());
        }
        chunks.push(v);
    }
    (text_of(&chunks), first_content.expect("content arrived"), done_at)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_simultaneous_streams_run_in_arrival_order_without_mixing() {
    let engine = MockEngine::new().with_delay(Duration::from_millis(15));
    let server = start(engine, 8).await;

    // Open A, then B: by the time `post` returns the request is queued, so arrival order is fixed.
    let a = Http::post(server.addr, CHAT, &streaming("alpha-alpha-alpha")).await;
    let mut b = Http::post(server.addr, CHAT, &streaming("beta")).await;

    // B's stream is already open (role chunk) while A is still generating.
    let b_role: Value = serde_json::from_str(&timeout(WAIT, b.next_data()).await.unwrap().unwrap()).unwrap();
    assert_eq!(b_role["choices"][0]["delta"]["role"], "assistant");

    let (a_res, b_res) = tokio::join!(timeout(WAIT, drain(a)), timeout(WAIT, drain(b)),);
    let (a_text, _a_first, a_done) = a_res.unwrap();
    let (b_text, b_first, b_done) = b_res.unwrap();

    assert_eq!(a_text, "Hello alpha-alpha-alpha");
    assert_eq!(b_text, "Hello beta");
    // FIFO: B produced nothing until A had finished.
    assert!(b_first >= a_done, "B started before A finished");
    assert!(b_done >= a_done);
    // And the engine saw them one at a time, in order.
    assert_eq!(server.engine.stats().finished.load(Ordering::SeqCst), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn five_requests_finish_in_fifo_order() {
    let engine = MockEngine::new().with_delay(Duration::from_millis(5));
    let server = start(engine, 8).await;
    let mut streams = Vec::new();
    for i in 0..5 {
        streams.push(Http::post(server.addr, CHAT, &streaming(&format!("req{i}"))).await);
    }
    let mut finished = Vec::new();
    let mut tasks = Vec::new();
    for (i, s) in streams.into_iter().enumerate() {
        tasks.push(tokio::spawn(async move {
            let (text, _first, done) = timeout(WAIT, drain(s)).await.unwrap();
            (i, text, done)
        }));
    }
    for t in tasks {
        finished.push(t.await.unwrap());
    }
    for (i, text, _) in &finished {
        assert_eq!(
            text,
            &format!("Hello req{i}"),
            "stream {i} got someone else's tokens"
        );
    }
    let mut by_time = finished.clone();
    by_time.sort_by_key(|(_, _, done)| *done);
    let order: Vec<usize> = by_time.iter().map(|(i, _, _)| *i).collect();
    assert_eq!(order, [0, 1, 2, 3, 4]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_disconnect_cancels_the_job_within_a_token() {
    let script: Vec<String> = (0..400).map(|i| format!("t{i} ")).collect();
    let engine = MockEngine::new()
        .with_script(script)
        .with_delay(Duration::from_millis(20));
    let server = start(engine, 4).await;
    let stats = server.engine.stats();

    let mut r = Http::post(server.addr, CHAT, &streaming("x")).await;
    // Read a few tokens, then hang up.
    let mut seen = 0;
    while seen < 5 {
        let d = timeout(WAIT, r.next_data()).await.unwrap().unwrap();
        let v: Value = serde_json::from_str(&d).unwrap();
        if v["choices"][0]["delta"]["content"]
            .as_str()
            .is_some_and(|c| !c.is_empty())
        {
            seen += 1;
        }
    }
    drop(r);

    // The engine notices the cancel flag at its next token and reports it.
    timeout(WAIT, async {
        while stats.cancelled.load(Ordering::SeqCst) == 0 {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("job was cancelled");

    // Once cancelled it emits nothing more, and it stopped long before the 400-token script.
    let at_cancel = stats.emitted.load(Ordering::SeqCst);
    sleep(Duration::from_millis(200)).await;
    assert_eq!(
        stats.emitted.load(Ordering::SeqCst),
        at_cancel,
        "kept generating after cancel"
    );
    assert!(at_cancel < 60, "took {at_cancel} tokens to notice the disconnect");
    assert_eq!(stats.finished.load(Ordering::SeqCst), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_slot_is_free_for_the_next_request_after_a_disconnect() {
    let script: Vec<String> = (0..400).map(|i| format!("t{i} ")).collect();
    let engine = MockEngine::new()
        .with_script(script)
        .with_delay(Duration::from_millis(20));
    let server = start(engine, 1).await;

    let mut r = Http::post(server.addr, CHAT, &streaming("x")).await;
    let _ = timeout(WAIT, r.next_data()).await.unwrap();
    // Capacity 1 and the slot is taken.
    let busy = Http::post(server.addr, CHAT, &chat_with("y", json!({"max_tokens": 1}))).await;
    assert_eq!(busy.status, 503);
    drop(r);

    // After the disconnect is noticed the slot frees up; retry until it does.
    let deadline = Instant::now() + WAIT;
    loop {
        let mut next = Http::post(server.addr, CHAT, &chat_with("z", json!({"max_tokens": 1}))).await;
        if next.status == 200 {
            let _ = next.text().await;
            break;
        }
        assert!(Instant::now() < deadline, "slot never freed after disconnect");
        sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_queued_request_that_disconnects_never_runs() {
    let engine = MockEngine::new().with_delay(Duration::from_millis(20));
    let server = start(engine, 4).await;
    let stats = server.engine.stats();

    let a = Http::post(server.addr, CHAT, &streaming("first")).await;
    let b = Http::post(server.addr, CHAT, &streaming("second")).await;
    let c = Http::post(server.addr, CHAT, &streaming("third")).await;
    // B hangs up while it is still waiting behind A.
    drop(b);
    let (a_text, _, _) = timeout(WAIT, drain(a)).await.unwrap();
    let (c_text, _, _) = timeout(WAIT, drain(c)).await.unwrap();
    assert_eq!(a_text, "Hello first");
    assert_eq!(c_text, "Hello third");
    // Only A and C reached the engine.
    assert_eq!(stats.finished.load(Ordering::SeqCst), 2);
    let last = server.engine.last_request().unwrap();
    assert!(format!("{last:?}").contains("third"));
}
