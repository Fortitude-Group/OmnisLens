//! Streaming and non-streaming responses (T072).

mod common;

use common::{Http, chat, chat_with, parse_chunks, start};
use omnis_lens_server::engine::MockEngine;
use serde_json::{Value, json};

const CHAT: &str = "/v1/chat/completions";

fn stream_body(content: &str, extra: Value) -> Value {
    let mut body = chat_with(content, json!({"stream": true}));
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    body
}

/// Concatenate a delta field over all choice chunks.
fn joined(chunks: &[Value], field: &str) -> String {
    chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"][field].as_str())
        .collect()
}

#[tokio::test]
async fn stream_has_role_then_deltas_then_finish_then_done() {
    let server = start(MockEngine::new(), 4).await;
    let mut r = Http::post(server.addr, CHAT, &stream_body("abc", json!({}))).await;
    assert_eq!(r.status, 200);
    assert!(r.header("content-type").unwrap().starts_with("text/event-stream"));
    let data = r.all_data().await;
    assert_eq!(data.last().map(String::as_str), Some("[DONE]"));
    let chunks = parse_chunks(&data);

    // 1. role chunk.
    let first = &chunks[0];
    assert_eq!(first["object"], "chat.completion.chunk");
    assert_eq!(first["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(first["choices"][0]["delta"]["content"], "");
    // 2. same id everywhere, chatcmpl-<request_id>, request id also in the header.
    let id = first["id"].as_str().unwrap();
    assert!(id.starts_with("chatcmpl-"), "{id}");
    assert_eq!(
        Some(id.trim_start_matches("chatcmpl-").to_string()),
        r.header("x-request-id")
    );
    assert!(
        chunks
            .iter()
            .all(|c| c["id"] == first["id"] && c["model"] == "mock-model")
    );
    // 3. content and reasoning deltas.
    assert_eq!(joined(&chunks, "content"), "Hello abc");
    assert_eq!(joined(&chunks, "reasoning_content"), "plan");
    // 4. last choice chunk: empty delta and finish_reason; nothing else after it but DONE.
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"][0]["delta"], json!({}));
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    assert!(last.get("usage").is_none());
    // Content chunks before the finish have a null finish_reason.
    assert!(
        chunks[..chunks.len() - 1]
            .iter()
            .all(|c| c["choices"][0]["finish_reason"].is_null())
    );
}

#[tokio::test]
async fn usage_chunk_only_with_include_usage() {
    let server = start(MockEngine::new(), 4).await;

    let mut r = Http::post(server.addr, CHAT, &stream_body("abc", json!({}))).await;
    let chunks = parse_chunks(&r.all_data().await);
    assert!(
        chunks.iter().all(|c| c.get("usage").is_none()),
        "no usage unless asked"
    );

    let body = stream_body("abc", json!({"stream_options": {"include_usage": true}}));
    let mut r = Http::post(server.addr, CHAT, &body).await;
    let data = r.all_data().await;
    let chunks = parse_chunks(&data);
    let n = chunks.len();
    // finish chunk, then the usage chunk with empty choices, then [DONE].
    assert_eq!(chunks[n - 2]["choices"][0]["finish_reason"], "stop");
    let usage_chunk = &chunks[n - 1];
    assert_eq!(usage_chunk["choices"], json!([]));
    let usage = &usage_chunk["usage"];
    assert!(usage["prompt_tokens"].as_u64().unwrap() > 0);
    // <think>, plan, </think>, "Hello ", then "abc" in one piece = 5 tokens.
    assert_eq!(usage["completion_tokens"], 5);
    assert_eq!(
        usage["total_tokens"].as_u64().unwrap(),
        usage["prompt_tokens"].as_u64().unwrap() + 5
    );
    assert_eq!(data.last().unwrap(), "[DONE]");
}

#[tokio::test]
async fn split_code_points_are_held_back_until_complete() {
    // "café 😀": the é and the emoji are each cut across tokens.
    let engine = MockEngine::new().with_script([
        &b"caf"[..],
        &[0xC3],
        &[0xA9],
        b" ",
        &[0xF0, 0x9F],
        &[0x98],
        &[0x80],
        b"!",
    ]);
    let server = start(engine, 4).await;
    let mut r = Http::post(server.addr, CHAT, &stream_body("x", json!({}))).await;
    let data = r.all_data().await;
    // Every data line is valid UTF-8 JSON (the helper would have panicked otherwise), and no
    // chunk carries a replacement character or a lone half of a character.
    let chunks = parse_chunks(&data);
    let pieces: Vec<&str> = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert!(pieces.iter().all(|p| !p.contains('\u{FFFD}')), "{pieces:?}");
    assert_eq!(pieces.concat(), "caf\u{e9} \u{1F600}!");
    // The held-back bytes were not sent as separate chunks.
    assert!(!pieces.contains(&"\u{FFFD}"));
}

#[tokio::test]
async fn think_section_is_split_into_reasoning_content() {
    // The tags arrive cut across tokens.
    let engine = MockEngine::new().with_script(["<th", "ink>let me ", "see</th", "ink>\n\n", "Answer", "."]);
    let server = start(engine, 4).await;
    let mut r = Http::post(server.addr, CHAT, &stream_body("x", json!({}))).await;
    let chunks = parse_chunks(&r.all_data().await);
    assert_eq!(joined(&chunks, "reasoning_content"), "let me see");
    assert_eq!(joined(&chunks, "content"), "Answer.");
    // No chunk carries both fields, and no tag text leaks.
    for c in &chunks {
        let d = &c["choices"][0]["delta"];
        assert!(!(d.get("content").is_some_and(|v| v != "") && d.get("reasoning_content").is_some()));
        assert!(!d.to_string().contains("think>"), "{d}");
    }
}

#[tokio::test]
async fn max_tokens_ends_the_stream_with_length() {
    let server = start(MockEngine::new(), 4).await;
    let mut r = Http::post(server.addr, CHAT, &stream_body("abc", json!({"max_tokens": 2}))).await;
    let chunks = parse_chunks(&r.all_data().await);
    assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "length");
}

#[tokio::test]
async fn stop_sequence_ends_generation_before_the_match() {
    let engine = MockEngine::new().with_script(["Hello ", "wor", "ld and ", "more"]);
    let server = start(engine, 4).await;
    let mut r = Http::post(server.addr, CHAT, &stream_body("x", json!({"stop": ["ld"]}))).await;
    let chunks = parse_chunks(&r.all_data().await);
    assert_eq!(joined(&chunks, "content"), "Hello wor");
    assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn an_error_mid_stream_is_an_error_event_then_done() {
    let engine = MockEngine::new()
        .with_script(["a", "b", "c", "d"])
        .with_failure_after(2);
    let server = start(engine, 4).await;
    let mut r = Http::post(server.addr, CHAT, &stream_body("x", json!({}))).await;
    assert_eq!(r.status, 200, "the stream had already started");
    let data = r.all_data().await;
    assert_eq!(data.last().unwrap(), "[DONE]");
    let chunks = parse_chunks(&data);
    let err = chunks.last().unwrap();
    assert_eq!(err["error"]["type"], "server_error");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("mock engine failure")
    );
    assert!(err["error"].get("param").is_some() && err["error"].get("code").is_some());
    assert_eq!(joined(&chunks, "content"), "ab");
}

// --- non-streaming --------------------------------------------------------------------------

#[tokio::test]
async fn non_stream_response_has_content_reasoning_finish_reason_and_usage() {
    let server = start(MockEngine::new(), 4).await;
    let mut r = Http::post(server.addr, CHAT, &chat("abc")).await;
    assert_eq!(r.status, 200);
    assert!(r.header("content-type").unwrap().starts_with("application/json"));
    let json = r.json().await;
    assert_eq!(json["object"], "chat.completion");
    assert!(json["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert_eq!(json["model"], "mock-model");
    assert!(json["created"].as_u64().unwrap() > 1_600_000_000);
    let choice = &json["choices"][0];
    assert_eq!(choice["index"], 0);
    assert_eq!(choice["message"]["role"], "assistant");
    assert_eq!(choice["message"]["content"], "Hello abc");
    assert_eq!(choice["message"]["reasoning_content"], "plan");
    assert_eq!(choice["finish_reason"], "stop");
    assert_eq!(json["usage"]["completion_tokens"], 5);
    assert_eq!(
        json["usage"]["total_tokens"].as_u64().unwrap(),
        json["usage"]["prompt_tokens"].as_u64().unwrap() + 5
    );
}

#[tokio::test]
async fn non_stream_joins_split_code_points_and_stops_at_stop() {
    let engine = MockEngine::new().with_script(["caf", "\u{e9}"]);
    // "é" as one piece is fine; the cut version is covered by the stream test above.
    let server = start(engine, 4).await;
    let mut r = Http::post(server.addr, CHAT, &chat("x")).await;
    assert_eq!(r.json().await["choices"][0]["message"]["content"], "caf\u{e9}");

    let server = start(MockEngine::new(), 4).await;
    let mut r = Http::post(
        server.addr,
        CHAT,
        &chat_with("one two three", json!({"stop": "two"})),
    )
    .await;
    let json = r.json().await;
    assert_eq!(json["choices"][0]["message"]["content"], "Hello one ");
    assert_eq!(json["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn non_stream_engine_failure_is_500_server_error() {
    let engine = MockEngine::new().with_script(["a", "b"]).with_failure_after(1);
    let server = start(engine, 4).await;
    let mut r = Http::post(server.addr, CHAT, &chat("x")).await;
    assert_eq!(r.status, 500);
    assert_eq!(r.json().await["error"]["type"], "server_error");
}

// --- /v1/completions ------------------------------------------------------------------------

#[tokio::test]
async fn completions_non_stream_is_text_completion_without_think_splitting() {
    let server = start(MockEngine::new(), 4).await;
    let body = json!({"model": "mock-model", "prompt": "raw prompt"});
    let mut r = Http::post(server.addr, "/v1/completions", &body).await;
    assert_eq!(r.status, 200);
    let json = r.json().await;
    assert_eq!(json["object"], "text_completion");
    assert!(json["id"].as_str().unwrap().starts_with("cmpl-"));
    let choice = &json["choices"][0];
    // Raw completions get the text exactly as generated, tags included.
    assert_eq!(choice["text"], "<think>plan</think>Hello raw prompt");
    assert_eq!(choice["finish_reason"], "stop");
    assert!(json["usage"]["total_tokens"].as_u64().unwrap() > 0);
    // The prompt went through unchanged, with no chat template.
    assert!(matches!(
        server.engine.last_request().unwrap().prompt,
        omnis_lens_server::engine::Prompt::Raw(ref p) if p == "raw prompt"
    ));
}

#[tokio::test]
async fn completions_stream_sends_text_chunks_usage_and_done() {
    let server = start(MockEngine::new().with_script(["Hel", "lo"]), 4).await;
    let body = json!({"model": "mock-model", "prompt": "x", "stream": true,
                      "stream_options": {"include_usage": true}});
    let mut r = Http::post(server.addr, "/v1/completions", &body).await;
    let data = r.all_data().await;
    assert_eq!(data.last().unwrap(), "[DONE]");
    let chunks = parse_chunks(&data);
    assert!(chunks.iter().all(|c| c["object"] == "text_completion"));
    let text: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["text"].as_str())
        .collect();
    assert_eq!(text, "Hello");
    let n = chunks.len();
    assert_eq!(chunks[n - 2]["choices"][0]["finish_reason"], "stop");
    assert_eq!(chunks[n - 1]["choices"], json!([]));
    assert_eq!(chunks[n - 1]["usage"]["completion_tokens"], 2);
}
