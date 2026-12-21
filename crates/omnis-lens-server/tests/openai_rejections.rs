//! The rejected and ignored rows of the request table, oil.steering, the error shape and
//! /v1/completions (contracts/openai-api.md). The honoured rows are in openai_validation.rs.

mod common;

use std::time::Duration;

use common::{Http, assert_accepted, assert_rejected, chat, chat_with, post, start, start_without_engine};
use omnis_lens_server::engine::MockEngine;
use serde_json::json;

const CHAT: &str = "/v1/chat/completions";

// --- rejected fields: 400 unsupported_parameter naming the field (FR-010) -------------------

#[tokio::test]
async fn n_greater_than_one_is_rejected() {
    assert_rejected(chat_with("x", json!({"n": 2})), "n", "unsupported_parameter").await;
    assert_accepted(chat_with("x", json!({"n": 1}))).await;
}

#[tokio::test]
async fn logit_bias_is_rejected() {
    assert_rejected(
        chat_with("x", json!({"logit_bias": {"50256": -100}})),
        "logit_bias",
        "unsupported_parameter",
    )
    .await;
}

#[tokio::test]
async fn tools_on_offer_are_accepted_and_never_called() {
    // Open WebUI sends its built-in tools with every chat; with tool_choice auto the model may
    // answer in text, which is all this engine does.
    let tools = json!([{"type": "function", "function": {"name": "f"}}]);
    assert_accepted(chat_with("x", json!({"tools": tools}))).await;
    assert_accepted(chat_with("x", json!({"tools": tools, "tool_choice": "auto"}))).await;
    assert_accepted(chat_with("x", json!({"tools": []}))).await;
    assert_rejected(chat_with("x", json!({"tools": "f"})), "tools", "invalid_value").await;
}

#[tokio::test]
async fn a_forced_tool_call_is_rejected() {
    assert_rejected(
        chat_with("x", json!({"tool_choice": "required"})),
        "tool_choice",
        "unsupported_parameter",
    )
    .await;
    assert_rejected(
        chat_with(
            "x",
            json!({"tool_choice": {"type": "function", "function": {"name": "f"}}}),
        ),
        "tool_choice",
        "unsupported_parameter",
    )
    .await;
    assert_accepted(chat_with("x", json!({"tool_choice": "none"}))).await;
    assert_accepted(chat_with("x", json!({"tool_choice": "auto"}))).await;
}

#[tokio::test]
async fn response_format_other_than_text_is_rejected() {
    assert_rejected(
        chat_with("x", json!({"response_format": {"type": "json_object"}})),
        "response_format",
        "unsupported_parameter",
    )
    .await;
    assert_rejected(
        chat_with(
            "x",
            json!({"response_format": {"type": "json_schema", "json_schema": {}}}),
        ),
        "response_format",
        "unsupported_parameter",
    )
    .await;
    assert_accepted(chat_with("x", json!({"response_format": {"type": "text"}}))).await;
}

#[tokio::test]
async fn logprobs_are_rejected() {
    assert_rejected(
        chat_with("x", json!({"logprobs": true})),
        "logprobs",
        "unsupported_parameter",
    )
    .await;
    assert_rejected(
        chat_with("x", json!({"top_logprobs": 3})),
        "top_logprobs",
        "unsupported_parameter",
    )
    .await;
    assert_accepted(chat_with("x", json!({"logprobs": false}))).await;
}

// --- ignored fields -------------------------------------------------------------------------

#[tokio::test]
async fn user_metadata_and_unknown_fields_are_ignored() {
    assert_accepted(chat_with(
        "x",
        json!({"user": "u-1", "metadata": {"a": "b"}, "store": true, "service_tier": "auto",
               "frobnicate": [1, 2, 3], "parallel_tool_calls": false}),
    ))
    .await;
}

// --- oil.steering ---------------------------------------------------------------------------

#[tokio::test]
async fn oil_steering_reaches_the_engine() {
    let server = start(MockEngine::new().with_steering_ids(&["honesty", "formal"]), 4).await;
    let body = chat_with(
        "x",
        json!({"oil": {"steering": [{"id": "honesty", "strength": 1.5}, {"id": "formal", "strength": -0.5}]}}),
    );
    let mut r = Http::post(server.addr, CHAT, &body).await;
    assert_eq!(r.status, 200);
    let _ = r.text().await;
    let steering = server.engine.last_request().unwrap().steering;
    assert_eq!(steering.len(), 2);
    assert_eq!(steering[0].id, "honesty");
    assert_eq!(steering[0].strength, 1.5);
    assert_eq!(steering[1].strength, -0.5);
}

#[tokio::test]
async fn oil_steering_is_validated() {
    assert_rejected(
        chat_with("x", json!({"oil": {"steering": "honesty"}})),
        "oil.steering",
        "invalid_value",
    )
    .await;
    assert_rejected(
        chat_with("x", json!({"oil": {"steering": [{"strength": 1}]}})),
        "oil.steering[0].id",
        "invalid_value",
    )
    .await;
    assert_rejected(
        chat_with(
            "x",
            json!({"oil": {"steering": [{"id": "a", "strength": "high"}]}}),
        ),
        "oil.steering[0].strength",
        "invalid_value",
    )
    .await;
    assert_rejected(
        chat_with("x", json!({"oil": {"steering": [{"id": "a", "strength": 1e9}]}})),
        "oil.steering[0].strength",
        "invalid_value",
    )
    .await;
    assert_rejected(chat_with("x", json!({"oil": 1})), "oil", "invalid_value").await;
}

#[tokio::test]
async fn an_unknown_steering_id_is_400_from_the_engine() {
    let server = start(MockEngine::new().with_steering_ids(&["honesty"]), 4).await;
    let body = chat_with("x", json!({"oil": {"steering": [{"id": "nope", "strength": 1}]}}));
    let mut r = Http::post(server.addr, CHAT, &body).await;
    assert_eq!(r.status, 400);
    let json = r.json().await;
    assert_eq!(json["error"]["param"], "oil.steering[0].id");
}

// --- error shape and status codes -----------------------------------------------------------

#[tokio::test]
async fn error_bodies_have_message_type_param_and_code() {
    let (status, json) = post(json!({"model": "nope", "messages": [{"role": "user", "content": "x"}]})).await;
    assert_eq!(status, 404);
    let err = json["error"].as_object().expect("error object");
    for key in ["message", "type", "param", "code"] {
        assert!(err.contains_key(key), "missing {key} in {json}");
    }
}

#[tokio::test]
async fn invalid_json_is_400_and_never_a_panic() {
    let server = start(MockEngine::new(), 4).await;
    for body in [&b"{not json"[..], b"[]", b"\"str\"", b"", b"\xff\xfe"] {
        let mut r = Http::post_raw(server.addr, CHAT, body, "").await;
        assert_eq!(r.status, 400, "{body:?}");
        let json = r.json().await;
        assert_eq!(json["error"]["type"], "invalid_request_error");
        assert_eq!(json["error"]["code"], "invalid_json");
    }
    // The server is still serving.
    let mut ok = Http::post(server.addr, CHAT, &chat("hi")).await;
    assert_eq!(ok.status, 200);
    let _ = ok.text().await;
}

#[tokio::test]
async fn a_body_over_the_limit_is_413_json() {
    let server = start(MockEngine::new(), 4).await;
    let big = chat(&"x".repeat(5 * 1024 * 1024)).to_string();
    let mut r = Http::post_raw(server.addr, CHAT, big.as_bytes(), "").await;
    assert_eq!(r.status, 413);
    let json = r.json().await;
    assert_eq!(json["error"]["code"], "request_too_large");
}

#[tokio::test]
async fn a_prompt_longer_than_the_context_is_409_with_both_lengths() {
    let server = start(MockEngine::new().with_context_length(16), 4).await;
    let mut r = Http::post(server.addr, CHAT, &chat(&"word ".repeat(100))).await;
    assert_eq!(r.status, 409);
    let json = r.json().await;
    assert_eq!(json["error"]["code"], "context_length_exceeded");
    assert_eq!(json["error"]["type"], "invalid_request_error");
    let message = json["error"]["message"].as_str().unwrap();
    assert!(message.contains("16"), "{message}");
    assert!(message.contains("129") || message.contains("tokens"), "{message}");
}

#[tokio::test]
async fn a_full_queue_is_503_with_retry_after() {
    // Capacity 1: one slow streaming request holds the only slot.
    let engine = MockEngine::new().with_delay(Duration::from_millis(100));
    let server = start(engine, 1).await;
    let first = Http::post(server.addr, CHAT, &chat_with("one", json!({"stream": true}))).await;
    assert_eq!(first.status, 200);
    let mut second = Http::post(server.addr, CHAT, &chat("two")).await;
    assert_eq!(second.status, 503);
    assert_eq!(second.header("retry-after").as_deref(), Some("1"));
    let json = second.json().await;
    assert_eq!(json["error"]["type"], "server_error");
    assert_eq!(json["error"]["code"], "server_busy");
    drop(first);
}

#[tokio::test]
async fn without_an_engine_the_api_is_503_model_not_loaded() {
    let addr = start_without_engine().await;
    let mut r = Http::post(addr, CHAT, &chat("hi")).await;
    assert_eq!(r.status, 503);
    assert_eq!(r.json().await["error"]["code"], "model_not_loaded");
    let r = Http::get(addr, "/v1/models", "").await;
    assert_eq!(r.status, 503);
}

// --- /v1/completions ------------------------------------------------------------------------

#[tokio::test]
async fn completions_validate_their_own_fields() {
    let server = start(MockEngine::new(), 4).await;
    let path = "/v1/completions";
    for (body, param, code) in [
        (
            json!({"model": "mock-model"}),
            "prompt",
            "missing_required_parameter",
        ),
        (
            json!({"model": "mock-model", "prompt": 5}),
            "prompt",
            "invalid_value",
        ),
        (
            json!({"model": "mock-model", "prompt": "a", "n": 2}),
            "n",
            "unsupported_parameter",
        ),
        (
            json!({"model": "mock-model", "prompt": "a", "logprobs": 1}),
            "logprobs",
            "unsupported_parameter",
        ),
        (
            json!({"model": "mock-model", "prompt": "a", "echo": true}),
            "echo",
            "unsupported_parameter",
        ),
        (
            json!({"model": "mock-model", "prompt": "a", "temperature": 9}),
            "temperature",
            "invalid_value",
        ),
        (
            json!({"model": "mock-model", "prompt": ["a", "b"]}),
            "prompt",
            "unsupported_parameter",
        ),
    ] {
        let mut r = Http::post(server.addr, path, &body).await;
        assert_eq!(r.status, 400, "{body}");
        let json = r.json().await;
        assert_eq!(json["error"]["param"], param, "{json}");
        assert_eq!(json["error"]["code"], code, "{json}");
    }
    let mut ok = Http::post(
        server.addr,
        path,
        &json!({"model": "mock-model", "prompt": ["hi"]}),
    )
    .await;
    assert_eq!(ok.status, 200);
    let _ = ok.text().await;
}
