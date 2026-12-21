//! One test per row of the request table in contracts/openai-api.md, plus the error shape.

mod common;

use common::{Http, assert_accepted, assert_rejected, chat, chat_with, post, start};
use omnis_lens_server::engine::{MockEngine, Prompt};
use serde_json::json;

const CHAT: &str = "/v1/chat/completions";

// --- endpoints ----------------------------------------------------------------------------

#[tokio::test]
async fn models_lists_the_loaded_model() {
    let server = start(MockEngine::new(), 4).await;
    let mut r = Http::get(server.addr, "/v1/models", "").await;
    assert_eq!(r.status, 200);
    let json = r.json().await;
    assert_eq!(json["object"], "list");
    let model = &json["data"][0];
    assert_eq!(model["id"], "mock-model");
    assert_eq!(model["object"], "model");
    assert_eq!(model["owned_by"], "omnis-lens");
    assert!(model["created"].as_u64().is_some_and(|c| c > 1_600_000_000));
}

#[tokio::test]
async fn any_authorization_header_is_accepted_and_ignored() {
    let server = start(MockEngine::new(), 4).await;
    let body = chat("hi").to_string();
    let mut r = Http::post_raw(
        server.addr,
        CHAT,
        body.as_bytes(),
        "Authorization: Bearer not-needed\r\n",
    )
    .await;
    assert_eq!(r.status, 200);
    let _ = r.text().await;
}

// --- model --------------------------------------------------------------------------------

#[tokio::test]
async fn unknown_model_is_404_model_not_found() {
    let (status, json) =
        post(json!({"model": "gpt-4", "messages": [{"role": "user", "content": "x"}]})).await;
    assert_eq!(status, 404);
    assert_eq!(json["error"]["code"], "model_not_found");
    assert_eq!(json["error"]["param"], "model");
    assert_eq!(json["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn an_alias_is_accepted_as_the_model() {
    let server = start(MockEngine::new().with_alias("qwen"), 4).await;
    let body = json!({"model": "qwen", "messages": [{"role": "user", "content": "x"}]});
    let mut r = Http::post(server.addr, CHAT, &body).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.json().await["model"], "mock-model");
}

#[tokio::test]
async fn missing_or_non_string_model_is_400() {
    assert_rejected(
        json!({"messages": [{"role": "user", "content": "x"}]}),
        "model",
        "missing_required_parameter",
    )
    .await;
    assert_rejected(
        json!({"model": 7, "messages": [{"role": "user", "content": "x"}]}),
        "model",
        "invalid_value",
    )
    .await;
}

// --- messages -----------------------------------------------------------------------------

#[tokio::test]
async fn roles_system_developer_user_assistant_are_accepted() {
    let server = start(MockEngine::new(), 4).await;
    let body = json!({"model": "mock-model", "messages": [
        {"role": "system", "content": "s"},
        {"role": "developer", "content": "d"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "last"},
    ]});
    let mut r = Http::post(server.addr, CHAT, &body).await;
    assert_eq!(r.status, 200);
    let _ = r.text().await;
    let req = server.engine.last_request().unwrap();
    let Prompt::Chat(messages) = req.prompt else {
        panic!("chat prompt")
    };
    let roles: Vec<&str> = messages.iter().map(|m| m.role.as_str()).collect();
    assert_eq!(roles, ["system", "system", "user", "assistant", "user"]);
}

#[tokio::test]
async fn content_may_be_an_array_of_text_parts() {
    let server = start(MockEngine::new(), 4).await;
    let body = json!({"model": "mock-model", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "ab"}, {"type": "text", "text": "cd"}]}
    ]});
    let mut r = Http::post(server.addr, CHAT, &body).await;
    assert_eq!(r.status, 200);
    let _ = r.text().await;
    let Prompt::Chat(m) = server.engine.last_request().unwrap().prompt else {
        panic!()
    };
    assert_eq!(m[0].content, "abcd");
}

#[tokio::test]
async fn image_parts_are_400_unsupported_content() {
    assert_rejected(
        json!({"model": "mock-model", "messages": [{"role": "user", "content": [
            {"type": "text", "text": "what is this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        ]}]}),
        "messages[0].content[1].type",
        "unsupported_content",
    )
    .await;
}

#[tokio::test]
async fn bad_messages_are_400_naming_the_field() {
    assert_rejected(
        json!({"model": "mock-model"}),
        "messages",
        "missing_required_parameter",
    )
    .await;
    assert_rejected(
        json!({"model": "mock-model", "messages": []}),
        "messages",
        "invalid_value",
    )
    .await;
    assert_rejected(
        json!({"model": "mock-model", "messages": [{"role": "tool", "content": "x"}]}),
        "messages[0].role",
        "invalid_value",
    )
    .await;
    assert_rejected(
        json!({"model": "mock-model", "messages": [{"role": "user", "content": 5}]}),
        "messages[0].content",
        "invalid_value",
    )
    .await;
    assert_rejected(
        json!({"model": "mock-model", "messages": [{"role": "user"}]}),
        "messages[0].content",
        "invalid_value",
    )
    .await;
}

// --- stream ---------------------------------------------------------------------------------

#[tokio::test]
async fn stream_and_stream_options_are_type_checked() {
    assert_rejected(
        chat_with("x", json!({"stream": "yes"})),
        "stream",
        "invalid_value",
    )
    .await;
    assert_rejected(
        chat_with("x", json!({"stream_options": {"include_usage": "yes"}})),
        "stream_options.include_usage",
        "invalid_value",
    )
    .await;
    assert_accepted(chat_with("x", json!({"stream": false, "stream_options": null}))).await;
}

// --- sampling fields: honoured, and out of range gives 400 naming the field -----------------

#[tokio::test]
async fn sampling_fields_reach_the_engine() {
    let server = start(MockEngine::new(), 4).await;
    let body = chat_with(
        "x",
        json!({"temperature": 0.5, "top_p": 0.9, "top_k": 40, "presence_penalty": 0.25,
               "frequency_penalty": -0.5, "seed": 42, "max_tokens": 7, "stop": ["a", "b"]}),
    );
    let mut r = Http::post(server.addr, CHAT, &body).await;
    assert_eq!(r.status, 200);
    let _ = r.text().await;
    let req = server.engine.last_request().unwrap();
    assert_eq!(req.sampling.temperature, Some(0.5));
    assert_eq!(req.sampling.top_p, Some(0.9));
    assert_eq!(req.sampling.top_k, Some(40));
    assert_eq!(req.sampling.presence_penalty, Some(0.25));
    assert_eq!(req.sampling.frequency_penalty, Some(-0.5));
    assert_eq!(req.sampling.seed, Some(42));
    assert_eq!(req.max_tokens, Some(7));
    assert_eq!(req.stop, ["a", "b"]);
}

#[tokio::test]
async fn nulls_count_as_absent() {
    assert_accepted(chat_with(
        "x",
        json!({"temperature": null, "top_p": null, "max_tokens": null, "stop": null, "seed": null,
               "logprobs": null, "n": null, "tools": null, "response_format": null}),
    ))
    .await;
}

#[tokio::test]
async fn temperature_out_of_range_is_400() {
    assert_rejected(
        chat_with("x", json!({"temperature": 2.5})),
        "temperature",
        "invalid_value",
    )
    .await;
    assert_rejected(
        chat_with("x", json!({"temperature": -0.1})),
        "temperature",
        "invalid_value",
    )
    .await;
    assert_rejected(
        chat_with("x", json!({"temperature": "hot"})),
        "temperature",
        "invalid_value",
    )
    .await;
}

#[tokio::test]
async fn top_p_out_of_range_is_400() {
    assert_rejected(chat_with("x", json!({"top_p": 1.5})), "top_p", "invalid_value").await;
}

#[tokio::test]
async fn top_k_must_be_a_non_negative_integer() {
    assert_rejected(chat_with("x", json!({"top_k": -1})), "top_k", "invalid_value").await;
    assert_rejected(chat_with("x", json!({"top_k": 1.5})), "top_k", "invalid_value").await;
    assert_accepted(chat_with("x", json!({"top_k": 0}))).await;
}

#[tokio::test]
async fn penalties_out_of_range_are_400() {
    assert_rejected(
        chat_with("x", json!({"presence_penalty": 3})),
        "presence_penalty",
        "invalid_value",
    )
    .await;
    assert_rejected(
        chat_with("x", json!({"frequency_penalty": -2.5})),
        "frequency_penalty",
        "invalid_value",
    )
    .await;
}

#[tokio::test]
async fn seed_must_be_an_integer() {
    assert_rejected(chat_with("x", json!({"seed": 1.5})), "seed", "invalid_value").await;
    assert_rejected(chat_with("x", json!({"seed": "abc"})), "seed", "invalid_value").await;
}

#[tokio::test]
async fn max_tokens_must_be_a_positive_integer() {
    assert_rejected(
        chat_with("x", json!({"max_tokens": 0})),
        "max_tokens",
        "invalid_value",
    )
    .await;
    assert_rejected(
        chat_with("x", json!({"max_tokens": -5})),
        "max_tokens",
        "invalid_value",
    )
    .await;
    assert_rejected(
        chat_with("x", json!({"max_tokens": 1.5})),
        "max_tokens",
        "invalid_value",
    )
    .await;
}

#[tokio::test]
async fn max_completion_tokens_is_honoured_and_wins_over_max_tokens() {
    let server = start(MockEngine::new(), 4).await;
    let body = chat_with("x", json!({"max_tokens": 9, "max_completion_tokens": 3}));
    let mut r = Http::post(server.addr, CHAT, &body).await;
    assert_eq!(r.status, 200);
    let json = r.json().await;
    assert_eq!(server.engine.last_request().unwrap().max_tokens, Some(3));
    assert_eq!(json["usage"]["completion_tokens"], 3);
    assert_eq!(json["choices"][0]["finish_reason"], "length");
    assert_rejected(
        chat_with("x", json!({"max_completion_tokens": 0})),
        "max_completion_tokens",
        "invalid_value",
    )
    .await;
}

#[tokio::test]
async fn stop_takes_a_string_or_up_to_four_strings() {
    let server = start(MockEngine::new(), 4).await;
    let mut r = Http::post(server.addr, CHAT, &chat_with("x", json!({"stop": "END"}))).await;
    assert_eq!(r.status, 200);
    let _ = r.text().await;
    assert_eq!(server.engine.last_request().unwrap().stop, ["END"]);

    assert_rejected(
        chat_with("x", json!({"stop": ["a", "b", "c", "d", "e"]})),
        "stop",
        "invalid_value",
    )
    .await;
    assert_rejected(chat_with("x", json!({"stop": [1]})), "stop[0]", "invalid_value").await;
    assert_rejected(chat_with("x", json!({"stop": [""]})), "stop[0]", "invalid_value").await;
    assert_rejected(chat_with("x", json!({"stop": 5})), "stop", "invalid_value").await;
}

// --- chat_template_kwargs.enable_thinking ---------------------------------------------------

#[tokio::test]
async fn enable_thinking_is_honoured() {
    let server = start(MockEngine::new(), 4).await;
    let body = chat_with("x", json!({"chat_template_kwargs": {"enable_thinking": false}}));
    let mut r = Http::post(server.addr, CHAT, &body).await;
    assert_eq!(r.status, 200);
    let json = r.json().await;
    assert_eq!(server.engine.last_request().unwrap().enable_thinking, Some(false));
    // The mock only thinks when asked to, so no reasoning came back.
    assert!(
        json["choices"][0]["message"].get("reasoning_content").is_none(),
        "{json}"
    );

    assert_rejected(
        chat_with("x", json!({"chat_template_kwargs": {"enable_thinking": "no"}})),
        "chat_template_kwargs.enable_thinking",
        "invalid_value",
    )
    .await;
    assert_rejected(
        chat_with("x", json!({"chat_template_kwargs": 3})),
        "chat_template_kwargs",
        "invalid_value",
    )
    .await;
}
