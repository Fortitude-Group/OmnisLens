//! Request validation: the honoured / rejected / ignored table in contracts/openai-api.md.
//!
//! Requests are parsed as loose JSON and checked field by field so every error can name the
//! field. Unknown fields are ignored on purpose. Nothing here panics on client input.

use serde_json::{Map, Value};

use super::error::ApiError;
use crate::engine::{ChatMessage, GenerateRequest, Prompt, Sampling, SteeringControl};

const MAX_MESSAGES: usize = 2048;
const MAX_STOP: usize = 4;
const MAX_STOP_BYTES: usize = 1024;
const MAX_STEERING: usize = 32;
const MAX_STEERING_ID_BYTES: usize = 128;
const MAX_STEERING_STRENGTH: f64 = 100.0;

/// A request that passed validation.
#[derive(Debug, Clone, PartialEq)]
pub struct Parsed {
    pub model: String,
    pub stream: bool,
    pub include_usage: bool,
    pub request: GenerateRequest,
}

type Obj = Map<String, Value>;

fn parse_object(body: &[u8]) -> Result<Obj, ApiError> {
    match serde_json::from_slice::<Value>(body) {
        Ok(Value::Object(o)) => Ok(o),
        Ok(_) => Err(ApiError::invalid_body("the request body must be a JSON object")),
        Err(e) => Err(ApiError::invalid_body(format!(
            "the request body is not valid JSON: {e}"
        ))),
    }
}

/// The field's value, treating JSON `null` like an absent field (SDKs send nulls).
fn field<'a>(obj: &'a Obj, name: &str) -> Option<&'a Value> {
    obj.get(name).filter(|v| !v.is_null())
}

fn number(obj: &Obj, name: &str, min: f64, max: f64) -> Result<Option<f32>, ApiError> {
    let Some(v) = field(obj, name) else {
        return Ok(None);
    };
    let n = v
        .as_f64()
        .ok_or_else(|| ApiError::invalid(name, format!("'{name}' must be a number")))?;
    if !n.is_finite() || n < min || n > max {
        return Err(ApiError::invalid(
            name,
            format!("'{name}' must be between {min} and {max}, got {n}"),
        ));
    }
    Ok(Some(n as f32))
}

fn integer(obj: &Obj, name: &str, min: u64, max: u64) -> Result<Option<u64>, ApiError> {
    let Some(v) = field(obj, name) else {
        return Ok(None);
    };
    let n = v
        .as_u64()
        .ok_or_else(|| ApiError::invalid(name, format!("'{name}' must be a non-negative integer")))?;
    if n < min || n > max {
        return Err(ApiError::invalid(
            name,
            format!("'{name}' must be between {min} and {max}, got {n}"),
        ));
    }
    Ok(Some(n))
}

fn boolean(obj: &Obj, name: &str) -> Result<Option<bool>, ApiError> {
    match field(obj, name) {
        None => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(ApiError::invalid(name, format!("'{name}' must be true or false"))),
    }
}

fn reject_if_set(obj: &Obj, name: &str) -> Result<(), ApiError> {
    match field(obj, name) {
        None => Ok(()),
        Some(_) => Err(ApiError::unsupported_parameter(name)),
    }
}

/// Fields every endpoint rejects: `n > 1`, `logit_bias`, `logprobs`.
fn reject_unsupported(obj: &Obj) -> Result<(), ApiError> {
    if let Some(n) = field(obj, "n") {
        match n.as_u64() {
            Some(1) => {}
            Some(_) => return Err(ApiError::unsupported_parameter("n")),
            None => return Err(ApiError::invalid("n", "'n' must be a positive integer")),
        }
    }
    match field(obj, "logit_bias") {
        None => {}
        Some(Value::Object(m)) if m.is_empty() => {}
        Some(_) => return Err(ApiError::unsupported_parameter("logit_bias")),
    }
    match field(obj, "logprobs") {
        None | Some(Value::Bool(false)) => {}
        Some(_) => return Err(ApiError::unsupported_parameter("logprobs")),
    }
    reject_if_set(obj, "top_logprobs")
}

fn stop_sequences(obj: &Obj) -> Result<Vec<String>, ApiError> {
    let items: Vec<&Value> = match field(obj, "stop") {
        None => return Ok(Vec::new()),
        Some(Value::String(_)) => vec![field(obj, "stop").unwrap_or(&Value::Null)],
        Some(Value::Array(a)) => a.iter().collect(),
        Some(_) => {
            return Err(ApiError::invalid(
                "stop",
                "'stop' must be a string or an array of strings",
            ));
        }
    };
    if items.len() > MAX_STOP {
        return Err(ApiError::invalid(
            "stop",
            format!("'stop' takes at most {MAX_STOP} sequences, got {}", items.len()),
        ));
    }
    let mut out = Vec::with_capacity(items.len());
    for (i, item) in items.into_iter().enumerate() {
        let Some(s) = item.as_str() else {
            return Err(ApiError::invalid(
                &format!("stop[{i}]"),
                "'stop' entries must be strings",
            ));
        };
        if s.is_empty() || s.len() > MAX_STOP_BYTES {
            return Err(ApiError::invalid(
                &format!("stop[{i}]"),
                format!("'stop' entries must be 1 to {MAX_STOP_BYTES} bytes long"),
            ));
        }
        out.push(s.to_string());
    }
    Ok(out)
}

fn steering(obj: &Obj) -> Result<Vec<SteeringControl>, ApiError> {
    let Some(oil) = field(obj, "oil") else {
        return Ok(Vec::new());
    };
    let Value::Object(oil) = oil else {
        return Err(ApiError::invalid("oil", "'oil' must be an object"));
    };
    let Some(list) = field(oil, "steering") else {
        return Ok(Vec::new());
    };
    let Value::Array(list) = list else {
        return Err(ApiError::invalid(
            "oil.steering",
            "'oil.steering' must be an array of {id, strength}",
        ));
    };
    if list.len() > MAX_STEERING {
        return Err(ApiError::invalid(
            "oil.steering",
            format!("'oil.steering' takes at most {MAX_STEERING} controls"),
        ));
    }
    let mut out = Vec::with_capacity(list.len());
    for (i, item) in list.iter().enumerate() {
        let at = |f: &str| format!("oil.steering[{i}].{f}");
        let Value::Object(item) = item else {
            return Err(ApiError::invalid(
                &format!("oil.steering[{i}]"),
                "each steering control must be an object {id, strength}",
            ));
        };
        let id = match item.get("id") {
            Some(Value::String(s)) if !s.is_empty() && s.len() <= MAX_STEERING_ID_BYTES => s.clone(),
            _ => {
                return Err(ApiError::invalid(
                    &at("id"),
                    format!("'id' must be a string of 1 to {MAX_STEERING_ID_BYTES} bytes"),
                ));
            }
        };
        let strength = item
            .get("strength")
            .and_then(Value::as_f64)
            .filter(|s| s.is_finite() && s.abs() <= MAX_STEERING_STRENGTH)
            .ok_or_else(|| {
                ApiError::invalid(
                    &at("strength"),
                    format!("'strength' must be a number between -{MAX_STEERING_STRENGTH} and {MAX_STEERING_STRENGTH}"),
                )
            })?;
        out.push(SteeringControl {
            id,
            strength: strength as f32,
        });
    }
    Ok(out)
}

fn sampling(obj: &Obj) -> Result<Sampling, ApiError> {
    let seed = match field(obj, "seed") {
        None => None,
        Some(v) => Some(
            v.as_u64()
                .or_else(|| v.as_i64().map(|i| i as u64))
                .ok_or_else(|| ApiError::invalid("seed", "'seed' must be an integer"))?,
        ),
    };
    Ok(Sampling {
        temperature: number(obj, "temperature", 0.0, 2.0)?,
        top_p: number(obj, "top_p", 0.0, 1.0)?,
        top_k: integer(obj, "top_k", 0, 1_000_000)?.map(|k| k as u32),
        presence_penalty: number(obj, "presence_penalty", -2.0, 2.0)?,
        frequency_penalty: number(obj, "frequency_penalty", -2.0, 2.0)?,
        seed,
    })
}

/// `max_completion_tokens` wins over `max_tokens` when both are given.
fn max_tokens(obj: &Obj) -> Result<Option<u32>, ApiError> {
    let cap = u64::from(u32::MAX);
    let new = integer(obj, "max_completion_tokens", 1, cap)?;
    let old = integer(obj, "max_tokens", 1, cap)?;
    Ok(new.or(old).map(|n| n as u32))
}

fn stream_flags(obj: &Obj) -> Result<(bool, bool), ApiError> {
    let stream = boolean(obj, "stream")?.unwrap_or(false);
    let include_usage = match field(obj, "stream_options") {
        None => false,
        Some(Value::Object(o)) => boolean(o, "include_usage")
            .map_err(|_| {
                ApiError::invalid(
                    "stream_options.include_usage",
                    "'include_usage' must be true or false",
                )
            })?
            .unwrap_or(false),
        Some(_) => {
            return Err(ApiError::invalid(
                "stream_options",
                "'stream_options' must be an object",
            ));
        }
    };
    Ok((stream, include_usage))
}

fn model(obj: &Obj) -> Result<String, ApiError> {
    match field(obj, "model") {
        None => Err(ApiError::missing("model")),
        Some(Value::String(s)) if !s.is_empty() => Ok(s.clone()),
        Some(_) => Err(ApiError::invalid("model", "'model' must be a non-empty string")),
    }
}

fn content_text(value: Option<&Value>, at: &str, allow_empty: bool) -> Result<String, ApiError> {
    match value {
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Null) | None if allow_empty => Ok(String::new()),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for (j, part) in parts.iter().enumerate() {
                let here = format!("{at}[{j}]");
                let Value::Object(part) = part else {
                    return Err(ApiError::invalid(&here, "each content part must be an object"));
                };
                match part.get("type").and_then(Value::as_str) {
                    Some("text") => match part.get("text") {
                        Some(Value::String(s)) => text.push_str(s),
                        _ => {
                            return Err(ApiError::invalid(
                                &format!("{here}.text"),
                                "'text' must be a string",
                            ));
                        }
                    },
                    Some(other) => return Err(ApiError::unsupported_content(&format!("{here}.type"), other)),
                    None => {
                        return Err(ApiError::invalid(
                            &format!("{here}.type"),
                            "content parts need a 'type'",
                        ));
                    }
                }
            }
            Ok(text)
        }
        _ => Err(ApiError::invalid(
            at,
            "'content' must be a string or an array of {type:\"text\"} parts",
        )),
    }
}

fn messages(obj: &Obj) -> Result<Vec<ChatMessage>, ApiError> {
    let list = match field(obj, "messages") {
        None => return Err(ApiError::missing("messages")),
        Some(Value::Array(a)) => a,
        Some(_) => return Err(ApiError::invalid("messages", "'messages' must be an array")),
    };
    if list.is_empty() {
        return Err(ApiError::invalid("messages", "'messages' must not be empty"));
    }
    if list.len() > MAX_MESSAGES {
        return Err(ApiError::invalid(
            "messages",
            format!("'messages' takes at most {MAX_MESSAGES} entries"),
        ));
    }
    let mut out = Vec::with_capacity(list.len());
    for (i, m) in list.iter().enumerate() {
        let Value::Object(m) = m else {
            return Err(ApiError::invalid(
                &format!("messages[{i}]"),
                "each message must be an object",
            ));
        };
        let role = match m.get("role").and_then(Value::as_str) {
            Some("developer") | Some("system") => "system",
            Some("user") => "user",
            Some("assistant") => "assistant",
            Some(other) => {
                return Err(ApiError::invalid(
                    &format!("messages[{i}].role"),
                    format!("role '{other}' is not supported; use system, developer, user or assistant"),
                ));
            }
            None => {
                return Err(ApiError::invalid(
                    &format!("messages[{i}].role"),
                    "'role' is required",
                ));
            }
        };
        // An assistant turn that only carried tool calls has no content.
        let text = content_text(
            m.get("content"),
            &format!("messages[{i}].content"),
            role == "assistant",
        )?;
        out.push(ChatMessage {
            role: role.to_string(),
            content: text,
        });
    }
    Ok(out)
}

fn chat_extensions(obj: &Obj) -> Result<Option<bool>, ApiError> {
    match field(obj, "chat_template_kwargs") {
        None => Ok(None),
        Some(Value::Object(k)) => boolean(k, "enable_thinking").map_err(|_| {
            ApiError::invalid(
                "chat_template_kwargs.enable_thinking",
                "'enable_thinking' must be true or false",
            )
        }),
        Some(_) => Err(ApiError::invalid(
            "chat_template_kwargs",
            "'chat_template_kwargs' must be an object",
        )),
    }
}

fn reject_chat_only(obj: &Obj) -> Result<(), ApiError> {
    // Tools on offer are fine: with tool_choice "auto" the model may always answer in text, and
    // this one always does. Open WebUI sends its built-in tools with every chat. A tool_choice
    // that forces a call ("required" or a named function) can't be honoured, so it's refused.
    match field(obj, "tools") {
        None | Some(Value::Array(_)) => {}
        Some(_) => return Err(ApiError::invalid("tools", "'tools' must be an array")),
    }
    match field(obj, "tool_choice") {
        None => {}
        Some(Value::String(s)) if s == "none" || s == "auto" => {}
        Some(_) => return Err(ApiError::unsupported_parameter("tool_choice")),
    }
    match field(obj, "response_format") {
        None => {}
        Some(Value::Object(o)) if o.get("type").and_then(Value::as_str) == Some("text") => {}
        Some(_) => return Err(ApiError::unsupported_parameter("response_format")),
    }
    Ok(())
}

/// Validate a `/v1/chat/completions` body.
pub fn parse_chat(body: &[u8]) -> Result<Parsed, ApiError> {
    let obj = parse_object(body)?;
    let model = model(&obj)?;
    reject_unsupported(&obj)?;
    reject_chat_only(&obj)?;
    let messages = messages(&obj)?;
    let (stream, include_usage) = stream_flags(&obj)?;
    let request = GenerateRequest {
        prompt: Prompt::Chat(messages),
        max_tokens: max_tokens(&obj)?,
        sampling: sampling(&obj)?,
        stop: stop_sequences(&obj)?,
        enable_thinking: chat_extensions(&obj)?,
        steering: steering(&obj)?,
    };
    Ok(Parsed {
        model,
        stream,
        include_usage,
        request,
    })
}

/// Validate a `/v1/completions` body.
pub fn parse_completion(body: &[u8]) -> Result<Parsed, ApiError> {
    let obj = parse_object(body)?;
    let model = model(&obj)?;
    reject_unsupported(&obj)?;
    reject_if_set(&obj, "suffix")?;
    if boolean(&obj, "echo")? == Some(true) {
        return Err(ApiError::unsupported_parameter("echo"));
    }
    if let Some(b) = integer(&obj, "best_of", 1, 1_000)? {
        if b > 1 {
            return Err(ApiError::unsupported_parameter("best_of"));
        }
    }
    let prompt = match field(&obj, "prompt") {
        None => return Err(ApiError::missing("prompt")),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) => match a.as_slice() {
            [Value::String(s)] => s.clone(),
            [] => return Err(ApiError::invalid("prompt", "'prompt' must not be empty")),
            [_] => {
                return Err(ApiError::invalid(
                    "prompt",
                    "token-array prompts are not supported; send text",
                ));
            }
            _ => return Err(ApiError::unsupported_parameter("prompt")),
        },
        Some(_) => return Err(ApiError::invalid("prompt", "'prompt' must be a string")),
    };
    let (stream, include_usage) = stream_flags(&obj)?;
    let request = GenerateRequest {
        prompt: Prompt::Raw(prompt),
        max_tokens: max_tokens(&obj)?,
        sampling: sampling(&obj)?,
        stop: stop_sequences(&obj)?,
        enable_thinking: None,
        steering: steering(&obj)?,
    };
    Ok(Parsed {
        model,
        stream,
        include_usage,
        request,
    })
}
