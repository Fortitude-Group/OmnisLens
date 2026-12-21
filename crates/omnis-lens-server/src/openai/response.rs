//! JSON bodies for responses and stream chunks, for both `chat.completion` and
//! `text_completion`.

use serde_json::{Value, json};

use crate::engine::{Finish, FinishReason};

/// Which endpoint a response belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Chat,
    Text,
}

/// What every chunk of one response shares.
#[derive(Debug, Clone)]
pub struct Shape {
    pub kind: Kind,
    pub id: String,
    pub created: u64,
    pub model: String,
}

/// `finish_reason` as the API spells it. Only `stop` and `length` exist for us.
pub fn finish_reason(r: FinishReason) -> &'static str {
    match r {
        FinishReason::Stop | FinishReason::Cancelled => "stop",
        FinishReason::Length | FinishReason::ContextFull => "length",
    }
}

pub fn usage(f: &Finish) -> Value {
    json!({
        "prompt_tokens": f.prompt_tokens,
        "completion_tokens": f.completion_tokens,
        "total_tokens": f.prompt_tokens + f.completion_tokens,
    })
}

impl Shape {
    pub fn new(kind: Kind, request_id: &str, created: u64, model: &str) -> Self {
        let prefix = match kind {
            Kind::Chat => "chatcmpl",
            Kind::Text => "cmpl",
        };
        Self {
            kind,
            id: format!("{prefix}-{request_id}"),
            created,
            model: model.to_string(),
        }
    }

    fn object(&self, stream: bool) -> &'static str {
        match (self.kind, stream) {
            (Kind::Chat, true) => "chat.completion.chunk",
            (Kind::Chat, false) => "chat.completion",
            (Kind::Text, _) => "text_completion",
        }
    }

    fn envelope(&self, stream: bool, choices: Value) -> Value {
        json!({
            "id": self.id,
            "object": self.object(stream),
            "created": self.created,
            "model": self.model,
            "choices": choices,
        })
    }

    /// The first chunk of a chat stream: `delta:{role:"assistant",content:""}`.
    pub fn role_chunk(&self) -> Value {
        self.envelope(
            true,
            json!([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]),
        )
    }

    /// A content or reasoning delta. Reasoning only exists for chat.
    pub fn delta_chunk(&self, reasoning: bool, text: &str) -> Value {
        let choice = match (self.kind, reasoning) {
            (Kind::Chat, false) => json!({"index": 0, "delta": {"content": text}, "finish_reason": null}),
            (Kind::Chat, true) => {
                json!({"index": 0, "delta": {"reasoning_content": text}, "finish_reason": null})
            }
            (Kind::Text, _) => json!({"index": 0, "text": text, "finish_reason": null}),
        };
        self.envelope(true, json!([choice]))
    }

    /// The last choice chunk: an empty delta carrying `finish_reason`.
    pub fn finish_chunk(&self, reason: FinishReason) -> Value {
        let r = finish_reason(reason);
        let choice = match self.kind {
            Kind::Chat => json!({"index": 0, "delta": {}, "finish_reason": r}),
            Kind::Text => json!({"index": 0, "text": "", "finish_reason": r}),
        };
        self.envelope(true, json!([choice]))
    }

    /// The usage chunk sent when `stream_options.include_usage` is set: no choices.
    pub fn usage_chunk(&self, f: &Finish) -> Value {
        let mut v = self.envelope(true, json!([]));
        v["usage"] = usage(f);
        v
    }

    /// A whole non-streamed response.
    pub fn full(&self, content: &str, reasoning: &str, f: &Finish) -> Value {
        let r = finish_reason(f.reason);
        let choice = match self.kind {
            Kind::Chat => {
                let mut message = json!({"role": "assistant", "content": content});
                if !reasoning.is_empty() {
                    message["reasoning_content"] = json!(reasoning);
                }
                json!({"index": 0, "message": message, "finish_reason": r})
            }
            Kind::Text => json!({"index": 0, "text": content, "finish_reason": r}),
        };
        let mut v = self.envelope(false, json!([choice]));
        v["usage"] = usage(f);
        v
    }
}
