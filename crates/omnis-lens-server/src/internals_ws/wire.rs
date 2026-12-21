//! JSON messages of the internals stream (contracts/internals-stream.md, protocol 1.0.0).

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub const PROTOCOL_VERSION: &str = "1.0.0";
pub const PROTOCOL_MAJOR: u16 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub arch: String,
    pub n_layers: u32,
    /// One entry per layer, for example `full_attention` or `linear_attention`.
    pub layer_kinds: Vec<String>,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub n_v_heads: u32,
    pub hidden: u32,
    pub vocab: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceInfo {
    pub name: String,
    pub backend: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SteeringControl {
    pub id: String,
    pub name: String,
    pub description: String,
    pub layer: u32,
    /// `[min, max]`; a steer request is clamped into it.
    pub range: [f32; 2],
    pub strength: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlState {
    pub id: String,
    pub strength: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RequestSource {
    Api,
    Terminal,
    Visualiser,
    Lmstudio,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextToken {
    pub id: u32,
    pub text: String,
    pub special: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
    ContextFull,
}

/// Which head a prefill matrix covers: the string `"mean"` or a head index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum HeadSel {
    Index(u32),
    Name(String),
}

impl HeadSel {
    pub fn mean() -> Self {
        HeadSel::Name("mean".into())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopToken {
    pub id: u32,
    pub text: String,
    pub prob: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AblationEntry {
    pub index: u32,
    /// How far the answer's log-probability fell when this token was removed (never negative).
    pub drop: f64,
}

/// Server to client, text frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerMsg {
    Hello {
        protocol: String,
        model: ModelInfo,
        device: DeviceInfo,
        steering_controls: Vec<SteeringControl>,
    },
    RequestStart {
        request_id: String,
        source: RequestSource,
        context_tokens: Vec<ContextToken>,
        prompt_len: u32,
    },
    /// Followed by exactly one binary frame holding `prompt_len * prompt_len` f16 values,
    /// row-major `[query][key]`. That frame has no `OILT` header.
    PrefillAttention {
        request_id: String,
        layer: u32,
        head: HeadSel,
    },
    RequestEnd {
        request_id: String,
        finish_reason: FinishReason,
        tokens: u32,
        ttft_ms: f64,
        tok_per_s: f64,
    },
    LensFull {
        request_id: String,
        index: u32,
        layer: u32,
        top: Vec<TopToken>,
    },
    SteeringState {
        controls: Vec<ControlState>,
    },
    /// Reply to `ablate`. Not in protocol 1.0.0 as first written; added so the reply has a type.
    AblationResult {
        request_id: String,
        base_logp: f64,
        tokens: Vec<AblationEntry>,
    },
    /// This client was too slow and the oldest `count` events were skipped.
    FramesDropped {
        count: u64,
    },
    Error {
        code: String,
        message: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        request_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        index: Option<u32>,
    },
}

impl ServerMsg {
    pub fn error(code: &str, message: impl Into<String>) -> Self {
        ServerMsg::Error {
            code: code.into(),
            message: message.into(),
            request_id: None,
            index: None,
        }
    }
}

/// Client to server, text frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientMsg {
    Subscribe {
        attention_layers: Vec<u32>,
        #[serde(default)]
        full_rows: bool,
    },
    /// The body is the same as `/v1/chat/completions`, alongside `type`.
    Chat {
        #[serde(flatten)]
        body: Map<String, Value>,
    },
    Steer {
        id: String,
        strength: f32,
    },
    LensRequest {
        request_id: String,
        index: u32,
        layer: u32,
    },
    Ablate {
        request_id: String,
        token_indexes: Vec<u32>,
    },
}

/// What the engine side knows about itself; the hub adds the protocol version.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Hello {
    pub model: ModelInfo,
    pub device: DeviceInfo,
    pub steering_controls: Vec<SteeringControl>,
}

impl Hello {
    pub fn into_message(self) -> ServerMsg {
        ServerMsg::Hello {
            protocol: PROTOCOL_VERSION.into(),
            model: self.model,
            device: self.device,
            steering_controls: self.steering_controls,
        }
    }
}
