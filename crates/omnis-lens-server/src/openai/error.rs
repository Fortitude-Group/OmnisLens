//! The API's error shape: `{"error":{"message","type","param","code"}}`.

use axum::Json;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use crate::engine::EngineError;

/// An error with the HTTP status it travels under.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    pub status: StatusCode,
    pub kind: &'static str,
    pub code: Option<&'static str>,
    pub param: Option<String>,
    pub message: String,
    /// Seconds for a `Retry-After` header (busy responses).
    pub retry_after: Option<u32>,
}

impl ApiError {
    fn new(status: StatusCode, kind: &'static str, code: Option<&'static str>, message: String) -> Self {
        Self {
            status,
            kind,
            code,
            param: None,
            message,
            retry_after: None,
        }
    }

    fn with_param(mut self, param: &str) -> Self {
        self.param = Some(param.to_string());
        self
    }

    /// 400 `invalid_request_error` naming the offending field.
    pub fn invalid(param: &str, message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("invalid_value"),
            message.into(),
        )
        .with_param(param)
    }

    /// 400 for a body that is not usable JSON at all.
    pub fn invalid_body(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("invalid_json"),
            message.into(),
        )
    }

    /// 400 for a required field that is missing.
    pub fn missing(param: &str) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("missing_required_parameter"),
            format!("'{param}' is required"),
        )
        .with_param(param)
    }

    /// 400 `unsupported_parameter`: a field this engine will not honour (FR-010).
    pub fn unsupported_parameter(param: &str) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("unsupported_parameter"),
            format!("'{param}' is not supported by OmnisLens"),
        )
        .with_param(param)
    }

    /// 400 `unsupported_content`: a content part this engine cannot read (images).
    pub fn unsupported_content(param: &str, kind: &str) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("unsupported_content"),
            format!("content parts of type '{kind}' are not supported; this model reads text only"),
        )
        .with_param(param)
    }

    pub fn model_not_found(model: &str) -> Self {
        Self::new(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            Some("model_not_found"),
            format!("the model '{model}' does not exist"),
        )
        .with_param("model")
    }

    pub fn payload_too_large(limit: usize) -> Self {
        Self::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            Some("request_too_large"),
            format!("the request body is larger than {limit} bytes"),
        )
    }

    /// 415: the body isn't sent as `application/json`. Refusing other types also stops a web
    /// page posting a "simple" cross-site form or `text/plain` request without a preflight.
    pub fn unsupported_media_type() -> Self {
        Self::new(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "invalid_request_error",
            Some("unsupported_media_type"),
            "send the request body as JSON with the header Content-Type: application/json".to_string(),
        )
    }

    /// 503: the queue is full. Clients should retry shortly.
    pub fn busy(message: String) -> Self {
        let mut e = Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Some("server_busy"),
            message,
        );
        e.retry_after = Some(1);
        e
    }

    /// 503: the server is up but has no model loaded.
    pub fn no_model() -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Some("model_not_loaded"),
            "no model is loaded".to_string(),
        )
    }

    pub fn server(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            Some("server_error"),
            message.into(),
        )
    }

    /// The JSON body: `{"error":{…}}`.
    pub fn body(&self) -> Value {
        json!({"error": {
            "message": self.message,
            "type": self.kind,
            "param": self.param,
            "code": self.code,
        }})
    }
}

impl From<&EngineError> for ApiError {
    fn from(e: &EngineError) -> Self {
        match e {
            EngineError::ContextLengthExceeded { .. } => Self::new(
                StatusCode::CONFLICT,
                "invalid_request_error",
                Some("context_length_exceeded"),
                e.to_string(),
            )
            .with_param("messages"),
            EngineError::Invalid { param, message } => Self::invalid(param, message.clone()),
            EngineError::Failed(message) => Self::server(message.clone()),
        }
    }
}

impl From<EngineError> for ApiError {
    fn from(e: EngineError) -> Self {
        Self::from(&e)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut resp = (self.status, Json(self.body())).into_response();
        if let Some(secs) = self.retry_after {
            if let Ok(v) = HeaderValue::from_str(&secs.to_string()) {
                resp.headers_mut().insert(header::RETRY_AFTER, v);
            }
        }
        resp
    }
}
