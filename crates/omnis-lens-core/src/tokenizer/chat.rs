//! Chat template rendering (T022).
//!
//! Renders the model's own Jinja template (`tokenizer.chat_template`) with minijinja, set up the
//! way Hugging Face transformers sets up Jinja2 (`trim_blocks`, `lstrip_blocks`, loop controls,
//! `raise_exception`, a Python-style `tojson`), plus the Python string methods Qwen templates call
//! (`startswith`, `split`, `rstrip`, …), which plain minijinja lacks.
//!
//! Thinking-mode and sampling defaults follow the Qwen3.5 model cards (research D9, R2 §5).

use std::collections::BTreeMap;

use minijinja::value::{Kwargs, Serde};
use minijinja::{Environment, ErrorKind, State, Value};
use serde::{Deserialize, Serialize};

use super::pycompat;
use crate::{Error, Result};

const TEMPLATE_NAME: &str = "chat";

/// Work one render may do, in minijinja fuel (about one unit per instruction or per 64 bytes
/// created). The template comes from the model file, so a loop that never ends must fail rather
/// than hang the server. Real templates use a few thousand units per message.
pub const RENDER_FUEL: u64 = 4_000_000;
/// Longest prompt a render may produce.
pub const MAX_RENDERED_BYTES: usize = 16 << 20;

/// One chat turn. Optional fields are left out of the template context when unset, so the
/// template's `is defined` checks behave as they do with a Python dict.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<serde_json::Value>,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct RenderOptions {
    /// End with the assistant header so the model writes the reply.
    pub add_generation_prompt: bool,
    /// `None` leaves `enable_thinking` undefined, which Qwen3.5 templates treat as on. Callers
    /// normally pass [`default_thinking`] for the model, overridable per request.
    pub enable_thinking: Option<bool>,
    /// Tool definitions (OpenAI shape), if any.
    pub tools: Option<serde_json::Value>,
}

/// A compiled chat template.
pub struct ChatTemplate {
    env: Environment<'static>,
}

impl std::fmt::Debug for ChatTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatTemplate").finish_non_exhaustive()
    }
}

impl ChatTemplate {
    pub fn new(source: impl Into<String>) -> Result<Self> {
        let mut env = Environment::new();
        let syntax = env
            .syntax()
            .to_builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()
            .map_err(template_error)?;
        env.set_syntax(syntax);
        env.add_function("raise_exception", raise_exception);
        env.add_filter("tojson", tojson);
        env.set_unknown_method_callback(pycompat::call_method);
        env.set_fuel(Some(RENDER_FUEL));
        env.add_template_owned(TEMPLATE_NAME, source.into())
            .map_err(template_error)?;
        let t = Self { env };
        t.check_runs()?;
        Ok(t)
    }

    /// Render a short chat once, so a template that loops forever or explodes is refused when
    /// the model loads rather than on the first request. Other errors are left for real
    /// requests: a template may insist on things a sample chat doesn't have.
    fn check_runs(&self) -> Result<()> {
        let sample = [
            ChatMessage::new("system", "You are a helpful assistant."),
            ChatMessage::new("user", "Hello"),
        ];
        let opts = RenderOptions {
            add_generation_prompt: true,
            ..RenderOptions::default()
        };
        match self.render_raw(&sample, &opts) {
            Err(e) if e.kind() == ErrorKind::OutOfFuel => Err(template_error(e)),
            Ok(out) if out.len() > MAX_RENDERED_BYTES => Err(too_long()),
            _ => Ok(()),
        }
    }

    pub fn render(&self, messages: &[ChatMessage], opts: &RenderOptions) -> Result<String> {
        let out = self.render_raw(messages, opts).map_err(template_error)?;
        if out.len() > MAX_RENDERED_BYTES {
            return Err(too_long());
        }
        Ok(out)
    }

    fn render_raw(
        &self,
        messages: &[ChatMessage],
        opts: &RenderOptions,
    ) -> std::result::Result<String, minijinja::Error> {
        let mut ctx: BTreeMap<&str, Value> = BTreeMap::new();
        ctx.insert("messages", Value::from(Serde(messages)));
        ctx.insert("add_generation_prompt", Value::from(opts.add_generation_prompt));
        ctx.insert("bos_token", Value::from(""));
        ctx.insert("eos_token", Value::from("<|im_end|>"));
        if let Some(t) = opts.enable_thinking {
            ctx.insert("enable_thinking", Value::from(t));
        }
        if let Some(tools) = &opts.tools {
            ctx.insert("tools", Value::from(Serde(tools)));
        }
        self.env.get_template(TEMPLATE_NAME)?.render(ctx)
    }
}

fn too_long() -> Error {
    Error::Runtime(format!(
        "chat template: the rendered prompt is longer than {MAX_RENDERED_BYTES} bytes"
    ))
}

fn template_error(e: minijinja::Error) -> Error {
    let mut msg = format!("chat template: {e}");
    let mut src = std::error::Error::source(&e);
    while let Some(s) = src {
        msg.push_str(&format!(": {s}"));
        src = s.source();
    }
    Error::Runtime(msg)
}

fn raise_exception(msg: String) -> std::result::Result<Value, minijinja::Error> {
    Err(minijinja::Error::new(ErrorKind::InvalidOperation, msg))
}

/// `json.dumps(x, ensure_ascii=False, indent=indent)`, as transformers' `tojson` filter: Python's
/// separators (`", "`, `": "`), not minijinja's compact, HTML-escaped form.
fn tojson(_state: &State, value: &Value, kwargs: Kwargs) -> std::result::Result<Value, minijinja::Error> {
    let indent: Option<usize> = kwargs.get("indent")?;
    let sort_keys: Option<bool> = kwargs.get("sort_keys")?;
    let _: Option<bool> = kwargs.get("ensure_ascii")?;
    kwargs.assert_all_used()?;
    let mut out = String::new();
    pycompat::write_json(&mut out, value, indent, sort_keys.unwrap_or(false), 0)?;
    Ok(Value::from_safe_string(out))
}

/// Thinking on by default for 4B and up, off for 0.8B/2B (the model cards).
pub fn default_thinking(params_billions: f64) -> bool {
    params_billions >= 3.0
}

/// Parameter count in billions from `general.size_label` (`752M`, `0.8B`, `4B`, `2x7B`).
pub fn params_from_size_label(label: &str) -> Option<f64> {
    let label = label.trim();
    let (count, rest) = match label.split_once(['x', 'X']) {
        Some((n, rest)) => (n.parse::<f64>().ok()?, rest),
        None => (1.0, label),
    };
    let unit = rest.chars().last()?;
    let num: f64 = rest[..rest.len() - unit.len_utf8()].parse().ok()?;
    let scale = match unit.to_ascii_uppercase() {
        'K' => 1e-6,
        'M' => 1e-3,
        'B' => 1.0,
        'T' => 1e3,
        _ => return None,
    };
    Some(count * num * scale)
}

/// Sampling defaults from the Qwen3.5 model cards (text tasks).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingDefaults {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub repetition_penalty: f32,
}

impl SamplingDefaults {
    /// 0.8B/2B card: non-thinking 1.0/1.0/20, presence 2.0; thinking 1.0/0.95/20, presence 1.5.
    /// 4B/9B card: thinking 1.0/0.95/20, presence 1.5; non-thinking 0.7/0.8/20, presence 1.5.
    pub fn for_model(params_billions: f64, thinking: bool) -> Self {
        let small = params_billions < 3.0;
        let (temperature, top_p, presence_penalty) = match (small, thinking) {
            (_, true) => (1.0, 0.95, 1.5),
            (true, false) => (1.0, 1.0, 2.0),
            (false, false) => (0.7, 0.8, 1.5),
        };
        Self {
            temperature,
            top_p,
            top_k: 20,
            min_p: 0.0,
            presence_penalty,
            repetition_penalty: 1.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_labels() {
        assert_eq!(params_from_size_label("752M"), Some(0.752));
        assert_eq!(params_from_size_label("4B"), Some(4.0));
        assert_eq!(params_from_size_label("0.8B"), Some(0.8));
        assert_eq!(params_from_size_label("2x7B"), Some(14.0));
        assert_eq!(params_from_size_label("big"), None);
    }

    #[test]
    fn thinking_defaults_by_size() {
        assert!(!default_thinking(0.752));
        assert!(!default_thinking(2.0));
        assert!(default_thinking(4.0));
        assert!(default_thinking(9.0));
    }

    #[test]
    fn sampling_tables() {
        let s = SamplingDefaults::for_model(0.8, false);
        assert_eq!(
            (s.temperature, s.top_p, s.top_k, s.presence_penalty),
            (1.0, 1.0, 20, 2.0)
        );
        let s = SamplingDefaults::for_model(4.0, false);
        assert_eq!((s.temperature, s.top_p, s.presence_penalty), (0.7, 0.8, 1.5));
        let s = SamplingDefaults::for_model(9.0, true);
        assert_eq!((s.temperature, s.top_p, s.presence_penalty), (1.0, 0.95, 1.5));
    }

    #[test]
    fn python_methods_and_raise() {
        let t = ChatTemplate::new(
            "{{ m.content.split('</think>')[-1].lstrip('\\n') }}|{{ 'abc'.startswith('ab') }}\
             |{{ ' x '.strip() }}|{{ {'a': [1, 2.5, none, true]} | tojson }}",
        )
        .unwrap();
        let mut ctx = BTreeMap::new();
        ctx.insert(
            "m",
            Value::from(Serde(ChatMessage::new("assistant", "r</think>\n\nhi"))),
        );
        let out = t.env.get_template(TEMPLATE_NAME).unwrap().render(ctx).unwrap();
        assert_eq!(out, r#"hi|True|x|{"a": [1, 2.5, null, true]}"#);

        let t = ChatTemplate::new("{{ raise_exception('nope') }}").unwrap();
        let err = t.render(&[], &RenderOptions::default()).unwrap_err();
        assert!(err.to_string().contains("nope"), "{err}");
    }

    /// Security review T105: the template comes from the model file, so one that never ends
    /// must fail cleanly. This one would take 10^10 iterations.
    #[test]
    fn a_template_that_loops_forever_is_refused_at_load() {
        let src = "{% for i in range(100000) %}{% for j in range(100000) %}x{% endfor %}{% endfor %}";
        let err = ChatTemplate::new(src).unwrap_err();
        assert!(err.to_string().contains("fuel"), "{err}");
    }

    /// A template that only blows up on real input passes the load check and fails the render.
    #[test]
    fn a_runaway_render_fails_cleanly() {
        let src = "{% for m in messages %}{% for i in range(m.content|length) %}\
                   {% for j in range(m.content|length) %}x{% endfor %}{% endfor %}{% endfor %}";
        let t = ChatTemplate::new(src).unwrap();
        let long = [ChatMessage::new("user", "y".repeat(50_000))];
        let err = t.render(&long, &RenderOptions::default()).unwrap_err();
        assert!(err.to_string().contains("fuel"), "{err}");
        let ok = t.render(&[ChatMessage::new("user", "hi")], &RenderOptions::default());
        assert_eq!(ok.unwrap(), "xxxx");
    }

    /// Our own string methods are sized before they run: fuel is charged after a call returns,
    /// so `replace("", s)` on a 100k string would otherwise ask for about 10 GB in one call.
    #[test]
    fn a_replace_that_would_explode_is_refused() {
        let src = r#"{% set s = "x" * 100000 %}{{ s.replace("", s) }}"#;
        let hi = [ChatMessage::new("user", "hi")];
        let err = ChatTemplate::new(src)
            .and_then(|t| t.render(&hi, &RenderOptions::default()))
            .unwrap_err();
        assert!(err.to_string().contains("replace"), "{err}");
    }

    /// A huge `tojson` indent is clamped rather than repeated.
    #[test]
    fn a_huge_tojson_indent_is_clamped() {
        let t = ChatTemplate::new(r#"{{ {"a": [1, 2]} | tojson(indent=100000000) }}"#).unwrap();
        let out = t.render(&[], &RenderOptions::default()).unwrap();
        assert!(out.len() < 200 && out.contains("\"a\""), "{out}");
    }

    /// Output past the cap is refused even within the fuel budget.
    #[test]
    fn a_huge_render_is_refused() {
        let t =
            ChatTemplate::new("{% for m in messages %}{{ m.content }}{{ m.content }}{% endfor %}").unwrap();
        let big = [ChatMessage::new("user", "z".repeat(MAX_RENDERED_BYTES / 2 + 1))];
        let err = t.render(&big, &RenderOptions::default()).unwrap_err();
        assert!(err.to_string().contains("longer than"), "{err}");
    }
}
