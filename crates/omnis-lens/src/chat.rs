//! Chat templating and sampling defaults shared by `oil run` and the server's engine adapter.
//!
//! The model's own Jinja template renders the conversation. Thinking and sampling defaults
//! follow the Qwen3.5 model cards (research D9); flags and request fields override them.

use omnis_lens_core::sampler::SamplingConfig;
use omnis_lens_core::tokenizer::{
    ChatMessage, ChatTemplate, RenderOptions, SamplingDefaults, default_thinking, params_from_size_label,
};

use crate::errors::Failure;

/// Sampling settings a person or a request asked for. `None` keeps the model card default.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SamplingOverrides {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub seed: Option<u64>,
}

/// A model's chat template plus its size, which picks the defaults.
pub struct Chat {
    template: Option<ChatTemplate>,
    /// Parameters in billions, from `general.size_label`; 0 when the file doesn't say.
    pub params_b: f64,
}

impl Chat {
    /// `template` is `tokenizer.chat_template`; without one, plain ChatML is used.
    pub fn new(template: Option<&str>, size_label: Option<&str>) -> Result<Self, Failure> {
        let template = template.map(ChatTemplate::new).transpose()?;
        let params_b = size_label.and_then(params_from_size_label).unwrap_or(0.0);
        Ok(Chat { template, params_b })
    }

    /// Thinking on for 4B and up, off for the small models (the model cards).
    pub fn default_thinking(&self) -> bool {
        default_thinking(self.params_b)
    }

    /// The prompt text for `messages`, ending with the assistant header.
    pub fn render(&self, messages: &[ChatMessage], thinking: bool) -> Result<String, Failure> {
        match &self.template {
            Some(t) => Ok(t.render(
                messages,
                &RenderOptions {
                    add_generation_prompt: true,
                    enable_thinking: Some(thinking),
                    tools: None,
                },
            )?),
            None => Ok(chatml(messages)),
        }
    }

    /// The sampler settings: model card defaults for this size and mode, then the overrides.
    /// A temperature of 0 means greedy.
    pub fn sampling(&self, thinking: bool, o: &SamplingOverrides) -> SamplingConfig {
        let d = SamplingDefaults::for_model(self.params_b.max(0.1), thinking);
        SamplingConfig {
            temperature: o.temperature.unwrap_or(d.temperature).max(0.0),
            top_k: o.top_k.unwrap_or(d.top_k),
            top_p: o.top_p.unwrap_or(d.top_p).clamp(f32::MIN_POSITIVE, 1.0),
            presence_penalty: o.presence_penalty.unwrap_or(d.presence_penalty),
            frequency_penalty: o.frequency_penalty.unwrap_or(0.0),
            seed: o.seed.unwrap_or_else(random_seed),
        }
    }
}

fn chatml(messages: &[ChatMessage]) -> String {
    let mut s = String::new();
    for m in messages {
        s.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content));
    }
    s.push_str("<|im_start|>assistant\n");
    s
}

fn random_seed() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64 ^ (std::process::id() as u64).rotate_left(32))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_follow_size_and_overrides_win() {
        let small = Chat::new(None, Some("0.8B")).unwrap();
        assert!(!small.default_thinking());
        let s = small.sampling(false, &SamplingOverrides::default());
        assert_eq!(
            (s.temperature, s.top_p, s.top_k, s.presence_penalty),
            (1.0, 1.0, 20, 2.0)
        );
        let s = small.sampling(
            false,
            &SamplingOverrides {
                temperature: Some(0.0),
                seed: Some(7),
                ..Default::default()
            },
        );
        assert_eq!((s.temperature, s.seed), (0.0, 7));
        assert!(Chat::new(None, Some("4B")).unwrap().default_thinking());
    }

    #[test]
    fn chatml_fallback_ends_with_the_assistant_header() {
        let c = Chat::new(None, None).unwrap();
        let p = c.render(&[ChatMessage::new("user", "hi")], false).unwrap();
        assert_eq!(p, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
    }
}
