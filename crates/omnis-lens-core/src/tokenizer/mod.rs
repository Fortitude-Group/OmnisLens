//! Tokeniser: byte-level BPE from GGUF metadata, pre-tokeniser, chat templates.

pub mod bpe;
pub mod chat;
pub mod pretok;
mod pycompat;
pub mod stream;
#[cfg(test)]
mod tests;

pub use bpe::{SpecialTokens, Tokenizer, TokenizerConfig};
pub use chat::{
    ChatMessage, ChatTemplate, RenderOptions, SamplingDefaults, default_thinking, params_from_size_label,
};
pub use stream::StreamDecoder;
