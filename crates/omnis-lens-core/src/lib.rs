//! OmnisLens engine core.
//!
//! Loads GGUF models, runs them on any GPU through wgpu with hand-written WGSL kernels, and
//! exposes the model's internals (attention, linear-attention memory, logit lens) while it runs.
//! The same crate compiles for native targets and for `wasm32-unknown-unknown`.
//!
//! # How the pieces fit
//!
//! - [`gguf`] reads a GGUF file and dequantises the K-quant and Q8_0 block formats on the CPU.
//! - [`model`] derives a `ModelConfig` from the file and builds the graph for Qwen3.5 (Gated
//!   DeltaNet layers mixed with full attention) or Qwen2. A graph is an ordered list of kernel
//!   dispatches, defined in [`plan`].
//! - [`kernels`] holds the WGSL sources and the pipeline cache. [`plan`] turns a graph into a
//!   decode plan (one token per submit) and a prefill plan (the prompt in chunks).
//! - [`tokenizer`] is a byte-level BPE with a streaming detokeniser and a chat template renderer.
//! - [`session`] ties it together: [`session::Session::load`] checks memory and uploads the
//!   weights, and `generate` streams [`session::Event`]s until a stop, the end of sequence, the
//!   token budget or a [`session::Cancel`]. Greedy and seeded sampling both reproduce run to run.
//! - [`trace`] captures the model's internals as it decodes (attention top positions, the logit
//!   lens, the linear-attention memory signals). [`steer`] adds a steering vector to the residual
//!   stream, checked against the model by fingerprint.
//! - [`device`] picks the adapter (by index, name or backend) and reports what it can do.
//!   [`models_dir`] finds models already on disk (Ollama, LM Studio, the download cache).
//! - [`reference`] is a plain CPU f32 forward pass, behind the `reference` feature (and in tests).
//!   It is the ground truth the GPU graph is checked against.
//!
//! Failures are [`Error`] values, and each one maps to one `oil` exit code (`contracts/cli.md`).
//!
//! # A typical run
//!
//! Open a GPU with [`device::open_blocking`], load a [`session::Session`] from a GGUF path with
//! [`session::SessionOptions`], tokenise a prompt with [`tokenizer`], then call `generate` with a
//! [`session::GenerateRequest`] and a callback that receives each token.
//!
//! Every blocking GPU wait is bounded (60 seconds), so a stuck device returns an error rather than
//! hanging the caller.

pub mod device;
pub mod error;
pub mod gguf;
pub mod kernels;
pub mod model;
pub mod plan;
pub mod sampler;
pub mod session;
pub mod steer;
pub mod tokenizer;
pub mod trace;

#[cfg(not(target_arch = "wasm32"))]
pub mod log;
#[cfg(not(target_arch = "wasm32"))]
pub mod models_dir;

#[cfg(all(feature = "wasm", target_arch = "wasm32"))]
pub mod wasm;

#[cfg(any(test, feature = "reference"))]
pub mod reference;

pub use error::{Error, Result};
