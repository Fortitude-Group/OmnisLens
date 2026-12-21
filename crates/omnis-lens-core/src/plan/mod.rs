//! Persistent GPU buffers, the graph a model builder emits, and the prebuilt decode/prefill plans.

pub mod buffers;
pub mod decode_plan;
pub mod graph;
pub mod ops;
pub mod ops_mixer;
pub mod prefill_plan;
#[cfg(not(target_arch = "wasm32"))]
pub mod profile;
pub mod program;
pub mod repack;
pub mod weights;
