//! Internals capture for the glass-box visualiser (T054).
//!
//! What a traced token produces (data-model TokenTrace, contracts/internals-stream.md):
//! attention top-32 per head and the mean output gate on full layers, six memory signals per value
//! head on linear layers, the live logit lens (every layer projected onto the final top-16 ids),
//! the final top-16 with probabilities, and every layer's residual for the on-demand full lens.
//!
//! The pieces:
//! - [`TraceConfig`]: subscriber count. With no subscriber nothing here runs: the decode plan keeps
//!   two prebuilt dispatch lists (plain and traced) and picks one per token, which is the only cost
//!   tracing adds when nobody is watching (FR-018, SC-005).
//! - [`gpu::TraceGpu`]: the trace buffers, the extra dispatches the traced list appends (tagged with
//!   the [`gpu::Stage`] they follow, as [`node`] specs the decode plan merges into its graph), and
//!   the per-token readback.
//! - [`lens::FullLens`]: the on-demand full-vocabulary lens for one stored residual (FR-019).
//! - [`ring::TraceRing`]: the host ring of the last 4096 tokens plus residuals, with an eviction
//!   marker so a missing token is reported as evicted, never shown as zeros (Constitution XII).
//! - [`memory`]: the linear-memory signals.

pub mod gpu;
pub mod lens;
pub mod memory;
pub mod node;
pub mod readback;
pub mod ring;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::model::config::{LayerKind, ModelConfig};

/// Tokens the host ring keeps (data-model TokenTrace).
pub const RING_TOKENS: usize = 4096;
/// Ids in the live lens and the final top-k.
pub const LENS_K: u32 = 16;
/// Positions per head in the live attention trace.
pub const ATTN_K: u32 = 32;
/// Default cap on the residuals the ring keeps (the 9B model needs 512 KB a token).
pub const RESIDUAL_BUDGET_BYTES: u64 = 512 << 20;

/// Who is watching, and what they asked for (the `subscribe` message).
#[derive(Debug, Clone)]
pub struct TraceConfig {
    subscribers: Arc<AtomicUsize>,
    /// Full-attention layers that send live top-k (the client's `attention_layers`). Empty = all.
    pub attention_layers: Vec<u32>,
    /// Whether clients want full attention rows on demand.
    pub full_rows: bool,
    /// Tokens kept in the host ring.
    pub ring_tokens: usize,
    /// Bytes of per-layer residuals the ring may hold; older residuals are evicted first.
    pub residual_budget_bytes: u64,
}

impl Default for TraceConfig {
    fn default() -> Self {
        TraceConfig {
            subscribers: Arc::new(AtomicUsize::new(0)),
            attention_layers: Vec::new(),
            full_rows: false,
            ring_tokens: RING_TOKENS,
            residual_budget_bytes: RESIDUAL_BUDGET_BYTES,
        }
    }
}

impl TraceConfig {
    /// Registers a subscriber; tracing stays on until every [`Subscription`] is dropped.
    pub fn subscribe(&self) -> Subscription {
        self.subscribers.fetch_add(1, Ordering::AcqRel);
        Subscription(self.subscribers.clone())
    }

    pub fn subscribers(&self) -> usize {
        self.subscribers.load(Ordering::Acquire)
    }

    /// The one per-token branch: run the traced dispatch list or the plain one.
    pub fn enabled(&self) -> bool {
        self.subscribers() > 0
    }

    /// Whether full layer `layer` should send its live attention top-k.
    pub fn wants_attention(&self, layer: u32) -> bool {
        self.attention_layers.is_empty() || self.attention_layers.contains(&layer)
    }
}

/// A live subscriber. Dropping it unsubscribes.
#[derive(Debug)]
pub struct Subscription(Arc<AtomicUsize>);

impl Drop for Subscription {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// The model dimensions the trace buffers are sized from.
#[derive(Debug, Clone, PartialEq)]
pub struct TraceShape {
    pub n_layers: u32,
    pub layer_kind: Vec<LayerKind>,
    pub hidden: u32,
    /// Query heads of a full layer.
    pub n_head: u32,
    /// Value heads of a linear layer (0 without linear layers).
    pub n_v_heads: u32,
    /// Value width of a linear head (the z gate's per-head width).
    pub d_v: u32,
    /// Longest context the KV cache holds (the attention trace row length).
    pub max_ctx: u32,
    pub vocab: u32,
    pub rms_eps: f32,
}

impl TraceShape {
    pub fn from_config(cfg: &ModelConfig, max_ctx: u32) -> Self {
        let (n_v_heads, d_v) = cfg.linear.map_or((0, 0), |l| (l.n_v_heads, l.d_v));
        TraceShape {
            n_layers: cfg.n_layers,
            layer_kind: cfg.layer_kind.clone(),
            hidden: cfg.hidden,
            n_head: cfg.n_head,
            n_v_heads,
            d_v,
            max_ctx,
            vocab: cfg.vocab,
            rms_eps: cfg.rms_eps,
        }
    }

    pub fn full_layers(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.n_layers).filter(|&i| self.layer_kind[i as usize] == LayerKind::Full)
    }

    pub fn linear_layers(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.n_layers).filter(|&i| self.layer_kind[i as usize] == LayerKind::Linear)
    }

    /// Bytes of residuals one token stores (all layers, f32).
    pub fn residual_bytes(&self) -> u64 {
        self.n_layers as u64 * self.hidden as u64 * 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subscriptions_turn_tracing_on_and_off() {
        let cfg = TraceConfig::default();
        assert!(!cfg.enabled());
        let a = cfg.subscribe();
        let b = cfg.clone().subscribe();
        assert_eq!(cfg.subscribers(), 2);
        drop(a);
        assert!(cfg.enabled());
        drop(b);
        assert!(!cfg.enabled());
    }

    #[test]
    fn attention_layer_filter() {
        let mut cfg = TraceConfig::default();
        assert!(cfg.wants_attention(3));
        cfg.attention_layers = vec![7];
        assert!(!cfg.wants_attention(3));
        assert!(cfg.wants_attention(7));
    }
}
