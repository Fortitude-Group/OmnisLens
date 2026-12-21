//! The host ring of token traces (T054): the last N tokens (default 4096) across all requests,
//! plus per-layer residuals for the on-demand full lens, under their own byte budget.
//!
//! Lookups distinguish a token that was evicted from one that never existed, so the server can
//! answer `lens_request` with `trace_evicted` rather than showing missing data as zeros.

use std::collections::{HashMap, VecDeque};

use half::f16;

/// One full layer's live attention trace.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerAttention {
    pub layer: u32,
    /// `heads * ATTN_K` entries of (position, weight), most attended first per head.
    /// Unused slots (context shorter than ATTN_K) have position `u32::MAX`.
    pub topk: Vec<(u32, f16)>,
    /// Mean sigmoid output gate per head; `None` for models without one (Qwen2.5).
    pub gate: Option<Vec<f16>>,
}

/// One linear layer's memory signals, `n_v_heads * 6` f16 (see [`super::memory`]).
#[derive(Debug, Clone, PartialEq)]
pub struct LayerMemory {
    pub layer: u32,
    pub signals: Vec<f16>,
}

/// The live logit lens: the final top-16 ids and each layer's logit for them.
#[derive(Debug, Clone, PartialEq)]
pub struct Lens {
    pub ids: Vec<u32>,
    /// `n_layers * ids.len()` logits, layer-major.
    pub logits: Vec<f16>,
}

/// One token's internals (data-model TokenTrace).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TokenTrace {
    /// Hash of the request id (the frame header's `request_id hash`).
    pub request: u64,
    pub index: u32,
    pub token_id: u32,
    pub t_ms: f32,
    pub attention: Vec<LayerAttention>,
    pub memory: Vec<LayerMemory>,
    pub lens: Option<Lens>,
    /// Final top-16 (id, probability).
    pub final_topk: Vec<(u32, f32)>,
    /// UTF-8 delta for this token.
    pub text: String,
}

/// What a ring lookup found.
#[derive(Debug, PartialEq)]
pub enum Lookup<T> {
    Present(T),
    /// The token existed but has been evicted (`trace_evicted`).
    Evicted,
    /// No such request or token (yet).
    Unknown,
}

/// Requests remembered for the evicted-or-unknown distinction.
const MAX_REQUESTS: usize = 1024;

pub struct TraceRing {
    cap: usize,
    traces: VecDeque<TokenTrace>,
    residual_cap: usize,
    /// (request, index, all layers' residuals).
    residuals: VecDeque<(u64, u32, Box<[f32]>)>,
    /// Tokens pushed per request, so an index below it that's gone was evicted.
    pushed: HashMap<u64, u32>,
    request_order: VecDeque<u64>,
}

impl TraceRing {
    /// `residual_bytes_per_token` is `TraceShape::residual_bytes`; `residual_budget` caps them.
    pub fn new(cap: usize, residual_bytes_per_token: u64, residual_budget: u64) -> Self {
        let per = residual_bytes_per_token.max(1);
        let residual_cap = ((residual_budget / per) as usize).min(cap);
        TraceRing {
            cap: cap.max(1),
            traces: VecDeque::new(),
            residual_cap,
            residuals: VecDeque::new(),
            pushed: HashMap::new(),
            request_order: VecDeque::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.traces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.traces.is_empty()
    }

    /// Tokens whose residuals the ring can hold at once.
    pub fn residual_capacity(&self) -> usize {
        self.residual_cap
    }

    /// Adds a token, evicting the oldest trace (and residual) when full.
    pub fn push(&mut self, trace: TokenTrace, residuals: Option<Vec<f32>>) {
        let (req, idx) = (trace.request, trace.index);
        if !self.pushed.contains_key(&req) {
            self.request_order.push_back(req);
            if self.request_order.len() > MAX_REQUESTS
                && let Some(old) = self.request_order.pop_front()
            {
                self.pushed.remove(&old);
            }
        }
        let n = self.pushed.entry(req).or_insert(0);
        *n = (*n).max(idx + 1);
        if self.traces.len() == self.cap {
            self.traces.pop_front();
        }
        self.traces.push_back(trace);
        if let Some(r) = residuals
            && self.residual_cap > 0
        {
            if self.residuals.len() == self.residual_cap {
                self.residuals.pop_front();
            }
            self.residuals.push_back((req, idx, r.into_boxed_slice()));
        }
    }

    fn missing<T>(&self, request: u64, index: u32) -> Lookup<T> {
        match self.pushed.get(&request) {
            Some(&n) if index < n => Lookup::Evicted,
            _ => Lookup::Unknown,
        }
    }

    pub fn get(&self, request: u64, index: u32) -> Lookup<&TokenTrace> {
        match self
            .traces
            .iter()
            .rev()
            .find(|t| t.request == request && t.index == index)
        {
            Some(t) => Lookup::Present(t),
            None => self.missing(request, index),
        }
    }

    /// One layer's stored residual (`hidden` floats) for the on-demand full lens.
    pub fn residual(&self, request: u64, index: u32, layer: u32, hidden: u32) -> Lookup<&[f32]> {
        let h = hidden as usize;
        match self
            .residuals
            .iter()
            .rev()
            .find(|(r, i, _)| *r == request && *i == index)
        {
            Some((_, _, all)) => match all.get(layer as usize * h..(layer as usize + 1) * h) {
                Some(s) => Lookup::Present(s),
                None => Lookup::Unknown,
            },
            None => self.missing(request, index),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(request: u64, index: u32) -> TokenTrace {
        TokenTrace {
            request,
            index,
            token_id: 100 + index,
            ..Default::default()
        }
    }

    #[test]
    fn keeps_the_last_n_and_marks_the_rest_evicted() {
        let mut ring = TraceRing::new(4, 8, 1 << 20);
        for i in 0..6 {
            ring.push(tok(7, i), Some(vec![i as f32, -(i as f32)]));
        }
        assert_eq!(ring.len(), 4);
        assert_eq!(ring.get(7, 0), Lookup::Evicted);
        assert_eq!(ring.get(7, 1), Lookup::Evicted);
        assert!(matches!(ring.get(7, 2), Lookup::Present(t) if t.token_id == 102));
        assert_eq!(ring.get(7, 6), Lookup::Unknown);
        assert_eq!(ring.get(8, 0), Lookup::Unknown);
        assert_eq!(ring.residual(7, 5, 1, 1), Lookup::Present(&[-5.0][..]));
        assert_eq!(ring.residual(7, 1, 0, 1), Lookup::Evicted);
    }

    #[test]
    fn residual_budget_evicts_residuals_before_traces() {
        // 2 layers x 1 float = 8 bytes a token, budget 16 bytes: two tokens of residuals.
        let mut ring = TraceRing::new(10, 8, 16);
        assert_eq!(ring.residual_capacity(), 2);
        for i in 0..3 {
            ring.push(tok(1, i), Some(vec![i as f32; 2]));
        }
        assert!(matches!(ring.get(1, 0), Lookup::Present(_)));
        assert_eq!(ring.residual(1, 0, 0, 1), Lookup::Evicted);
        assert_eq!(ring.residual(1, 2, 1, 1), Lookup::Present(&[2.0][..]));
    }

    #[test]
    fn interleaved_requests_share_the_ring() {
        let mut ring = TraceRing::new(3, 4, 0);
        ring.push(tok(1, 0), None);
        ring.push(tok(2, 0), None);
        ring.push(tok(1, 1), None);
        ring.push(tok(2, 1), None);
        assert_eq!(ring.get(1, 0), Lookup::Evicted);
        assert!(matches!(ring.get(2, 0), Lookup::Present(_)));
        assert_eq!(ring.residual(2, 1, 0, 1), Lookup::Evicted);
    }
}
