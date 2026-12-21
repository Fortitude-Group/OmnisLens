//! The session's glass-box side: the traced decode list, the host trace ring, the on-demand
//! full lens and the steering strengths (T054, T059).

// These imports serve native-only methods, which the browser build compiles out.
#![cfg_attr(target_arch = "wasm32", allow(unused_imports))]

use std::time::Instant;

use super::Session;
use crate::steer::{SteeringMeta, Strength};
use crate::trace::ring::{Lookup, TokenTrace};
use crate::{Error, Result};

/// Called with every traced token as soon as its trace is read back.
pub type TraceSink = Box<dyn FnMut(&TokenTrace) + Send>;

/// A steering control loaded with the model and its live strength.
pub struct LoadedControl {
    pub meta: SteeringMeta,
    pub strength: Strength,
}

impl Session {
    /// Whether this session was loaded with the traced decode list (`SessionOptions::trace`).
    pub fn can_trace(&self) -> bool {
        self.traced.is_some()
    }

    /// The trace switch: tokens are traced while at least one subscription is alive.
    pub fn trace_config(&self) -> &crate::trace::TraceConfig {
        &self.trace_config
    }

    /// Where traced tokens go as they are read back (besides the ring).
    pub fn set_trace_sink(&mut self, sink: Option<TraceSink>) {
        self.trace_sink = sink;
    }

    /// The request key the next generation's traces are stored under (the frame's request hash).
    pub fn set_trace_request(&mut self, request: u64) {
        self.trace_request = request;
    }

    /// One stored token's trace, or whether it was evicted.
    pub fn stored_trace(&self, request: u64, index: u32) -> Lookup<&TokenTrace> {
        self.trace_ring.get(request, index)
    }

    /// Full-vocabulary top-k `(id, prob)` at `layer` for a stored token (FR-019).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn full_lens(&self, request: u64, index: u32, layer: u32) -> Result<Lookup<Vec<(u32, f32)>>> {
        let Some(lens) = &self.full_lens else {
            return Err(Error::Runtime("this session was loaded without the trace".into()));
        };
        if layer >= self.cfg.n_layers {
            return Err(Error::Usage(format!(
                "layer {layer} is out of range (the model has {})",
                self.cfg.n_layers
            )));
        }
        Ok(
            match self.trace_ring.residual(request, index, layer, self.cfg.hidden) {
                Lookup::Present(r) => {
                    Lookup::Present(lens.run_blocking(&self.gpu.device, &self.gpu.queue, r)?)
                }
                Lookup::Evicted => Lookup::Evicted,
                Lookup::Unknown => Lookup::Unknown,
            },
        )
    }

    /// The steering controls loaded with the model, with their current strengths.
    pub fn steering(&self) -> impl Iterator<Item = (&SteeringMeta, f32)> {
        self.controls.iter().map(|c| (&c.meta, c.strength.get()))
    }

    /// The live strength handles, so a caller can steer without locking the session.
    pub fn steering_handles(&self) -> Vec<(SteeringMeta, Strength)> {
        self.controls
            .iter()
            .map(|c| (c.meta.clone(), c.strength.clone()))
            .collect()
    }

    /// Sets a control's strength (clamped to its range; NaN counts as 0) from the next token.
    /// Returns the value applied, or `None` for an unknown id.
    pub fn set_steering(&self, id: &str, strength: f32) -> Option<f32> {
        let c = self.controls.iter().find(|c| c.meta.id == id)?;
        let [lo, hi] = c.meta.range;
        let s = if strength.is_nan() {
            0.0
        } else {
            strength.clamp(lo, hi)
        };
        c.strength.set(s);
        Some(s)
    }

    /// Reads back a traced token's internals (its map completed while the id was taken) and
    /// stores them. `index` is the token's place in the reply.
    pub(super) fn collect_trace(&mut self, slot: usize, index: u32, token_id: u32, t0: Instant, text: &str) {
        let Some(traced) = self.traced.as_mut() else {
            return;
        };
        let _ = self.gpu.device.poll(wgpu::PollType::Poll);
        match traced.trace.try_take(slot) {
            Some(Ok(sections)) => {
                let t_ms = t0.elapsed().as_secs_f32() * 1000.0;
                let (trace, residuals) =
                    sections.into_trace(self.trace_request, index, token_id, t_ms, text.to_string());
                if let Some(sink) = self.trace_sink.as_mut() {
                    sink(&trace);
                }
                self.trace_ring.push(trace, Some(residuals));
            }
            Some(Err(e)) => tracing::warn!(error = %e, index, "trace readback failed"),
            None => tracing::warn!(index, "trace readback was not ready"),
        }
    }
}
