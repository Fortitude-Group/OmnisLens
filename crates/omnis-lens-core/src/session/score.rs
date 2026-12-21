//! `Session::score_answer`: the teacher-forced log-probability of an answer (the visualiser's
//! ablation analysis, the same quantity as the TypeScript engine's `scoreAnswer`).

// These imports serve native-only methods, which the browser build compiles out.
#![cfg_attr(target_arch = "wasm32", allow(unused_imports))]

use std::collections::VecDeque;

use super::{Session, SessionState};
use crate::plan::decode_plan::{InFlight, take};
use crate::plan::graph::Step;
use crate::{Error, Result};

/// `ln softmax(logits)[id]`, computed stably in f64.
pub fn log_prob(logits: &[f32], id: u32) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&l| (l as f64 - max).exp()).sum();
    logits
        .get(id as usize)
        .map_or(f64::NEG_INFINITY, |&l| l as f64 - max - sum.ln())
}

impl Session {
    /// Total `ln p(answer | context)` under teacher forcing. 0 when either is empty.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn score_answer(&mut self, context: &[u32], answer: &[u32]) -> Result<f64> {
        if context.is_empty() || answer.is_empty() {
            return Ok(0.0);
        }
        let total = (context.len() + answer.len()) as u32;
        if total > self.st.max_ctx {
            return Err(Error::ContextLength {
                prompt: context.len() as u32,
                max_tokens: answer.len() as u32,
                context: self.st.max_ctx,
            });
        }
        if let Some(&bad) = context.iter().chain(answer).find(|&&t| t >= self.cfg.vocab) {
            return Err(Error::Usage(format!("token id {bad} is outside the vocabulary")));
        }
        self.state = SessionState::Generating;
        let r = self.score_inner(context, answer);
        self.state = SessionState::Ready;
        r
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn score_inner(&mut self, context: &[u32], answer: &[u32]) -> Result<f64> {
        let greedy = crate::sampler::SamplingConfig::default();
        let first: VecDeque<InFlight> = self.start(context, &greedy)?.into_iter().collect();
        let mut sum = 0.0;
        for f in first {
            take(&self.gpu.device, &mut self.ring, &f)?;
        }
        sum += log_prob(&self.read_logits(), answer[0]);
        for (pos, w) in (context.len() as u32..).zip(answer.windows(2)) {
            let f = self.decode.submit(
                &self.gpu.device,
                &self.gpu.queue,
                &mut self.ring,
                Step::decode(pos),
                Some(w[0]),
                None,
            )?;
            if let Some(f) = f {
                take(&self.gpu.device, &mut self.ring, &f)?;
            }
            sum += log_prob(&self.read_logits(), w[1]);
        }
        Ok(sum)
    }
}

#[cfg(test)]
mod tests {
    use super::log_prob;

    #[test]
    fn log_prob_is_a_log_softmax() {
        let l = [0.0f32, 0.0, 0.0, 0.0];
        assert!((log_prob(&l, 2) - (0.25f64).ln()).abs() < 1e-12);
        let l = [1000.0f32, 0.0];
        assert!(log_prob(&l, 0).abs() < 1e-9);
        assert_eq!(log_prob(&l, 9), f64::NEG_INFINITY);
    }
}
