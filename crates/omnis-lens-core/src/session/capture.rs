//! `Session::mean_residuals`: every layer's residual stream averaged over a text's tokens, for
//! `oil steer compute` (contrastive activation addition, research D8).

// These imports serve native-only methods, which the browser build compiles out.
#![cfg_attr(target_arch = "wasm32", allow(unused_imports))]

use super::{Session, SessionState};
use crate::plan::graph::Step;
use crate::plan::program::encode_reset;
use crate::sampler::{SamplerParams, SamplingConfig};
use crate::{Error, Result};

impl Session {
    /// Runs `ids` token by token from an empty state and returns the mean over positions of
    /// each layer's output (`n_layers * hidden` f32, layer-major). Needs a session loaded with
    /// `SessionOptions::capture`. Steering is never applied here (no sampling steps).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn mean_residuals(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let Some(cap) = self.st.capture.clone() else {
            return Err(Error::Usage(
                "load the session with capture on to read residuals".into(),
            ));
        };
        if ids.is_empty() {
            return Err(Error::Usage("no tokens to capture".into()));
        }
        if ids.len() as u32 > self.st.max_ctx {
            return Err(Error::ContextLength {
                prompt: ids.len() as u32,
                max_tokens: 0,
                context: self.st.max_ctx,
            });
        }
        if let Some(&bad) = ids.iter().find(|&&t| t >= self.cfg.vocab) {
            return Err(Error::Usage(format!("token id {bad} is outside the vocabulary")));
        }
        self.state = SessionState::Generating;
        let r = (|| {
            let (dev, queue) = (&self.gpu.device, &self.gpu.queue);
            let sp = SamplerParams::new(self.cfg.vocab, &SamplingConfig::default());
            queue.write_buffer(&self.st.sampler.params, 0, bytemuck::bytes_of(&sp));
            let mut enc = dev.create_command_encoder(&Default::default());
            encode_reset(&mut enc, &self.decode.prog.reset);
            queue.submit([enc.finish()]);
            let mut sum = vec![0f64; (self.cfg.n_layers * self.cfg.hidden) as usize];
            for (pos, &id) in ids.iter().enumerate() {
                let step = Step {
                    pos0: pos as u32,
                    n_tokens: 1,
                    sample: false,
                };
                self.decode
                    .submit(dev, queue, &mut self.ring, step, Some(id), None)?;
                let v = crate::plan::buffers::read_f32_blocking(dev, queue, &cap);
                for (s, x) in sum.iter_mut().zip(&v) {
                    *s += *x as f64;
                }
            }
            let n = ids.len() as f64;
            Ok(sum.into_iter().map(|s| (s / n) as f32).collect())
        })();
        self.state = SessionState::Ready;
        r
    }
}
