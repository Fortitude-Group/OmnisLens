//! In-process timing for `oil bench` (T046): prefill a prompt on top of an existing context,
//! and, separately, decode from the depth, the way llama-bench's pp and tg tests at a depth measure them.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use super::{Session, SessionState};
use crate::plan::decode_plan::{InFlight, take};
use crate::plan::graph::Step;
use crate::plan::program::encode_reset;
use crate::sampler::{SamplerParams, SamplingConfig};
use crate::{Error, Result};

/// One benchmark run's timings.
#[derive(Clone, Copy, Debug)]
pub struct BenchTimes {
    /// From the start of the timed prompt to its first generated token.
    pub ttft: Duration,
    pub prefill_tok_s: f64,
    /// Generated tokens per second, timed from a `depth`-token context (llama-bench tg).
    pub decode_tok_s: f64,
    pub dispatches_per_token: u32,
}

impl Session {
    /// Times prefilling `prompt_tokens` on top of `depth` tokens of context (untimed), and,
    /// separately, greedily generating `gen_tokens` from a `depth`-token context. Token ids are a fixed pattern (timings don't depend
    /// on them). Fails with [`Error::Timeout`] past `timeout`.
    pub fn bench(
        &mut self,
        depth: u32,
        prompt_tokens: u32,
        gen_tokens: u32,
        timeout: Duration,
    ) -> Result<BenchTimes> {
        if prompt_tokens == 0 || gen_tokens == 0 {
            return Err(Error::Usage("bench needs prompt and generated tokens".into()));
        }
        let total = depth + prompt_tokens + gen_tokens;
        if total > self.st.max_ctx {
            return Err(Error::ContextLength {
                prompt: depth + prompt_tokens,
                max_tokens: gen_tokens,
                context: self.st.max_ctx,
            });
        }
        self.state = SessionState::Generating;
        let r = self.bench_inner(depth, prompt_tokens, gen_tokens, timeout);
        self.state = SessionState::Ready;
        r
    }

    fn reset_for_bench(&mut self) {
        let vocab = self.cfg.vocab;
        let (dev, queue) = (&self.gpu.device, &self.gpu.queue);
        let sp = SamplerParams::new(vocab, &SamplingConfig::default());
        queue.write_buffer(&self.st.sampler.params, 0, bytemuck::bytes_of(&sp));
        let mut enc = dev.create_command_encoder(&Default::default());
        encode_reset(&mut enc, &self.decode.prog.reset);
        queue.submit([enc.finish()]);
    }

    /// Two phases, as llama-bench's pp and tg tests at a depth: the prompt (`pp` tokens on top
    /// of `depth`) for TTFT and prefill speed, then, from a fresh `depth`-token context, `tg`
    /// generated tokens for decode speed. So decode is timed at positions `depth..depth + tg`,
    /// the same positions llama-bench's tg test uses, not after the prompt.
    fn bench_inner(&mut self, depth: u32, pp: u32, tg: u32, timeout: Duration) -> Result<BenchTimes> {
        let vocab = self.cfg.vocab;
        let ids: Vec<u32> = (0..depth + pp)
            .map(|i| 1000 + (i * 7919) % (vocab - 2000))
            .collect();
        let started = Instant::now();
        let over = |what: &str| Error::Timeout {
            what: format!("benchmark run ({what}, depth {depth}, pp {pp}, tg {tg})"),
            seconds: timeout.as_secs(),
        };
        // Phase 1: the prompt. The context is untimed.
        self.reset_for_bench();
        if depth > 0 {
            self.submit_prompt(&ids[..depth as usize], 0, false)?;
            crate::plan::buffers::wait_bounded(&self.gpu.device)?;
        }
        let t0 = Instant::now();
        let first = self
            .submit_prompt(&ids[depth as usize..], depth, true)?
            .ok_or_else(|| Error::Runtime("the prompt sampled nothing".into()))?;
        take(&self.gpu.device, &mut self.ring, &first)?;
        let ttft = t0.elapsed();
        if started.elapsed() > timeout {
            return Err(over("prompt"));
        }
        // Phase 2: decode from a fresh context of `depth` tokens. The first token of the
        // pattern goes through the prompt path untimed (when depth is 0 it is the whole context),
        // so the timed tokens are all single-token decode steps.
        self.reset_for_bench();
        let ctx = depth.max(1);
        let seed = self
            .submit_prompt(&ids[..ctx as usize], 0, true)?
            .ok_or_else(|| Error::Runtime("the context sampled nothing".into()))?;
        take(&self.gpu.device, &mut self.ring, &seed)?;
        let t1 = Instant::now();
        let mut pending: VecDeque<(InFlight, Option<usize>)> = VecDeque::new();
        let mut pos = ctx;
        let (mut done, mut submitted, mut dispatches) = (0u32, 0u32, 0);
        while let Some((f, trace_slot)) = {
            let ahead = super::generate::decode_ahead();
            while submitted < tg && pending.len() <= ahead {
                let (dev, queue) = (&self.gpu.device, &self.gpu.queue);
                // Same branch as `generate`: traced only while someone subscribes.
                match self.traced.as_mut() {
                    Some(t) if self.trace_config.enabled() => {
                        let n = t.submit(dev, queue, &mut self.ring, Step::decode(pos))?;
                        dispatches = n.token.dispatches;
                        pending.push_back((n.token, Some(n.trace_slot)));
                    }
                    _ => {
                        if let Some(n) =
                            self.decode
                                .submit(dev, queue, &mut self.ring, Step::decode(pos), None, None)?
                        {
                            dispatches = n.dispatches;
                            pending.push_back((n, None));
                        }
                    }
                }
                pos += 1;
                submitted += 1;
            }
            pending.pop_front()
        } {
            take(&self.gpu.device, &mut self.ring, &f)?;
            if let (Some(slot), Some(t)) = (trace_slot, self.traced.as_mut()) {
                // Read the trace back as a live run would (the cost being measured).
                let _ = t.trace.try_take(slot);
            }
            done += 1;
            if started.elapsed() > timeout {
                for (f, _) in pending.drain(..) {
                    take(&self.gpu.device, &mut self.ring, &f)?;
                }
                return Err(over("decode"));
            }
        }
        let decode_s = t1.elapsed().as_secs_f64();
        Ok(BenchTimes {
            ttft,
            prefill_tok_s: pp as f64 / ttft.as_secs_f64(),
            decode_tok_s: if done > 0 { f64::from(done) / decode_s } else { 0.0 },
            dispatches_per_token: dispatches,
        })
    }

    /// Submits prompt tokens from `pos0` (batched prefill, else token by token); samples after
    /// the last one when `sample`.
    pub(super) fn submit_prompt(
        &mut self,
        prompt: &[u32],
        pos0: u32,
        sample: bool,
    ) -> Result<Option<InFlight>> {
        let (dev, queue) = (&self.gpu.device, &self.gpu.queue);
        if let Some(p) = &self.prefill {
            return p.run(dev, queue, &mut self.ring, prompt, pos0, sample, None);
        }
        let n = prompt.len();
        let mut last = None;
        for (i, &t) in prompt.iter().enumerate() {
            let step = Step {
                pos0: pos0 + i as u32,
                n_tokens: 1,
                sample: sample && i + 1 == n,
            };
            last = self
                .decode
                .submit(dev, queue, &mut self.ring, step, Some(t), None)?;
        }
        Ok(last)
    }
}
