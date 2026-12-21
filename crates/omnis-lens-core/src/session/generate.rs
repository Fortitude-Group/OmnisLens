//! `Session::generate`: prefill, then the pipelined decode loop with stop handling.

use std::collections::VecDeque;
use std::time::Instant;

use super::{Cancel, Event, Finish, FinishReason, GenerateRequest, Session, SessionState};
use crate::plan::decode_plan::{InFlight, take};
use crate::plan::graph::Step;
use crate::plan::program::encode_reset;
use crate::sampler::SamplerParams;
use crate::tokenizer::StreamDecoder;
use crate::{Error, Result};

/// Holds back generated text that might be the start of a stop string.
struct StopFilter {
    stops: Vec<String>,
    held: String,
}

impl StopFilter {
    /// Adds text; returns (text safe to emit, whether a stop string was hit).
    fn push(&mut self, text: &str) -> (String, bool) {
        self.held.push_str(text);
        if let Some(at) = self.stops.iter().filter_map(|s| self.held.find(s.as_str())).min() {
            let out = self.held[..at].to_string();
            self.held.clear();
            return (out, true);
        }
        // Keep the longest tail that is a proper prefix of some stop string.
        let mut keep = 0;
        for s in &self.stops {
            for (i, _) in s.char_indices().skip(1) {
                if i > keep && self.held.ends_with(&s[..i]) {
                    keep = i;
                }
            }
        }
        let cut = self.held.len() - keep;
        let out = self.held[..cut].to_string();
        self.held.drain(..cut);
        (out, false)
    }

    fn flush(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

/// Tokens the decode loop keeps submitted beyond the one it is reading: 2 by default,
/// `OIL_DECODE_AHEAD` (1 to 3) for A/B runs. Recording a token costs the CPU 2 to 5 ms in
/// wgpu's command encoding, and with only one token queued any stall in that (another process
/// taking the core) shows up as GPU idle time; a second queued token absorbs it. The cost is up
/// to two wasted tokens after a stop, which are collected and dropped.
pub(crate) fn decode_ahead() -> usize {
    static AHEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| {
        std::env::var("OIL_DECODE_AHEAD")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .map_or(2, |n: usize| n.clamp(1, 3))
    })
}

impl Session {
    /// Resets the state, writes the sampler settings and submits the prompt (batched prefill or
    /// token by token); returns the in-flight first sampled token.
    pub(crate) fn start(
        &mut self,
        prompt: &[u32],
        sampling: &crate::sampler::SamplingConfig,
    ) -> Result<Option<InFlight>> {
        let (dev, queue) = (&self.gpu.device, &self.gpu.queue);
        let sp = SamplerParams::new(self.cfg.vocab, sampling);
        queue.write_buffer(&self.st.sampler.params, 0, bytemuck::bytes_of(&sp));
        let mut enc = dev.create_command_encoder(&Default::default());
        encode_reset(&mut enc, &self.decode.prog.reset);
        queue.submit([enc.finish()]);
        self.submit_prompt(prompt, 0, true)
    }

    /// Greedy predictions under teacher forcing: element i is the argmax after `prompt` plus
    /// `forced[..i]`, for i in `0..forced.len()` (parity checks against another engine's output).
    pub fn teacher_forced(&mut self, prompt: &[u32], forced: &[u32]) -> Result<Vec<u32>> {
        if prompt.is_empty() || forced.is_empty() {
            return Err(Error::Usage(
                "teacher forcing needs a prompt and forced tokens".into(),
            ));
        }
        let total = (prompt.len() + forced.len()) as u32;
        if total > self.st.max_ctx {
            return Err(Error::ContextLength {
                prompt: prompt.len() as u32,
                max_tokens: forced.len() as u32,
                context: self.st.max_ctx,
            });
        }
        self.state = SessionState::Generating;
        let greedy = crate::sampler::SamplingConfig::default();
        let first = self.start(prompt, &greedy);
        let r = first.and_then(|first| {
            let (dev, queue) = (&self.gpu.device, &self.gpu.queue);
            let mut pending: VecDeque<InFlight> = first.into_iter().collect();
            let mut out = Vec::with_capacity(forced.len());
            for (pos, &t) in (prompt.len() as u32..).zip(&forced[..forced.len() - 1]) {
                pending.extend(self.decode.submit(
                    dev,
                    queue,
                    &mut self.ring,
                    Step::decode(pos),
                    Some(t),
                    None,
                )?);
                if pending.len() >= 3 {
                    let f = pending.pop_front().expect("pending");
                    out.push(take(dev, &mut self.ring, &f)?);
                }
            }
            for f in pending.drain(..) {
                out.push(take(dev, &mut self.ring, &f)?);
            }
            Ok(out)
        });
        self.state = SessionState::Ready;
        r
    }

    /// Generates from `req.prompt_ids`, streaming each token to `on_event`. The KV cache and the
    /// recurrent state start empty for every request.
    pub fn generate(
        &mut self,
        req: &GenerateRequest,
        cancel: &Cancel,
        on_event: &mut dyn FnMut(Event),
    ) -> Result<Finish> {
        let n = req.prompt_ids.len() as u32;
        if n == 0 {
            return Err(Error::Usage("the prompt is empty".into()));
        }
        if req.max_tokens == 0 {
            return Err(Error::Usage("max_tokens must be at least 1".into()));
        }
        if req.stop.len() > 4 {
            return Err(Error::Usage("at most 4 stop strings".into()));
        }
        if let Some(&bad) = req.prompt_ids.iter().find(|&&t| t >= self.cfg.vocab) {
            return Err(Error::Usage(format!("token id {bad} is outside the vocabulary")));
        }
        if n as u64 + req.max_tokens as u64 > self.st.max_ctx as u64 {
            return Err(Error::ContextLength {
                prompt: n,
                max_tokens: req.max_tokens,
                context: self.st.max_ctx,
            });
        }
        // A token whose trace map hadn't completed when it was collected leaves its staging slot
        // pending, so start every request on an empty trace ring.
        if let Some(t) = self.traced.as_mut() {
            t.trace.drain_readback(&self.gpu.device);
        }
        self.state = SessionState::Generating;
        let r = self.run(req, cancel, on_event);
        self.state = SessionState::Ready;
        r
    }

    fn run(
        &mut self,
        req: &GenerateRequest,
        cancel: &Cancel,
        on_event: &mut dyn FnMut(Event),
    ) -> Result<Finish> {
        let t0 = Instant::now();
        let mut sampling = req.sampling;
        if let Some(s) = req.seed {
            sampling.seed = s;
        }
        let prompt = &req.prompt_ids;
        let n = prompt.len() as u32;
        let first = self.start(prompt, &sampling)?;
        // (token, trace staging slot). The first token comes from the prompt pass: no trace.
        let mut pending: VecDeque<(InFlight, Option<usize>)> = VecDeque::new();
        pending.extend(first.map(|f| (f, None)));

        let special = self.tokenizer.special().clone();
        let mut reasoning = match (
            special
                .think_open
                .and_then(|o| prompt.iter().rposition(|&t| t == o)),
            special
                .think_close
                .and_then(|c| prompt.iter().rposition(|&t| t == c)),
        ) {
            (Some(o), Some(c)) => o > c,
            (Some(_), None) => true,
            _ => false,
        };
        let mut detok = StreamDecoder::new(false);
        let mut stops = StopFilter {
            stops: req.stop.iter().filter(|s| !s.is_empty()).cloned().collect(),
            held: String::new(),
        };
        let mut pos = n;
        let mut done = 0u32;
        let mut ttft = None;
        let mut t_first = t0;
        let mut dispatches = 0;
        let mut last_emit: Option<(u32, bool)> = None;
        let mut hit_stop = false;
        let reason = loop {
            if cancel.is_cancelled() {
                break FinishReason::Cancelled;
            }
            // Keep `ahead` tokens in flight beyond the one being read.
            let ahead = decode_ahead();
            while done + (pending.len() as u32) < req.max_tokens
                && pos < self.st.max_ctx
                && !pending.is_empty()
                && pending.len() <= ahead
            {
                let (dev, queue) = (&self.gpu.device, &self.gpu.queue);
                // The one per-token trace branch (FR-018): nobody watching means the plain list.
                match self.traced.as_mut() {
                    Some(t) if self.trace_config.enabled() => {
                        let f = t.submit(dev, queue, &mut self.ring, Step::decode(pos))?;
                        dispatches = f.token.dispatches;
                        pending.push_back((f.token, Some(f.trace_slot)));
                    }
                    _ => {
                        if let Some(f) =
                            self.decode
                                .submit(dev, queue, &mut self.ring, Step::decode(pos), None, None)?
                        {
                            dispatches = f.dispatches;
                            pending.push_back((f, None));
                        }
                    }
                }
                pos += 1;
            }
            let Some((f, trace_slot)) = pending.pop_front() else {
                break FinishReason::ContextFull;
            };
            let id = take(&self.gpu.device, &mut self.ring, &f)?;
            done += 1;
            if ttft.is_none() {
                ttft = Some(t0.elapsed());
                t_first = Instant::now();
            }
            if self.eos.contains(&id) {
                break FinishReason::Stop;
            }
            if Some(id) == special.think_open {
                reasoning = true;
            }
            let piece = detok.push(&self.tokenizer, id);
            let (text, hit) = stops.push(&piece);
            if let Some(slot) = trace_slot {
                self.collect_trace(slot, done - 1, id, t0, &text);
            }
            on_event(Event::Token { id, text, reasoning });
            last_emit = Some((id, reasoning));
            if Some(id) == special.think_close {
                reasoning = false;
            }
            if hit {
                hit_stop = true;
                break FinishReason::Stop;
            }
            if done >= req.max_tokens {
                break FinishReason::Length;
            }
            if pending.is_empty() && pos >= self.st.max_ctx {
                break FinishReason::ContextFull;
            }
        };
        // Text still held back (an unfinished character or a partial stop string) goes out
        // with the last token unless a stop string ended the generation.
        if !hit_stop {
            let tail = stops.flush() + &detok.finish();
            if let (false, Some((id, r))) = (tail.is_empty(), last_emit) {
                on_event(Event::Token {
                    id,
                    text: tail,
                    reasoning: r,
                });
            }
        }
        // Collect tokens already submitted past the end, so their readback slots are free.
        for (f, trace_slot) in pending.drain(..) {
            take(&self.gpu.device, &mut self.ring, &f)?;
            if let (Some(slot), Some(t)) = (trace_slot, self.traced.as_mut()) {
                let _ = t.trace.try_take(slot);
            }
        }
        let ttft = ttft.unwrap_or_else(|| t0.elapsed());
        let decode_s = t_first.elapsed().as_secs_f64();
        Ok(Finish {
            reason,
            prompt_tokens: n,
            completion_tokens: done,
            ttft,
            decode_tok_s: if done > 1 && decode_s > 0.0 {
                (done - 1) as f64 / decode_s
            } else {
                0.0
            },
            dispatches_per_token: dispatches,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::StopFilter;

    #[test]
    fn stop_filter_holds_back_partial_matches() {
        let mut f = StopFilter {
            stops: vec!["</end>".into()],
            held: String::new(),
        };
        assert_eq!(f.push("hello <"), ("hello ".to_string(), false));
        assert_eq!(f.push("/en"), (String::new(), false));
        assert_eq!(f.push("d> more"), (String::new(), true));
        let mut f = StopFilter {
            stops: vec!["ab".into()],
            held: String::new(),
        };
        assert_eq!(f.push("xa"), ("x".to_string(), false));
        assert_eq!(f.push("c"), ("ac".to_string(), false));
    }
}
