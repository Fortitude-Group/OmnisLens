//! The decode loop of [`crate::session::Session::generate`] as a step machine that never waits.
//!
//! Natively the loop blocks on each token's readback. In the browser the readback's map
//! completes only after the page returns to its event loop, so [`Generation::step`] does what
//! it can without waiting and returns [`Step::Pending`] when the next token isn't readable
//! yet. The page awaits a macrotask and steps again. Token handling (EOS, `<think>`, stop
//! strings, the held-back tail) matches the native loop, so greedy output is the same.

use std::collections::VecDeque;

use crate::plan::decode_plan::InFlight;
use crate::plan::graph::Step as PlanStep;
use crate::sampler::SamplingConfig;
use crate::session::{FinishReason, GenerateRequest, Session};
use crate::tokenizer::StreamDecoder;
use crate::{Error, Result};

/// Tokens submitted ahead of the one being read. The readback ring has four slots; three in
/// flight keeps the GPU busy while the page waits for the event loop to deliver a map.
const DEPTH: usize = 3;

/// What one [`Generation::step`] produced.
#[derive(Debug, PartialEq)]
pub(crate) enum Step {
    /// Nothing readable yet: yield to the event loop and step again.
    Pending,
    /// `tail` marks the text held back at the end, sent with the last token's id again (the
    /// native loop does the same); it is not a new token.
    Token {
        id: u32,
        text: String,
        reasoning: bool,
        tail: bool,
    },
    Done(FinishReason),
}

/// Holds back generated text that might be the start of a stop string (as the native loop).
struct StopFilter {
    stops: Vec<String>,
    held: String,
}

impl StopFilter {
    fn push(&mut self, text: &str) -> (String, bool) {
        self.held.push_str(text);
        if let Some(at) = self.stops.iter().filter_map(|s| self.held.find(s.as_str())).min() {
            let out = self.held[..at].to_string();
            self.held.clear();
            return (out, true);
        }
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
}

pub(crate) struct Generation {
    pending: VecDeque<InFlight>,
    pos: u32,
    done: u32,
    max_tokens: u32,
    reasoning: bool,
    detok: StreamDecoder,
    stops: StopFilter,
    last_emit: Option<(u32, bool)>,
    /// Set once generation has ended; the remaining steps flush the tail and drain readbacks.
    finished: Option<FinishReason>,
    hit_stop: bool,
    tail_sent: bool,
}

impl Generation {
    /// Validates `req` as [`Session::generate`] does, resets the state and submits the prompt.
    pub(crate) fn begin(s: &mut Session, req: &GenerateRequest) -> Result<Generation> {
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
        if let Some(&bad) = req.prompt_ids.iter().find(|&&t| t >= s.cfg.vocab) {
            return Err(Error::Usage(format!("token id {bad} is outside the vocabulary")));
        }
        if n as u64 + req.max_tokens as u64 > s.max_ctx() as u64 {
            return Err(Error::ContextLength {
                prompt: n,
                max_tokens: req.max_tokens,
                context: s.max_ctx(),
            });
        }
        let mut sampling: SamplingConfig = req.sampling;
        if let Some(seed) = req.seed {
            sampling.seed = seed;
        }
        let prompt = &req.prompt_ids;
        let special = s.tokenizer.special().clone();
        let reasoning = match (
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
        let first = s.start(prompt, &sampling)?;
        Ok(Generation {
            pending: first.into_iter().collect(),
            pos: n,
            done: 0,
            max_tokens: req.max_tokens,
            reasoning,
            detok: StreamDecoder::new(false),
            stops: StopFilter {
                stops: req.stop.iter().filter(|x| !x.is_empty()).cloned().collect(),
                held: String::new(),
            },
            last_emit: None,
            finished: None,
            hit_stop: false,
            tail_sent: false,
        })
    }

    /// Advances as far as it can without waiting. `cancel` ends the generation at this step.
    pub(crate) fn step(&mut self, s: &mut Session, cancel: bool) -> Result<Step> {
        if cancel && self.finished.is_none() {
            self.finished = Some(FinishReason::Cancelled);
        }
        if let Some(reason) = self.finished {
            return self.wind_down(s, reason);
        }
        let max_ctx = s.max_ctx();
        let (gpu, decode, ring) = s.decode_parts();
        while !self.pending.is_empty()
            && self.pending.len() < DEPTH
            && self.done + (self.pending.len() as u32) < self.max_tokens
            && self.pos < max_ctx
        {
            if let Some(f) = decode.submit(
                &gpu.device,
                &gpu.queue,
                ring,
                PlanStep::decode(self.pos),
                None,
                None,
            )? {
                self.pending.push_back(f);
            }
            self.pos += 1;
        }
        let Some(front) = self.pending.front() else {
            self.finished = Some(FinishReason::ContextFull);
            return self.wind_down(s, FinishReason::ContextFull);
        };
        let Some(bytes) = ring.try_take(front.slot) else {
            return Ok(Step::Pending);
        };
        self.pending.pop_front();
        let id = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        self.done += 1;
        if s.eos.contains(&id) {
            self.finished = Some(FinishReason::Stop);
            return self.wind_down(s, FinishReason::Stop);
        }
        let special = s.tokenizer.special();
        if Some(id) == special.think_open {
            self.reasoning = true;
        }
        let reasoning = self.reasoning;
        if Some(id) == special.think_close {
            self.reasoning = false;
        }
        let piece = self.detok.push(&s.tokenizer, id);
        let (text, hit) = self.stops.push(&piece);
        self.last_emit = Some((id, reasoning));
        if hit {
            self.hit_stop = true;
            self.finished = Some(FinishReason::Stop);
        } else if self.done >= self.max_tokens {
            self.finished = Some(FinishReason::Length);
        } else if self.pending.is_empty() && self.pos >= max_ctx {
            self.finished = Some(FinishReason::ContextFull);
        }
        Ok(Step::Token {
            id,
            text,
            reasoning,
            tail: false,
        })
    }

    /// After the end: emit the held-back tail once, then collect tokens already submitted past
    /// the end so their readback slots are free for the next request.
    fn wind_down(&mut self, s: &mut Session, reason: FinishReason) -> Result<Step> {
        if !self.tail_sent {
            self.tail_sent = true;
            if !self.hit_stop {
                let tail = std::mem::take(&mut self.stops.held) + &self.detok.finish();
                if let (false, Some((id, reasoning))) = (tail.is_empty(), self.last_emit) {
                    return Ok(Step::Token {
                        id,
                        text: tail,
                        reasoning,
                        tail: true,
                    });
                }
            }
        }
        let (_, _, ring) = s.decode_parts();
        while let Some(f) = self.pending.front() {
            if ring.try_take(f.slot).is_none() {
                return Ok(Step::Pending);
            }
            self.pending.pop_front();
        }
        Ok(Step::Done(reason))
    }
}

#[cfg(test)]
mod tests {
    use super::StopFilter;

    #[test]
    fn stop_filter_matches_the_native_one() {
        let mut f = StopFilter {
            stops: vec!["</end>".into()],
            held: String::new(),
        };
        assert_eq!(f.push("hello <"), ("hello ".to_string(), false));
        assert_eq!(f.push("/en"), (String::new(), false));
        assert_eq!(f.push("d> more"), (String::new(), true));
    }
}
