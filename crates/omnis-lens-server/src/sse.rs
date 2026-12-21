//! Turning engine tokens into API output (T072): UTF-8 holdback, `<think>` splitting, the
//! SSE chunk sequence and the non-streaming collector.
//!
//! Stream order (contracts/openai-api.md): a role chunk, content / reasoning deltas, a finish
//! chunk, a usage chunk when asked for, then `data: [DONE]`. An error after the stream has
//! started is sent as a `data: {"error":…}` event, then `[DONE]`.

use std::collections::VecDeque;
use std::convert::Infallible;

use axum::response::sse::Event as SseEvent;
use futures::Stream;
use futures::stream;
use tokio::sync::mpsc::UnboundedReceiver;

use crate::engine::{EngineError, Finish};
use crate::openai::error::ApiError;
use crate::openai::response::{Kind, Shape};
use crate::openai::{CancelOnDrop, JobMsg};

const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";

/// Where a piece of text belongs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Channel {
    Content,
    Reasoning,
}

/// Text ready to send, with its channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Delta {
    pub channel: Channel,
    pub text: String,
}

/// Turns raw token bytes into clean deltas.
///
/// * A code point split across tokens is held back until it is complete. Bytes that can
///   never be valid UTF-8 become U+FFFD instead of stalling the stream.
/// * With `split_think`, text between `<think>` and `</think>` goes to
///   [`Channel::Reasoning`] and the tags are dropped, even when a tag arrives in pieces.
///   Whitespace right after `</think>` is trimmed. Tokens the engine flags as reasoning
///   are passed through as reasoning untouched.
#[derive(Debug)]
pub struct Decoder {
    split_think: bool,
    bytes: Vec<u8>,
    held: String,
    in_think: bool,
    trim_lead: bool,
}

impl Decoder {
    pub fn new(split_think: bool) -> Self {
        Self {
            split_think,
            bytes: Vec::new(),
            held: String::new(),
            in_think: false,
            trim_lead: false,
        }
    }

    /// Feed one token. Returns the deltas that are now safe to send.
    pub fn push(&mut self, piece: &[u8], reasoning: bool) -> Vec<Delta> {
        let text = self.decode(piece);
        let mut out = Vec::new();
        if reasoning {
            self.flush_held(&mut out);
            emit(&mut out, Channel::Reasoning, text);
        } else if self.split_think {
            self.split(text, &mut out);
        } else {
            emit(&mut out, Channel::Content, text);
        }
        out
    }

    /// End of output: release anything still held back.
    pub fn finish(&mut self) -> Vec<Delta> {
        let mut out = Vec::new();
        if !self.bytes.is_empty() {
            self.bytes.clear();
            self.held.push('\u{FFFD}');
        }
        self.flush_held(&mut out);
        out
    }

    fn channel(&self) -> Channel {
        if self.in_think {
            Channel::Reasoning
        } else {
            Channel::Content
        }
    }

    fn flush_held(&mut self, out: &mut Vec<Delta>) {
        let held = std::mem::take(&mut self.held);
        let channel = self.channel();
        self.content(out, channel, held);
    }

    fn content(&mut self, out: &mut Vec<Delta>, channel: Channel, mut text: String) {
        if channel == Channel::Content && self.trim_lead {
            text = text.trim_start().to_string();
            if !text.is_empty() {
                self.trim_lead = false;
            }
        }
        emit(out, channel, text);
    }

    /// Append `piece` to the byte buffer and return the longest complete prefix as text.
    fn decode(&mut self, piece: &[u8]) -> String {
        self.bytes.extend_from_slice(piece);
        let mut text = String::new();
        loop {
            match std::str::from_utf8(&self.bytes) {
                Ok(s) => {
                    text.push_str(s);
                    self.bytes.clear();
                    return text;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    // SAFETY-free: the prefix was just validated, so this cannot fail.
                    text.push_str(&String::from_utf8_lossy(&self.bytes[..good]));
                    match e.error_len() {
                        // Incomplete code point at the end: wait for the next token.
                        None => {
                            self.bytes.drain(..good);
                            return text;
                        }
                        Some(bad) => {
                            text.push('\u{FFFD}');
                            self.bytes.drain(..good + bad);
                        }
                    }
                }
            }
        }
    }

    fn split(&mut self, text: String, out: &mut Vec<Delta>) {
        let mut rest = std::mem::take(&mut self.held);
        rest.push_str(&text);
        loop {
            let tag = if self.in_think { CLOSE } else { OPEN };
            if let Some(at) = rest.find(tag) {
                let before = rest[..at].to_string();
                let channel = self.channel();
                self.content(out, channel, before);
                rest = rest[at + tag.len()..].to_string();
                self.in_think = !self.in_think;
                self.trim_lead = !self.in_think;
                continue;
            }
            // Hold back a tail that could be the start of the tag.
            let keep = partial_tag_len(&rest, tag);
            let split_at = rest.len() - keep;
            self.held = rest[split_at..].to_string();
            let channel = self.channel();
            self.content(out, channel, rest[..split_at].to_string());
            return;
        }
    }
}

fn emit(out: &mut Vec<Delta>, channel: Channel, text: String) {
    if !text.is_empty() {
        out.push(Delta { channel, text });
    }
}

/// Length of the longest suffix of `s` that is a proper prefix of `tag`.
fn partial_tag_len(s: &str, tag: &str) -> usize {
    (1..tag.len())
        .rev()
        .find(|&n| s.len() >= n && s.is_char_boundary(s.len() - n) && s.ends_with(&tag[..n]))
        .unwrap_or(0)
}

/// A finished non-streaming generation.
#[derive(Debug)]
pub struct Collected {
    pub content: String,
    pub reasoning: String,
    pub finish: Finish,
}

/// Drain a job's messages into one result (non-streaming requests).
pub async fn collect(mut rx: UnboundedReceiver<JobMsg>, split_think: bool) -> Result<Collected, ApiError> {
    let mut dec = Decoder::new(split_think);
    let (mut content, mut reasoning) = (String::new(), String::new());
    let mut add = |deltas: Vec<Delta>| {
        for d in deltas {
            match d.channel {
                Channel::Content => content.push_str(&d.text),
                Channel::Reasoning => reasoning.push_str(&d.text),
            }
        }
    };
    while let Some(msg) = rx.recv().await {
        match msg {
            JobMsg::Token { piece, reasoning } => add(dec.push(&piece, reasoning)),
            JobMsg::Done(Ok(finish)) => {
                add(dec.finish());
                return Ok(Collected {
                    content,
                    reasoning,
                    finish,
                });
            }
            JobMsg::Done(Err(e)) => return Err(ApiError::from(&e)),
        }
    }
    Err(ApiError::server("the generation ended without a result"))
}

/// What is left to send, in order.
#[derive(PartialEq, Eq)]
enum Phase {
    Start,
    Running,
    Closed,
}

struct StreamState {
    rx: UnboundedReceiver<JobMsg>,
    dec: Decoder,
    shape: Shape,
    include_usage: bool,
    phase: Phase,
    pending: VecDeque<String>,
    /// Cancels the job when the client drops the stream.
    _guard: CancelOnDrop,
}

impl StreamState {
    fn push_deltas(&mut self, deltas: Vec<Delta>) {
        for d in deltas {
            let chunk = self.shape.delta_chunk(d.channel == Channel::Reasoning, &d.text);
            self.pending.push_back(chunk.to_string());
        }
    }

    fn close(&mut self) {
        self.pending.push_back("[DONE]".to_string());
        self.phase = Phase::Closed;
    }

    async fn advance(&mut self) {
        match self.phase {
            Phase::Closed => {}
            Phase::Start => {
                if self.shape.kind == Kind::Chat {
                    self.pending.push_back(self.shape.role_chunk().to_string());
                }
                self.phase = Phase::Running;
            }
            Phase::Running => match self.rx.recv().await {
                Some(JobMsg::Token { piece, reasoning }) => {
                    let deltas = self.dec.push(&piece, reasoning);
                    self.push_deltas(deltas);
                }
                Some(JobMsg::Done(Ok(finish))) => {
                    let tail = self.dec.finish();
                    self.push_deltas(tail);
                    self.pending
                        .push_back(self.shape.finish_chunk(finish.reason).to_string());
                    if self.include_usage {
                        self.pending
                            .push_back(self.shape.usage_chunk(&finish).to_string());
                    }
                    self.close();
                }
                Some(JobMsg::Done(Err(e))) => self.fail(&e),
                // The job was dropped before it ran (cancelled while queued).
                None => self.close(),
            },
        }
    }

    fn fail(&mut self, e: &EngineError) {
        self.pending.push_back(ApiError::from(e).body().to_string());
        self.close();
    }
}

/// The SSE event stream for one streamed request. Dropping it (client gone) cancels the job.
pub fn event_stream(
    rx: UnboundedReceiver<JobMsg>,
    shape: Shape,
    include_usage: bool,
    guard: CancelOnDrop,
) -> impl Stream<Item = Result<SseEvent, Infallible>> {
    let split_think = shape.kind == Kind::Chat;
    let state = StreamState {
        rx,
        dec: Decoder::new(split_think),
        shape,
        include_usage,
        phase: Phase::Start,
        pending: VecDeque::new(),
        _guard: guard,
    };
    stream::unfold(state, |mut st| async move {
        loop {
            if let Some(data) = st.pending.pop_front() {
                return Some((Ok(SseEvent::default().data(data)), st));
            }
            if st.phase == Phase::Closed {
                return None;
            }
            st.advance().await;
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(dec: &mut Decoder, pieces: &[(&[u8], bool)]) -> Vec<(Channel, String)> {
        let mut all = Vec::new();
        for (p, r) in pieces {
            all.extend(dec.push(p, *r));
        }
        all.extend(dec.finish());
        all.into_iter().map(|d| (d.channel, d.text)).collect()
    }

    fn joined(v: &[(Channel, String)], c: Channel) -> String {
        v.iter()
            .filter(|(ch, _)| *ch == c)
            .map(|(_, t)| t.as_str())
            .collect()
    }

    #[test]
    fn holds_back_split_code_points() {
        let mut d = Decoder::new(false);
        let out = run(&mut d, &[(b"caf", false), (&[0xC3], false), (&[0xA9], false)]);
        assert_eq!(joined(&out, Channel::Content), "caf\u{e9}");
        // Nothing was emitted for the dangling lead byte on its own.
        assert!(out.iter().all(|(_, t)| !t.contains('\u{FFFD}')));
    }

    #[test]
    fn four_byte_emoji_in_four_tokens() {
        let mut d = Decoder::new(false);
        let bytes = "\u{1F600}".as_bytes();
        let pieces: Vec<(&[u8], bool)> = bytes.chunks(1).map(|c| (c, false)).collect();
        let out = run(&mut d, &pieces);
        assert_eq!(out, vec![(Channel::Content, "\u{1F600}".to_string())]);
    }

    #[test]
    fn invalid_bytes_become_replacement_not_a_stall() {
        let mut d = Decoder::new(false);
        let out = run(&mut d, &[(&[b'a', 0xFF, b'b'], false)]);
        assert_eq!(joined(&out, Channel::Content), "a\u{FFFD}b");
    }

    #[test]
    fn truncated_tail_is_replaced_at_the_end() {
        let mut d = Decoder::new(false);
        let out = run(&mut d, &[(&[b'a', 0xC3], false)]);
        assert_eq!(joined(&out, Channel::Content), "a\u{FFFD}");
    }

    #[test]
    fn think_section_goes_to_reasoning_even_when_tags_are_split() {
        let mut d = Decoder::new(true);
        let out = run(
            &mut d,
            &[
                (b"<th", false),
                (b"ink>pl", false),
                (b"an</thi", false),
                (b"nk>\n\nHi", false),
            ],
        );
        assert_eq!(joined(&out, Channel::Reasoning), "plan");
        assert_eq!(joined(&out, Channel::Content), "Hi");
    }

    #[test]
    fn a_lone_angle_bracket_is_not_swallowed() {
        let mut d = Decoder::new(true);
        let out = run(&mut d, &[(b"a <", false), (b"b", false)]);
        assert_eq!(joined(&out, Channel::Content), "a <b");
    }

    #[test]
    fn unclosed_think_flushes_as_reasoning() {
        let mut d = Decoder::new(true);
        let out = run(&mut d, &[(b"<think>hmm</thi", false)]);
        assert_eq!(joined(&out, Channel::Reasoning), "hmm</thi");
        assert_eq!(joined(&out, Channel::Content), "");
    }

    #[test]
    fn engine_flagged_reasoning_passes_through() {
        let mut d = Decoder::new(true);
        let out = run(&mut d, &[(b"why", true), (b"answer", false)]);
        assert_eq!(joined(&out, Channel::Reasoning), "why");
        assert_eq!(joined(&out, Channel::Content), "answer");
    }

    #[test]
    fn no_splitting_for_raw_completions() {
        let mut d = Decoder::new(false);
        let out = run(&mut d, &[(b"<think>x</think>y", false)]);
        assert_eq!(joined(&out, Channel::Content), "<think>x</think>y");
    }
}
