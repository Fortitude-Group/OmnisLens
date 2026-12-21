//! A fake [`InternalsSource`] for tests and for developing the visualiser without an engine.
//!
//! It is deterministic: the same calls give the same traces. `demo_request` builds one whole
//! request (start, prefill matrix, tokens, end) shaped like a hybrid Qwen3.5 model, with
//! full-attention layers every fourth layer and Gated DeltaNet memory in the others.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use futures::future::BoxFuture;
use serde_json::{Map, Value};
use tokio::sync::broadcast;

use super::f16::f32_to_f16;
use super::frame::{FINAL_TOPK, LENS_IDS, Section, TokenTrace};
use super::source::{
    AblationInputs, InternalsSource, LensQuery, PrefillMatrix, RequestEnd, RequestStart, SharedEvent,
    SourceError, TraceEvent,
};
use super::wire::{
    ContextToken, ControlState, DeviceInfo, FinishReason, HeadSel, Hello, ModelInfo, RequestSource,
    SteeringControl, TopToken,
};
use crate::queue::CancelToken;

/// Counts a held chat whose token was cancelled when it ended.
struct SeenCancel<'a> {
    token: CancelToken,
    count: &'a AtomicUsize,
}

impl Drop for SeenCancel<'_> {
    fn drop(&mut self) {
        if self.token.is_cancelled() {
            self.count.fetch_add(1, Ordering::AcqRel);
        }
    }
}

pub const N_LAYERS: u32 = 24;
pub const N_HEADS: u32 = 8;
pub const N_V_HEADS: u32 = 16;

/// What the fake was asked to do, for tests to assert on.
#[derive(Debug, Clone, PartialEq)]
pub struct TracingCall {
    pub active: bool,
    pub layers: Vec<u32>,
    pub full_rows: bool,
}

pub struct FakeSource {
    tx: broadcast::Sender<SharedEvent>,
    strengths: Mutex<Vec<ControlState>>,
    tracing: Mutex<Vec<TracingCall>>,
    requests: Mutex<HashMap<String, AblationInputs>>,
    evicted: Mutex<HashSet<(String, u32)>>,
    chats: Mutex<Vec<Map<String, Value>>>,
    hold_chats: AtomicBool,
    hold_lens: AtomicBool,
    chats_cancelled: AtomicUsize,
}

pub fn layer_kind(layer: u32) -> &'static str {
    if layer % 4 == 3 {
        "full_attention"
    } else {
        "linear_attention"
    }
}

/// Small deterministic generator (xorshift64*), so the fake needs no `rand`.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let v = self.0.wrapping_mul(0x2545_f491_4f6c_dd1d);
        (v >> 40) as f32 / (1u64 << 24) as f32
    }
}

impl FakeSource {
    /// `capacity` is the broadcast buffer: how many events a client may fall behind by.
    pub fn new(capacity: usize) -> Arc<Self> {
        let (tx, _) = broadcast::channel(capacity.max(1));
        Arc::new(Self {
            tx,
            strengths: Mutex::new(vec![
                ControlState {
                    id: "brevity".into(),
                    strength: 0.0,
                },
                ControlState {
                    id: "formality".into(),
                    strength: 0.0,
                },
            ]),
            tracing: Mutex::new(Vec::new()),
            requests: Mutex::new(HashMap::new()),
            evicted: Mutex::new(HashSet::new()),
            chats: Mutex::new(Vec::new()),
            hold_chats: AtomicBool::new(false),
            hold_lens: AtomicBool::new(false),
            chats_cancelled: AtomicUsize::new(0),
        })
    }

    pub fn emit(&self, ev: TraceEvent) {
        let _ = self.tx.send(Arc::new(ev)); // no receivers is fine
    }

    pub fn tracing_calls(&self) -> Vec<TracingCall> {
        self.tracing.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn strengths(&self) -> Vec<ControlState> {
        self.strengths.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn chats(&self) -> Vec<Map<String, Value>> {
        self.chats.lock().map(|g| g.clone()).unwrap_or_default()
    }

    /// Make every later `chat` run until it is cancelled, as a long generation would.
    pub fn hold_chats(&self) {
        self.hold_chats.store(true, Ordering::Release);
    }

    /// Make every later `lens` request wait forever, as a lens stuck behind a long generation.
    pub fn hold_lens(&self) {
        self.hold_lens.store(true, Ordering::Release);
    }

    /// How many held chats have ended with their cancel token cancelled.
    pub fn chats_cancelled(&self) -> usize {
        self.chats_cancelled.load(Ordering::Acquire)
    }

    /// Whether any client has asked for tracing, from the last `tracing_changed` call.
    pub fn tracing_active(&self) -> bool {
        self.tracing
            .lock()
            .ok()
            .and_then(|g| g.last().map(|c| c.active))
            .unwrap_or(false)
    }

    /// Make a request known to `ablation_inputs`.
    pub fn register_request(&self, request_id: &str, inputs: AblationInputs) {
        if let Ok(mut g) = self.requests.lock() {
            g.insert(request_id.into(), inputs);
        }
    }

    /// Mark one token's lens trace as having left the ring.
    pub fn evict(&self, request_id: &str, index: u32) {
        if let Ok(mut g) = self.evicted.lock() {
            g.insert((request_id.into(), index));
        }
    }

    pub fn hello_message() -> Hello {
        Hello {
            model: ModelInfo {
                id: "fake-hybrid-0.8b".into(),
                arch: "qwen3_5".into(),
                n_layers: N_LAYERS,
                layer_kinds: (0..N_LAYERS).map(|l| layer_kind(l).into()).collect(),
                n_heads: N_HEADS,
                n_kv_heads: 2,
                n_v_heads: N_V_HEADS,
                hidden: 1024,
                vocab: 248_320,
            },
            device: DeviceInfo {
                name: "Fake GPU".into(),
                backend: "fake".into(),
            },
            steering_controls: vec![
                SteeringControl {
                    id: "brevity".into(),
                    name: "Brevity".into(),
                    description: "Pushes answers shorter (positive) or longer (negative).".into(),
                    layer: 12,
                    range: [-4.0, 4.0],
                    strength: 0.0,
                },
                SteeringControl {
                    id: "formality".into(),
                    name: "Formality".into(),
                    description: "Moves the register between casual and formal.".into(),
                    layer: 16,
                    range: [-2.0, 2.0],
                    strength: 0.0,
                },
            ],
        }
    }

    /// One whole request as events, `n_gen` generated tokens after the given prompt words.
    pub fn demo_request(request_id: &str, prompt: &[&str], answer: &[&str]) -> Vec<TraceEvent> {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ u64::from(prompt.len() as u32));
        let plen = prompt.len() as u32;
        let mut evs = vec![TraceEvent::RequestStart(RequestStart {
            request_id: request_id.into(),
            source: RequestSource::Visualiser,
            context_tokens: prompt
                .iter()
                .enumerate()
                .map(|(i, t)| ContextToken {
                    id: 1000 + i as u32,
                    text: (*t).into(),
                    special: t.starts_with("<|"),
                })
                .collect(),
            prompt_len: plen,
        })];
        let mut m = Vec::with_capacity((plen * plen) as usize);
        for q in 0..plen {
            let raw: Vec<f32> = (0..plen)
                .map(|k| {
                    if k <= q {
                        0.1 + rng.next() + if k == 0 { 1.5 } else { 0.0 }
                    } else {
                        0.0
                    }
                })
                .collect();
            let sum: f32 = raw.iter().sum();
            m.extend(raw.iter().map(|v| f32_to_f16(v / sum)));
        }
        evs.push(TraceEvent::Prefill(PrefillMatrix {
            request_id: request_id.into(),
            layer: 11,
            head: HeadSel::mean(),
            prompt_len: plen,
            f16: m,
        }));
        for (i, text) in answer.iter().enumerate() {
            let index = plen + i as u32;
            evs.push(TraceEvent::Token(Self::demo_token(
                request_id, index, text, &mut rng,
            )));
        }
        evs.push(TraceEvent::RequestEnd(RequestEnd {
            request_id: request_id.into(),
            finish_reason: FinishReason::Stop,
            tokens: answer.len() as u32,
            ttft_ms: 41.0,
            tok_per_s: 32.5,
        }));
        evs
    }

    fn demo_token(request_id: &str, index: u32, text: &str, rng: &mut Rng) -> TokenTrace {
        let mut sections = Vec::new();
        for layer in (0..N_LAYERS).filter(|l| l % 4 == 3) {
            let heads = (0..N_HEADS)
                .map(|_| {
                    let n = 12 + (rng.next() * 18.0) as u32;
                    let mut w: Vec<f32> = (0..n).map(|k| 1.0 / (1.0 + k as f32 + rng.next())).collect();
                    let s: f32 = w.iter().sum();
                    w.iter_mut().for_each(|v| *v /= s);
                    w.iter()
                        .enumerate()
                        .map(|(k, v)| ((index.saturating_sub(k as u32 + 1)), *v))
                        .collect()
                })
                .collect();
            sections.push(Section::AttnTopk {
                layer: layer as u16,
                heads,
            });
            sections.push(Section::AttnGate {
                layer: layer as u16,
                gates: (0..N_HEADS).map(|_| rng.next()).collect(),
            });
        }
        for layer in (0..N_LAYERS).filter(|l| l % 4 != 3) {
            let heads = (0..N_V_HEADS)
                .map(|h| {
                    let wave = ((index as f32) * 0.35 + h as f32).sin() * 0.5 + 0.5;
                    [
                        0.4 + 0.5 * rng.next(),
                        wave,
                        rng.next() * wave,
                        1.0 + rng.next(),
                        4.0 + rng.next(),
                        rng.next(),
                    ]
                })
                .collect();
            sections.push(Section::Memory {
                layer: layer as u16,
                heads,
            });
        }
        let mut ids = [0u32; LENS_IDS];
        for (k, id) in ids.iter_mut().enumerate() {
            *id = 2000 + k as u32;
        }
        let layers = (0..N_LAYERS)
            .map(|l| {
                let mut row = [0f32; LENS_IDS];
                for (k, v) in row.iter_mut().enumerate() {
                    let ramp = l as f32 / N_LAYERS as f32;
                    *v = if k == 0 {
                        -4.0 + 14.0 * ramp * ramp
                    } else {
                        -2.0 - k as f32 * 0.3 * ramp + rng.next()
                    };
                }
                row
            })
            .collect();
        sections.push(Section::Lens { ids, layers });
        let mut entries = [(0u32, 0f32); FINAL_TOPK];
        let mut left = 1.0f32;
        for (k, e) in entries.iter_mut().enumerate() {
            let p = if k == FINAL_TOPK - 1 {
                left
            } else {
                left * (0.55 - k as f32 * 0.02)
            };
            *e = (2000 + k as u32, p);
            left -= p;
        }
        sections.push(Section::FinalTopk { entries });
        sections.push(Section::Text(text.into()));
        TokenTrace {
            request_id: request_id.into(),
            index,
            token_id: 2000,
            t_ms: 30.0 * (index as f32),
            sections,
        }
    }
}

/// Weight of one token in the fake scoring model: removing it lowers the score by this much.
pub fn fake_weight(id: u32) -> f64 {
    f64::from(id % 5) * 0.5
}

impl InternalsSource for FakeSource {
    fn hello(&self) -> Hello {
        let mut h = Self::hello_message();
        for (c, s) in h.steering_controls.iter_mut().zip(self.strengths()) {
            c.strength = s.strength;
        }
        h
    }

    fn events(&self) -> broadcast::Receiver<SharedEvent> {
        self.tx.subscribe()
    }

    fn tracing_changed(&self, active: bool, attention_layers: &[u32], full_rows: bool) {
        if let Ok(mut g) = self.tracing.lock() {
            g.push(TracingCall {
                active,
                layers: attention_layers.to_vec(),
                full_rows,
            });
        }
    }

    fn steer(&self, id: &str, strength: f32) -> Result<Vec<ControlState>, SourceError> {
        let mut g = self
            .strengths
            .lock()
            .map_err(|_| SourceError::Failed("poisoned".into()))?;
        let c = g
            .iter_mut()
            .find(|c| c.id == id)
            .ok_or_else(|| SourceError::UnknownControl(id.into()))?;
        c.strength = strength;
        Ok(g.clone())
    }

    fn chat(&self, body: Map<String, Value>, cancel: CancelToken) -> BoxFuture<'_, Result<(), SourceError>> {
        Box::pin(async move {
            if !body.contains_key("messages") {
                return Err(SourceError::Invalid("chat body needs messages".into()));
            }
            if let Ok(mut g) = self.chats.lock() {
                g.push(body);
            }
            if self.hold_chats.load(Ordering::Acquire) {
                // Counted when the chat ends, by finishing or by being dropped (the hub aborts
                // a closed connection's tasks), if its token was cancelled by then.
                let _seen = SeenCancel {
                    token: cancel.clone(),
                    count: &self.chats_cancelled,
                };
                cancel.cancelled().await;
            }
            Ok(())
        })
    }

    fn lens<'a>(&'a self, q: LensQuery<'a>) -> BoxFuture<'a, Result<Vec<TopToken>, SourceError>> {
        Box::pin(async move {
            if self.hold_lens.load(Ordering::Acquire) {
                futures::future::pending::<()>().await;
            }
            let known = self
                .requests
                .lock()
                .map(|g| g.contains_key(q.request_id))
                .unwrap_or(false);
            if !known {
                return Err(SourceError::UnknownRequest(q.request_id.into()));
            }
            let gone = self
                .evicted
                .lock()
                .map(|g| g.contains(&(q.request_id.to_string(), q.index)))
                .unwrap_or(false);
            if gone {
                return Err(SourceError::TraceEvicted);
            }
            let sharp = (q.layer as f32 + 1.0) / N_LAYERS as f32;
            let mut probs: Vec<f32> = (0..5)
                .map(|k| if k == 0 { sharp } else { (1.0 - sharp) / 4.0 })
                .collect();
            probs.sort_by(|a, b| b.total_cmp(a));
            Ok(probs
                .into_iter()
                .enumerate()
                .map(|(k, prob)| TopToken {
                    id: 2000 + k as u32,
                    text: format!("tok{k}"),
                    prob,
                })
                .collect())
        })
    }

    fn ablation_inputs(&self, request_id: &str) -> Option<AblationInputs> {
        self.requests.lock().ok()?.get(request_id).cloned()
    }

    fn score_answer(
        &self,
        context_ids: Vec<u32>,
        answer_ids: Vec<u32>,
    ) -> BoxFuture<'_, Result<f64, SourceError>> {
        Box::pin(async move {
            if context_ids.is_empty() || answer_ids.is_empty() {
                return Ok(0.0);
            }
            let ctx: f64 = context_ids.iter().map(|id| fake_weight(*id)).sum();
            Ok(ctx - 2.0 * answer_ids.len() as f64)
        })
    }
}
