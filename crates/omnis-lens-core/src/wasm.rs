//! Browser bindings (T102, feature `wasm`, `wasm32-unknown-unknown` only).
//!
//! The same engine as native, reached through wasm-bindgen. Nothing here blocks: the page
//! drives every wait. The flow, as `app/engine/lens.ts` wraps it:
//!
//! ```text
//! const open = openGpu();            while (!open.poll()) await tick();   const gpu = open.take();
//! const bytes = new GgufBytes(size); bytes.push(chunk) ...                 // streamed from fetch
//! const engine = Engine.load(gpu, bytes, 2048);
//! engine.begin(engine.encode(engine.chatPrompt(text, system), true), 200, 0, 64, 1, 0);
//! for (;;) { const k = engine.step(); if (k === PENDING) await tick(); else if (k === TOKEN)
//!   emit(engine.tokenText()); else break; }
//! ```
//!
//! `tick()` is a macrotask (a `MessageChannel` round trip): a readback's map completes when
//! the browser's event loop runs, so a step that returns `PENDING` must yield before retrying.
//! [`Engine::cancel`] ends a generation at the next step.

mod generate;
mod task;

use wasm_bindgen::prelude::*;

use crate::device::{AdapterChoice, Gpu};
use crate::gguf::reader::GgufFile;
use crate::sampler::SamplingConfig;
use crate::session::{FinishReason, GenerateRequest, Session, SessionOptions};
use crate::tokenizer::{ChatMessage, ChatTemplate, RenderOptions};
use generate::{Generation, Step};
use task::PollTask;

/// [`Engine::step`] results.
pub const STEP_PENDING: u32 = 0;
pub const STEP_TOKEN: u32 = 1;
pub const STEP_DONE: u32 = 2;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console, js_name = error)]
    fn console_error(s: &str);
}

/// Sends Rust panics to the browser console instead of an opaque `unreachable`.
#[wasm_bindgen(start)]
pub fn init() {
    std::panic::set_hook(Box::new(|info| {
        console_error(&format!("omnis-lens panic: {info}"))
    }));
}

fn js_err(e: crate::Error) -> JsError {
    JsError::new(&e.to_string())
}

/// Opening the WebGPU device: poll until true, then [`OpenGpu::take`].
#[wasm_bindgen]
pub struct OpenGpu(PollTask<crate::Result<Gpu>>);

#[wasm_bindgen(js_name = openGpu)]
pub fn open_gpu() -> OpenGpu {
    OpenGpu(PollTask::new(async {
        crate::device::open(&AdapterChoice::default()).await
    }))
}

#[wasm_bindgen]
impl OpenGpu {
    pub fn poll(&mut self) -> bool {
        self.0.poll()
    }

    pub fn take(&mut self) -> Result<LensGpu, JsError> {
        match self.0.take() {
            Some(r) => {
                let gpu = r.map_err(js_err)?;
                // Validation errors (a kernel the browser rejects, a bad binding) would otherwise
                // only skip work silently; send them to the console.
                gpu.device
                    .on_uncaptured_error(std::sync::Arc::new(|e: wgpu::Error| {
                        console_error(&format!("omnis-lens WebGPU error: {e}"));
                    }));
                Ok(LensGpu(gpu))
            }
            None => Err(JsError::new(
                "the GPU is not open yet: poll until it returns true",
            )),
        }
    }
}

/// An open device, consumed by [`Engine::load`].
#[wasm_bindgen]
pub struct LensGpu(Gpu);

#[wasm_bindgen]
impl LensGpu {
    /// The adapter's description (name, backend, granted features and limits) as JSON.
    #[wasm_bindgen(js_name = reportJson)]
    pub fn report_json(&self) -> String {
        serde_json::to_string(&self.0.report).unwrap_or_default()
    }
}

/// A GGUF being received in chunks, so the page never holds a second whole copy.
#[wasm_bindgen]
pub struct GgufBytes(Vec<u8>);

#[wasm_bindgen]
impl GgufBytes {
    #[wasm_bindgen(constructor)]
    pub fn new(expected_len: f64) -> GgufBytes {
        GgufBytes(Vec::with_capacity(expected_len.max(0.0) as usize))
    }

    pub fn push(&mut self, chunk: &[u8]) {
        self.0.extend_from_slice(chunk);
    }

    #[wasm_bindgen(getter)]
    pub fn length(&self) -> f64 {
        self.0.len() as f64
    }
}

/// A loaded model and at most one running generation.
#[wasm_bindgen]
pub struct Engine {
    session: Session,
    template: Option<ChatTemplate>,
    running: Option<Generation>,
    cancel: bool,
    text: String,
    id: u32,
    reasoning: bool,
    tail: bool,
    finish: Option<FinishReason>,
}

#[wasm_bindgen]
impl Engine {
    /// Parses and uploads the model. `max_ctx` 0 takes the core's default.
    pub fn load(gpu: LensGpu, bytes: GgufBytes, max_ctx: u32) -> Result<Engine, JsError> {
        let file = GgufFile::from_bytes("model.gguf", bytes.0).map_err(js_err)?;
        let opts = SessionOptions {
            max_ctx: (max_ctx > 0).then_some(max_ctx),
            ..SessionOptions::default()
        };
        let session = Session::load_file(gpu.0, file, &opts).map_err(js_err)?;
        let template = match session.chat_template.as_deref() {
            Some(src) => Some(ChatTemplate::new(src).map_err(js_err)?),
            None => None,
        };
        Ok(Engine {
            session,
            template,
            running: None,
            cancel: false,
            text: String::new(),
            id: 0,
            reasoning: false,
            tail: false,
            finish: None,
        })
    }

    #[wasm_bindgen(getter)]
    pub fn arch(&self) -> String {
        self.session.cfg.arch.gguf_name().to_string()
    }

    #[wasm_bindgen(getter, js_name = maxCtx)]
    pub fn max_ctx(&self) -> u32 {
        self.session.max_ctx()
    }

    #[wasm_bindgen(getter, js_name = weightBytes)]
    pub fn weight_bytes(&self) -> f64 {
        self.session.weight_bytes() as f64
    }

    #[wasm_bindgen(js_name = reportJson)]
    pub fn report_json(&self) -> String {
        serde_json::to_string(&self.session.gpu().report).unwrap_or_default()
    }

    /// Token ids for `text`; `parse_special` turns `<|im_start|>` and friends into their ids.
    pub fn encode(&self, text: &str, parse_special: bool) -> Result<Vec<u32>, JsError> {
        self.session.tokenizer.encode(text, parse_special).map_err(js_err)
    }

    pub fn decode(&self, ids: Vec<u32>) -> String {
        self.session.tokenizer.decode(&ids, false)
    }

    /// The model's chat template applied to one user turn (and an optional system turn), ending
    /// with the assistant header. Without a template the text is returned unchanged.
    #[wasm_bindgen(js_name = chatPrompt)]
    pub fn chat_prompt(&self, user: &str, system: Option<String>) -> Result<String, JsError> {
        let Some(t) = &self.template else {
            return Ok(user.to_string());
        };
        let mut msgs = Vec::new();
        if let Some(s) = system {
            msgs.push(ChatMessage::new("system", s));
        }
        msgs.push(ChatMessage::new("user", user));
        let opts = RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(false),
            tools: None,
        };
        t.render(&msgs, &opts).map_err(js_err)
    }

    /// Starts a generation (any running one is dropped). `temperature` 0 is greedy.
    pub fn begin(
        &mut self,
        prompt_ids: Vec<u32>,
        max_tokens: u32,
        temperature: f32,
        top_k: u32,
        top_p: f32,
        seed: f64,
    ) -> Result<(), JsError> {
        if self.running.is_some() {
            return Err(JsError::new(
                "a generation is already running: step it to the end or cancel it",
            ));
        }
        let req = GenerateRequest {
            prompt_ids,
            max_tokens,
            sampling: SamplingConfig {
                temperature,
                top_k,
                top_p,
                seed: seed as u64,
                ..SamplingConfig::default()
            },
            stop: Vec::new(),
            seed: None,
        };
        self.cancel = false;
        self.finish = None;
        self.running = Some(Generation::begin(&mut self.session, &req).map_err(js_err)?);
        Ok(())
    }

    /// Advances without waiting: [`STEP_PENDING`] (yield, then call again), [`STEP_TOKEN`]
    /// (read `tokenId`, `tokenText`, `reasoning`, `tail`) or [`STEP_DONE`] (read `finishReason`).
    pub fn step(&mut self) -> Result<u32, JsError> {
        let Some(g) = self.running.as_mut() else {
            return Ok(STEP_DONE);
        };
        let r = g.step(&mut self.session, self.cancel);
        match r {
            Ok(Step::Pending) => Ok(STEP_PENDING),
            Ok(Step::Token {
                id,
                text,
                reasoning,
                tail,
            }) => {
                self.id = id;
                self.text = text;
                self.reasoning = reasoning;
                self.tail = tail;
                Ok(STEP_TOKEN)
            }
            Ok(Step::Done(reason)) => {
                self.finish = Some(reason);
                self.running = None;
                Ok(STEP_DONE)
            }
            Err(e) => {
                self.running = None;
                Err(js_err(e))
            }
        }
    }

    /// Ends the running generation at its next step.
    pub fn cancel(&mut self) {
        self.cancel = true;
    }

    #[wasm_bindgen(getter, js_name = tokenId)]
    pub fn token_id(&self) -> u32 {
        self.id
    }

    #[wasm_bindgen(getter, js_name = tokenText)]
    pub fn token_text(&self) -> String {
        self.text.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn reasoning(&self) -> bool {
        self.reasoning
    }

    /// True when the last token step only flushed held-back text (same id as the one before).
    #[wasm_bindgen(getter)]
    pub fn tail(&self) -> bool {
        self.tail
    }

    /// `stop`, `length`, `cancelled` or `context_full` once done; empty before.
    #[wasm_bindgen(getter, js_name = finishReason)]
    pub fn finish_reason(&self) -> String {
        match self.finish {
            Some(FinishReason::Stop) => "stop",
            Some(FinishReason::Length) => "length",
            Some(FinishReason::Cancelled) => "cancelled",
            Some(FinishReason::ContextFull) => "context_full",
            None => "",
        }
        .to_string()
    }
}
