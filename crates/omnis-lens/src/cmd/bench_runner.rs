//! The in-process OmnisLens runner with the glass-box trace switched on (`oil bench --trace`).
//! The trace-off runner is `omnis_lens_bench::ours::OursRunner`; this one loads the traced
//! decode list and holds a subscription, so every generated token is traced and read back the
//! way a live visualiser session would (SC-005 measures the difference). With `subscribe` false
//! it loads the same traced list and never subscribes: `oil serve` with no visualiser open.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use omnis_lens_bench::harness::{Case, EngineInfo, EngineRunner, ModelRecord, RunError, Sample};
use omnis_lens_bench::ours::sha256_file;
use omnis_lens_core::device::{AdapterChoice, open_blocking};
use omnis_lens_core::session::{Session, SessionOptions};
use omnis_lens_core::trace::Subscription;

pub struct TracedRunner {
    path: PathBuf,
    gpu: AdapterChoice,
    max_ctx: u32,
    subscribe: bool,
    sha256: Option<String>,
    backend: String,
    load_ms: Option<f64>,
    session: Option<(Session, Option<Subscription>)>,
}

impl TracedRunner {
    pub fn new(path: impl Into<PathBuf>, gpu: AdapterChoice, max_ctx: u32, subscribe: bool) -> Self {
        TracedRunner {
            path: path.into(),
            gpu,
            max_ctx,
            subscribe,
            sha256: None,
            backend: "unknown".into(),
            load_ms: None,
            session: None,
        }
    }
}

impl EngineRunner for TracedRunner {
    fn info(&self) -> EngineInfo {
        EngineInfo {
            name: "omnis-lens".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            backend: self.backend.clone(),
            trace: Some(if self.subscribe { "on" } else { "idle" }.into()),
            ..Default::default()
        }
    }

    fn model_sha256(&self) -> Option<String> {
        self.sha256.clone().or_else(|| sha256_file(&self.path).ok())
    }

    fn prepare(&mut self, _model: &ModelRecord) -> Result<(), String> {
        self.sha256 = Some(sha256_file(&self.path).map_err(|e| e.to_string())?);
        let gpu = open_blocking(&self.gpu).map_err(|e| e.to_string())?;
        self.backend = gpu.report.backend.to_lowercase();
        let opts = SessionOptions {
            max_ctx: Some(self.max_ctx),
            trace: true,
            ..Default::default()
        };
        let t = Instant::now();
        let s = Session::load(gpu, &self.path, &opts).map_err(|e| e.to_string())?;
        if !s.can_trace() {
            return Err("the trace isn't available for this model".into());
        }
        self.load_ms = Some(t.elapsed().as_secs_f64() * 1e3);
        let sub = self.subscribe.then(|| s.trace_config().subscribe());
        self.session = Some((s, sub));
        Ok(())
    }

    fn run(&mut self, case: &Case, timeout: Duration) -> Result<Sample, RunError> {
        let (s, _) = self
            .session
            .as_mut()
            .ok_or_else(|| RunError::Failed("not prepared".into()))?;
        match s.bench(case.depth, case.prompt_tokens, case.gen_tokens, timeout) {
            Ok(t) => Ok(Sample {
                load_ms: self.load_ms,
                ttft_ms: Some(t.ttft.as_secs_f64() * 1e3),
                prefill_tok_s: Some(t.prefill_tok_s),
                decode_tok_s: (case.gen_tokens > 1).then_some(t.decode_tok_s),
            }),
            Err(omnis_lens_core::Error::Timeout { .. }) => Err(RunError::Timeout(timeout)),
            Err(e) => Err(RunError::Failed(e.to_string())),
        }
    }

    fn finish(&mut self) {
        self.session = None;
    }
}
