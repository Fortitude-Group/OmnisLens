//! Benchmark protocol and result types (T077), `contracts/benchmark-result.md` 2.0.0.
//!
//! An engine runner implements [`EngineRunner`]. The harness ([`run_matrix`]) owns the protocol:
//! warm-up, repetitions, interleaving across engines run by run, a timeout per run, the
//! statistics, and the rule-1/rule-2 validation. A runner only measures one run of one case.

use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::machine::Machine;

pub const SCHEMA: &str = "omnis-lens/benchmark-result@2.0.0";
/// Rule 2: below these, no result is emitted.
pub const MIN_WARMUP: u32 = 1;
pub const MIN_RUNS: u32 = 5;
/// Published runs use these.
pub const PUBLISHED_WARMUP: u32 = 3;
pub const PUBLISHED_RUNS: u32 = 10;
/// Stated in every result, because a reader must know nothing was quietly dropped.
pub const OUTLIER_POLICY: &str = "none removed: every successful run is kept and counted; mean and sd (n-1) are over all of them; timed-out and failed runs are listed under failures";

#[derive(Debug, thiserror::Error)]
pub enum HarnessError {
    #[error("rule 2: warmup {warmup} runs {runs} (need warmup >= {MIN_WARMUP} and runs >= {MIN_RUNS})")]
    Rule2 { warmup: u32, runs: u32 },
    #[error("rule 1: engine {engine} measured model {got}, expected {want}")]
    Rule1 {
        engine: String,
        want: String,
        got: String,
    },
    #[error("rule 1: engine {0} is not a GGUF engine and has no `note` saying how it differs")]
    UnflaggedException(String),
    #[error("no engine produced a result")]
    NothingMeasured,
    #[error("invalid result: {0}")]
    Invalid(String),
}

/// What is measured. Rendered with a one-line what and why (rule 5) by `report`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Measure {
    LoadMs,
    TtftMs,
    PrefillTokS,
    DecodeTokS,
}

impl Measure {
    pub const ALL: [Measure; 4] = [
        Measure::LoadMs,
        Measure::TtftMs,
        Measure::PrefillTokS,
        Measure::DecodeTokS,
    ];
    /// True when a bigger number is better.
    pub fn higher_is_better(self) -> bool {
        matches!(self, Measure::PrefillTokS | Measure::DecodeTokS)
    }
    pub fn key(self) -> &'static str {
        match self {
            Measure::LoadMs => "load_ms",
            Measure::TtftMs => "ttft_ms",
            Measure::PrefillTokS => "prefill_tok_s",
            Measure::DecodeTokS => "decode_tok_s",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Protocol {
    pub warmup: u32,
    pub runs: u32,
    pub prompt_tokens: u32,
    pub gen_tokens: u32,
    pub depths: Vec<u32>,
    pub sampling: String,
    pub interleaved: bool,
    pub speculative: String,
    pub tokenisation: String,
    /// Per-run timeout in seconds.
    pub timeout_s: u64,
    /// Pause before every run after the first, in seconds (thermal / cache settling), so every
    /// engine starts each run from the same idle GPU.
    pub cooldown_s: u64,
    pub outlier_policy: String,
}

impl Protocol {
    /// The published protocol: 3 warm-ups, 10 runs, pp512/tg128 at depths 0/512/2048.
    pub fn published() -> Self {
        Protocol {
            warmup: PUBLISHED_WARMUP,
            runs: PUBLISHED_RUNS,
            prompt_tokens: 512,
            gen_tokens: 128,
            depths: vec![0, 512, 2048],
            sampling: "greedy".into(),
            interleaved: true,
            speculative: "off (all engines)".into(),
            tokenisation: "excluded (all engines)".into(),
            timeout_s: 20 * 60,
            cooldown_s: 5,
            outlier_policy: OUTLIER_POLICY.into(),
        }
    }
    /// Rule 2.
    pub fn validate(&self) -> Result<(), HarnessError> {
        if self.warmup < MIN_WARMUP || self.runs < MIN_RUNS {
            return Err(HarnessError::Rule2 {
                warmup: self.warmup,
                runs: self.runs,
            });
        }
        if self.depths.is_empty() || self.prompt_tokens == 0 || self.gen_tokens == 0 {
            return Err(HarnessError::Invalid("empty depths or zero token counts".into()));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelRecord {
    pub file: String,
    pub sha256: String,
    pub bytes: u64,
    pub arch: String,
}

/// One engine as it appears in `engines[]`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct EngineInfo {
    pub name: String,
    pub version: String,
    pub backend: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flags: Option<String>,
    /// Set only for engines that do not use the shared GGUF (transformers.js).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// How this engine's measurement differs (e.g. "different quantisation"). Required with `model`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

impl EngineInfo {
    pub fn label(&self) -> String {
        let mut s = format!("{} {} ({})", self.name, self.version, self.backend);
        if let Some(t) = &self.trace {
            s.push_str(&format!(", trace {t}"));
        }
        s
    }
}

/// One run of one case.
#[derive(Debug, Clone, Copy)]
pub struct Case {
    pub depth: u32,
    pub prompt_tokens: u32,
    pub gen_tokens: u32,
}

/// What one run measured. A runner fills what it can; `None` means "this engine cannot say", and
/// that measure is then absent for the engine (never a zero).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Sample {
    pub load_ms: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub prefill_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
}

impl Sample {
    pub fn get(&self, m: Measure) -> Option<f64> {
        match m {
            Measure::LoadMs => self.load_ms,
            Measure::TtftMs => self.ttft_ms,
            Measure::PrefillTokS => self.prefill_tok_s,
            Measure::DecodeTokS => self.decode_tok_s,
        }
    }
}

#[derive(Debug, Clone, thiserror::Error)]
pub enum RunError {
    /// The run exceeded `timeout`; the runner must have killed whatever it started.
    #[error("timed out after {0:?}")]
    Timeout(Duration),
    #[error("{0}")]
    Failed(String),
}

/// The interface an engine runner implements (`ours.rs`, `llamacpp.rs`, `transformersjs.rs`).
pub trait EngineRunner {
    /// Static description for `engines[]`.
    fn info(&self) -> EngineInfo;
    /// sha256 of the GGUF this engine will run, or `None` for a non-GGUF engine (needs `note`).
    fn model_sha256(&self) -> Option<String>;
    /// Called once before anything is measured: load/locate the model, start servers. An `Err`
    /// puts the engine in `not_measured` with that reason; the rest of the matrix carries on.
    fn prepare(&mut self, model: &ModelRecord) -> Result<(), String>;
    /// One run: prefill `case.prompt_tokens` on top of `case.depth` tokens of context, then
    /// generate `case.gen_tokens` greedily. Must return within `timeout` or kill its child
    /// and return [`RunError::Timeout`]. Warm-up runs call this too and discard the result.
    fn run(&mut self, case: &Case, timeout: Duration) -> Result<Sample, RunError>;
    /// All the timed runs of one case in one go, for an engine whose own tool repeats in one
    /// process (llama-bench `-r n`), so it isn't charged a cold start on every run. `None`
    /// (the default) means the harness calls [`run`](Self::run) `n` times.
    fn run_repeated(
        &mut self,
        _case: &Case,
        _n: u32,
        _timeout: Duration,
    ) -> Option<Result<Vec<Sample>, RunError>> {
        None
    }
    /// Called once at the end: stop servers, delete temp files. Must not panic.
    fn finish(&mut self) {}
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResultRow {
    pub engine: usize,
    pub measure: Measure,
    pub depth: u32,
    pub mean: f64,
    pub sd: f64,
    pub min: f64,
    pub max: f64,
    pub samples: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NotMeasured {
    pub engine: String,
    pub reason: String,
}

/// A run that did not produce a sample, kept so a timeout is never dropped silently (rule 8).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RunFailure {
    pub engine: usize,
    pub depth: u32,
    pub run: u32,
    /// "timeout" or "error"
    pub kind: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Parity {
    pub against: String,
    pub prompts: u32,
    pub token_agreement_pct: f64,
    pub first_divergence_median: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BenchResult {
    pub schema: String,
    pub run_id: String,
    /// The exact `oil bench ...` command line (rule 7).
    pub command_line: String,
    pub machine: Machine,
    pub model: ModelRecord,
    pub protocol: Protocol,
    pub engines: Vec<EngineInfo>,
    pub results: Vec<ResultRow>,
    #[serde(default)]
    pub failures: Vec<RunFailure>,
    pub not_measured: Vec<NotMeasured>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parity: Option<Parity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_ref: Option<String>,
}

/// mean, sd (n-1), min, max. `None` for an empty slice. sd is 0 for a single sample.
pub fn stats(xs: &[f64]) -> Option<(f64, f64, f64, f64)> {
    if xs.is_empty() {
        return None;
    }
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let sd = if xs.len() > 1 {
        (xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt()
    } else {
        0.0
    };
    let min = xs.iter().copied().fold(f64::INFINITY, f64::min);
    let max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Some((mean, sd, min, max))
}

impl BenchResult {
    /// Rules 1 and 2 on a finished result (also run by the renderer and the CLI on read-back).
    pub fn validate(&self) -> Result<(), HarnessError> {
        if self.schema != SCHEMA {
            return Err(HarnessError::Invalid(format!("schema {}", self.schema)));
        }
        self.protocol.validate()?;
        for e in &self.engines {
            if e.model.is_some() && e.note.is_none() {
                return Err(HarnessError::UnflaggedException(e.label()));
            }
        }
        for r in &self.results {
            if r.engine >= self.engines.len() {
                return Err(HarnessError::Invalid(format!("row engine index {}", r.engine)));
            }
            if r.samples.len() < self.protocol.runs as usize && r.samples.len() < MIN_RUNS as usize {
                return Err(HarnessError::Invalid(format!(
                    "engine {} {} depth {} has {} samples, fewer than {MIN_RUNS}",
                    r.engine,
                    r.measure.key(),
                    r.depth,
                    r.samples.len()
                )));
            }
        }
        Ok(())
    }
}

pub struct MatrixInput<'a> {
    pub run_id: String,
    pub command_line: String,
    pub machine: Machine,
    pub model: ModelRecord,
    pub protocol: Protocol,
    pub baseline_ref: Option<String>,
    pub runners: &'a mut [Box<dyn EngineRunner>],
}

/// Run each engine over every depth, one engine at a time, and build the result.
/// `sleep` is injected so tests do not wait for the cool-down.
pub fn run_matrix(input: MatrixInput<'_>, sleep: &dyn Fn(Duration)) -> Result<BenchResult, HarnessError> {
    let MatrixInput {
        run_id,
        command_line,
        machine,
        model,
        protocol,
        baseline_ref,
        runners,
    } = input;
    protocol.validate()?;
    // Rule 1, before any GPU time is spent.
    for r in runners.iter() {
        let info = r.info();
        match r.model_sha256() {
            Some(sha) if sha != model.sha256 => {
                return Err(HarnessError::Rule1 {
                    engine: info.label(),
                    want: model.sha256,
                    got: sha,
                });
            }
            None if info.note.is_none() => return Err(HarnessError::UnflaggedException(info.label())),
            _ => {}
        }
    }
    let mut not_measured = Vec::new();
    let timeout = Duration::from_secs(protocol.timeout_s);
    let cooldown = Duration::from_secs(protocol.cooldown_s);
    let mut samples: std::collections::BTreeMap<(usize, u32, Measure), Vec<f64>> = Default::default();
    let mut failures = Vec::new();
    let mut first_run = true;
    // One engine at a time: load it, measure every depth, unload it, then the next. Holding
    // every engine loaded at once and taking turns run by run left both OmnisLens sessions
    // resident while llama.cpp ran: on the 3080 Ti that pushed llama.cpp's Vulkan 4B past
    // 12 GB into system memory (2 tok/s against 177 alone) and made its 0.8B numbers swing
    // by +-15% (2026-12-19 baseline).
    for (i, r) in runners.iter_mut().enumerate() {
        if let Err(reason) = r.prepare(&model) {
            not_measured.push(NotMeasured {
                engine: r.info().label(),
                reason,
            });
            r.finish();
            continue;
        }
        for &depth in &protocol.depths {
            let case = Case {
                depth,
                prompt_tokens: protocol.prompt_tokens,
                gen_tokens: protocol.gen_tokens,
            };
            // One cool-down before each engine's warm-ups at each depth (but the very first), so
            // every group starts from the same idle GPU; then warm-ups and timed runs follow
            // back to back, the way llama-bench runs its `-r` repetitions. Pausing before every
            // timed run let the clocks fall to idle (210 MHz on the 3080 Ti, ~0.5 s to ramp), so a
            // 0.3 s depth-0 run measured mostly a ramping clock: 470 +- 83 tok/s against 530 warm,
            // while llama.cpp's in-process repetitions never paid it (2026-12-20).
            if !std::mem::take(&mut first_run) {
                sleep(cooldown);
            }
            let mut fail = |run: u32, warm: bool, e: RunError, secs: f64| {
                let kind = if matches!(e, RunError::Timeout(_)) {
                    "timeout"
                } else {
                    "error"
                };
                failures.push(RunFailure {
                    engine: i,
                    depth,
                    run,
                    kind: kind.into(),
                    detail: format!("{}{e} after {secs:.1}s", if warm { "warm-up: " } else { "" }),
                });
            };
            let mut keep = |s: &Sample| {
                for m in Measure::ALL {
                    if let Some(v) = s.get(m).filter(|v| v.is_finite()) {
                        samples.entry((i, depth, m)).or_default().push(v);
                    }
                }
            };
            // Warm-up failures count too: a timeout is never dropped silently.
            for run in 0..protocol.warmup {
                let t = Instant::now();
                if let Err(e) = r.run(&case, timeout) {
                    fail(run, true, e, t.elapsed().as_secs_f64());
                }
            }
            let t = Instant::now();
            match r.run_repeated(&case, protocol.runs, timeout * protocol.runs) {
                Some(Ok(xs)) => xs.iter().for_each(&mut keep),
                Some(Err(e)) => fail(0, false, e, t.elapsed().as_secs_f64()),
                None => {
                    for run in 0..protocol.runs {
                        let t = Instant::now();
                        match r.run(&case, timeout) {
                            Ok(s) => keep(&s),
                            Err(e) => fail(run, false, e, t.elapsed().as_secs_f64()),
                        }
                    }
                }
            }
        }
        r.finish();
    }
    let mut results = Vec::new();
    for ((engine, depth, measure), xs) in samples {
        if xs.len() < MIN_RUNS as usize {
            let reason = format!(
                "{} depth {depth}: only {} of {} runs gave a number (see failures)",
                measure.key(),
                xs.len(),
                protocol.runs
            );
            not_measured.push(NotMeasured {
                engine: runners[engine].info().label(),
                reason,
            });
            continue;
        }
        let (mean, sd, min, max) = stats(&xs).expect("non-empty");
        results.push(ResultRow {
            engine,
            measure,
            depth,
            mean,
            sd,
            min,
            max,
            samples: xs,
        });
    }
    if results.is_empty() {
        return Err(HarnessError::NothingMeasured);
    }
    let out = BenchResult {
        schema: SCHEMA.into(),
        run_id,
        command_line,
        machine,
        model,
        protocol,
        engines: runners.iter().map(|r| r.info()).collect(),
        results,
        failures,
        not_measured,
        parity: None,
        baseline_ref,
    };
    out.validate()?;
    Ok(out)
}
