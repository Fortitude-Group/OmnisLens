//! transformers.js runner (T079): drives `bench/transformersjs/run.mjs` (Chrome + WebGPU) over
//! stdin/stdout, one JSON line per request, so it can be interleaved with the other engines.
//!
//! It is the contract's stated exception to rule 1: it runs an ONNX export, not the shared GGUF,
//! so `info().model` and `info().note` always say so.

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::Duration;

use serde::Deserialize;

use crate::harness::{Case, EngineInfo, EngineRunner, ModelRecord, RunError, Sample};

/// The pinned transformers.js version (also pinned in `bench/transformersjs/package.json`).
pub const VERSION: &str = "4.3.2";

#[derive(Debug, Clone)]
pub struct Config {
    /// `node`, or a full path.
    pub program: PathBuf,
    /// `bench/transformersjs/run.mjs`; its folder must hold `node_modules` (`npm ci`).
    pub script: PathBuf,
    /// e.g. `onnx-community/Qwen3.5-4B-ONNX-OPT`
    pub model: String,
    /// e.g. `q4f16`
    pub dtype: String,
    /// `high` or `low` power GPU preference.
    pub gpu: String,
    /// How long the model may take to download, compile and load.
    pub load_timeout: Duration,
    /// Extra environment for the child (e.g. `OIL_CACHE_DIR`).
    pub env: Vec<(String, String)>,
}

/// A line the runner printed.
#[derive(Debug, Clone, PartialEq)]
pub enum Reply {
    Ready {
        transformers: Option<String>,
        chrome: String,
        adapter: String,
    },
    Failed(String),
    Sample(Sample),
    Error(String),
}

#[derive(Deserialize)]
struct WireSample {
    load_ms: Option<f64>,
    ttft_ms: Option<f64>,
    prefill_tok_s: Option<f64>,
    decode_tok_s: Option<f64>,
}

pub fn parse_line(line: &str) -> Result<Reply, String> {
    let v: serde_json::Value = serde_json::from_str(line).map_err(|e| format!("bad line {line:?}: {e}"))?;
    let s = |k: &str| v[k].as_str().map(str::to_string);
    match v["event"].as_str() {
        Some("ready") => {
            let a = &v["adapter"];
            let adapter = ["vendor", "architecture", "device", "description"]
                .iter()
                .filter_map(|k| a[*k].as_str().filter(|x| !x.is_empty()))
                .collect::<Vec<_>>()
                .join(" ");
            return Ok(Reply::Ready {
                transformers: s("transformers"),
                chrome: s("chrome").unwrap_or_else(|| "unknown".into()),
                adapter,
            });
        }
        Some("failed") => return Ok(Reply::Failed(s("error").unwrap_or_default())),
        Some("crashed") => return Ok(Reply::Failed("the browser page crashed".into())),
        Some(other) => return Err(format!("unknown event {other}")),
        None => {}
    }
    match v["ok"].as_bool() {
        Some(true) => {
            let w: WireSample = serde_json::from_value(v["sample"].clone()).map_err(|e| e.to_string())?;
            Ok(Reply::Sample(Sample {
                load_ms: w.load_ms,
                ttft_ms: w.ttft_ms,
                prefill_tok_s: w.prefill_tok_s,
                decode_tok_s: w.decode_tok_s,
            }))
        }
        Some(false) => Ok(Reply::Error(s("error").unwrap_or_default())),
        None => Err(format!("unrecognised line {line:?}")),
    }
}

pub struct TransformersJsRunner {
    cfg: Config,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    lines: Option<Receiver<String>>,
    chrome: Option<String>,
    adapter: Option<String>,
    version: String,
}

impl TransformersJsRunner {
    pub fn new(cfg: Config) -> Self {
        Self {
            cfg,
            child: None,
            stdin: None,
            lines: None,
            chrome: None,
            adapter: None,
            version: VERSION.into(),
        }
    }

    fn kill(&mut self) {
        self.stdin = None;
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        self.lines = None;
    }

    fn next(&mut self, timeout: Duration) -> Result<Reply, RunError> {
        let rx = self
            .lines
            .as_ref()
            .ok_or_else(|| RunError::Failed("runner not started".into()))?;
        match rx.recv_timeout(timeout) {
            Ok(l) => parse_line(&l).map_err(RunError::Failed),
            Err(RecvTimeoutError::Timeout) => {
                self.kill();
                Err(RunError::Timeout(timeout))
            }
            Err(RecvTimeoutError::Disconnected) => {
                self.kill();
                Err(RunError::Failed("transformers.js runner exited".into()))
            }
        }
    }
}

impl Drop for TransformersJsRunner {
    fn drop(&mut self) {
        self.kill();
    }
}

impl EngineRunner for TransformersJsRunner {
    fn info(&self) -> EngineInfo {
        EngineInfo {
            name: "transformers.js".into(),
            version: self.version.clone(),
            backend: match (&self.chrome, &self.adapter) {
                (Some(c), Some(a)) => format!("webgpu (Chrome {c}, {a})"),
                _ => "webgpu (Chrome)".into(),
            },
            model: Some(format!("{} {}", self.cfg.model, self.cfg.dtype)),
            note: Some(format!(
                "different quantisation: ONNX {} instead of the shared GGUF; depth is prefilled in the same call and prefill speed is taken from the difference of two timed generations; first token to last token gives decode speed",
                self.cfg.dtype
            )),
            ..Default::default()
        }
    }
    fn model_sha256(&self) -> Option<String> {
        None
    }
    fn prepare(&mut self, _model: &ModelRecord) -> Result<(), String> {
        let dir = self.cfg.script.parent().map(PathBuf::from).unwrap_or_default();
        if !dir.join("node_modules").is_dir() {
            return Err(format!(
                "run `npm ci` in {} first (node_modules is missing)",
                dir.display()
            ));
        }
        let mut child = Command::new(&self.cfg.program)
            .arg(&self.cfg.script)
            .args([
                "--model",
                &self.cfg.model,
                "--dtype",
                &self.cfg.dtype,
                "--gpu",
                &self.cfg.gpu,
            ])
            .envs(self.cfg.env.iter().map(|(k, v)| (k, v)))
            .current_dir(&dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("could not start {}: {e}", self.cfg.program.display()))?;
        let stdout = child.stdout.take().ok_or("no stdout")?;
        self.stdin = child.stdin.take();
        self.child = Some(child);
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for l in BufReader::new(stdout).lines().map_while(Result::ok) {
                if tx.send(l).is_err() {
                    break;
                }
            }
        });
        self.lines = Some(rx);
        loop {
            match self.next(self.cfg.load_timeout) {
                Ok(Reply::Ready {
                    transformers,
                    chrome,
                    adapter,
                }) => {
                    if let Some(t) = transformers {
                        self.version = t;
                    }
                    self.chrome = Some(chrome);
                    self.adapter = Some(adapter);
                    return Ok(());
                }
                Ok(Reply::Failed(e)) => {
                    self.kill();
                    return Err(e);
                }
                Ok(_) => continue,
                Err(e) => return Err(format!("model did not load: {e}")),
            }
        }
    }
    fn run(&mut self, case: &Case, timeout: Duration) -> Result<Sample, RunError> {
        let req = serde_json::json!({
            "cmd": "run", "depth": case.depth,
            "prompt_tokens": case.prompt_tokens, "gen_tokens": case.gen_tokens,
        });
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| RunError::Failed("runner not started".into()))?;
        writeln!(stdin, "{req}")
            .and_then(|()| stdin.flush())
            .map_err(|e| RunError::Failed(format!("write failed: {e}")))?;
        match self.next(timeout)? {
            Reply::Sample(s) => Ok(s),
            Reply::Error(e) => Err(RunError::Failed(e)),
            other => Err(RunError::Failed(format!("unexpected reply {other:?}"))),
        }
    }
    fn finish(&mut self) {
        if let Some(s) = self.stdin.as_mut() {
            let _ = writeln!(s, "{{\"cmd\":\"quit\"}}");
        }
        std::thread::sleep(Duration::from_millis(200));
        self.kill();
    }
}
