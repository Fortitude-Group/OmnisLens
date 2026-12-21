//! In-process OmnisLens runner (T046): loads the GGUF once in [`EngineRunner::prepare`] and
//! times each run with `Session::bench` (prefill `prompt_tokens` on top of `depth` tokens of
//! context, then greedy decode of `gen_tokens`). Tokenisation is not involved at all.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use omnis_lens_core::device::{AdapterChoice, open_blocking};
use omnis_lens_core::session::{Session, SessionOptions};
use sha2::{Digest, Sha256};

use crate::harness::{Case, EngineInfo, EngineRunner, ModelRecord, RunError, Sample};

pub struct OursRunner {
    path: PathBuf,
    gpu: AdapterChoice,
    sha256: Option<String>,
    session: Option<Session>,
    backend: String,
    load_ms: Option<f64>,
    /// Context to allocate: enough for the deepest case.
    max_ctx: u32,
}

impl OursRunner {
    /// A runner for `path` on the GPU `gpu` picks (as `--gpu` / `--backend`). `max_ctx` must cover
    /// the deepest depth + prompt + generated tokens.
    pub fn new(path: impl Into<PathBuf>, gpu: AdapterChoice, max_ctx: u32) -> Self {
        OursRunner {
            path: path.into(),
            gpu,
            sha256: None,
            session: None,
            backend: "unknown".into(),
            load_ms: None,
            max_ctx,
        }
    }
}

/// sha256 of a file, hex.
pub fn sha256_file(path: &std::path::Path) -> std::io::Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

impl EngineRunner for OursRunner {
    fn info(&self) -> EngineInfo {
        EngineInfo {
            name: "omnis-lens".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            backend: self.backend.clone(),
            trace: Some("off".into()),
            flags: None,
            model: None,
            note: None,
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
            ..Default::default()
        };
        let t = Instant::now();
        let s = Session::load(gpu, &self.path, &opts).map_err(|e| e.to_string())?;
        self.load_ms = Some(t.elapsed().as_secs_f64() * 1e3);
        self.session = Some(s);
        Ok(())
    }

    fn run(&mut self, case: &Case, timeout: Duration) -> Result<Sample, RunError> {
        let s = self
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
            Err(e) => {
                eprintln!("omnis-lens run failed: {e}");
                Err(RunError::Failed(e.to_string()))
            }
        }
    }

    fn finish(&mut self) {
        self.session = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::{MatrixInput, Protocol, run_matrix};

    /// Records baseline (c), the first correct native build:
    ///
    /// ```text
    /// $env:OIL_TEST_GPU="3080"; $env:OIL_BENCH_TAG="3080ti"
    /// cargo test --release -p omnis-lens-bench --lib ours -- --ignored --nocapture
    /// ```
    ///
    /// `OIL_BENCH_MODEL` picks the model (default `qwen3.5:4b`). The machine is shared while
    /// the swarm runs, so the file is marked PROVISIONAL.
    #[test]
    #[ignore = "records results/baseline/omnislens-first-<tag>.json; run in release with --ignored"]
    fn record_first_baseline() {
        use omnis_lens_core::models_dir::{ModelRoots, resolve};
        let name = std::env::var("OIL_BENCH_MODEL").unwrap_or_else(|_| "qwen3.5:4b".into());
        let tag = std::env::var("OIL_BENCH_TAG").unwrap_or_else(|_| "gpu".into());
        let path = resolve(&name, &ModelRoots::from_env())
            .expect("resolve")
            .expect("model present")
            .path;
        let file = omnis_lens_core::gguf::reader::GgufFile::open(&path).unwrap();
        let arch = file.header.architecture().unwrap_or("unknown").to_string();
        drop(file);
        let choice = AdapterChoice {
            gpu: std::env::var("OIL_TEST_GPU").ok(),
            backend: std::env::var("OIL_TEST_BACKEND")
                .ok()
                .map(|b| omnis_lens_core::device::parse_backend(&b).unwrap()),
        };
        let gpu_name = open_blocking(&choice).unwrap().report.name.clone();
        let mut protocol = Protocol::published();
        if let Ok(r) = std::env::var("OIL_BENCH_RUNS") {
            protocol.runs = r.parse().unwrap();
        }
        let max_ctx =
            protocol.depths.iter().max().unwrap() + protocol.prompt_tokens + protocol.gen_tokens + 16;
        let model = ModelRecord {
            file: path.file_name().unwrap().to_string_lossy().into(),
            sha256: sha256_file(&path).unwrap(),
            bytes: std::fs::metadata(&path).unwrap().len(),
            arch,
        };
        let mut runners: Vec<Box<dyn EngineRunner>> = vec![Box::new(OursRunner::new(&path, choice, max_ctx))];
        let mut machine = crate::machine::detect_for(Some(&gpu_name));
        machine.clocks = format!(
            "{}; PROVISIONAL: GPU shared with other test agents",
            machine.clocks
        );
        let res = run_matrix(
            MatrixInput {
                run_id: format!("omnislens-first-{tag}"),
                command_line: format!(
                    "OIL_BENCH_MODEL={name} OIL_BENCH_TAG={tag} cargo test --release -p omnis-lens-bench --lib ours -- --ignored"
                ),
                machine,
                model,
                protocol,
                baseline_ref: None,
                runners: &mut runners,
            },
            &std::thread::sleep,
        )
        .unwrap();
        let json = serde_json::to_string_pretty(&res).unwrap();
        let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../results/baseline")
            .join(format!("omnislens-first-{tag}.json"));
        std::fs::write(&out, json + "\n").unwrap();
        eprintln!("wrote {}", out.display());
    }
}
