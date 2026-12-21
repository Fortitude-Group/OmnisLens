//! Parity through `llama-server` at temperature 0 (T078, SC-002).
//!
//! Parity is teacher-forced agreement. For each prompt, llama.cpp produces its greedy tokens; the
//! engine under test is then handed llama.cpp's own history (prompt plus the tokens llama.cpp
//! chose so far) at every position and we count how often its greedy pick equals llama.cpp's. The
//! first token must match, unless llama.cpp's own top two logits are within [`TIE_LOGITS`] of each
//! other, in which case either pick is a fair answer. Free-running agreement and the median first
//! divergence are reported as well, but they are not the gate: one near-tie early on makes every
//! later token differ however correct both engines are.
//!
//! The reference side matches `scripts/fixtures/make-parity-fixtures.ps1`: raw prompt text (no
//! chat template), ids from the server's own `/tokenize` with `add_special`, then `/completion` on
//! those ids at temperature 0, `top_k` 1, one slot, f32 KV cache, flash attention off. The same
//! numbers can come from a fixture file instead of a live server (see [`load_fixture`]).
//!
//! The server is a long-lived child, so it is not run through `proc::run`. It is started here with
//! a hard deadline on the health check and on every request, and it is killed when the [`Server`]
//! is dropped, so a panic or an early return cannot leave one behind. Short-lived children (the
//! `--version` check) do go through `proc::run`.

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::json;

use super::BuildDir;
use crate::harness::Parity;

/// Largest top-two logit gap at which a first-token mismatch still counts as a match (SC-002).
pub const TIE_LOGITS: f32 = 0.25;
/// The required share of teacher-forced agreement (SC-002).
pub const MIN_AGREEMENT_PCT: f64 = 95.0;

/// Server flags as in the fixture script, minus the parts that depend on the machine.
const SERVER_FLAGS: &[&str] = &[
    "-np",
    "1",
    "--no-warmup",
    "-ctk",
    "f32",
    "-ctv",
    "f32",
    "-fa",
    "off",
];

/// One prompt and what llama.cpp said about it.
#[derive(Debug, Clone, PartialEq)]
pub struct ParityCase {
    pub id: String,
    pub prompt_ids: Vec<u32>,
    /// llama.cpp's greedy tokens (stopped early if it emitted EOS).
    pub generated_ids: Vec<u32>,
    /// llama.cpp's gap between its top two logits at the first position, when it was asked for
    /// them. `None` for fixtures, which only keep ids.
    pub first_gap: Option<f32>,
}

/// The engine being checked against llama.cpp. All three calls take token ids, so tokenisation
/// is out of the comparison.
pub trait ParitySubject {
    /// Greedy picks under teacher forcing: element i is the argmax after `prompt` plus
    /// `forced[..i]`, for i in `0..forced.len()`.
    fn teacher_forced(&mut self, prompt: &[u32], forced: &[u32]) -> Result<Vec<u32>, String>;
    /// Free-running greedy decode of `n` tokens (no stop tokens).
    fn generate(&mut self, prompt: &[u32], n: usize) -> Result<Vec<u32>, String>;
    /// Our own `logit[a] - logit[b]` for the first position after `prompt`. Used only to judge a
    /// first-token mismatch when the reference did not record its own top two.
    fn first_logit_gap(&mut self, prompt: &[u32], a: u32, b: u32) -> Result<f32, String>;
}

/// Per-prompt outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct CaseOutcome {
    pub id: String,
    pub tokens: usize,
    pub forced_matches: usize,
    pub free_matches: usize,
    /// Index of the first free-running token that differs; `tokens` if none did.
    pub first_divergence: usize,
    /// The first token differed and the gap was too large to call it a tie.
    pub first_token_failure: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParityOutcome {
    /// The block a benchmark result carries.
    pub parity: Parity,
    pub free_running_agreement_pct: f64,
    pub cases: Vec<CaseOutcome>,
    pub first_token_failures: Vec<String>,
}

impl ParityOutcome {
    /// SC-002: at least 95 % teacher-forced agreement and no first-token failure.
    pub fn passes(&self) -> bool {
        self.parity.token_agreement_pct >= MIN_AGREEMENT_PCT && self.first_token_failures.is_empty()
    }
}

/// The label stored in `parity.against`.
pub fn against_label(build: &str) -> String {
    format!("llama.cpp {build} llama-server temp 0")
}

fn median(sorted: &[usize]) -> f64 {
    match sorted.len() {
        0 => 0.0,
        n if n % 2 == 1 => sorted[n / 2] as f64,
        n => (sorted[n / 2 - 1] + sorted[n / 2]) as f64 / 2.0,
    }
}

/// Run `subject` over `cases` and score it. A case with no generated tokens is skipped (nothing
/// to compare); an empty set is an error, never a pass.
pub fn measure(
    subject: &mut dyn ParitySubject,
    cases: &[ParityCase],
    against: &str,
) -> Result<ParityOutcome, String> {
    let mut out = Vec::new();
    for c in cases
        .iter()
        .filter(|c| !c.generated_ids.is_empty() && !c.prompt_ids.is_empty())
    {
        let n = c.generated_ids.len();
        let forced = subject.teacher_forced(&c.prompt_ids, &c.generated_ids)?;
        let free = subject.generate(&c.prompt_ids, n)?;
        let count = |a: &[u32]| a.iter().zip(&c.generated_ids).filter(|(x, y)| x == y).count();
        let first_divergence = free
            .iter()
            .zip(&c.generated_ids)
            .position(|(a, b)| a != b)
            .unwrap_or(n);
        let first_token_failure = match (forced.first(), c.generated_ids.first()) {
            (Some(&ours), Some(&theirs)) if ours != theirs => {
                let gap = match c.first_gap {
                    Some(g) => g,
                    None => subject.first_logit_gap(&c.prompt_ids, ours, theirs)?.abs(),
                };
                (gap > TIE_LOGITS).then(|| {
                    format!(
                        "{}: first token {ours} vs llama.cpp {theirs}, logit gap {gap:.3} > {TIE_LOGITS}",
                        c.id
                    )
                })
            }
            _ => None,
        };
        out.push(CaseOutcome {
            id: c.id.clone(),
            tokens: n,
            forced_matches: count(&forced),
            free_matches: count(&free),
            first_divergence,
            first_token_failure,
        });
    }
    if out.is_empty() {
        return Err("no parity cases with tokens to compare".into());
    }
    let total: usize = out.iter().map(|o| o.tokens).sum();
    let pct = |m: usize| m as f64 / total as f64 * 100.0;
    let mut divs: Vec<usize> = out.iter().map(|o| o.first_divergence).collect();
    divs.sort_unstable();
    Ok(ParityOutcome {
        parity: Parity {
            against: against.to_string(),
            prompts: out.len() as u32,
            token_agreement_pct: pct(out.iter().map(|o| o.forced_matches).sum()),
            first_divergence_median: median(&divs),
        },
        free_running_agreement_pct: pct(out.iter().map(|o| o.free_matches).sum()),
        first_token_failures: out.iter().filter_map(|o| o.first_token_failure.clone()).collect(),
        cases: out,
    })
}

// --- fixtures -------------------------------------------------------------------------------

#[derive(Deserialize)]
struct FixtureFile {
    cases: Vec<FixtureCase>,
}

#[derive(Deserialize)]
struct FixtureCase {
    #[serde(default)]
    id: String,
    prompt_ids: Vec<u32>,
    generated_ids: Vec<u32>,
}

/// Read a fixture in the format `make-parity-fixtures.ps1` writes
/// (`crates/omnis-lens-core/tests/fixtures/parity/*.json`).
pub fn load_fixture(json: &str) -> Result<Vec<ParityCase>, String> {
    let f: FixtureFile = serde_json::from_str(json).map_err(|e| format!("parity fixture: {e}"))?;
    Ok(f.cases
        .into_iter()
        .enumerate()
        .map(|(i, c)| ParityCase {
            id: if c.id.is_empty() { format!("#{i}") } else { c.id },
            prompt_ids: c.prompt_ids,
            generated_ids: c.generated_ids,
            first_gap: None,
        })
        .collect())
}

/// One line of `bench/prompts/parity.jsonl`.
#[derive(Debug, Clone, Deserialize)]
pub struct Prompt {
    pub id: String,
    #[serde(default)]
    pub category: String,
    pub text: String,
}

pub fn parse_prompts(jsonl: &str) -> Result<Vec<Prompt>, String> {
    jsonl
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).map_err(|e| format!("prompt line {l:?}: {e}")))
        .collect()
}

// --- response parsing -----------------------------------------------------------------------

/// Ids from a `/tokenize` response.
pub fn parse_tokenize(v: &serde_json::Value) -> Result<Vec<u32>, String> {
    v["tokens"]
        .as_array()
        .ok_or("/tokenize: no `tokens` array")?
        .iter()
        .map(|t| {
            t.as_u64()
                .map(|n| n as u32)
                .ok_or_else(|| "/tokenize: non-integer id".to_string())
        })
        .collect()
}

/// The generated ids from a `/completion` response, plus the gap between the top two logits at
/// the first position when the server returned probabilities. `top_logprobs` are log-softmax of
/// the raw logits, so their difference is the logit difference.
pub fn parse_completion(v: &serde_json::Value) -> Result<(Vec<u32>, Option<f32>), String> {
    let ids: Vec<u32> = v["tokens"]
        .as_array()
        .ok_or("/completion: no `tokens` array (was return_tokens set?)")?
        .iter()
        .map(|t| {
            t.as_u64()
                .map(|n| n as u32)
                .ok_or_else(|| "/completion: non-integer id".to_string())
        })
        .collect::<Result<_, _>>()?;
    let gap = v["completion_probabilities"]
        .get(0)
        .and_then(|p| p["top_logprobs"].as_array())
        .filter(|t| t.len() >= 2)
        .and_then(|t| Some((t[0]["logprob"].as_f64()? - t[1]["logprob"].as_f64()?).abs() as f32));
    Ok((ids, gap))
}

// --- the server -----------------------------------------------------------------------------

/// A running `llama-server`, killed on drop.
pub struct Server {
    child: Child,
    base: String,
    http: reqwest::blocking::Client,
}

/// The server executable of a build, after checking it reports the pinned build (the check runs
/// through `proc::run`, so it has a timeout).
fn server_exe(build: &BuildDir) -> Result<PathBuf, String> {
    let exe = build
        .server
        .clone()
        .ok_or_else(|| format!("no llama-server in {}", build.dir.display()))?;
    super::identify(&exe, super::BUILD)?;
    Ok(exe)
}

fn free_port() -> Result<u16, String> {
    let l = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("no free port: {e}"))?;
    l.local_addr().map(|a| a.port()).map_err(|e| e.to_string())
}

impl Server {
    /// Start `llama-server` on `model` (CPU or the build's backend, `gpu_layers` as `-ngl`) and
    /// wait until `/health` says ok, for at most `startup`. `request_timeout` bounds every later
    /// request.
    pub fn start(
        build: &BuildDir,
        model: &Path,
        gpu_layers: u32,
        ctx: u32,
        startup: Duration,
        request_timeout: Duration,
    ) -> Result<Server, String> {
        if !model.is_file() {
            return Err(format!("model not found: {}", model.display()));
        }
        let exe = server_exe(build)?;
        let port = free_port()?;
        let mut cmd = Command::new(&exe);
        cmd.arg("-m")
            .arg(model)
            .args(["--host", "127.0.0.1", "--port", &port.to_string()])
            .args(["-ngl", &gpu_layers.to_string(), "-c", &ctx.to_string()])
            .args(SERVER_FLAGS)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let child = cmd
            .spawn()
            .map_err(|e| format!("could not start {}: {e}", exe.display()))?;
        let http = reqwest::blocking::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(request_timeout)
            .build()
            .map_err(|e| e.to_string())?;
        // From here the Drop impl owns the child, so every early return kills it.
        let mut s = Server {
            child,
            base: format!("http://127.0.0.1:{port}"),
            http,
        };
        let deadline = Instant::now() + startup;
        loop {
            if let Ok(Some(st)) = s.child.try_wait() {
                return Err(format!("llama-server exited during startup ({st})"));
            }
            let ok = s
                .http
                .get(format!("{}/health", s.base))
                .timeout(Duration::from_secs(5))
                .send()
                .ok()
                .and_then(|r| r.json::<serde_json::Value>().ok())
                .is_some_and(|v| v["status"] == "ok");
            if ok {
                return Ok(s);
            }
            if Instant::now() >= deadline {
                return Err(format!("llama-server did not become healthy within {startup:?}"));
            }
            std::thread::sleep(Duration::from_millis(500));
        }
    }

    fn post(&self, path: &str, body: serde_json::Value) -> Result<serde_json::Value, String> {
        self.http
            .post(format!("{}{path}", self.base))
            .json(&body)
            .send()
            .and_then(|r| r.error_for_status())
            .and_then(|r| r.json())
            .map_err(|e| format!("llama-server {path}: {e}"))
    }

    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
        parse_tokenize(&self.post("/tokenize", json!({ "content": text, "add_special": true }))?)
    }

    /// llama.cpp's greedy continuation of `prompt_ids`, with its first-position top-two gap.
    pub fn greedy(&self, prompt_ids: &[u32], n_predict: u32) -> Result<(Vec<u32>, Option<f32>), String> {
        parse_completion(&self.post(
            "/completion",
            json!({
                "prompt": prompt_ids, "n_predict": n_predict, "temperature": 0, "top_k": 1,
                "cache_prompt": false, "return_tokens": true, "samplers": ["top_k"], "seed": 1,
                "n_probs": 2, "post_sampling_probs": false,
            }),
        )?)
    }

    /// The reference for every prompt. One prompt failing fails the lot: a partial reference
    /// would score a different set of prompts than the result claims.
    pub fn reference(&self, prompts: &[Prompt], n_predict: u32) -> Result<Vec<ParityCase>, String> {
        prompts
            .iter()
            .map(|p| {
                let prompt_ids = self.tokenize(&p.text)?;
                let (generated_ids, first_gap) = self.greedy(&prompt_ids, n_predict)?;
                Ok(ParityCase {
                    id: p.id.clone(),
                    prompt_ids,
                    generated_ids,
                    first_gap,
                })
            })
            .collect()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
