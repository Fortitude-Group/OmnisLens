//! Reading `llama-bench -o json`: the rows it prints and the samples they become.
use crate::harness::{Case, Sample};
use serde::Deserialize;

/// One test row of `llama-bench -o json`.
#[derive(Debug, Clone, Deserialize)]
pub struct BenchEntry {
    pub build_number: u64,
    pub model_size: u64,
    pub n_prompt: u32,
    pub n_gen: u32,
    #[serde(default)]
    pub n_depth: u32,
    pub avg_ts: f64,
    pub stddev_ts: f64,
    #[serde(default)]
    pub samples_ts: Vec<f64>,
}

/// Parse `llama-bench -o json` stdout. Anything before the first `[` (log noise) is ignored.
pub fn parse_bench_json(stdout: &str) -> Result<Vec<BenchEntry>, String> {
    let start = stdout.find('[').ok_or("llama-bench printed no JSON array")?;
    serde_json::from_str(&stdout[start..]).map_err(|e| format!("llama-bench JSON: {e}"))
}

/// Turn the pp and tg rows for `case` into a sample. `ttft_ms` is derived from the prefill speed
/// (llama-bench has no first-token timer), and `load_ms` is not available, so it stays `None`.
pub fn sample_from(entries: &[BenchEntry], case: &Case) -> Result<Sample, String> {
    let row = |pp: bool| {
        entries.iter().find(|e| {
            e.n_depth == case.depth
                && if pp {
                    e.n_prompt == case.prompt_tokens && e.n_gen == 0
                } else {
                    e.n_gen == case.gen_tokens && e.n_prompt == 0
                }
        })
    };
    let pp = row(true).ok_or("no pp row in llama-bench output")?;
    let tg = row(false).ok_or("no tg row in llama-bench output")?;
    if !(pp.avg_ts > 0.0 && tg.avg_ts > 0.0) {
        return Err("llama-bench reported a zero speed".into());
    }
    Ok(Sample {
        load_ms: None,
        ttft_ms: Some(f64::from(case.prompt_tokens) / pp.avg_ts * 1000.0),
        prefill_tok_s: Some(pp.avg_ts),
        decode_tok_s: Some(tg.avg_ts),
    })
}

/// One sample per repetition from a `-r n` run, pairing the pp and tg rows' `samples_ts`.
pub fn samples_from(entries: &[BenchEntry], case: &Case, n: u32) -> Result<Vec<Sample>, String> {
    let row = |pp: bool| {
        entries.iter().find(|e| {
            e.n_depth == case.depth
                && if pp {
                    e.n_prompt == case.prompt_tokens && e.n_gen == 0
                } else {
                    e.n_gen == case.gen_tokens && e.n_prompt == 0
                }
        })
    };
    let pp = row(true).ok_or("no pp row in llama-bench output")?;
    let tg = row(false).ok_or("no tg row in llama-bench output")?;
    let want = n as usize;
    if pp.samples_ts.len() != want || tg.samples_ts.len() != want {
        return Err(format!(
            "llama-bench gave {} pp and {} tg samples, expected {want}",
            pp.samples_ts.len(),
            tg.samples_ts.len()
        ));
    }
    pp.samples_ts
        .iter()
        .zip(&tg.samples_ts)
        .map(|(&p, &t)| {
            if p > 0.0 && t > 0.0 {
                Ok(Sample {
                    load_ms: None,
                    ttft_ms: Some(f64::from(case.prompt_tokens) / p * 1000.0),
                    prefill_tok_s: Some(p),
                    decode_tok_s: Some(t),
                })
            } else {
                Err("llama-bench reported a zero speed".to_string())
            }
        })
        .collect()
}

/// The `-dev` name (`Vulkan1`, `CUDA0`) whose description in `llama-bench --list-devices`
/// output starts with `gpu`, so llama.cpp runs on the same GPU as we do. `None` when no
/// device matches, or when more than one does and the name alone can't tell them apart.
pub fn device_for(list_devices: &str, gpu: &str) -> Option<String> {
    let mut hits = list_devices.lines().filter_map(|l| {
        let (dev, desc) = l.trim().split_once(": ")?;
        let named = !dev.is_empty() && dev.chars().all(|c| c.is_ascii_alphanumeric());
        (named && desc.starts_with(gpu)).then(|| dev.to_string())
    });
    let first = hits.next()?;
    hits.next().is_none().then_some(first)
}
