//! Decode profiler (T084): GPU time of every kernel in the decode dispatch list.
//!
//! It builds the same decode graph `model::build` gives the session, compiles it into its own
//! [`Program`] and records each token with a timestamp before and after every dispatch
//! (`TIMESTAMP_QUERY_INSIDE_PASSES`), or with one pass per dispatch where the device only has
//! pass timestamps (Metal). The per-pass mode adds a pass boundary per dispatch, so its times
//! include that cost; the report says which mode ran.
//!
//! Context depth only changes the attention grids and uniforms, so a profile at depth `d` runs
//! `Step::decode(d)` straight away over an unwritten KV cache: the work done is the same and
//! the values never leave the GPU. The same process also times untimed tokens submitted back to
//! back (no readback), which is the GPU-bound decode rate the timestamps should add up to.
//!
//! Bytes per dispatch are an estimate from what it binds: every distinct buffer once, with the
//! KV cache and split-KV partials counted for the live context only.

use std::collections::BTreeMap;
use std::time::Instant;

use super::buffers::wait_bounded;
use super::graph::{Graph, Node, Step};
use super::program::{Program, encode_reset};
use crate::device::Gpu;
use crate::gguf::reader::GgufFile;
use crate::kernels::Kernels;
use crate::model::config::ModelConfig;
use crate::model::{self, State};
use crate::plan::weights::GpuWeights;
use crate::sampler::{SamplerParams, SamplingConfig};
use crate::{Error, Result};

/// What to profile.
#[derive(Clone, Debug)]
pub struct ProfileOptions {
    /// Context positions already filled when the timed tokens run.
    pub depth: u32,
    /// Timed tokens (the per-dispatch times are their mean).
    pub tokens: u32,
    /// Untimed warm-up tokens before the timed ones.
    pub warmup: u32,
    /// Then this long of untimed tokens back to back, so the card reaches its boost clocks
    /// before anything is measured (milliseconds; 0 skips it).
    pub warmup_ms: u32,
    /// Rounds of untimed back-to-back tokens; the report keeps the fastest.
    pub untimed_rounds: u32,
    /// Context the plan is built for (sizes the KV cache).
    pub max_ctx: u32,
    /// Dispatches whose label contains any of these are left out of the graph. The values are
    /// then wrong, but the untimed rate against a full run gives each op's marginal cost with
    /// no timestamp inside the pass (which adds a few µs to every dispatch).
    pub skip: Vec<String>,
}

impl Default for ProfileOptions {
    fn default() -> Self {
        ProfileOptions {
            depth: 0,
            tokens: 32,
            warmup: 8,
            warmup_ms: 2000,
            untimed_rounds: 3,
            max_ctx: 4096,
            skip: Vec::new(),
        }
    }
}

/// One dispatch of the decode list.
#[derive(Clone, Debug)]
pub struct DispatchTime {
    pub label: String,
    /// Kernel file name (`gemv_q4k`, `rope`, ...).
    pub kernel: String,
    pub layer: Option<u32>,
    /// Mean GPU time per token, microseconds.
    pub us: f64,
    /// Estimated bytes read and written.
    pub bytes: u64,
}

/// One kernel's share of a token, summed over its dispatches.
#[derive(Clone, Debug)]
pub struct KernelTotal {
    pub kernel: String,
    pub dispatches: u32,
    pub us: f64,
    pub bytes: u64,
}

/// A decode profile.
#[derive(Clone, Debug)]
pub struct Profile {
    pub gpu: String,
    pub backend: String,
    pub model: String,
    pub depth: u32,
    pub tokens: u32,
    pub n_layers: u32,
    /// "inside passes" or "one pass per dispatch".
    pub mode: &'static str,
    pub dispatches: Vec<DispatchTime>,
    /// First timestamp to last, per token (includes barriers and gaps).
    pub span_us: f64,
    /// Untimed tokens submitted back to back: tokens per second.
    pub untimed_tok_s: f64,
    /// Untimed tokens at the profile's position, one and eight per submit: tokens per second.
    pub per_submit_tok_s: [f64; 2],
}

impl Profile {
    /// Sum of the dispatch times of one token.
    pub fn kernel_us(&self) -> f64 {
        self.dispatches.iter().map(|d| d.us).sum()
    }

    /// Dispatches per token.
    pub fn count(&self) -> usize {
        self.dispatches.len()
    }

    /// Dispatches per layer (those with a layer, over the layer count).
    pub fn per_layer(&self) -> f64 {
        let n = self.dispatches.iter().filter(|d| d.layer.is_some()).count();
        n as f64 / self.n_layers.max(1) as f64
    }

    /// Per kernel, slowest first.
    pub fn by_kernel(&self) -> Vec<KernelTotal> {
        let mut m: BTreeMap<&str, KernelTotal> = BTreeMap::new();
        for d in &self.dispatches {
            let e = m.entry(&d.kernel).or_insert_with(|| KernelTotal {
                kernel: d.kernel.clone(),
                dispatches: 0,
                us: 0.0,
                bytes: 0,
            });
            e.dispatches += 1;
            e.us += d.us;
            e.bytes += d.bytes;
        }
        let mut v: Vec<KernelTotal> = m.into_values().collect();
        v.sort_by(|a, b| b.us.total_cmp(&a.us));
        v
    }

    /// Per label with the layer prefix removed (`gemv_q4k ffn_gate_up`), slowest first.
    pub fn by_op(&self) -> Vec<KernelTotal> {
        let mut m: BTreeMap<String, KernelTotal> = BTreeMap::new();
        for d in &self.dispatches {
            let op = strip_layer(&d.label).to_string();
            let e = m.entry(op.clone()).or_insert_with(|| KernelTotal {
                kernel: op,
                dispatches: 0,
                us: 0.0,
                bytes: 0,
            });
            e.dispatches += 1;
            e.us += d.us;
            e.bytes += d.bytes;
        }
        let mut v: Vec<KernelTotal> = m.into_values().collect();
        v.sort_by(|a, b| b.us.total_cmp(&a.us));
        v
    }

    /// The profile as Markdown tables; `peak_gbs` is the card's memory bandwidth.
    pub fn markdown(&self, peak_gbs: f64) -> String {
        let total = self.kernel_us();
        let mut s = format!(
            "{} ({}), {}, depth {}, {} timed tokens, timestamps {}.\n\n\
             - dispatches per token: {} ({:.2} per layer over {} layers)\n\
             - kernel time per token: {:.1} µs; first-to-last timestamp span {:.1} µs\n\
             - untimed back-to-back decode: {:.1} tok/s ({:.1} µs per token)\n\
             - at one position: {:.1} µs per token one per submit, {:.1} µs eight per submit\n\n",
            self.gpu,
            self.backend,
            self.model,
            self.depth,
            self.tokens,
            self.mode,
            self.count(),
            self.per_layer(),
            self.n_layers,
            total,
            self.span_us,
            self.untimed_tok_s,
            1e6 / self.untimed_tok_s.max(1e-9),
            1e6 / self.per_submit_tok_s[0].max(1e-9),
            1e6 / self.per_submit_tok_s[1].max(1e-9),
        );
        let table = |rows: &[KernelTotal], what: &str| {
            let mut t = format!(
                "| {what} | dispatches | µs/token | % of token | est. MB | GB/s | % of peak |\n\
                 |---|---:|---:|---:|---:|---:|---:|\n"
            );
            for r in rows {
                let gbs = r.bytes as f64 / (r.us.max(1e-9) * 1e3);
                t += &format!(
                    "| {} | {} | {:.1} | {:.1} | {:.2} | {:.0} | {:.0} |\n",
                    r.kernel,
                    r.dispatches,
                    r.us,
                    100.0 * r.us / total.max(1e-9),
                    r.bytes as f64 / 1e6,
                    gbs,
                    100.0 * gbs / peak_gbs
                );
            }
            t
        };
        s += &table(&self.by_kernel(), "kernel");
        s += "\n";
        s += &table(&self.by_op(), "op (summed over layers)");
        s
    }
}

fn strip_layer(label: &str) -> &str {
    match label.split_once(' ') {
        Some((l, rest)) if l.starts_with('L') && l[1..].chars().all(|c| c.is_ascii_digit()) => rest,
        _ => label,
    }
}

fn kernel_of(label: &str) -> String {
    strip_layer(label).split(' ').next().unwrap_or(label).to_string()
}

/// Tensors the decode graph reads (the trunk; multi-token-prediction blocks are skipped).
fn wanted(cfg: &ModelConfig, name: &str) -> bool {
    match name.strip_prefix("blk.") {
        Some(rest) => rest
            .split('.')
            .next()
            .and_then(|n| n.parse::<u32>().ok())
            .is_some_and(|i| i < cfg.n_layers),
        None => true,
    }
}

/// Estimated bytes each dispatch moves at context `ctx` (see the module notes).
fn dispatch_bytes(g: &Graph, ctx: u32, max_ctx: u32) -> Vec<u64> {
    let scale = |b: u64| (b as f64 * ctx as f64 / max_ctx as f64) as u64;
    g.dispatches()
        .map(|d| {
            let kernel = kernel_of(&d.label);
            let mut seen: Vec<&wgpu::Buffer> = Vec::new();
            let mut total = 0u64;
            for (binding, b) in &d.binds {
                if seen.contains(&&b.buf) {
                    continue;
                }
                seen.push(&b.buf);
                let size = b.size.unwrap_or(b.buf.size() - b.offset);
                total += match (kernel.as_str(), binding) {
                    // KV cache and partials: only the live context is read.
                    ("attention_decode", 2 | 3 | 6 | 7) => scale(size),
                    // RoPE reads one table row and writes one KV row.
                    ("rope", 1 | 6 | 7) | ("attention_decode", 9) => size / max_ctx as u64,
                    // One embedding row, about the size of the f32 row it writes.
                    ("embed_gather", 3) => 0,
                    _ => size,
                };
            }
            total
        })
        .collect()
}

/// Loads `path` on `gpu` and profiles its decode list.
pub fn profile_decode(gpu: &Gpu, path: &std::path::Path, o: &ProfileOptions) -> Result<Profile> {
    if o.tokens == 0 || o.depth + o.warmup + 2 * o.tokens >= o.max_ctx {
        return Err(Error::Usage(format!(
            "profile: depth {} + warm-up {} + 2 x {} tokens must fit a {}-token context",
            o.depth, o.warmup, o.tokens, o.max_ctx
        )));
    }
    let file = GgufFile::open(path)?;
    let cfg = ModelConfig::from_gguf(&file.header)?;
    let w = GpuWeights::load(&gpu.device, &file, |n| wanted(&cfg, n))?;
    drop(file);
    let st = State::new(&gpu.device, &cfg, o.max_ctx, 1, false);
    let mut ks = Kernels::new(gpu);
    if w.q6_repacked {
        ks.add_base_define(crate::plan::repack::DEFINE);
    }
    let mut graph = model::build(&ks, gpu, &cfg, &w, &st)?.decode;
    graph.nodes.retain(|n| match n {
        Node::Dispatch(d) => !o.skip.iter().any(|s| d.label.contains(s.as_str())),
        Node::Copy { .. } => true,
    });
    let bytes = dispatch_bytes(&graph, o.depth + 1, o.max_ctx);
    let labels: Vec<String> = graph.dispatches().map(|d| d.label.clone()).collect();
    let layers: Vec<Option<u32>> = graph.dispatches().map(|d| d.layer).collect();
    let prog = Program::new(&gpu.device, &gpu.queue, graph)?;
    let (dev, queue) = (&gpu.device, &gpu.queue);

    // The session's sampler settings (greedy, as `oil bench` runs). Left zeroed, the sampler
    // took its top-64 radix path over a zero-vocab and cost ~50 µs instead of the greedy ~10.
    let sp = SamplerParams::new(cfg.vocab, &SamplingConfig::default());
    queue.write_buffer(&st.sampler.params, 0, bytemuck::bytes_of(&sp));
    let mut enc = dev.create_command_encoder(&Default::default());
    encode_reset(&mut enc, &prog.reset);
    queue.submit([enc.finish()]);
    let run = |pos: u32| {
        let step = Step::decode(pos);
        prog.write_params(queue, &step);
        let mut enc = dev.create_command_encoder(&Default::default());
        prog.record(&mut enc, &step);
        queue.submit([enc.finish()]);
    };
    for i in 0..o.warmup {
        run(o.depth + i);
        wait_bounded(dev)?;
    }
    // Clock warm-up: an idle card sits in a low power state, and a burst of a few hundred
    // milliseconds ends before it has boosted, which doubled every 0.8B number (its 64 tokens
    // took ~150 ms against the 4B's ~450 ms). Keep the GPU busy, a few tokens queued at a time.
    let t_warm = Instant::now();
    while t_warm.elapsed().as_millis() < o.warmup_ms as u128 {
        for _ in 0..8 {
            run(o.depth);
        }
        wait_bounded(dev)?;
    }
    // Untimed, back to back; the fastest of the rounds.
    let mut untimed_tok_s = 0f64;
    for _ in 0..o.untimed_rounds.max(1) {
        let t0 = Instant::now();
        for i in 0..o.tokens {
            run(o.depth + o.warmup + i);
        }
        wait_bounded(dev)?;
        untimed_tok_s = untimed_tok_s.max(o.tokens as f64 / t0.elapsed().as_secs_f64());
    }
    // The cost of a submit boundary: the same tokens at one position, recorded one per command
    // buffer and submit, then eight per command buffer (the uniforms don't change, so one write
    // serves them all).
    let step = Step::decode(o.depth);
    prog.write_params(queue, &step);
    let mut per_submit = [0f64; 2];
    for (k, rate) in [1u32, 8].into_iter().zip(&mut per_submit) {
        for _ in 0..o.untimed_rounds.max(1) {
            let t0 = Instant::now();
            for _ in 0..o.tokens.div_ceil(k) {
                let mut enc = dev.create_command_encoder(&Default::default());
                for _ in 0..k {
                    prog.record(&mut enc, &step);
                }
                queue.submit([enc.finish()]);
            }
            wait_bounded(dev)?;
            let n = (o.tokens.div_ceil(k) * k) as f64;
            *rate = rate.max(n / t0.elapsed().as_secs_f64());
        }
    }

    // Timed, one token at a time, each at depth `o.depth` (the profile's context).
    let in_pass = gpu.caps.timestamps_in_passes;
    if !dev.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        return Err(Error::Unsupported(format!(
            "{} has no timestamp queries, so it can't be profiled",
            gpu.report.name
        )));
    }
    // Every timed token gets its own query set and is submitted back to back, so the GPU never
    // idles (and drops its clocks) between them; the results are read once at the end.
    let n_q = 2 * prog.budget;
    let mut sets = Vec::new();
    let step = Step::decode(o.depth);
    prog.write_params(queue, &step);
    let mut order: Vec<usize> = Vec::new();
    for _ in 0..o.tokens {
        let qs = dev.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("profile"),
            ty: wgpu::QueryType::Timestamp,
            count: n_q,
        });
        let resolve = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("profile resolve"),
            size: n_q as u64 * 8,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut enc = dev.create_command_encoder(&Default::default());
        order = prog.record_timed(&mut enc, &step, &qs, in_pass);
        enc.resolve_query_set(&qs, 0..2 * order.len() as u32, &resolve, 0);
        queue.submit([enc.finish()]);
        sets.push((qs, resolve));
    }
    let period = queue.get_timestamp_period() as f64 / 1e3; // ticks to µs
    let mut sums = vec![0f64; labels.len()];
    let mut span = 0f64;
    let used = 2 * order.len() as u32;
    for (_qs, resolve) in &sets {
        let raw = crate::plan::buffers::read_bytes_blocking(dev, queue, resolve);
        let ticks: &[u64] = bytemuck::cast_slice(&raw[..used as usize * 8]);
        for (j, &di) in order.iter().enumerate() {
            sums[di] += ticks[2 * j + 1].saturating_sub(ticks[2 * j]) as f64 * period;
        }
        span += ticks[used as usize - 1].saturating_sub(ticks[0]) as f64 * period;
    }
    let n = o.tokens as f64;
    let dispatches = order
        .iter()
        .map(|&di| DispatchTime {
            label: labels[di].clone(),
            kernel: kernel_of(&labels[di]),
            layer: layers[di],
            us: sums[di] / n,
            bytes: bytes[di],
        })
        .collect();
    Ok(Profile {
        gpu: gpu.report.name.clone(),
        backend: gpu.report.backend.clone(),
        model: path
            .file_name()
            .map(|f| f.to_string_lossy().into_owned())
            .unwrap_or_default(),
        depth: o.depth,
        tokens: o.tokens,
        n_layers: cfg.n_layers,
        mode: if in_pass {
            "inside passes"
        } else {
            "one pass per dispatch"
        },
        dispatches,
        span_us: span / n,
        untimed_tok_s,
        per_submit_tok_s: per_submit,
    })
}
