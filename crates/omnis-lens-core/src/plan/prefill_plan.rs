//! The prefill plan (T040): the prompt in chunks of up to `rows` tokens. Only the last chunk
//! runs the LM head and the sampler, and its sampled id goes to a readback slot like any decode
//! token.
//!
//! Submit sizing: Windows resets a GPU when one submit runs for more than about two seconds
//! (TDR). On a slow integrated GPU even a 64-token pass of a small model can take that long
//! (the UHD 750 needs about 1.6 s for 8 tokens of the 0.8B), so cutting chunks shorter isn't
//! enough. The graph is cut at layer boundaries into segments, each its own program. The first
//! prompt the plan sees runs its first chunk ([`CALIBRATE`] tokens) one segment per submit,
//! each waited for and timed. After that a chunk's segments go in as few submits as keep each
//! under [`SUBMIT_BUDGET`] (a chunk that needs several is timed again): all in one on a fast GPU, a few layers per submit on a slow one, and
//! shorter chunks only when one layer over `rows` tokens is already too long. The budget is an
//! eighth of the TDR limit, which leaves room for attention growing with depth. Each submit
//! waits for the one before it, so a long prompt never piles up minutes of queued work.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use super::buffers::{ReadbackRing, wait_bounded};
use super::decode_plan::InFlight;
use super::graph::{Bind, Graph, Grid, Node, Params, Step, pod_bytes};
use super::ops::{Emit, Seg};
use super::ops_mixer::MatmulExtra;
use super::program::{Program, wait_for};
use super::weights::WTensor;
use crate::Result;
use crate::kernels::{Variant, fusion_off};

/// Tokens in the timed first chunk: one matmul tile, so it costs no more than fewer tokens would.
pub const CALIBRATE: u32 = 64;
/// Longest one prefill submit should run: well under the 2 s Windows TDR limit.
pub const SUBMIT_BUDGET: Duration = Duration::from_millis(250);

/// How chunks go to the GPU: `tokens` per chunk, `segs` layer segments per submit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Split {
    pub tokens: u32,
    pub segs: usize,
}

/// The split for up to `rows`-token chunks over `n_segs` segments, given `cost`, the measured
/// seconds per segment per token (averaged over the segments). A chunk under [`CALIBRATE`] tokens costs as much as a full
/// one (the matmul tile), so the estimate never goes below that.
pub fn split(cost: Option<f64>, rows: u32, n_segs: usize) -> Split {
    let n_segs = n_segs.max(1);
    let Some(c) = cost.filter(|c| *c > 0.0) else {
        return Split {
            tokens: CALIBRATE.min(rows),
            segs: 1,
        };
    };
    let budget = SUBMIT_BUDGET.as_secs_f64();
    let fit = (budget / (c * rows.max(CALIBRATE) as f64)) as usize;
    if fit >= 1 {
        return Split {
            tokens: rows,
            segs: fit.min(n_segs),
        };
    }
    // One segment over `rows` tokens is already too long: shorter chunks, a segment a submit.
    let tokens = ((budget / c) as u32 / CALIBRATE * CALIBRATE).clamp(CALIBRATE.min(rows), rows);
    Split { tokens, segs: 1 }
}

/// Cuts `g` where the layer changes. Nodes outside any layer (embedding, head, sampler, copies)
/// stay with their neighbours, so the first segment embeds and the last one samples.
fn cut(g: Graph) -> Vec<Graph> {
    let mut out = vec![Graph {
        nodes: Vec::new(),
        reset: g.reset,
    }];
    let mut cur = None;
    for n in g.nodes {
        if let Node::Dispatch(d) = &n
            && let Some(l) = d.layer
        {
            if cur.is_some_and(|c| c != l) {
                out.push(Graph::default());
            }
            cur = Some(l);
        }
        out.last_mut().expect("at least one segment").nodes.push(n);
    }
    out
}

pub struct PrefillPlan {
    /// The graph's layer segments, in order.
    pub segs: Vec<Program>,
    tokens: wgpu::Buffer,
    out_id: wgpu::Buffer,
    pub rows: u32,
    /// Measured seconds per segment per token on this device, as f64 bits (0 until measured).
    cost: AtomicU64,
}

impl PrefillPlan {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        graph: Graph,
        tokens: &wgpu::Buffer,
        out_id: &wgpu::Buffer,
        rows: u32,
    ) -> Result<Self> {
        let segs = cut(graph)
            .into_iter()
            .map(|g| Program::new(device, queue, g))
            .collect::<Result<Vec<_>>>()?;
        Ok(PrefillPlan {
            segs,
            tokens: tokens.clone(),
            out_id: out_id.clone(),
            rows,
            cost: AtomicU64::new(0),
        })
    }

    /// The learned cost per segment per prompt token, in seconds.
    pub fn token_cost(&self) -> Option<f64> {
        let bits = self.cost.load(Ordering::Relaxed);
        (bits != 0).then(|| f64::from_bits(bits))
    }

    /// Runs `prompt` from position `pos0`; samples after the last token when `sample`.
    /// `pre` (state resets) goes into the first submit. A prompt from position 0 starts a new
    /// request, so readback slots an earlier failed request left pending are released first.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ring: &mut ReadbackRing,
        prompt: &[u32],
        pos0: u32,
        sample: bool,
        mut pre: Option<wgpu::CommandBuffer>,
    ) -> Result<Option<InFlight>> {
        if pos0 == 0 {
            ring.drain(device);
        }
        let mut last = None;
        // The previous submit when a prompt takes several: each new one waits for the one before
        // it, so the queue never holds more than two and no single wait runs long, while the GPU
        // still always has the next submit ready.
        let mut prev: Option<wgpu::SubmissionIndex> = None;
        let mut at = 0usize;
        while at < prompt.len() {
            let timed = self.token_cost().is_none();
            let sp = split(self.token_cost(), self.rows, self.segs.len());
            let n = (sp.tokens as usize).min(prompt.len() - at);
            let is_last = at + n == prompt.len();
            let step = Step {
                pos0: pos0 + at as u32,
                n_tokens: n as u32,
                sample: sample && is_last,
            };
            queue.write_buffer(&self.tokens, 0, bytemuck::cast_slice(&prompt[at..at + n]));
            for p in &self.segs {
                p.write_params(queue, &step);
            }
            let groups: Vec<&[Program]> = self.segs.chunks(sp.segs).collect();
            let (mut dispatches, mut busy) = (0u32, 0f64);
            let t_chunk = now();
            for (gi, grp) in groups.iter().enumerate() {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("prefill"),
                });
                for p in grp.iter() {
                    dispatches += p.record(&mut enc, &step);
                }
                let slot = if step.sample && gi + 1 == groups.len() {
                    Some(ring.encode_copy(&mut enc, &self.out_id)?)
                } else {
                    None
                };
                if timed {
                    // Time this submit alone: let earlier work finish first.
                    if let Some(p) = pre.take() {
                        queue.submit([p]);
                    }
                    wait_bounded(device)?;
                }
                let t = now();
                let index =
                    super::program::submitted(queue.submit(pre.take().into_iter().chain([enc.finish()])))?;
                // The web backend has no submission indices (and nothing may block there), so
                // the pacing and timing below are native-only.
                if let Some(idx) = &index {
                    if timed {
                        wait_for(device, idx.clone())?;
                        busy += t.map_or(0.0, |t| t.elapsed().as_secs_f64());
                    } else if let Some(p) = prev.replace(idx.clone()) {
                        wait_for(device, p)?;
                    }
                    if !timed && groups.len() > 1 && gi + 1 == groups.len() {
                        // A split chunk: wait for its end too and re-measure, so the estimate
                        // follows depth and recovers from a calibration a busy machine made too
                        // pessimistic.
                        wait_for(device, idx.clone())?;
                        prev = None;
                        busy = t_chunk.map_or(0.0, |t| t.elapsed().as_secs_f64());
                    }
                }
                if let Some(slot) = slot {
                    ring.request(slot);
                    last = Some(InFlight {
                        index,
                        slot,
                        dispatches,
                    });
                }
            }
            tracing::debug!(
                pos0 = step.pos0,
                tokens = step.n_tokens,
                submits = groups.len(),
                dispatches,
                "prefill chunk"
            );
            if busy > 0.0 {
                let cost = busy / (self.segs.len() as f64 * (n as u32).max(CALIBRATE) as f64);
                tracing::debug!(ms = busy * 1e3, tokens = n, "prefill chunk timed");
                self.cost.store(cost.max(1e-12).to_bits(), Ordering::Relaxed);
            }
            at += n;
        }
        Ok(last)
    }
}

/// The time now, or `None` in the browser, where `Instant::now` panics. Submits there are never
/// timed (WebGPU gives no submission index to wait on), so nothing reads it.
fn now() -> Option<Instant> {
    (!cfg!(target_arch = "wasm32")).then(Instant::now)
}

/// Where a Gated DeltaNet layer's prefill projections landed: the per-token stride of the qkv
/// rows, and beta and alpha as (buffer, element offset of head 0, per-token stride).
pub struct LinearProj<'b> {
    pub qkv_stride: u32,
    pub beta: (&'b wgpu::Buffer, u32, u32),
    pub alpha: (&'b wgpu::Buffer, u32, u32),
}

/// The linear layer's input projections over `x`: `segs` are the (tensor, first row, rows) of
/// qkv, z, beta and alpha, `out` their buffers. beta and alpha ride on the qkv matmul (TAIL,
/// rows `[qkv | beta | alpha]` in `out[0]`, which needs room for them) instead of two
/// 8-workgroup grids of their own, unless `OIL_NO_FUSE=ba` or they don't fit.
pub fn linear_projections<'b>(
    e: &mut Emit,
    x: &wgpu::Buffer,
    segs: [(&WTensor, u64, u64); 4],
    out: [&'b wgpu::Buffer; 4],
) -> Result<LinearProj<'b>> {
    let [sq, sz, sb, sa] = segs.map(|(w, row0, rows)| Seg {
        w,
        row0,
        rows,
        out_off: 0,
    });
    let [qkv, z, b, a] = out;
    let (nq, nb) = (sq.rows as u32, sb.rows as u32);
    let x = Bind::whole(x);
    let tail = MatmulExtra::Tail([sb, sa]);
    if !fusion_off("ba") && e.matmul_ex("qkv_beta_alpha", x.clone(), Bind::whole(qkv), sq, false, tail)? {
        e.matmul("z", x, Bind::whole(z), sz, false)?;
        let stride = nq + nb + sa.rows as u32;
        return Ok(LinearProj {
            qkv_stride: stride,
            beta: (qkv, nq, stride),
            alpha: (qkv, nq + nb, stride),
        });
    }
    for (what, s, o) in [("qkv", sq, qkv), ("z", sz, z), ("beta", sb, b), ("alpha", sa, a)] {
        e.matmul(what, x.clone(), Bind::whole(o), s, false)?;
    }
    Ok(LinearProj {
        qkv_stride: nq,
        beta: (b, 0, nb),
        alpha: (a, 0, sa.rows as u32),
    })
}

/// f32 of chunked delta-net scratch per (64-token chunk, value head): SCR in
/// gated_delta_net_chunked.wgsl.
const GDN_SCR: u64 = 20672;

/// Scratch bytes [`gdn_chunked`] needs for up to `rows` tokens and `hv` value heads.
pub fn gdn_scratch_bytes(rows: u32, hv: u32) -> u64 {
    rows.div_ceil(64) as u64 * hv as u64 * GDN_SCR * 4
}

/// Chunked Gated DeltaNet for prefill (T090): `prep` over all 64-token chunks at once, then
/// `scan` walking them in order. Arguments as [`Emit::gdn`], plus `scratch` of
/// [`gdn_scratch_bytes`]; `layout` = [qkv_stride, q_off, k_off, v_off, b_stride, b_off,
/// a_stride, a_off, out_stride].
#[allow(clippy::too_many_arguments)]
pub fn gdn_chunked(
    e: &mut Emit,
    io: [&wgpu::Buffer; 8],
    hv: u32,
    hk: u32,
    d_k: u32,
    layout: [u32; 9],
    eps: f32,
) -> Result<()> {
    let [qkv, b, a, ssm_a, ssm_dt, state, out, scratch] = io;
    let scale = (1.0 / (d_k as f32).sqrt()).to_bits();
    let [qs, qo, ko, vo, bs, bo, as_, ao, os] = layout;
    let p = move |s: &Step| {
        pod_bytes(&[
            s.n_tokens,
            hv,
            hk,
            qs,
            qo,
            ko,
            vo,
            bs,
            bo,
            as_,
            ao,
            os,
            eps.to_bits(),
            scale,
            0,
            0,
        ])
    };
    let w = Bind::whole;
    e.raw(
        "gated_delta_net_chunked prep",
        Variant::new("gated_delta_net_chunked", "prep"),
        Params::Dynamic(Box::new(p)),
        vec![
            (1, w(qkv)),
            (2, w(b)),
            (3, w(a)),
            (4, w(ssm_a)),
            (5, w(ssm_dt)),
            (8, w(scratch)),
        ],
        Grid::Dynamic(Box::new(move |s: &Step| Some([s.n_tokens.div_ceil(64), hv, 1]))),
    )?;
    e.raw(
        "gated_delta_net_chunked scan",
        Variant::new("gated_delta_net_chunked", "scan"),
        Params::Dynamic(Box::new(p)),
        vec![(1, w(qkv)), (6, w(state)), (7, w(out)), (8, w(scratch))],
        Grid::Fixed([hv, 4, 1]),
    )
}

#[cfg(test)]
mod tests {
    use super::{CALIBRATE, Split, split};

    #[test]
    fn submits_fit_the_budget() {
        // Unknown cost: a timed calibration chunk, a segment a submit.
        assert_eq!(
            split(None, 512, 26),
            Split {
                tokens: CALIBRATE,
                segs: 1
            }
        );
        assert_eq!(split(None, 16, 26), Split { tokens: 16, segs: 1 });
        // 1 us per segment-token: a 512-token segment takes 0.5 ms, everything in one submit.
        assert_eq!(
            split(Some(1e-6), 512, 26),
            Split {
                tokens: 512,
                segs: 26
            }
        );
        // 0.1 ms: 51 ms a segment, four segments a submit.
        assert_eq!(split(Some(1e-4), 512, 26), Split { tokens: 512, segs: 4 });
        // 2 ms: 1 s a segment over 512 tokens, so 64-token chunks (125 fit, down to a multiple of 64).
        assert_eq!(split(Some(2e-3), 512, 26), Split { tokens: 64, segs: 1 });
        // Slower still makes progress, a tile at a time.
        assert_eq!(split(Some(1.0), 512, 26), Split { tokens: 64, segs: 1 });
        // Short chunks are costed as a full tile.
        assert_eq!(split(Some(1e-3), 32, 26), Split { tokens: 32, segs: 3 });
    }
}
