//! Emitters for the token-mixing kernels: RoPE + KV append, attention, the causal conv, the
//! Gated DeltaNet recurrence and the sampler. Same conventions as [`super::ops`].

use super::graph::{Bind, Grid, Params, Step, pod_bytes};
use super::ops::{Emit, Seg, type_define};
use crate::gguf::quant::GgmlType;
use crate::kernels::{Variant, fusion_off};
use crate::sampler;
use crate::{Error, Result};

mod attention;
pub use attention::{AttnIo, chunk_for, max_chunks, rope_table, v16};

/// Work a prefill matmul does beside `Y (+)= X W^T`.
pub enum MatmulExtra<'b> {
    None,
    /// `+ B[n]` (f32, one per output row): Qwen2's q/k/v biases.
    Bias(&'b wgpu::Buffer),
    /// Two Q8_0 segments whose rows follow the main segment's in `y` (whose rows are then main
    /// rows plus both tails apart): Qwen3.5's beta and alpha beside its qkv projection.
    Tail([Seg<'b>; 2]),
}

/// Output rows from which matmul_coop switches to its 128 x 128 tile (BIG).
const COOP_BIG_N: u32 = 2048;

/// The one binding a segment's rows live in, as (buffer, first row, rows).
fn one_piece(what: &str, s: &Seg) -> Result<(wgpu::Buffer, u32, u32)> {
    let mut pieces = s.w.pieces(s.row0, s.rows);
    if pieces.len() != 1 {
        return Err(Error::Unsupported(format!(
            "{what}: prefill matmul over a tensor split across bindings ({})",
            s.w.name
        )));
    }
    let (buf, r0, n) = pieces.pop().expect("one piece");
    Ok((buf, r0 as u32, n as u32))
}

impl Emit<'_> {
    /// The prefill matmul kernel for this device: `matmul_coop` (16 x 16 cooperative matrices)
    /// where [`crate::device::Caps::coopmat`] put `COOPMAT` in the base defines, `matmul_coop8`
    /// (8 x 8, Apple) where `coopmat8` put `COOPMAT8` there, else `matmul_quant`.
    pub fn matmul_kernel(&self) -> &'static str {
        let d = self.ks.base_defines();
        if d.contains("COOPMAT") {
            "matmul_coop"
        } else if d.contains("COOPMAT8") {
            "matmul_coop8"
        } else {
            "matmul_quant"
        }
    }

    /// [`Emit::matmul`] plus `extra`. Returns false, having emitted nothing, when a
    /// [`MatmulExtra::Tail`] doesn't fit (tails not Q8_0, or main rows not a multiple of the
    /// 64-row tile); the caller then emits the parts on their own.
    pub fn matmul_ex(
        &mut self,
        what: &str,
        x: Bind,
        y: Bind,
        s: Seg,
        accum: bool,
        extra: MatmulExtra,
    ) -> Result<bool> {
        let (buf, r0, n_main) = one_piece(what, &s)?;
        let kernel = self.matmul_kernel();
        let mut v = Variant::new(kernel, "main").define(type_define(s.w.ty)?);
        if accum {
            v = v.define("ACCUM");
        }
        let k = s.w.cols() as u32;
        let mut binds = vec![(1, x), (2, y), (3, Bind::whole(&buf))];
        // [n_split, tb_rows, tb_row0, ta_row0] with TAIL.
        let mut tail_p = None;
        match extra {
            MatmulExtra::None => {}
            MatmulExtra::Bias(b) => {
                v = v.define("BIAS");
                binds.push((4, Bind::whole(b)));
            }
            MatmulExtra::Tail([tb, ta]) => {
                let fits = n_main.is_multiple_of(64)
                    && [&tb, &ta]
                        .iter()
                        .all(|t| t.w.ty == GgmlType::Q8_0 && t.w.cols() as u32 == k);
                if !fits {
                    return Ok(false);
                }
                let (bb, b0, bn) = one_piece(what, &tb)?;
                let (ab, a0, an) = one_piece(what, &ta)?;
                v = v.define("TAIL");
                binds.push((5, Bind::whole(&bb)));
                binds.push((6, Bind::whole(&ab)));
                tail_p = Some(([n_main, bn, b0, a0], an));
            }
        }
        let n = n_main + tail_p.map_or(0, |(p, an)| p[1] + an);
        // matmul_coop's 128 x 128 tiles halve the staging per multiply-add but give a quarter
        // of the workgroups, so only wide matmuls use them. matmul_coop8's were slower at every
        // shape timed on the M2 (measurements/metal-m2.md), so it always takes 64 x 64.
        let tile = if kernel == "matmul_coop" && n >= COOP_BIG_N {
            v = v.define("BIG");
            128
        } else {
            64
        };
        let params = move |st: &Step| match tail_p {
            Some((t, _)) => pod_bytes(&[st.n_tokens, n, k, r0, t[0], t[1], t[2], t[3]]),
            None => pod_bytes(&[st.n_tokens, n, k, r0]),
        };
        self.raw(
            &format!("{kernel} {what}"),
            v,
            Params::Dynamic(Box::new(params)),
            binds,
            Grid::Dynamic(Box::new(move |st: &Step| {
                Some([n.div_ceil(tile), st.n_tokens.div_ceil(tile), 1])
            })),
        )?;
        Ok(true)
    }

    /// Causal conv1d + SiLU over `channels` channels read at `x[t * x_stride + x_off + c]`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d(
        &mut self,
        x: &wgpu::Buffer,
        x_off: u32,
        x_stride: u32,
        w: &wgpu::Buffer,
        state: &wgpu::Buffer,
        out: &wgpu::Buffer,
        channels: u32,
        batched: bool,
    ) -> Result<()> {
        let binds = || {
            vec![
                (1, Bind::whole(x)),
                (2, Bind::whole(w)),
                (3, Bind::whole(state)),
                (4, Bind::whole(out)),
            ]
        };
        let p = move |t: u32| pod_bytes(&[channels, t, x_stride, x_off, channels, 0, 0, 0]);
        let gx = channels.div_ceil(64);
        if !batched {
            return self.raw(
                "conv1d_silu decode",
                Variant::new("conv1d_silu", "decode"),
                Params::Static(p(1)),
                binds(),
                Grid::Fixed([gx, 1, 1]),
            );
        }
        self.raw(
            "conv1d_silu prefill",
            Variant::new("conv1d_silu", "prefill"),
            Params::Dynamic(Box::new(move |s: &Step| p(s.n_tokens))),
            binds(),
            Grid::Dynamic(Box::new(move |s: &Step| Some([gx, s.n_tokens, 1]))),
        )?;
        self.raw(
            "conv1d_silu prefill_state",
            Variant::new("conv1d_silu", "prefill_state"),
            Params::Dynamic(Box::new(move |s: &Step| p(s.n_tokens))),
            binds(),
            Grid::Fixed([gx, 1, 1]),
        )
    }

    /// Gated DeltaNet recurrence. `layout` = [qkv_stride, q_off, k_off, v_off, b_stride, b_off,
    /// a_stride, a_off, out_stride] in elements.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn(
        &mut self,
        qkv: &wgpu::Buffer,
        b: &wgpu::Buffer,
        a: &wgpu::Buffer,
        ssm_a: &wgpu::Buffer,
        ssm_dt: &wgpu::Buffer,
        state: &wgpu::Buffer,
        out: &wgpu::Buffer,
        hv: u32,
        hk: u32,
        d_k: u32,
        layout: [u32; 9],
        eps: f32,
        batched: bool,
    ) -> Result<()> {
        let scale = (1.0 / (d_k as f32).sqrt()).to_bits();
        let [qs, qo, ko, vo, bs, bo, as_, ao, os] = layout;
        let p = move |t: u32| {
            pod_bytes(&[
                t,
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
        let binds = vec![
            (1, Bind::whole(qkv)),
            (2, Bind::whole(b)),
            (3, Bind::whole(a)),
            (4, Bind::whole(ssm_a)),
            (5, Bind::whole(ssm_dt)),
            (6, Bind::whole(state)),
            (7, Bind::whole(out)),
        ];
        if batched {
            return self.raw(
                "gated_delta_net",
                Variant::new("gated_delta_net", "main"),
                Params::Dynamic(Box::new(move |s: &Step| p(s.n_tokens))),
                binds,
                Grid::Fixed([hv, 4, 1]),
            );
        }
        // One token: the `decode` entry (every load up front, 8 column tiles per head).
        // `OIL_NO_FUSE=gdn_decode` brings back `main`, for A/B. (A register-resident variant
        // with subgroup shuffles and no barriers, after llama.cpp's CUDA kernel, ran 2.6x slower
        // on the 3080 Ti: decode-rest.md.)
        // With subgroups, `decode_lb` (two barriers instead of five; `OIL_NO_FUSE=gdn_lb` for A/B).
        // `OIL_GDN_V4=1` (opt-in) swaps in `decode_v4`: 16-byte state loads and stores, row sums
        // by subgroup shuffles, so it needs 32-wide subgroups laid out by local index, which only
        // the coop-matrix devices are known to have (device.rs `subgroups_of_32`). ~1 us faster a
        // layer on the 3080 Ti but not bit-exact with decode_lb (decode-round4-gdn.md).
        let d = self.ks.base_defines();
        let sg32 = d.contains("COOPMAT") || d.contains("COOPMAT8");
        let v4 = std::env::var("OIL_GDN_V4").is_ok_and(|v| v.trim() == "1");
        let (v, tiles) = if fusion_off("gdn_decode") {
            (Variant::new("gated_delta_net", "main"), 4)
        } else if sg32 && v4 {
            (Variant::new("gated_delta_net", "decode_v4"), 8)
        } else if d.contains("SUBGROUPS") && !fusion_off("gdn_lb") {
            (Variant::new("gated_delta_net", "decode_lb"), 8)
        } else {
            (Variant::new("gated_delta_net", "decode"), 8)
        };
        self.raw(
            "gated_delta_net",
            v,
            Params::Static(p(1)),
            binds,
            Grid::Fixed([hv, tiles, 1]),
        )
    }

    /// The two sampler dispatches (`topk_select`, `finish`), run only on sampling steps.
    pub fn sampler(&mut self, sp: &SamplerBufs, logits: &wgpu::Buffer, vocab: u32) -> Result<()> {
        let n_wg = sampler::n_workgroups(vocab);
        let b = |i: u32, buf: &wgpu::Buffer| (i, Bind::whole(buf));
        self.raw(
            "sampler topk_select",
            Variant::new("sampler", "topk_select"),
            Params::External(sp.params.clone()),
            vec![b(1, logits), b(2, &sp.counts), b(3, &sp.cand)],
            Grid::Dynamic(Box::new(move |s: &Step| s.sample.then_some([n_wg, 1, 1]))),
        )?;
        self.raw(
            "sampler finish",
            Variant::new("sampler", "finish"),
            Params::External(sp.params.clone()),
            vec![
                b(1, logits),
                b(2, &sp.counts),
                b(3, &sp.cand),
                b(4, &sp.state),
                b(5, &sp.out_id),
                b(6, &sp.topk),
            ],
            Grid::Dynamic(Box::new(|s: &Step| s.sample.then_some([1, 1, 1]))),
        )
    }
}

/// The sampler's buffers. `out_id[0]` is the sampled token, which the next decode step's
/// embedding reads straight from the GPU.
pub struct SamplerBufs {
    pub params: wgpu::Buffer,
    pub counts: wgpu::Buffer,
    pub cand: wgpu::Buffer,
    pub state: wgpu::Buffer,
    pub out_id: wgpu::Buffer,
    pub topk: wgpu::Buffer,
}

impl SamplerBufs {
    pub fn new(device: &wgpu::Device, vocab: u32) -> Self {
        use super::buffers::storage;
        SamplerBufs {
            params: super::buffers::Params::new(device, "sampler params", 48).buffer,
            counts: storage(device, "sampler counts", vocab as u64 * 4),
            cand: storage(device, "sampler cand", sampler::candidate_bytes(vocab)),
            state: storage(device, "sampler state", 16),
            out_id: storage(device, "sampled id", 16),
            topk: storage(device, "sampler topk", sampler::MAX_TOP_K as u64 * 8),
        }
    }
}
