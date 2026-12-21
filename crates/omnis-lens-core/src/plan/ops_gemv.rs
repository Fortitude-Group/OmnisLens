//! Decode GEMV emitters (split from `ops`): segments, fused side jobs, and the int8-x path
//! (XQ8), where one `quantize_x` dispatch turns the GEMV input into int8 blocks that every
//! group of the call then reads with integer dot products.

use bytemuck::{Pod, Zeroable};

use super::super::buffers;
use super::super::graph::{Bind, Grid, Params, pod_bytes};
use super::super::weights::WTensor;
use super::{Emit, NR, rows_grid};
use crate::gguf::quant::GgmlType;
use crate::kernels::tune::{gemv_rows, gemv_threads, q6k_long_k, q6k_wide, row_split};
use crate::kernels::{Variant, fusion_off};
use crate::{Error, Result};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GemvP {
    k: u32,
    rows: u32,
    eps: f32,
    pad: u32,
    seg_end: [u32; 4],
    out_off: [u32; 4],
    w_row: [u32; 4],
}

/// Rows `[row0, row0 + rows)` of a weight matrix, written to `y[out_off..]`.
#[derive(Clone, Copy)]
pub struct Seg<'w> {
    pub w: &'w WTensor,
    pub row0: u64,
    pub rows: u64,
    pub out_off: u32,
}

impl<'w> Seg<'w> {
    pub fn all(w: &'w WTensor, out_off: u32) -> Self {
        Seg {
            w,
            row0: 0,
            rows: w.rows(),
            out_off,
        }
    }
}

/// Work a decode GEMV dispatch does beside its matrix-vector product (quant_gemv, quant_input).
pub enum Fuse<'b> {
    None,
    /// Segments are `[gate, up]` of one type; `y[i] = silu(gate_i) * up_i` (decode FFN).
    SwiGlu,
    /// The first `channels` rows go through conv1d + SiLU with the rolling `state` (linear
    /// attention input), as `conv1d_silu decode` does.
    Conv {
        channels: u32,
        taps: &'b wgpu::Buffer,
        state: &'b wgpu::Buffer,
    },
    /// The input is the gated per-head RMSNorm `rms_head(x) * w * silu(z)` (Gated DeltaNet output).
    GatedNorm {
        z: Bind,
        w: &'b wgpu::Buffer,
        head_dim: u32,
        eps: f32,
    },
}

fn gemv_kernel(t: GgmlType) -> Result<(&'static str, Option<&'static str>)> {
    Ok(match t {
        GgmlType::Q4_K => ("gemv_q4k", None),
        GgmlType::Q5_K => ("gemv_q5k", None),
        GgmlType::Q6_K => ("gemv_q6k", None),
        GgmlType::Q8_0 => ("gemv_q8_0", None),
        GgmlType::F32 => ("gemv_float", Some("WF32")),
        GgmlType::BF16 => ("gemv_float", Some("WBF16")),
        GgmlType::F16 => ("gemv_float", None),
        other => return Err(Error::Unsupported(format!("no GEMV kernel for {}", other.name()))),
    })
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QxP {
    k: u32,
    eps: f32,
    aux: u32,
    pad: u32,
}

/// Whether the comma-separated `OIL_XQ8_SKIP` names this GEMV (`ffn_down`, `ssm_out`, ...):
/// it then reads f32 x. For per-op A/B runs.
fn xq8_skip(what: &str) -> bool {
    std::env::var("OIL_XQ8_SKIP").is_ok_and(|v| v.split(',').any(|f| f.trim() == what))
}

/// Whether GEMV kernel `name` has the int8-x path (XQ8 in quant_input.wgsl).
fn has_xq8(name: &str) -> bool {
    match name {
        "gemv_q4k" | "gemv_q6k" => true,
        "gemv_q8_0" => std::env::var("OIL_XQ8_Q80").is_ok_and(|v| v.trim() == "1"),
        _ => false,
    }
}

/// Row groups a many-row Q8_0 workgroup stages its input for (XS in gemv_q8_0.wgsl), 0 for
/// no staging: needs subgroups and K <= 4096. With int8 activations on a discrete GPU, 4 groups
/// of 64 threads stage x as int8 blocks (XSQ), which takes the 0.8B from 545 to 588 tok/s on the
/// 3080 Ti without a quantize_x dispatch (measurements/decode-round2-gemv.md). Staging f32 x
/// (`OIL_Q80_XSQ=0`) and 8 groups were slower, and so was staging the few-row GEMVs
/// (`OIL_Q80_XS_FEW=1`). `OIL_Q80_RG` (1, 2, 4, 8) overrides the count.
fn q80_staged_groups(ks: &crate::kernels::Kernels, groups: u32, k: u32, threads: u32) -> u32 {
    let knob = |n: &str| std::env::var(n).ok().and_then(|v| v.trim().parse::<u32>().ok());
    let t = &ks.tune;
    let on = t.xq8 && t.discrete && !t.apple && !fusion_off("xq8");
    let rg = knob("OIL_Q80_RG")
        .filter(|r| [1, 2, 4, 8].contains(r))
        .unwrap_or(if on { 4 } else { 1 });
    if k > 4096 || !ks.base_defines().contains("SUBGROUPS") {
        return 0;
    }
    if groups < 1024 {
        return u32::from(knob("OIL_Q80_XS_FEW") == Some(1));
    }
    if rg == 1 || threads * rg > 256 {
        return 0;
    }
    rg
}

impl Emit<'_> {
    /// Decode GEMV, `y[seg.out_off + r] (+)= (norm(x) or x) · W[seg.row0 + r]` for every segment.
    /// Segments of one weight type share a dispatch (up to four bindings, MULTI); `norm` fuses
    /// the RMSNorm of `x` (with that weight), `accum` adds into `y` (fused residual).
    pub fn gemv(
        &mut self,
        what: &str,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        segs: &[Seg],
        norm: Option<(&wgpu::Buffer, f32)>,
        accum: bool,
    ) -> Result<()> {
        self.gemv_fused(what, x, y, segs, norm, accum, Fuse::None)
            .map(|_| ())
    }

    /// [`Emit::gemv`] plus a fused side job (see [`Fuse`]). Returns false, having emitted
    /// nothing, when the fusion doesn't fit these segments; the caller then emits it unfused.
    /// Q4_K segments followed by two Q8_0 segments share one dispatch (TAIL_Q80) either way.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_fused(
        &mut self,
        what: &str,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        segs: &[Seg],
        norm: Option<(&wgpu::Buffer, f32)>,
        accum: bool,
        fuse: Fuse,
    ) -> Result<bool> {
        let k = segs[0].w.cols() as u32;
        // Split segments at slice boundaries, then group by type keeping order.
        let mut pieces: Vec<(GgmlType, wgpu::Buffer, u64, u64, u32)> = Vec::new();
        for s in segs {
            if s.w.cols() as u32 != k {
                return Err(Error::Runtime(format!("{what}: GEMV segments disagree on K")));
            }
            let mut out = s.out_off;
            for (buf, r0, n) in s.w.pieces(s.row0, s.rows) {
                pieces.push((s.w.ty, buf, r0, n, out));
                out += n as u32;
            }
        }
        let types: Vec<GgmlType> = pieces.iter().map(|p| p.0).collect();
        let tail = !fusion_off("tail")
            && types == [GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q8_0, GgmlType::Q8_0]
            && (pieces[0].3 + pieces[1].3).is_multiple_of(NR as u64);
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for (i, p) in pieces.iter().enumerate() {
            match groups
                .iter_mut()
                .find(|g| (tail || pieces[g[0]].0 == p.0) && g.len() < 4)
            {
                Some(g) => g.push(i),
                None => groups.push(vec![i]),
            }
        }
        let one_quant =
            groups.len() == 1 && !matches!(types[0], GgmlType::F32 | GgmlType::F16 | GgmlType::BF16);
        let fits = match &fuse {
            Fuse::None => true,
            Fuse::SwiGlu => groups.len() == 1 && pieces.len() == 2 && pieces[0].3 == pieces[1].3 && !tail,
            Fuse::Conv { channels, .. } => pieces[0].4 == 0 && pieces[0].3 >= *channels as u64,
            Fuse::GatedNorm { head_dim, .. } => {
                one_quant
                    && norm.is_none()
                    && k.is_multiple_of(*head_dim)
                    && k / head_dim <= 64
                    && head_dim.is_multiple_of(4)
            }
        };
        if !fits {
            return Ok(false);
        }
        // XQ8: the groups whose kernel has the path read int8 x, quantised once here for all of them;
        // the rest (a Q8_0 group, say) keep f32 x.
        let gnorm_ok = match &fuse {
            Fuse::GatedNorm { head_dim, .. } => head_dim.is_multiple_of(32) && 2048 % head_dim == 0,
            _ => true,
        };
        let xq8 = self.ks.tune.xq8
            && !fusion_off("xq8")
            && !xq8_skip(what)
            && k.is_multiple_of(256)
            && gnorm_ok
            && groups
                .iter()
                .any(|g| gemv_kernel(pieces[g[0]].0).is_ok_and(|(n, _)| has_xq8(n)));
        let xq = if xq8 {
            Some(self.quantize_x(what, k, x, norm, &fuse)?)
        } else {
            None
        };
        for (gi, g) in groups.into_iter().enumerate() {
            let ty = pieces[g[0]].0;
            let (name, def) = gemv_kernel(ty)?;
            let multi = g.len() > 1;
            let xq = xq.as_ref().filter(|_| has_xq8(name));
            let mut v = Variant::new(name, "main");
            if let Some(d) = def {
                v = v.define(d);
            }
            if multi {
                v = v.define("MULTI");
            }
            if tail {
                v = v.define("TAIL_Q80");
            }
            if norm.is_some() {
                v = v.define("FUSED_NORM");
            }
            if accum {
                v = v.define("ACCUM");
                // YPRE: the old y is read at workgroup start, off the end-of-workgroup critical
                // path (4B ssm_out -12 %, decode-round3-gemv-bw.md). `OIL_YPRE=0` turns it off.
                if matches!(ty, GgmlType::Q4_K | GgmlType::Q6_K)
                    && std::env::var("OIL_YPRE").map_or(true, |v| v.trim() != "0")
                {
                    v = v.define("YPRE");
                }
            }
            let mut p = GemvP {
                k,
                rows: 0,
                eps: norm.map(|n| n.1).unwrap_or(1e-6),
                pad: 0,
                seg_end: [u32::MAX; 4],
                out_off: [0; 4],
                w_row: [0; 4],
            };
            let p_rows: u32 = g.iter().map(|&i| pieces[i].3 as u32).sum();
            // The 4B's Q6_K ffn_down (K = 9216): 8-weight tasks, 4 rows, 96 threads.
            let long6 = ty == GgmlType::Q6_K && xq.is_some() && q6k_long_k(k, &self.ks.tune);
            if xq.is_some() {
                v = v.define("XQ8");
                if ty == GgmlType::Q6_K && (long6 || q6k_wide(p_rows, &self.ks.tune)) {
                    v = v.define("Q6W8");
                }
            }
            let mut binds = vec![(1, Bind::whole(xq.unwrap_or(x))), (2, Bind::whole(y))];
            for (s, &i) in g.iter().enumerate() {
                let (_, buf, r0, n, out) = &pieces[i];
                p.rows += *n as u32;
                p.seg_end[s] = p.rows;
                p.out_off[s] = *out;
                p.w_row[s] = *r0 as u32;
                if s == 0 || multi {
                    binds.push((3 + s as u32, Bind::whole(buf)));
                }
            }
            if multi {
                let last = pieces[*g.last().expect("group")].1.clone();
                for s in g.len()..4 {
                    binds.push((3 + s as u32, Bind::whole(&last)));
                }
            }
            if let Some((nw, _)) = norm.filter(|_| xq.is_none()) {
                binds.push((7, Bind::whole(nw)));
            }
            match &fuse {
                Fuse::SwiGlu => {
                    v = v.define("SWIGLU");
                    p.out_off[0] = 0;
                }
                Fuse::Conv {
                    channels,
                    taps,
                    state,
                } if gi == 0 => {
                    v = v.define("CONV");
                    p.pad = *channels;
                    binds.push((8, Bind::whole(taps)));
                    binds.push((9, Bind::whole(state)));
                }
                Fuse::GatedNorm { z, w, head_dim, eps } if xq.is_none() => {
                    v = v.define("GNORM_IN");
                    p.pad = *head_dim;
                    p.eps = *eps;
                    binds.push((7, Bind::whole(w)));
                    binds.push((8, z.clone()));
                }
                _ => {}
            }
            // NR8 only where every NR boundary the kernel relies on still holds.
            let swiglu = matches!(fuse, Fuse::SwiGlu);
            let nr = match gemv_rows(ty, p.rows, swiglu, xq.is_some(), &self.ks.tune) {
                _ if long6 => 4,
                8 if !tail || p.seg_end[1].is_multiple_of(8) => 8,
                2 => 2,
                1 if !swiglu => 1,
                _ => NR,
            };
            // Per-op A/B override: OIL_SHAPE_<what>=nr,threads (e.g. OIL_SHAPE_ssm_out=2,128).
            let shape: Option<Vec<u32>> = std::env::var(format!("OIL_SHAPE_{what}_{}", &name[5..]))
                .or_else(|_| std::env::var(format!("OIL_SHAPE_{what}")))
                .ok()
                .map(|s| s.split(',').filter_map(|v| v.trim().parse().ok()).collect());
            let nr = match shape.as_ref().and_then(|s| s.first().copied()) {
                Some(n @ (1 | 2 | 4 | 8)) if !(swiglu && n == 1) => n,
                _ => nr,
            };
            match nr {
                8 => v = v.define("NR8"),
                2 => v = v.define("NR2"),
                1 => v = v.define("NR1"),
                _ => {}
            }
            let wg = p.rows.div_ceil(nr);
            let mut threads = gemv_threads(ty, wg, k, xq.is_some(), &self.ks.tune);
            if long6 {
                threads = 96;
            }
            if let Some(w) = shape
                .as_ref()
                .and_then(|s| s.get(1).copied())
                .filter(|w| w % 32 == 0 && (32..=256).contains(w))
            {
                threads = w;
            }
            // Many-row Q8_0 over f32 x: RG row groups a workgroup share one staged copy of the
            // input (XS), so the x and norm-weight loads happen once per RG * NR rows.
            let rg = match (ty, xq.is_some()) {
                (GgmlType::Q8_0, false) => q80_staged_groups(self.ks, wg, k, threads),
                _ => 0,
            };
            let grid = wg.div_ceil(rg.max(1));
            if rg > 0 {
                threads *= rg;
                v = v.define("XS").constant("RG", rg as f64);
                v = if std::env::var("OIL_Q80_XSQ").map_or(true, |v| v.trim() != "0") {
                    v.define("XSQ")
                        .constant("XSW", (k / 16) as f64)
                        .constant("XSB", (k / 32) as f64)
                } else {
                    v.constant("XSN", (k / 4) as f64)
                };
            }
            if threads != 64 {
                v = v.constant("WG", threads as f64);
            }
            let rs = shape
                .as_ref()
                .and_then(|s| s.get(2).copied())
                .filter(|r| [1, 2, 4].contains(r) && !tail)
                .unwrap_or_else(|| row_split(ty, k, threads, &self.ks.tune));
            match rs.min(nr) {
                2 => v = v.define("RS2"),
                4 => v = v.define("RS4"),
                _ => {}
            }
            self.push(
                &format!("{name} {what}"),
                v,
                Params::Static(pod_bytes(&p)),
                binds,
                Grid::Fixed(rows_grid(grid)),
            )?;
        }
        Ok(true)
    }

    /// The int8 copy of a K-element GEMV input (quantize_x's layout), one per K for the graph.
    fn xq_buffer(&mut self, k: u32) -> wgpu::Buffer {
        if let Some((_, b)) = self.xq.iter().find(|(kk, _)| *kk == k) {
            return b.clone();
        }
        let bytes = (k as u64 / 16 + k as u64 / 32) * 16;
        let b = buffers::storage(self.ks.device(), "xq8", bytes);
        self.xq.push((k, b.clone()));
        b
    }

    /// Emits quantize_x for this GEMV input (with the RMSNorm weight or gated norm folded in)
    /// and returns the buffer it writes.
    fn quantize_x(
        &mut self,
        what: &str,
        k: u32,
        x: &wgpu::Buffer,
        norm: Option<(&wgpu::Buffer, f32)>,
        fuse: &Fuse,
    ) -> Result<wgpu::Buffer> {
        let xq = self.xq_buffer(k);
        if norm.is_none() && matches!(fuse, Fuse::None) && self.fold_attn_combine(x, &xq) {
            return Ok(xq);
        }
        let mut v = Variant::new("quantize_x", "main");
        let mut p = QxP {
            k,
            eps: 1e-6,
            aux: 0,
            pad: 0,
        };
        // QX_VEC: a thread a vec4 (subgroup shuffles), for latency; see quantize_x.wgsl.
        let vec = self.ks.base_defines().contains("SUBGROUPS")
            && std::env::var("OIL_QX_VEC").map_or(true, |v| v.trim() != "0")
            && match fuse {
                Fuse::GatedNorm { head_dim, .. } => 1024 % head_dim == 0,
                _ => true,
            };
        if vec {
            v = v.define("QX_VEC");
        }
        let mut binds = vec![(1, Bind::whole(x)), (2, Bind::whole(&xq))];
        if let Some((nw, eps)) = norm {
            v = v.define("FUSED_NORM");
            p.eps = eps;
            binds.push((7, Bind::whole(nw)));
        }
        if let Fuse::GatedNorm { z, w, head_dim, eps } = fuse {
            v = v.define("GNORM_IN");
            p.aux = *head_dim;
            p.eps = *eps;
            binds.push((7, Bind::whole(w)));
            binds.push((8, z.clone()));
        }
        self.push(
            &format!("quantize_x {what}"),
            v,
            Params::Static(pod_bytes(&p)),
            binds,
            Grid::Fixed([
                if vec {
                    k.div_ceil(1024)
                } else {
                    (k / 32).div_ceil(64)
                },
                1,
                1,
            ]),
        )?;
        Ok(xq)
    }
}
