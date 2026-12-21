//! One emitter per kernel: each turns "multiply this by that into there" into a [`Dispatch`]
//! with the bindings, uniform layout and grid its kernel's test (tests/kernel_*.rs) uses.
//!
//! `batched` emitters take the token count from the [`Step`] (prefill); the others assume one
//! token (decode) and get static uniforms.

use super::graph::{Bind, Dispatch, Graph, Grid, Params, Step, pod_bytes};
use super::weights::WTensor;
use crate::gguf::quant::GgmlType;
use crate::kernels::{Kernels, Variant};
use crate::{Error, Result};

#[path = "ops_gemv.rs"]
mod ops_gemv;
pub use ops_gemv::{Fuse, Seg};

/// Rows per GEMV workgroup (NR in quant_gemv.wgsl).
const NR: u32 = 4;

/// Graph under construction plus the kernel registry.
pub struct Emit<'a> {
    pub ks: &'a Kernels,
    pub g: Graph,
    /// The layer the next dispatches belong to.
    pub layer: Option<u32>,
    /// quantize_x output buffers by K (XQ8 GEMV inputs), shared by every GEMV of that K.
    xq: Vec<(u32, wgpu::Buffer)>,
    /// A decode attention combine that the next quantize_x of its output may fold in
    /// ([`Emit::fold_attn_combine`]): that output, the combine's node index, and the fused
    /// quantize_x dispatch without its output binding.
    pub(crate) attn_qx: Option<(wgpu::Buffer, usize, Dispatch)>,
}

pub(super) fn type_define(t: GgmlType) -> Result<&'static str> {
    Ok(match t {
        GgmlType::Q4_K => "Q4K",
        GgmlType::Q5_K => "Q5K",
        GgmlType::Q6_K => "Q6K",
        GgmlType::Q8_0 => "Q80",
        GgmlType::F32 => "WF32",
        GgmlType::F16 => "WF16",
        GgmlType::BF16 => "WBF16",
        other => {
            return Err(Error::Unsupported(format!(
                "no kernel for weight type {}",
                other.name()
            )));
        }
    })
}

fn rows_grid(rows: u32) -> [u32; 3] {
    let x = rows.clamp(1, 65535);
    [x, rows.div_ceil(x).max(1), 1]
}

impl Emit<'_> {
    pub fn new(ks: &Kernels) -> Emit<'_> {
        Emit {
            ks,
            g: Graph::default(),
            layer: None,
            xq: Vec::new(),
            attn_qx: None,
        }
    }

    fn label(&self, what: &str) -> String {
        match self.layer {
            Some(l) => format!("L{l} {what}"),
            None => what.to_string(),
        }
    }

    fn push(
        &mut self,
        what: &str,
        v: Variant,
        params: Params,
        binds: Vec<(u32, Bind)>,
        grid: Grid,
    ) -> Result<()> {
        let kernel = self.ks.get(&v)?;
        let label = self.label(what);
        self.g.push(Dispatch {
            label,
            layer: self.layer,
            kernel,
            params,
            binds,
            grid,
        });
        Ok(())
    }

    /// Prefill matmul `Y[t, :] (+)= X[t, :] · W[row0 .. row0 + n]^T` for the step's tokens.
    /// `y` rows are `n` apart. Runs on cooperative matrices where the device has them
    /// ([`Emit::matmul_ex`] in `plan::ops_mixer`).
    pub fn matmul(&mut self, what: &str, x: Bind, y: Bind, s: Seg, accum: bool) -> Result<()> {
        self.matmul_ex(what, x, y, s, accum, super::ops_mixer::MatmulExtra::None)
            .map(|_| ())
    }

    /// Embedding rows for `tok[0 .. T]` (T = 1 unless batched) into `y`.
    pub fn embed(
        &mut self,
        table: &WTensor,
        tok: &wgpu::Buffer,
        y: &wgpu::Buffer,
        batched: bool,
    ) -> Result<()> {
        let v = Variant::new("embed_gather", "main").define(type_define(table.ty)?);
        let k = table.cols() as u32;
        let binds = vec![
            (1, Bind::whole(tok)),
            (2, Bind::whole(y)),
            (3, Bind::whole(table.single()?)),
        ];
        let p = pod_bytes(&[k, 0, 0, 0]);
        let grid = if batched {
            Grid::Dynamic(Box::new(move |s: &Step| Some([k.div_ceil(256), s.n_tokens, 1])))
        } else {
            Grid::Fixed([k.div_ceil(256), 1, 1])
        };
        self.push("embed_gather", v, Params::Static(p), binds, grid)
    }

    /// RMSNorm of `rows` rows (times the step's tokens when batched). `z` makes it the gated
    /// variant (`· silu(z)`), with `z` rows `z_stride` apart.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm(
        &mut self,
        what: &str,
        x: Bind,
        w: &wgpu::Buffer,
        out: Bind,
        n: u32,
        rows: u32,
        z: Option<(Bind, u32)>,
        eps: f32,
        batched: bool,
    ) -> Result<()> {
        let mut v = Variant::new("rmsnorm", "main");
        let mut binds = vec![(1, x), (2, Bind::whole(w))];
        let z_stride = z.as_ref().map(|z| z.1).unwrap_or(0);
        match z {
            Some((zb, _)) => {
                v = v.define("GATED");
                binds.push((3, zb));
                binds.push((4, out));
            }
            None => binds.push((3, out)),
        }
        let bytes = move |r: u32| {
            let mut p = pod_bytes(&[n, r, n, n, z_stride, 0, 0, 0]);
            p[20..24].copy_from_slice(&eps.to_le_bytes());
            p
        };
        let (params, grid) = if batched {
            (
                Params::Dynamic(Box::new(move |s: &Step| bytes(rows * s.n_tokens))),
                Grid::Dynamic(Box::new(move |s: &Step| Some(rows_grid(rows * s.n_tokens)))),
            )
        } else {
            (Params::Static(bytes(rows)), Grid::Fixed(rows_grid(rows)))
        };
        self.push(&format!("rmsnorm {what}"), v, params, binds, grid)
    }

    /// `out[t, i] = silu(gu[t, i]) * gu[t, ffn + i]` over T rows (batched) or one.
    pub fn swiglu(
        &mut self,
        gu: Bind,
        out: &wgpu::Buffer,
        ffn: u32,
        tokens_fixed: Option<u32>,
    ) -> Result<()> {
        let v = Variant::new("swiglu", "main");
        let binds = vec![(1, gu), (2, Bind::whole(out))];
        let gx = (ffn / 4).div_ceil(256);
        let (params, grid) = match tokens_fixed {
            Some(t) => (
                Params::Static(pod_bytes(&[ffn, t, 0, 0])),
                Grid::Fixed([gx, t, 1]),
            ),
            None => (
                Params::Dynamic(Box::new(move |s: &Step| pod_bytes(&[ffn, s.n_tokens, 0, 0]))),
                Grid::Dynamic(Box::new(move |s: &Step| Some([gx, s.n_tokens, 1]))),
            ),
        };
        self.push("swiglu", v, params, binds, grid)
    }

    /// `res[i] += x[i]` for `i < n` (`n` times the step's tokens when batched).
    pub fn residual_add(&mut self, what: &str, x: Bind, res: Bind, n: u32) -> Result<()> {
        let v = Variant::new("residual_add", "main");
        let groups = (n / 4).div_ceil(256);
        self.push(
            &format!("residual_add {what}"),
            v,
            Params::Static(pod_bytes(&[n, 0, 0, 0])),
            vec![(1, x), (2, res)],
            Grid::Fixed(rows_grid(groups)),
        )
    }

    /// Low-level escape hatch for the attention, rope, conv, delta-net and sampler emitters
    /// (`plan::ops_mixer`).
    pub fn raw(
        &mut self,
        what: &str,
        v: Variant,
        params: Params,
        binds: Vec<(u32, Bind)>,
        grid: Grid,
    ) -> Result<()> {
        self.push(what, v, params, binds, grid)
    }
}
