//! Norm and element-wise kernels (T030, T035): rmsnorm (plain, strided per-head, fused residual,
//! gated), swiglu and residual_add, each against a CPU reference.

mod common;

use bytemuck::{Pod, Zeroable};
use omnis_lens_core::device::Gpu;
use omnis_lens_core::kernels::{Kernels, Variant};
use omnis_lens_core::plan::buffers;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NormParams {
    n: u32,
    rows: u32,
    in_stride: u32,
    out_stride: u32,
    z_stride: u32,
    eps: f32,
    _p: [u32; 2],
}

const EPS: f32 = 1e-6;

fn norm_ref(x: &[f32], w: &[f32]) -> Vec<f32> {
    let ms = x.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + EPS as f64).sqrt();
    x.iter()
        .zip(w)
        .map(|(v, w)| (*v as f64 * inv * *w as f64) as f32)
        .collect()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn run(gpu: &Gpu, define: Option<&str>, p: NormParams, bufs: &[&wgpu::Buffer]) {
    let ks = Kernels::new(gpu);
    let mut v = Variant::new("rmsnorm", "main");
    if let Some(d) = define {
        v = v.define(d);
    }
    let k = ks.get(&v).unwrap();
    let params = buffers::Params::new(&gpu.device, "p", 32);
    params.write(&gpu.queue, &p);
    let mut all = vec![&params.buffer];
    all.extend_from_slice(bufs);
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    buffers::dispatch_once(&gpu.device, &mut enc, &k, &all, [p.rows, 1, 1]);
    gpu.queue.submit([enc.finish()]);
}

#[test]
fn rmsnorm_plain_rows() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let (n, rows) = (1024usize, 3usize);
    let x = common::rand_f32(n * rows, 1, 4.0);
    let w = common::rand_f32(n, 2, 1.5);
    let xb = buffers::upload_f32(&gpu.device, "x", &x);
    let wb = buffers::upload_f32(&gpu.device, "w", &w);
    let out = buffers::storage(&gpu.device, "o", (n * rows * 4) as u64);
    let p = NormParams {
        n: n as u32,
        rows: rows as u32,
        in_stride: n as u32,
        out_stride: n as u32,
        z_stride: 0,
        eps: EPS,
        _p: [0; 2],
    };
    run(&gpu, None, p, &[&xb, &wb, &out]);
    let got = buffers::read_f32_blocking(&gpu.device, &gpu.queue, &out);
    let want: Vec<f32> = x.chunks(n).flat_map(|r| norm_ref(r, &w)).collect();
    assert!(common::max_rel_diff(&got, &want, 1e-2) < 1e-4);
}

/// Qwen3.5 q-norm: 8 heads of 256 read from [q | gate] pairs (stride 512), written packed.
#[test]
fn rmsnorm_per_head_with_stride() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let (hd, heads) = (256usize, 8usize);
    let x = common::rand_f32(2 * hd * heads, 3, 2.0);
    let w = common::rand_f32(hd, 4, 1.5);
    let xb = buffers::upload_f32(&gpu.device, "x", &x);
    let wb = buffers::upload_f32(&gpu.device, "w", &w);
    let out = buffers::storage(&gpu.device, "o", (hd * heads * 4) as u64);
    let p = NormParams {
        n: hd as u32,
        rows: heads as u32,
        in_stride: 2 * hd as u32,
        out_stride: hd as u32,
        z_stride: 0,
        eps: EPS,
        _p: [0; 2],
    };
    run(&gpu, None, p, &[&xb, &wb, &out]);
    let got = buffers::read_f32_blocking(&gpu.device, &gpu.queue, &out);
    let want: Vec<f32> = (0..heads)
        .flat_map(|h| norm_ref(&x[2 * h * hd..2 * h * hd + hd], &w))
        .collect();
    assert!(common::max_rel_diff(&got, &want, 1e-2) < 1e-4);
}

#[test]
fn rmsnorm_fused_residual_add() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let (n, rows) = (2048usize, 2usize);
    let res = common::rand_f32(n * rows, 5, 3.0);
    let delta = common::rand_f32(n * rows, 6, 1.0);
    let w = common::rand_f32(n, 7, 1.5);
    let db = buffers::upload_f32(&gpu.device, "d", &delta);
    let wb = buffers::upload_f32(&gpu.device, "w", &w);
    let rb = buffers::upload_f32(&gpu.device, "r", &res);
    let out = buffers::storage(&gpu.device, "o", (n * rows * 4) as u64);
    let p = NormParams {
        n: n as u32,
        rows: rows as u32,
        in_stride: n as u32,
        out_stride: n as u32,
        z_stride: 0,
        eps: EPS,
        _p: [0; 2],
    };
    run(&gpu, Some("RESIDUAL"), p, &[&db, &wb, &rb, &out]);
    let sum: Vec<f32> = res.iter().zip(&delta).map(|(a, b)| a + b).collect();
    let got_res = buffers::read_f32_blocking(&gpu.device, &gpu.queue, &rb);
    assert_eq!(got_res, sum, "residual must be exactly res + delta");
    let got = buffers::read_f32_blocking(&gpu.device, &gpu.queue, &out);
    let want: Vec<f32> = sum.chunks(n).flat_map(|r| norm_ref(r, &w)).collect();
    assert!(common::max_rel_diff(&got, &want, 1e-2) < 1e-4);
}

/// The Gated DeltaNet output norm: 16 value heads of 128, times silu(z).
#[test]
fn rmsnorm_gated_per_head() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let (hd, heads) = (128usize, 16usize);
    let x = common::rand_f32(hd * heads, 8, 2.0);
    let z = common::rand_f32(hd * heads, 9, 4.0);
    let w = common::rand_f32(hd, 10, 1.5);
    let xb = buffers::upload_f32(&gpu.device, "x", &x);
    let wb = buffers::upload_f32(&gpu.device, "w", &w);
    let zb = buffers::upload_f32(&gpu.device, "z", &z);
    let out = buffers::storage(&gpu.device, "o", (hd * heads * 4) as u64);
    let p = NormParams {
        n: hd as u32,
        rows: heads as u32,
        in_stride: hd as u32,
        out_stride: hd as u32,
        z_stride: hd as u32,
        eps: EPS,
        _p: [0; 2],
    };
    run(&gpu, Some("GATED"), p, &[&xb, &wb, &zb, &out]);
    let got = buffers::read_f32_blocking(&gpu.device, &gpu.queue, &out);
    let want: Vec<f32> = (0..heads)
        .flat_map(|h| {
            let r = norm_ref(&x[h * hd..(h + 1) * hd], &w);
            r.into_iter()
                .zip(&z[h * hd..(h + 1) * hd])
                .map(|(a, z)| a * silu(*z))
                .collect::<Vec<_>>()
        })
        .collect();
    assert!(common::max_abs_diff(&got, &want) < 1e-4);
}

#[test]
fn swiglu_over_concatenated_gate_up() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let (f, t) = (3584usize, 3usize);
    let gu = common::rand_f32(2 * f * t, 11, 6.0);
    let ks = Kernels::new(&gpu);
    let k = ks.get(&Variant::new("swiglu", "main")).unwrap();
    let params = buffers::Params::new(&gpu.device, "p", 16);
    params.write(&gpu.queue, &[f as u32, t as u32, 0, 0]);
    let gb = buffers::upload_f32(&gpu.device, "gu", &gu);
    let out = buffers::storage(&gpu.device, "o", (f * t * 4) as u64);
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    buffers::dispatch_once(
        &gpu.device,
        &mut enc,
        &k,
        &[&params.buffer, &gb, &out],
        [(f as u32 / 4).div_ceil(256), t as u32, 1],
    );
    gpu.queue.submit([enc.finish()]);
    let got = buffers::read_f32_blocking(&gpu.device, &gpu.queue, &out);
    let want: Vec<f32> = (0..t)
        .flat_map(|r| {
            let row = &gu[r * 2 * f..(r + 1) * 2 * f];
            (0..f).map(move |i| silu(row[i]) * row[f + i])
        })
        .collect();
    assert!(common::max_rel_diff(&got, &want, 1e-3) < 1e-5);
}

#[test]
fn residual_add_in_place() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let n = 4096usize;
    let x = common::rand_f32(n, 12, 2.0);
    let r = common::rand_f32(n, 13, 2.0);
    let ks = Kernels::new(&gpu);
    let k = ks.get(&Variant::new("residual_add", "main")).unwrap();
    let params = buffers::Params::new(&gpu.device, "p", 16);
    params.write(&gpu.queue, &[n as u32, 0, 0, 0]);
    let xb = buffers::upload_f32(&gpu.device, "x", &x);
    let rb = buffers::upload_f32(&gpu.device, "r", &r);
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    buffers::dispatch_once(
        &gpu.device,
        &mut enc,
        &k,
        &[&params.buffer, &xb, &rb],
        [(n as u32 / 4).div_ceil(256), 1, 1],
    );
    gpu.queue.submit([enc.finish()]);
    let got = buffers::read_f32_blocking(&gpu.device, &gpu.queue, &rb);
    let want: Vec<f32> = x.iter().zip(&r).map(|(a, b)| a + b).collect();
    assert_eq!(got, want);
}

/// Every variant of this lane's kernels parses and validates in naga, with readable errors.
#[test]
fn lane_kernel_variants_validate() {
    use std::collections::BTreeSet;
    use wgpu::naga;
    let cases: &[(&str, &[&str])] = &[
        ("rmsnorm", &["RESIDUAL", "GATED"]),
        ("rope", &["QK_NORM"]),
        ("attention_decode", &["TRACE"]),
        ("attention_prefill", &[]),
        ("swiglu", &[]),
        ("residual_add", &[]),
        ("sampler", &[]),
    ];
    for (name, extra) in cases {
        let mut sets: Vec<BTreeSet<String>> = vec![BTreeSet::new()];
        for d in extra.iter() {
            sets.push([d.to_string()].into());
        }
        for base in [None, Some("SUBGROUPS")] {
            for set in &sets {
                let mut defs = set.clone();
                if let Some(b) = base {
                    defs.insert(b.into());
                }
                let src = omnis_lens_core::kernels::preprocess(name, &defs).unwrap();
                let module = naga::front::wgsl::parse_str(&src)
                    .unwrap_or_else(|e| panic!("{name} {defs:?}:\n{}", e.emit_to_string(&src)));
                naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::all(),
                )
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name} {defs:?}:\n{}", e.emit_to_string(&src)));
            }
        }
    }
}
