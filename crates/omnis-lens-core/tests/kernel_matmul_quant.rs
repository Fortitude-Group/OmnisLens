//! matmul_quant (T029): prefill matrix multiply over every weight type against the CPU
//! reference, on the f16-tile path (where the device has shader-f16) and the f32 fallback.

mod common;
mod quantref;

use omnis_lens_core::plan::buffers;
use quantref::harness::{self, Path};
use quantref::{QType, Rng, dequant_all, random_weights, rel_err, round_f16};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    m: u32,
    n: u32,
    k: u32,
    w_row: u32,
}

/// Y (+)= X W^T (+ b) for an M x K activation block and N weight rows starting `skip` rows into
/// the binding.
#[allow(clippy::too_many_arguments)]
fn check(
    gpu: &omnis_lens_core::device::Gpu,
    t: QType,
    m: usize,
    n: usize,
    k: usize,
    skip: usize,
    accum: bool,
    bias: bool,
    path: Path,
) {
    let w = random_weights(t, skip + n, k, (m * 7 + n * 3 + k) as u64);
    let mut rng = Rng::new((m + n + k) as u64);
    let x: Vec<f32> = (0..m * k).map(|_| rng.unit()).collect();
    let y0: Vec<f32> = (0..m * n).map(|_| if accum { rng.unit() } else { 0.0 }).collect();
    let b: Vec<f32> = (0..n).map(|_| if bias { rng.unit() } else { 0.0 }).collect();
    let f16_tiles = path == Path::Device && gpu.caps.f16;
    let r = |v: f32| if f16_tiles { round_f16(v) } else { v };
    let wd = dequant_all(t, &w[skip * t.row_bytes(k)..], k);
    let mut want = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let s: f64 = (0..k)
                .map(|kk| r(x[i * k + kk]) as f64 * r(wd[j][kk]) as f64)
                .sum();
            want[i * n + j] = s as f32 + b[j] + y0[i * n + j];
        }
    }
    let mut defines = vec![t.define()];
    if accum {
        defines.push("ACCUM");
    }
    if bias {
        defines.push("BIAS");
    }
    let pipe = harness::pipe(gpu, "matmul_quant", &defines, path, &[]);
    let dev = &gpu.device;
    let p = buffers::Params::new(dev, "p", 16);
    p.write(
        &gpu.queue,
        &Params {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            w_row: skip as u32,
        },
    );
    let xb = buffers::upload_f32(dev, "x", &x);
    let yb = buffers::upload_f32(dev, "y", &y0);
    let wb = buffers::storage_init(dev, "w", &w);
    let grid = [(n as u32).div_ceil(64), (m as u32).div_ceil(64), 1];
    let bb = buffers::upload_f32(dev, "b", &b);
    let mut binds = vec![(0, &p.buffer), (1, &xb), (2, &yb), (3, &wb)];
    if bias {
        binds.push((4, &bb));
    }
    harness::run(gpu, &pipe, &binds, grid);
    let got = harness::read(gpu, &yb);
    let e = rel_err(&got, &want);
    assert!(e <= 1e-4, "{t:?} M={m} N={n} K={k} {path:?}: error {e}");
    for i in 0..m {
        let (g, wn) = (&got[i * n..(i + 1) * n], &want[i * n..(i + 1) * n]);
        assert_eq!(
            quantref::argmax(g),
            quantref::argmax(wn),
            "{t:?} row {i}: argmax differs"
        );
    }
}

fn sweep(t: QType) {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let u = quantref::gemv::unit(t);
    for path in Path::all(&gpu) {
        // M = 2 and N = 1; a single tile; ragged M, N and K (K not a multiple of the 16-wide tile
        // for float rows); several tiles each way.
        check(&gpu, t, 2, 1, u, 0, false, false, path);
        check(&gpu, t, 64, 64, 2 * u.max(16), 0, false, false, path);
        check(&gpu, t, 65, 130, 3 * u.max(6), 0, false, false, path);
        check(&gpu, t, 17, 70, 10 * u.max(16), 3, true, false, path);
        // Qwen2's fused q/k/v bias, alone and with the residual.
        check(&gpu, t, 33, 72, 2 * u.max(16), 1, false, true, path);
        check(&gpu, t, 5, 20, u.max(16), 0, true, true, path);
        // The 9B model's widest K (ffn 12288) and its hidden size, on a slice of tokens and rows.
        check(&gpu, t, 9, 96, 12288, 0, false, false, path);
        check(&gpu, t, 20, 200, 4096, 0, false, false, path);
    }
}

#[test]
fn matmul_q4k() {
    sweep(QType::Q4K);
}

#[test]
fn matmul_q5k() {
    sweep(QType::Q5K);
}

#[test]
fn matmul_q6k() {
    sweep(QType::Q6K);
}

#[test]
fn matmul_q8_0() {
    sweep(QType::Q80);
}

#[test]
fn matmul_float_rows() {
    sweep(QType::F32);
    sweep(QType::F16);
    sweep(QType::BF16);
}

/// Times the 4B's ffn_up shape (512 tokens, 9216 Q4_K rows, K 2560), fastest of 10, and prints
/// TFLOP/s.
/// `cargo test --release -p omnis-lens-core --test kernel_matmul_quant -- --ignored --nocapture`
#[test]
#[ignore = "timing; run in release with --ignored --nocapture"]
fn matmul_timing() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let (m, n, k) = (512usize, 9216usize, 2560usize);
    let t = QType::Q4K;
    let w = random_weights(t, n, k, 1);
    let x: Vec<f32> = (0..m * k).map(|i| ((i % 97) as f32 - 48.0) / 97.0).collect();
    let pipe = harness::pipe(&gpu, "matmul_quant", &[t.define()], Path::Device, &[]);
    let dev = &gpu.device;
    let p = buffers::Params::new(dev, "p", 16);
    p.write(
        &gpu.queue,
        &Params {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            w_row: 0,
        },
    );
    let xb = buffers::upload_f32(dev, "x", &x);
    let yb = buffers::storage(dev, "y", (m * n * 4) as u64);
    let wb = buffers::storage_init(dev, "w", &w);
    let grid = [(n as u32).div_ceil(64), (m as u32).div_ceil(64), 1];
    let binds = [(0, &p.buffer), (1, &xb), (2, &yb), (3, &wb)];
    let mut best = f64::MAX;
    for _ in 0..11 {
        let t0 = std::time::Instant::now();
        harness::run(&gpu, &pipe, &binds, grid);
        buffers::wait_bounded(dev).unwrap();
        best = best.min(t0.elapsed().as_secs_f64());
    }
    let flop = 2.0 * (m * n * k) as f64;
    eprintln!(
        "PROVISIONAL matmul_quant Q4_K {m}x{n}x{k} on {}: {:.2} ms, {:.1} TFLOP/s",
        gpu.report.name,
        best * 1e3,
        flop / best / 1e12
    );
}
