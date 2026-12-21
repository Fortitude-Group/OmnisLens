//! matmul_coop (wave D) and matmul_coop8: the cooperative-matrix prefill matmuls against the CPU
//! reference over every weight type, and the TAIL fusion (Qwen3.5's beta and alpha riding on the
//! qkv matmul) on every matmul kernel. The coop cases skip on devices without `Caps::coopmat`
//! (16 x 16 tiles) or `Caps::coopmat8` (8 x 8 tiles, Apple).

mod common;
mod quantref;

use omnis_lens_core::device::Gpu;
use omnis_lens_core::kernels::{Kernels, Variant};
use omnis_lens_core::plan::buffers;
use quantref::harness::{self, Path};
use quantref::{QType, Rng, dequant_all, random_weights, rel_err, round_f16};

/// Which kernel and device defines a case runs with.
#[derive(Clone, Copy, Debug, PartialEq)]
enum K {
    /// matmul_coop (with BIG, 128 x 128 tiles): always f16 tiles, subgroups and cooperative matrices.
    Coop(bool),
    /// matmul_coop8 (with BIG): the same on 8 x 8 cooperative matrices.
    Coop8(bool),
    /// matmul_quant on the given path.
    Quant(Path),
}

impl K {
    fn f16_tiles(self, gpu: &Gpu) -> bool {
        match self {
            K::Coop(_) | K::Coop8(_) => true,
            K::Quant(p) => p == Path::Device && gpu.caps.f16,
        }
    }

    fn pipe(self, gpu: &Gpu, defines: &[&str]) -> harness::Pipe {
        match self {
            K::Coop(big) => {
                let mut d = defines.to_vec();
                d.extend(["F16", "SUBGROUPS", "COOPMAT"]);
                if big {
                    d.push("BIG");
                }
                harness::pipe(gpu, "matmul_coop", &d, Path::Fallback, &[])
            }
            K::Coop8(big) => {
                let mut d = defines.to_vec();
                d.extend(["F16", "SUBGROUPS", "COOPMAT8"]);
                if big {
                    d.push("BIG");
                }
                harness::pipe(gpu, "matmul_coop8", &d, Path::Fallback, &[])
            }
            K::Quant(p) => harness::pipe(gpu, "matmul_quant", defines, p, &[]),
        }
    }
}

/// The kernels worth running on this device.
fn kernels(gpu: &Gpu) -> Vec<K> {
    let mut v: Vec<K> = Path::all(gpu).into_iter().map(K::Quant).collect();
    v.extend(coops(gpu));
    v
}

/// The cooperative-matrix kernels this device has, at both tile sizes.
fn coops(gpu: &Gpu) -> Vec<K> {
    let mut v = Vec::new();
    if gpu.caps.coopmat {
        v.extend([K::Coop(false), K::Coop(true)]);
    }
    if gpu.caps.coopmat8 {
        v.extend([K::Coop8(false), K::Coop8(true)]);
    }
    v
}

/// Tail rows: (beta rows, first beta row in its buffer, alpha rows, first alpha row).
type Tail = (usize, usize, usize, usize);

struct Case {
    t: QType,
    m: usize,
    n: usize,
    k: usize,
    skip: usize,
    accum: bool,
    bias: bool,
    tail: Option<Tail>,
}

impl Case {
    fn new(t: QType, m: usize, n: usize, k: usize) -> Self {
        Case {
            t,
            m,
            n,
            k,
            skip: 0,
            accum: false,
            bias: false,
            tail: None,
        }
    }
}

/// Runs `c` on `kern` and returns the relative error against the f64 CPU reference.
fn check(gpu: &Gpu, kern: K, c: &Case, tol: f32) {
    let (t, m, k) = (c.t, c.m, c.k);
    let w = random_weights(t, c.skip + c.n, k, (m * 7 + c.n * 3 + k) as u64);
    let mut wd = dequant_all(t, &w[c.skip * t.row_bytes(k)..], k);
    // Tail tensors: Q8_0, rows taken from `row0` on in their own buffers.
    let (wb, wa) = match c.tail {
        Some((bn, b0, an, a0)) => {
            let wb = random_weights(QType::Q80, b0 + bn, k, 11 + k as u64);
            let wa = random_weights(QType::Q80, a0 + an, k, 13 + k as u64);
            let rb = QType::Q80.row_bytes(k);
            wd.extend(dequant_all(QType::Q80, &wb[b0 * rb..], k));
            wd.extend(dequant_all(QType::Q80, &wa[a0 * rb..], k));
            (wb, wa)
        }
        None => (vec![0u8; 4], vec![0u8; 4]),
    };
    let n = wd.len();
    let mut rng = Rng::new((m + n + k) as u64);
    let x: Vec<f32> = (0..m * k).map(|_| rng.unit()).collect();
    let y0: Vec<f32> = (0..m * n)
        .map(|_| if c.accum { rng.unit() } else { 0.0 })
        .collect();
    let b: Vec<f32> = (0..n).map(|_| if c.bias { rng.unit() } else { 0.0 }).collect();
    let r = |v: f32| if kern.f16_tiles(gpu) { round_f16(v) } else { v };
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
    if c.accum {
        defines.push("ACCUM");
    }
    if c.bias {
        defines.push("BIAS");
    }
    if c.tail.is_some() {
        defines.push("TAIL");
    }
    let pipe = kern.pipe(gpu, &defines);
    let dev = &gpu.device;
    let p = buffers::Params::new(dev, "p", 32);
    let (n_main, tb, tb0, ta0) = match c.tail {
        Some((bn, b0, _, a0)) => (c.n, bn, b0, a0),
        None => (n, 0, 0, 0),
    };
    let words = [m, n, k, c.skip, n_main, tb, tb0, ta0].map(|v| v as u32);
    p.write(&gpu.queue, &words);
    let xb = buffers::upload_f32(dev, "x", &x);
    let yb = buffers::upload_f32(dev, "y", &y0);
    let wbuf = buffers::storage_init(dev, "w", &w);
    let bb = buffers::upload_f32(dev, "b", &b);
    let tbb = buffers::storage_init(dev, "tb", &wb);
    let tab = buffers::storage_init(dev, "ta", &wa);
    let mut binds = vec![(0, &p.buffer), (1, &xb), (2, &yb), (3, &wbuf)];
    if c.bias {
        binds.push((4, &bb));
    }
    if c.tail.is_some() {
        binds.push((5, &tbb));
        binds.push((6, &tab));
    }
    let tile = if matches!(kern, K::Coop(true) | K::Coop8(true)) {
        128
    } else {
        64
    };
    let grid = [(n as u32).div_ceil(tile), (m as u32).div_ceil(tile), 1];
    harness::run(gpu, &pipe, &binds, grid);
    let got = harness::read(gpu, &yb);
    let e = rel_err(&got, &want);
    assert!(
        e <= tol,
        "{kern:?} {t:?} M={m} N={n} K={k} tail {:?}: error {e}",
        c.tail
    );
    for i in 0..m {
        let (g, wn) = (&got[i * n..(i + 1) * n], &want[i * n..(i + 1) * n]);
        assert_eq!(
            quantref::argmax(g),
            quantref::argmax(wn),
            "{kern:?} {t:?} row {i}: argmax differs"
        );
    }
}

/// Coop accumulates each 16-wide (8-wide on coop8) k-step inside the matrix unit and has no second summation
/// level, so it gets 1e-3 (matmul_quant's two-level sum holds 1e-4). Inputs are rounded to f16
/// in the reference exactly as the kernel rounds them, so this measures accumulation only.
const COOP_TOL: f32 = 1e-3;

fn coop_sweep(t: QType) {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let kerns = coops(&gpu);
    if kerns.is_empty() {
        eprintln!("SKIP: {} has no cooperative matrices", gpu.report.name);
        return;
    }
    let u = quantref::gemv::unit(t);
    let cases = [
        Case::new(t, 2, 1, u),
        Case::new(t, 64, 64, 2 * u.max(16)),
        Case::new(t, 65, 130, 3 * u.max(6)),
        Case {
            skip: 3,
            accum: true,
            ..Case::new(t, 17, 70, 10 * u.max(16))
        },
        Case {
            skip: 1,
            bias: true,
            ..Case::new(t, 33, 72, 2 * u.max(16))
        },
        Case {
            accum: true,
            bias: true,
            ..Case::new(t, 5, 20, u.max(16))
        },
        Case::new(t, 9, 96, 12288),
        Case::new(t, 130, 200, 4096),
    ];
    for c in &cases {
        for &kern in &kerns {
            check(&gpu, kern, c, COOP_TOL);
        }
    }
}

#[test]
fn coop_q4k() {
    coop_sweep(QType::Q4K);
}

#[test]
fn coop_q5k() {
    coop_sweep(QType::Q5K);
}

#[test]
fn coop_q6k() {
    coop_sweep(QType::Q6K);
}

#[test]
fn coop_q8_0() {
    coop_sweep(QType::Q80);
}

#[test]
fn coop_float_rows() {
    coop_sweep(QType::F32);
    coop_sweep(QType::F16);
    coop_sweep(QType::BF16);
}

/// The TAIL fusion on every kernel the device has: the 4B's shape (Q4_K qkv, 32 + 32 Q8_0
/// rows), the 0.8B's (all Q8_0, 16 + 16), rows taken from inside the tail buffers, and a ragged
/// token count.
#[test]
fn tail_beta_alpha() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    for kern in kernels(&gpu) {
        let tol = if matches!(kern, K::Coop(_) | K::Coop8(_)) {
            COOP_TOL
        } else {
            1e-4
        };
        for (t, n, tail, m, k) in [
            (QType::Q4K, 128, (32, 0, 32, 0), 64, 512),
            (QType::Q80, 64, (16, 0, 16, 0), 37, 256),
            (QType::Q80, 192, (16, 16, 16, 0), 70, 1024),
            (QType::Q6K, 64, (5, 2, 7, 3), 3, 256),
        ] {
            let c = Case {
                tail: Some(tail),
                ..Case::new(t, m, n, k)
            };
            check(&gpu, kern, &c, tol);
        }
    }
}

/// Times the 4B's ffn_up (Q4_K 9216 x 2560), ffn_down (Q6_K 2560 x 9216) and k (Q4_K 1024 x
/// 2560) shapes and the 0.8B's ffn_up and ffn_down (Q8_0 3584 x 1024 and 1024 x 3584) over 512
/// tokens on both tile sizes of the device's coop kernel, fastest of 10, and prints TFLOP/s.
/// `cargo test --release -p omnis-lens-core --test kernel_matmul_coop -- --ignored --nocapture`
#[test]
#[ignore = "timing; run in release with --ignored --nocapture"]
fn coop_timing() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let name = match (gpu.caps.coopmat, gpu.caps.coopmat8) {
        (true, _) => "matmul_coop",
        (false, true) => "matmul_coop8",
        _ => return,
    };
    let ks = Kernels::new(&gpu);
    let m = 512usize;
    for (t, n, k) in [
        (QType::Q4K, 9216usize, 2560usize),
        (QType::Q6K, 2560, 9216),
        (QType::Q4K, 1024, 2560),
        (QType::Q80, 3584, 1024),
        (QType::Q80, 1024, 3584),
    ] {
        let w = random_weights(t, n, k, 1);
        let x: Vec<f32> = (0..m * k).map(|i| ((i % 97) as f32 - 48.0) / 97.0).collect();
        let dev = &gpu.device;
        let p = buffers::Params::new(dev, "p", 16);
        p.write(&gpu.queue, &[m as u32, n as u32, k as u32, 0]);
        let xb = buffers::upload_f32(dev, "x", &x);
        let yb = buffers::storage(dev, "y", (m * n * 4) as u64);
        let wb = buffers::storage_init(dev, "w", &w);
        let binds = [(0, &p.buffer), (1, &xb), (2, &yb), (3, &wb)];
        for big in [false, true] {
            // Through the registry, so OIL_UNCHECKED_SHADERS=1 times the unchecked build.
            let mut v = Variant::new(name, "main").define(t.define());
            if big {
                v = v.define("BIG");
            }
            let kern = ks.get(&v).unwrap();
            let pipe = harness::Pipe {
                pipeline: kern.pipeline.clone(),
                layout: kern.layout.clone(),
            };
            let tile = if big { 128 } else { 64 };
            let grid = [(n as u32).div_ceil(tile), (m as u32).div_ceil(tile), 1];
            let mut best = f64::MAX;
            for _ in 0..11 {
                let t0 = std::time::Instant::now();
                harness::run(&gpu, &pipe, &binds, grid);
                buffers::wait_bounded(dev).unwrap();
                best = best.min(t0.elapsed().as_secs_f64());
            }
            let flop = 2.0 * (m * n * k) as f64;
            eprintln!(
                "PROVISIONAL {name}{} {t:?} {m}x{n}x{k} on {}: {:.2} ms, {:.1} TFLOP/s",
                if big { " BIG" } else { "" },
                gpu.report.name,
                best * 1e3,
                flop / best / 1e12
            );
        }
    }
}
