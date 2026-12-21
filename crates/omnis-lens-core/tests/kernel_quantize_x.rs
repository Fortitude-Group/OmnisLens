//! quantize_x and the XQ8 (int8 x) paths of gemv_q4k and gemv_q6k.
//!
//! quantize_x is checked against a CPU quantiser (each int8 within one step, the scales and
//! sums to f32 rounding). The XQ8 GEMVs are checked against the CPU product of the dequantised
//! weights with the x that quantize_x actually wrote (read back), so the GEMV itself is held to
//! the same 1e-4 as the f32 path; a looser check against the unquantised x bounds what int8
//! x costs end to end.

mod common;
mod quantref;

use omnis_lens_core::device::Gpu;
use omnis_lens_core::plan::buffers;
use quantref::harness::{self, GemvParams, Path};
use quantref::{QType, Rng, dequant_all, gemv_ref, random_weights, rel_err};

/// What quantize_x wrote, decoded: the x it stands for, per-block d, and the raw sums of squares.
struct Qx {
    x: Vec<f32>,
    d: Vec<f32>,
    ss: Vec<f32>,
    q: Vec<i8>,
}

fn qx_params(gpu: &Gpu, k: u32, eps: f32, aux: u32) -> wgpu::Buffer {
    let b = buffers::Params::new(&gpu.device, "qx params", 16);
    b.write(&gpu.queue, &[k, eps.to_bits(), aux, 0]);
    b.buffer
}

/// Whether the device path runs quantize_x's QX_VEC form (subgroups), as the engine does.
fn vec_form(gpu: &Gpu, path: Path) -> bool {
    matches!(path, Path::Device) && gpu.device.features().contains(wgpu::Features::SUBGROUP)
}

/// Runs quantize_x on `x` with the given mode, in the form the engine would use on this path.
fn quantize(
    gpu: &Gpu,
    path: Path,
    x: &[f32],
    nw: Option<&[f32]>,
    gnorm: Option<(&[f32], &[f32], u32)>,
) -> (wgpu::Buffer, Qx) {
    quantize_as(gpu, path, vec_form(gpu, path), x, nw, gnorm)
}

/// Runs quantize_x on `x` with the given mode (QX_VEC when `vec`); returns the raw output
/// buffer and its decoding.
fn quantize_as(
    gpu: &Gpu,
    path: Path,
    vec: bool,
    x: &[f32],
    nw: Option<&[f32]>,
    gnorm: Option<(&[f32], &[f32], u32)>,
) -> (wgpu::Buffer, Qx) {
    let k = x.len();
    let dev = &gpu.device;
    let mut defines = vec![];
    if vec {
        defines.push("QX_VEC");
    }
    let (eps, aux) = (1e-6f32, gnorm.map(|g| g.2).unwrap_or(0));
    let xb = buffers::upload_f32(dev, "x", x);
    let out = buffers::storage(dev, "xq", ((k / 16 + k / 32) * 16) as u64);
    let pb = qx_params(gpu, k as u32, eps, aux);
    let mut extra = vec![];
    if let Some(w) = nw {
        defines.push("FUSED_NORM");
        extra.push((7, buffers::upload_f32(dev, "nw", w)));
    }
    if let Some((w, z, _)) = gnorm {
        defines.push("GNORM_IN");
        extra.push((7, buffers::upload_f32(dev, "nw", w)));
        extra.push((8, buffers::upload_f32(dev, "z", z)));
    }
    let pipe = harness::pipe(gpu, "quantize_x", &defines, path, &[]);
    let mut entries: Vec<(u32, &wgpu::Buffer)> = vec![(0, &pb), (1, &xb), (2, &out)];
    for (b, buf) in &extra {
        entries.push((*b, buf));
    }
    let groups = if vec {
        (k as u32).div_ceil(1024)
    } else {
        (k as u32 / 32).div_ceil(64)
    };
    harness::run(gpu, &pipe, &entries, [groups, 1, 1]);
    let raw = buffers::read_u32_blocking(dev, &gpu.queue, &out);
    let q: Vec<i8> = raw[..k / 4]
        .iter()
        .flat_map(|w| w.to_le_bytes().map(|b| b as i8))
        .collect();
    let nb = k / 32;
    let s: Vec<f32> = raw[k / 4..].iter().map(|w| f32::from_bits(*w)).collect();
    let d: Vec<f32> = (0..nb).map(|b| s[b * 4]).collect();
    let ss: Vec<f32> = (0..nb).map(|b| s[b * 4 + 3]).collect();
    for b in 0..nb {
        let (lo, hi): (i32, i32) = (
            q[b * 32..b * 32 + 16].iter().map(|&v| v as i32).sum(),
            q[b * 32 + 16..b * 32 + 32].iter().map(|&v| v as i32).sum(),
        );
        assert!((s[b * 4 + 1] - d[b] * lo as f32).abs() <= 1e-5 * d[b].max(1e-30) * 512.0);
        assert!((s[b * 4 + 2] - d[b] * hi as f32).abs() <= 1e-5 * d[b].max(1e-30) * 512.0);
    }
    let xq: Vec<f32> = (0..k).map(|i| d[i / 32] * q[i] as f32).collect();
    (out, Qx { x: xq, d, ss, q })
}

/// The values quantize_x quantises in each mode (before the int8 step), on the CPU.
fn cpu_input(x: &[f32], nw: Option<&[f32]>, gnorm: Option<(&[f32], &[f32], u32)>) -> Vec<f32> {
    if let Some(w) = nw {
        return x.iter().zip(w).map(|(a, b)| a * b).collect();
    }
    if let Some((w, z, dv)) = gnorm {
        let dv = dv as usize;
        let mut u = vec![0f32; x.len()];
        for (h, (xs, us)) in x.chunks(dv).zip(u.chunks_mut(dv)).enumerate() {
            let rs = 1.0 / (xs.iter().map(|v| v * v).sum::<f32>() / dv as f32 + 1e-6).sqrt();
            for i in 0..dv {
                let zz = z[h * dv + i];
                us[i] = xs[i] * rs * w[i] * (zz / (1.0 + (-zz).exp()));
            }
        }
        return u;
    }
    x.to_vec()
}

fn check_quantize(gpu: &Gpu, path: Path, vec: bool, k: usize, mode: u32, seed: u64) {
    let mut rng = Rng::new(seed);
    let x: Vec<f32> = (0..k).map(|_| rng.unit() * 3.0).collect();
    let w: Vec<f32> = (0..k).map(|_| 1.0 + 0.5 * rng.unit()).collect();
    let z: Vec<f32> = (0..k).map(|_| rng.unit() * 4.0).collect();
    let (nw, gn) = match mode {
        1 => (Some(&w[..]), None),
        2 => (None, Some((&w[..128], &z[..], 128u32))),
        _ => (None, None),
    };
    let (_, got) = quantize_as(gpu, path, vec, &x, nw, gn);
    let u = cpu_input(&x, nw, gn);
    for b in 0..k / 32 {
        let blk = &u[b * 32..b * 32 + 32];
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        assert!(
            (got.d[b] - d).abs() <= d * 1e-4,
            "{path:?} vec {vec} mode {mode} block {b}: d {} vs {d}",
            got.d[b]
        );
        let ss: f32 = x[b * 32..b * 32 + 32].iter().map(|v| v * v).sum();
        assert!((got.ss[b] - ss).abs() <= ss * 1e-5 + 1e-6, "block {b}: sum x^2");
        for (i, v) in blk.iter().enumerate() {
            let want = if d > 0.0 { (v / d).round() } else { 0.0 };
            let g = got.q[b * 32 + i] as f32;
            assert!(
                (g - want).abs() <= 1.0,
                "{path:?} vec {vec} mode {mode} x[{}]: q {g} vs {want}",
                b * 32 + i
            );
        }
    }
}

#[test]
fn quantize_x_matches_cpu_in_every_mode() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    for path in Path::all(&gpu) {
        for (k, mode) in [
            (256, 0),
            (2560, 0),
            (2560, 1),
            (9216, 1),
            (4096, 2),
            (2048 * 3 + 128, 2),
        ] {
            for vec in [false, true] {
                if vec && !vec_form(&gpu, path) {
                    continue;
                }
                check_quantize(&gpu, path, vec, k, mode, k as u64 + mode as u64);
            }
        }
    }
    // An all-zero block gets d = 0 and zero values, not NaN.
    for vec in [false, vec_form(&gpu, Path::Device)] {
        let (_, got) = quantize_as(&gpu, Path::Device, vec, &[0.0; 256], None, None);
        assert!(got.d.iter().all(|&d| d == 0.0) && got.q.iter().all(|&q| q == 0));
    }
}

/// An XQ8 GEMV case: weights of type `t` in segments, optionally with a Q8_0 tail (gemv_q4k).
struct Case {
    k: usize,
    segs: Vec<usize>,
    multi: bool,
    fused_norm: bool,
    tail: bool,
    wg: Option<u32>,
    extra: Vec<&'static str>,
}

fn check_gemv(gpu: &Gpu, path: Path, kernel: &str, t: QType, c: &Case, seed: u64) {
    let k = c.k;
    let mut rng = Rng::new(seed);
    let x: Vec<f32> = (0..k).map(|_| rng.unit()).collect();
    let nw: Vec<f32> = (0..k).map(|_| 1.0 + 0.5 * rng.unit()).collect();
    let (xq, qx) = quantize(gpu, path, &x, c.fused_norm.then_some(&nw[..]), None);
    let rs = if c.fused_norm {
        1.0 / (x.iter().map(|v| v * v).sum::<f32>() / k as f32 + 1e-6).sqrt()
    } else {
        1.0
    };
    let exact_x: Vec<f32> = if c.fused_norm {
        x.iter().zip(&nw).map(|(a, b)| a * b * rs).collect()
    } else {
        x.clone()
    };
    let types: Vec<QType> = (0..c.segs.len())
        .map(|s| if c.tail && s >= 2 { QType::Q80 } else { t })
        .collect();
    let mut want = Vec::new();
    let mut want_exact = Vec::new();
    let mut bytes = Vec::new();
    for (s, &rows) in c.segs.iter().enumerate() {
        let w = random_weights(types[s], rows, k, seed + 7 * s as u64);
        let dq = dequant_all(types[s], &w, k);
        want.extend(gemv_ref(&dq, &qx.x).iter().map(|v| v * rs));
        want_exact.extend(gemv_ref(&dq, &exact_x));
        bytes.push(w);
    }
    let total: usize = c.segs.iter().sum();
    let mut p = GemvParams::single(k as u32, total as u32);
    let mut end = 0;
    for (s, &rows) in c.segs.iter().enumerate() {
        p.seg_end[s] = (end + rows) as u32;
        p.out_off[s] = end as u32;
        p.w_row[s] = 0;
        end += rows;
    }
    let mut defines = vec!["XQ8"];
    if c.multi {
        defines.push("MULTI");
    }
    if c.fused_norm {
        defines.push("FUSED_NORM");
    }
    if c.tail {
        defines.push("TAIL_Q80");
    }
    defines.extend(c.extra.iter().copied());
    let wg: Vec<(&str, f64)> = c.wg.map(|w| ("WG", w as f64)).into_iter().collect();
    let pipe = harness::pipe(gpu, kernel, &defines, path, &wg);
    let dev = &gpu.device;
    let pb = harness::params(gpu, &p);
    let yb = buffers::upload_f32(dev, "y", &vec![0.0; total]);
    let wbufs: Vec<wgpu::Buffer> = bytes.iter().map(|b| buffers::storage_init(dev, "w", b)).collect();
    let mut entries: Vec<(u32, &wgpu::Buffer)> = vec![(0, &pb), (1, &xq), (2, &yb), (3, &wbufs[0])];
    if c.multi {
        for i in 1..4 {
            entries.push((3 + i as u32, &wbufs[i.min(wbufs.len() - 1)]));
        }
    }
    // NR1 / NR2 change the rows per workgroup, and so the grid.
    let nr = if c.extra.contains(&"NR1") {
        1
    } else if c.extra.contains(&"NR2") {
        2
    } else {
        4
    };
    harness::run(gpu, &pipe, &entries, [(total as u32).div_ceil(nr), 1, 1]);
    let got = harness::read(gpu, &yb);
    let e = rel_err(&got, &want);
    assert!(
        e <= 1e-4,
        "{kernel} {path:?} K={k} {:?}: rel err {e} against the quantised x",
        c.segs
    );
    // Int8 x end to end, what llama.cpp's Q8_1 activations cost too: the worst error against
    // the largest output (rel_err's 1 % floor would turn a 0.2 % error on a cancelled row into
    // 20 %). Measured 0.1-0.3 % here; a sign or block-order bug gives tens of percent.
    let scale = want_exact.iter().fold(0f32, |m, v| m.max(v.abs()));
    let ee = got
        .iter()
        .zip(&want_exact)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
        / scale;
    assert!(
        ee <= 1e-2,
        "{kernel} {path:?} K={k}: error {ee} of max |y| against f32 x"
    );
    eprintln!("{kernel} {path:?} K={k} rows={total}: {e:.1e} vs quantised x, {ee:.1e} of max |y| vs f32 x");
}

fn case(k: usize, segs: &[usize]) -> Case {
    Case {
        k,
        segs: segs.to_vec(),
        multi: false,
        fused_norm: false,
        tail: false,
        wg: None,
        extra: vec![],
    }
}

fn sweep(gpu: &Gpu, kernel: &str, t: QType) {
    for path in Path::all(gpu) {
        for (k, rows) in [(256, 1), (256, 7), (768, 5), (2560, 33), (9216, 9)] {
            check_gemv(gpu, path, kernel, t, &case(k, &[rows]), (k + rows) as u64);
        }
        let mut c = case(2560, &[61]);
        c.fused_norm = true;
        check_gemv(gpu, path, kernel, t, &c, 3);
        let mut c = case(2560, &[13, 6, 1, 22]);
        c.multi = true;
        c.fused_norm = true;
        check_gemv(gpu, path, kernel, t, &c, 4);
        for nr in ["NR1", "NR2"] {
            let mut c = case(2560, &[13, 6, 1, 23]);
            c.multi = true;
            c.fused_norm = true;
            c.extra = vec![nr];
            check_gemv(gpu, path, kernel, t, &c, 11);
            c.extra = vec![nr, "RS2"];
            c.wg = Some(64);
            if nr == "NR2" {
                check_gemv(gpu, path, kernel, t, &c, 12);
            }
        }
        for wg in [96, 128, 256] {
            let mut c = case(4096, &[37]);
            c.wg = Some(wg);
            check_gemv(gpu, path, kernel, t, &c, wg as u64);
        }
    }
}

#[test]
fn gemv_q4k_xq8_matches_reference() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    sweep(&gpu, "gemv_q4k", QType::Q4K);
    // The Qwen3.5 qkv | z | beta | alpha shape: Q4_K rows, then two Q8_0 tail segments.
    for path in Path::all(&gpu) {
        let mut c = case(2560, &[24, 8, 4, 4]);
        c.multi = true;
        c.tail = true;
        c.fused_norm = true;
        check_gemv(&gpu, path, "gemv_q4k", QType::Q4K, &c, 5);
        c.wg = Some(96);
        check_gemv(&gpu, path, "gemv_q4k", QType::Q4K, &c, 6);
        c.extra = vec!["NR2"];
        check_gemv(&gpu, path, "gemv_q4k", QType::Q4K, &c, 7);
        c.extra = vec!["NR1"];
        check_gemv(&gpu, path, "gemv_q4k", QType::Q4K, &c, 8);
    }
}

#[test]
fn gemv_q6k_xq8_matches_reference() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    sweep(&gpu, "gemv_q6k", QType::Q6K);
    for path in Path::all(&gpu) {
        for rs in ["RS2", "RS4"] {
            let mut c = case(2560, &[45]);
            c.extra = vec![rs];
            check_gemv(&gpu, path, "gemv_q6k", QType::Q6K, &c, 9);
            // The LM head's 8-weight tasks, with and without the norm and a row split.
            c.extra = vec![rs, "Q6W8"];
            check_gemv(&gpu, path, "gemv_q6k", QType::Q6K, &c, 10);
        }
        for k in [256, 2560, 9216] {
            let mut c = case(k, &[13, 6, 1, 23]);
            c.multi = true;
            c.fused_norm = true;
            c.extra = vec!["Q6W8"];
            check_gemv(&gpu, path, "gemv_q6k", QType::Q6K, &c, k as u64);
        }
    }
}

/// Q8_0 over int8 x (`OIL_XQ8_Q80=1`): NR = 4 always; half-block tasks at up to 64 threads a
/// row group, quarter blocks above (the 0.8B's few-row GEMVs run 256 threads).
#[test]
fn gemv_q8_0_xq8_matches_reference() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    for path in Path::all(&gpu) {
        for (k, rows) in [(256, 1), (256, 7), (1024, 33), (2048, 9), (3584, 21)] {
            for wg in [None, Some(128), Some(256)] {
                let mut c = case(k, &[rows]);
                c.wg = wg;
                check_gemv(&gpu, path, "gemv_q8_0", QType::Q80, &c, (k + rows) as u64);
            }
        }
        for wg in [None, Some(256)] {
            let mut c = case(1024, &[61]);
            c.fused_norm = true;
            c.wg = wg;
            check_gemv(&gpu, path, "gemv_q8_0", QType::Q80, &c, 3);
            let mut c = case(1024, &[13, 6, 1, 22]);
            c.multi = true;
            c.fused_norm = true;
            c.wg = wg;
            check_gemv(&gpu, path, "gemv_q8_0", QType::Q80, &c, 4);
        }
    }
}
