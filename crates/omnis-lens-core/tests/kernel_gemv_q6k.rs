//! gemv_q6k (T027): decode GEMV over raw Q6_K blocks against the CPU reference, plus an
//! ignored-by-default bandwidth check (`cargo test --test kernel_gemv_q6k -- --ignored --nocapture`).

mod common;
mod quantref;

use quantref::QType;

#[test]
fn gemv_q6k_matches_reference_on_edge_shapes() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    quantref::gemv::sweep(&gpu, "gemv_q6k", QType::Q6K);
}

#[test]
fn gemv_q6k_lm_head_shapes() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    quantref::gemv::lm_head(&gpu, "gemv_q6k", QType::Q6K);
}

#[test]
#[ignore = "bandwidth benchmark: run with --ignored --nocapture"]
fn gemv_q6k_bandwidth() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    quantref::bench::gemv_bandwidth(&gpu, "gemv_q6k", QType::Q6K);
}

#[test]
fn gemv_q6k_row_split_and_workgroup_sizes() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    quantref::gemv::tuned(
        &gpu,
        "gemv_q6k",
        QType::Q6K,
        &["", "RS2", "RS4"],
        &[64, 96, 128, 256],
    );
}

// ---- Q6P: the load-time repack (plan/repack.rs) must give bit-identical results ----

use omnis_lens_core::device::Gpu;
use omnis_lens_core::plan::{buffers, repack};
use quantref::harness::{self, GemvParams, Path};
use quantref::{Rng, random_weights};

/// Int8 x in quantize_x's layout (as kernel_gemv_q4k builds it): K int8 values, then per 32-block
/// (d, d * sum q[0..16], d * sum q[16..32], sum x^2).
fn xq8_words(x: &[f32]) -> Vec<u32> {
    let k = x.len();
    let mut q = vec![0i8; k];
    let mut tail = Vec::new();
    for b in 0..k / 32 {
        let blk = &x[b * 32..b * 32 + 32];
        let d = blk.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        for i in 0..32 {
            q[b * 32 + i] = (blk[i] * inv).round().clamp(-127.0, 127.0) as i8;
        }
        let sum = |r: std::ops::Range<usize>| q[b * 32..][r].iter().map(|&v| v as i32).sum::<i32>();
        let ss: f32 = blk.iter().map(|v| v * v).sum();
        tail.extend([d, d * sum(0..16) as f32, d * sum(16..32) as f32, ss].map(f32::to_bits));
    }
    let mut words: Vec<u32> = q
        .chunks(4)
        .map(|c| u32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8]))
        .collect();
    words.extend(tail);
    words
}

/// Runs `kernel` once over the raw blocks and once over the repacked ones with `Q6P`, the same
/// other bindings (weights at 3, and 4-6 with MULTI; y at 2, reset to `y0` each time), and
/// asserts the two outputs are the same bits.
#[allow(clippy::too_many_arguments)]
fn same_bits(
    gpu: &Gpu,
    kernel: &str,
    defines: &[&str],
    path: Path,
    consts: &[(&str, f64)],
    raw: &[u8],
    k: usize,
    others: &[(u32, &wgpu::Buffer)],
    y0: &[f32],
    grid: [u32; 3],
    tag: &str,
) {
    let dev = &gpu.device;
    let mut got = Vec::new();
    for packed in [false, true] {
        let mut d = defines.to_vec();
        if packed {
            d.push(repack::DEFINE);
        }
        let pipe = harness::pipe(gpu, kernel, &d, path, consts);
        let w = if packed {
            buffers::storage_init(dev, "w", &repack::pack(raw, k as u64))
        } else {
            buffers::storage_init(dev, "w", raw)
        };
        let y = buffers::upload_f32(dev, "y", y0);
        let mut e: Vec<(u32, &wgpu::Buffer)> = vec![(2, &y), (3, &w)];
        if d.contains(&"MULTI") {
            e.extend([(4, &w), (5, &w), (6, &w)]);
        }
        e.extend_from_slice(others);
        harness::run(gpu, &pipe, &e, grid);
        got.push(harness::read(gpu, &y));
    }
    let diff = got[0]
        .iter()
        .zip(&got[1])
        .position(|(a, b)| a.to_bits() != b.to_bits());
    assert!(diff.is_none(), "{tag}: Q6P differs at {diff:?}");
    assert!(got[0].iter().any(|v| *v != 0.0), "{tag}: all zero");
}

fn grid2(groups: u32) -> [u32; 3] {
    let x = groups.clamp(1, 65535);
    [x, groups.div_ceil(x), 1]
}

/// The 4B's Q6_K GEMVs as decode launches them (tune.rs and ops_gemv.rs), plus the f32-x path
/// the browser and integrated GPUs take, on both device paths: the LM head (248320 x 2560,
/// XQ8 Q6W8 NR4 RS2), `ffn_down` (2560 x 9216: Q6W8 NR4 96 threads ACCUM YPRE, and the 4-weight
/// NR2 shape), and the attention V rows (1024 x 2560, segments in MULTI bindings, fused norm).
#[test]
fn gemv_q6k_repacked_pairs_match_raw_bit_for_bit() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let dev = &gpu.device;
    // (K, rows, [(defines, NR, threads)] for XQ8, the same for f32 x).
    type Shape = (&'static [&'static str], u32, u32);
    let cases: [(usize, usize, &[Shape], &[Shape]); 3] = [
        (
            2560,
            248_320,
            &[(&["Q6W8", "RS2"], 4, 64), (&["RS2"], 4, 64)],
            &[(&["FUSED_NORM", "RS2"], 4, 64), (&["FUSED_NORM"], 4, 64)],
        ),
        (
            9216,
            2560,
            &[
                (&["Q6W8", "ACCUM", "YPRE"], 4, 96),
                (&["NR2", "ACCUM", "YPRE"], 2, 64),
            ],
            &[(&["ACCUM"], 4, 64), (&["ACCUM", "YPRE"], 4, 256)],
        ),
        (
            2560,
            1024,
            &[(&["NR2", "MULTI", "FUSED_NORM"], 2, 64)],
            &[(&["MULTI", "FUSED_NORM"], 4, 64), (&["MULTI", "RS2"], 4, 128)],
        ),
    ];
    for (k, rows, xq8_shapes, f32_shapes) in cases {
        let raw = random_weights(QType::Q6K, rows, k, (k + rows) as u64);
        let mut rng = Rng::new(k as u64 ^ 0x5157);
        let x: Vec<f32> = (0..k).map(|_| rng.unit()).collect();
        let nw: Vec<f32> = (0..k).map(|_| 1.0 + 0.5 * rng.unit()).collect();
        let y0: Vec<f32> = (0..rows).map(|_| rng.unit()).collect();
        let xb = buffers::upload_f32(dev, "x", &x);
        let xq = buffers::upload_u32(dev, "xq", &xq8_words(&x));
        let nb = buffers::upload_f32(dev, "nw", &nw);
        // MULTI cases: four segments over the one binding at different weight rows.
        let mut multi = GemvParams::single(k as u32, rows as u32);
        let q = rows as u32 / 4;
        multi.seg_end = [q, 2 * q, 3 * q, rows as u32];
        multi.out_off = [0, q, 2 * q, 3 * q];
        multi.w_row = [3 * q, 2 * q, q, 0];
        let pm = harness::params(&gpu, &multi);
        let ps = harness::params(&gpu, &GemvParams::single(k as u32, rows as u32));
        for path in Path::all(&gpu) {
            for (xq8, shapes) in [(true, xq8_shapes), (false, f32_shapes)] {
                for &(extra, nr, wg) in shapes {
                    let mut d: Vec<&str> = extra.to_vec();
                    let p = if d.contains(&"MULTI") { &pm } else { &ps };
                    let mut others = vec![(0, p)];
                    if xq8 {
                        d.push("XQ8");
                        others.push((1, &xq));
                    } else {
                        others.push((1, &xb));
                        if d.contains(&"FUSED_NORM") {
                            others.push((7, &nb));
                        }
                    }
                    let tag = format!("K={k} rows={rows} {path:?} {d:?} WG{wg}");
                    let consts = [("WG", wg as f64)];
                    let grid = grid2((rows as u32).div_ceil(nr));
                    same_bits(
                        &gpu, "gemv_q6k", &d, path, &consts, &raw, k, &others, &y0, grid, &tag,
                    );
                    eprintln!("{tag}: identical");
                }
            }
        }
    }
}

/// Prefill reads the same weight buffers: matmul_quant (both paths) and, where the device has
/// cooperative matrices, matmul_coop at both tile sizes, over the 4B's Q6_K shapes (`ffn_down`
/// K = 9216, the V rows K = 2560) with a row offset into the binding and ACCUM.
#[test]
fn matmul_q6k_repacked_pairs_match_raw_bit_for_bit() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let dev = &gpu.device;
    let mut kernels: Vec<(&str, Vec<&str>, Path, u32)> = Path::all(&gpu)
        .into_iter()
        .map(|p| ("matmul_quant", vec![], p, 64))
        .collect();
    if gpu.caps.coopmat {
        let coop = vec!["F16", "SUBGROUPS", "COOPMAT"];
        kernels.push(("matmul_coop", coop.clone(), Path::Fallback, 64));
        let mut big = coop;
        big.push("BIG");
        kernels.push(("matmul_coop", big, Path::Fallback, 128));
    }
    for (m, n, k, skip) in [(37usize, 160usize, 9216usize, 3usize), (70, 200, 2560, 0)] {
        let raw = random_weights(QType::Q6K, skip + n, k, (m + n + k) as u64);
        let mut rng = Rng::new((m * n) as u64);
        let x: Vec<f32> = (0..m * k).map(|_| rng.unit()).collect();
        let y0: Vec<f32> = (0..m * n).map(|_| rng.unit()).collect();
        let xb = buffers::upload_f32(dev, "x", &x);
        let p = buffers::Params::new(dev, "p", 32);
        p.write(&gpu.queue, &[m, n, k, skip, n, 0, 0, 0].map(|v| v as u32));
        for (name, defs, path, tile) in &kernels {
            let mut d = defs.clone();
            d.extend(["Q6K", "ACCUM"]);
            let tag = format!("{name} {path:?} {d:?} M={m} N={n} K={k}");
            let grid = [(n as u32).div_ceil(*tile), (m as u32).div_ceil(*tile), 1];
            let others = [(0, &p.buffer), (1, &xb)];
            same_bits(&gpu, name, &d, *path, &[], &raw, k, &others, &y0, grid, &tag);
            eprintln!("{tag}: identical");
        }
    }
}

/// quant_dequant (embed_gather here; lens_topk includes the same function) over repacked rows,
/// odd and even blocks of a K = 2560 table, including its last row.
#[test]
fn embed_gather_q6k_repacked_pairs_match_raw_bit_for_bit() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let dev = &gpu.device;
    let (vocab, k) = (777usize, 2560usize);
    let raw = random_weights(QType::Q6K, vocab, k, 99);
    let toks = [u32::MAX, 0, 5, 776, 300, 1];
    let tok = buffers::upload_u32(dev, "tok", &toks);
    let p = buffers::Params::new(dev, "p", 16);
    p.write(&gpu.queue, &[k as u32, 1, 3, 0]);
    let y0 = vec![-9.0f32; 3 + (toks.len() - 1) * k];
    let grid = [(k as u32).div_ceil(256), toks.len() as u32 - 1, 1];
    let others = [(0, &p.buffer), (1, &tok)];
    let tag = "embed_gather Q6K K=2560";
    same_bits(
        &gpu,
        "embed_gather",
        &["Q6K"],
        Path::Device,
        &[],
        &raw,
        k,
        &others,
        &y0,
        grid,
        tag,
    );
}
