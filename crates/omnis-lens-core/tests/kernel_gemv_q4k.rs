//! gemv_q4k (T025): decode GEMV over raw Q4_K blocks against the CPU reference, plus an
//! ignored-by-default bandwidth check (`cargo test --test kernel_gemv_q4k -- --ignored --nocapture`).

mod common;
mod quantref;

use quantref::QType;

#[test]
fn gemv_q4k_matches_reference_on_edge_shapes() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    quantref::gemv::sweep(&gpu, "gemv_q4k", QType::Q4K);
}

#[test]
fn gemv_q4k_lm_head_shapes() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    quantref::gemv::lm_head(&gpu, "gemv_q4k", QType::Q4K);
}

#[test]
#[ignore = "bandwidth benchmark: run with --ignored --nocapture"]
fn gemv_q4k_bandwidth() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    quantref::bench::gemv_bandwidth(&gpu, "gemv_q4k", QType::Q4K);
}

#[test]
fn gemv_q4k_row_split_and_workgroup_sizes() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    quantref::gemv::tuned(&gpu, "gemv_q4k", QType::Q4K, &[""], &[64, 96, 128, 256]);
}

/// Int8 x in quantize_x's layout, built on the CPU: K int8 values, then per 32-block
/// (d, d * sum q[0..16], d * sum q[16..32], sum x^2). Returns the words and the x it stands for.
fn xq8_cpu(x: &[f32]) -> (Vec<u32>, Vec<f32>) {
    let k = x.len();
    let mut q = vec![0i8; k];
    let mut xs = vec![0f32; k];
    let mut tail = Vec::new();
    for b in 0..k / 32 {
        let blk = &x[b * 32..b * 32 + 32];
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        for i in 0..32 {
            q[b * 32 + i] = (blk[i] * inv).round().clamp(-127.0, 127.0) as i8;
            xs[b * 32 + i] = d * q[b * 32 + i] as f32;
        }
        let sum =
            |r: std::ops::Range<usize>| q[b * 32..b * 32 + 32][r].iter().map(|&v| v as i32).sum::<i32>();
        let ss: f32 = blk.iter().map(|v| v * v).sum();
        tail.extend([d, d * sum(0..16) as f32, d * sum(16..32) as f32, ss].map(f32::to_bits));
    }
    let mut words: Vec<u32> = q
        .chunks(4)
        .map(|c| u32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8]))
        .collect();
    words.extend(tail);
    (words, xs)
}

/// YPRE: ACCUM GEMVs read the old y at workgroup start. Over every NR, a few workgroup sizes,
/// both paths and both kernels (gemv_q4k, gemv_q6k with and without its 8-weight tasks, as the
/// 4B's Q6_K ffn_down runs: Q6W8, NR4, 96 threads), with a distinct non-zero y per row, the
/// result must equal the plain ACCUM read-modify-write bit for bit, and the reference to 1e-4.
#[test]
fn gemv_xq8_accum_prefetch_matches_plain_accum() {
    use omnis_lens_core::plan::buffers;
    use quantref::harness::{self, GemvParams, Path};
    use quantref::{Rng, dequant_all, gemv_ref, random_weights, rel_err};
    let Some(gpu) = common::gpu_or_skip() else { return };
    let dev = &gpu.device;
    for path in Path::all(&gpu) {
        for (kernel, t, wide) in [
            ("gemv_q4k", QType::Q4K, false),
            ("gemv_q6k", QType::Q6K, false),
            ("gemv_q6k", QType::Q6K, true),
        ] {
            for (k, rows) in [(2560usize, 37usize), (4096, 24), (9216, 10)] {
                let mut rng = Rng::new((k + rows) as u64);
                let x: Vec<f32> = (0..k).map(|_| rng.unit()).collect();
                let y0: Vec<f32> = (0..rows).map(|r| 3.0 + r as f32 * 0.25 + rng.unit()).collect();
                let (words, xs) = xq8_cpu(&x);
                let w = random_weights(t, rows, k, 7 + k as u64);
                let want: Vec<f32> = gemv_ref(&dequant_all(t, &w, k), &xs)
                    .iter()
                    .zip(&y0)
                    .map(|(a, b)| a + b)
                    .collect();
                let wb = buffers::storage_init(dev, "w", &w);
                let xq = buffers::storage_init(dev, "xq", bytemuck::cast_slice(&words));
                let pb = harness::params(&gpu, &GemvParams::single(k as u32, rows as u32));
                for (nr, nrd) in [(1u32, "NR1"), (2, "NR2"), (4, "")] {
                    for wg in [64u32, 96, 128, 256] {
                        let mut got = Vec::new();
                        for ypre in [false, true] {
                            let mut defines = vec!["XQ8", "ACCUM"];
                            if !nrd.is_empty() {
                                defines.push(nrd);
                            }
                            if ypre {
                                defines.push("YPRE");
                            }
                            if wide {
                                defines.push("Q6W8");
                            }
                            let pipe = harness::pipe(&gpu, kernel, &defines, path, &[("WG", wg as f64)]);
                            let yb = buffers::upload_f32(dev, "y", &y0);
                            let entries: Vec<(u32, &wgpu::Buffer)> =
                                vec![(0, &pb), (1, &xq), (2, &yb), (3, &wb)];
                            harness::run(&gpu, &pipe, &entries, [(rows as u32).div_ceil(nr), 1, 1]);
                            got.push(harness::read(&gpu, &yb));
                        }
                        let tag = format!("{kernel} {path:?} K={k} rows={rows} NR{nr} WG{wg} Q6W8 {wide}");
                        let same = got[0]
                            .iter()
                            .zip(&got[1])
                            .all(|(a, b)| a.to_bits() == b.to_bits());
                        assert!(same, "{tag}: YPRE differs from plain ACCUM");
                        let e = rel_err(&got[1], &want);
                        assert!(e <= 1e-4, "{tag}: rel err {e}");
                    }
                }
            }
        }
    }
}
