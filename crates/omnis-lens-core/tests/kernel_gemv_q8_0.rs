//! gemv_q8_0 (T028): decode GEMV over raw Q8_0 blocks against the CPU reference, plus an
//! ignored-by-default bandwidth check (`cargo test --test kernel_gemv_q8_0 -- --ignored --nocapture`).

mod common;
mod quantref;

use quantref::QType;

#[test]
fn gemv_q8_0_matches_reference_on_edge_shapes() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    quantref::gemv::sweep(&gpu, "gemv_q8_0", QType::Q80);
}

#[test]
fn gemv_q8_0_lm_head_shapes() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    quantref::gemv::lm_head(&gpu, "gemv_q8_0", QType::Q80);
}

#[test]
#[ignore = "bandwidth benchmark: run with --ignored --nocapture"]
fn gemv_q8_0_bandwidth() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    quantref::bench::gemv_bandwidth(&gpu, "gemv_q8_0", QType::Q80);
}

#[test]
fn gemv_q8_0_row_split_and_workgroup_sizes() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    quantref::gemv::tuned(&gpu, "gemv_q8_0", QType::Q80, &[""], &[64, 96, 128, 256]);
}

/// Per-shape timing at the Qwen3.5 0.8B decode shapes (all Q8_0), with a barrier between
/// dispatches as in a real decode chain and enough weight copies cycled to defeat the L2. Each
/// shape runs at the thread count the engine picks on a discrete GPU unless `OIL_BENCH_WG` names
/// one, with `OIL_BENCH_RG` row groups (default 1); `OIL_BENCH_DEFINES` adds defines (`;`
/// separates sets). Every shape is timed in `OIL_BENCH_PASSES` passes (default 3) over all the
/// shapes and keeps its best, so a burst of other work on the card spoils one pass, not the
/// result. Prints us per dispatch, GB/s of weights and the per-token total.
/// `cargo test --release --test kernel_gemv_q8_0 -- --ignored --nocapture q08b`
#[test]
#[ignore = "bandwidth benchmark: run with --ignored --nocapture"]
fn gemv_q8_0_bench_q08b() {
    use omnis_lens_core::plan::buffers;
    use quantref::harness::{self, GemvParams, Path};
    let Some(gpu) = common::gpu_or_skip() else { return };
    let env = |n: &str| std::env::var(n).ok();
    let sets: Vec<Vec<String>> = env("OIL_BENCH_DEFINES")
        .map(|v| {
            v.split(';')
                .map(|d| d.split(',').filter(|s| !s.is_empty()).map(String::from).collect())
                .collect()
        })
        .unwrap_or_else(|| vec![vec![]]);
    let wg_env: Option<f64> = env("OIL_BENCH_WG").and_then(|v| v.parse().ok());
    let rg: u32 = env("OIL_BENCH_RG").and_then(|v| v.parse().ok()).unwrap_or(1);
    let passes: usize = env("OIL_BENCH_PASSES").and_then(|v| v.parse().ok()).unwrap_or(3);
    // (name, rows, K, dispatches per token)
    let shapes = [
        ("qkv_z_b_a", 8224usize, 1024usize, 18u32),
        ("ssm_out", 1024, 2048, 18),
        ("q_gate_k_v", 5120, 1024, 6),
        ("attn_output", 1024, 2048, 6),
        ("ffn_gate_up", 7168, 1024, 24),
        ("ffn_down", 1024, 3584, 24),
        ("lm_head", 248_320, 1024, 1),
        // Floor: one block a row, so the time is launch, barrier and reduction.
        ("floor_8224", 8224, 32, 0),
    ];
    let dev = &gpu.device;
    for defs in &sets {
        let defs: Vec<&str> = defs.iter().map(|s| s.as_str()).collect();
        // Per shape: weight bytes, pipeline, bind groups (one per weight copy, shared y), grid, wg.
        let mut runs = Vec::new();
        for (name, rows, k, n) in shapes {
            let w = quantref::random_weights(QType::Q80, rows, k, 7);
            let copies = (48_000_000 / w.len()).clamp(1, 16);
            let wbufs: Vec<wgpu::Buffer> = (0..copies).map(|_| buffers::storage_init(dev, "w", &w)).collect();
            // XQ8 reads quantize_x's layout: K int8 then K / 32 vec4 scales (any bits do for timing).
            let xbuf = if defs.contains(&"XQ8") {
                buffers::upload_f32(dev, "xq", &common::rand_f32(k / 4 + k / 8, 3, 1.0))
            } else {
                buffers::upload_f32(dev, "x", &common::rand_f32(k, 3, 1.0))
            };
            let nwbuf = buffers::upload_f32(dev, "nw", &common::rand_f32(k, 5, 1.0));
            let ybuf = buffers::storage(dev, "y", rows as u64 * 4);
            let pbuf = harness::params(&gpu, &GemvParams::single(k as u32, rows as u32));
            let wg = wg_env.unwrap_or(match (rows as u32).div_ceil(harness::NR) {
                0..512 => 256.0,
                512..1024 => 128.0,
                _ => 64.0,
            });
            let mut consts = vec![("WG", wg), ("RG", rg as f64)];
            if defs.contains(&"XSQ") {
                consts.push(("XSW", (k / 16) as f64));
                consts.push(("XSB", (k / 32) as f64));
            } else if defs.contains(&"XS") {
                consts.push(("XSN", (k / 4) as f64));
            }
            let pipe = harness::pipe(&gpu, "gemv_q8_0", &defs, Path::Device, &consts);
            let bgs: Vec<wgpu::BindGroup> = wbufs
                .iter()
                .map(|wb| {
                    let mut e = vec![(0, &pbuf), (1, &xbuf), (2, &ybuf), (3, wb)];
                    if defs.contains(&"FUSED_NORM") && !defs.contains(&"XQ8") {
                        e.push((7, &nwbuf));
                    }
                    harness::bind_group(&gpu, &pipe, &e)
                })
                .collect();
            let grid = harness::gemv_grid((rows as u32).div_ceil(rg), 65535);
            runs.push((
                name,
                rows,
                k,
                n,
                w.len(),
                pipe,
                bgs,
                grid,
                wg,
                f64::MAX,
                wbufs,
                (xbuf, nwbuf),
                ybuf,
                pbuf,
            ));
        }
        for _ in 0..passes {
            for r in runs.iter_mut() {
                let secs = quantref::bench::time_dispatch(&gpu, &r.5, &r.6, r.7).0;
                r.9 = r.9.min(secs);
            }
        }
        let mut total = 0.0;
        for (name, rows, k, n, bytes, _, _, _, wg, secs, ..) in &runs {
            total += secs * *n as f64;
            eprintln!(
                "Q08B {defs:?} {name:12} N={rows} K={k} WG={wg} RG={rg}: {:7.2} us {:4.0} GB/s",
                secs * 1e6,
                *bytes as f64 / secs / 1e9
            );
        }
        eprintln!("Q08B {defs:?} per-token GEMV total {:.0} us", total * 1e6);
    }
}

/// One row-group case: `segs` as (rows, junk rows before them); RG row groups of WG / RG threads,
/// a grid of rows / (NR * RG) workgroups. Returns the relative error against the CPU reference.
#[allow(clippy::too_many_arguments)]
fn check_rg(
    gpu: &omnis_lens_core::device::Gpu,
    path: quantref::harness::Path,
    k: usize,
    segs: &[(usize, usize)],
    wg: u32,
    rg: u32,
    defines: &[&str],
    multi: bool,
) -> f32 {
    use omnis_lens_core::plan::buffers;
    use quantref::harness::{self, GemvParams};
    let t = QType::Q80;
    let norm = defines.contains(&"FUSED_NORM");
    let accum = defines.contains(&"ACCUM");
    let mut rng = quantref::Rng::new((k * 7 + segs.len()) as u64);
    let x: Vec<f32> = (0..k).map(|_| rng.unit()).collect();
    let nw: Vec<f32> = (0..k).map(|_| 1.0 + 0.5 * rng.unit()).collect();
    let xr = if norm {
        quantref::rmsnorm_ref(&x, &nw, 1e-6)
    } else {
        x.clone()
    };
    let (rb, gap) = (t.row_bytes(k), 3usize);
    let (mut p, mut bytes, mut want) = (GemvParams::single(k as u32, 0), Vec::new(), Vec::new());
    let (mut out, mut wrow) = (0usize, 0usize);
    for (s, &(rows, junk)) in segs.iter().enumerate() {
        let w = quantref::random_weights(t, junk + rows, k, 11 + s as u64);
        want.push((
            out,
            quantref::gemv_ref(&quantref::dequant_all(t, &w[junk * rb..], k), &xr),
        ));
        p.rows += rows as u32;
        p.seg_end[s] = p.rows;
        p.out_off[s] = out as u32;
        p.w_row[s] = if multi { junk } else { wrow + junk } as u32;
        out += rows + gap;
        wrow += junk + rows;
        bytes.push(w);
    }
    let y0: Vec<f32> = (0..out).map(|_| if accum { rng.unit() } else { 0.0 }).collect();
    let mut defs: Vec<&str> = defines.to_vec();
    if multi {
        defs.push("MULTI");
    }
    let mut consts = vec![("WG", wg as f64), ("RG", rg as f64)];
    let xsq = defines.contains(&"XSQ");
    if xsq {
        consts.push(("XSW", (k / 16) as f64));
        consts.push(("XSB", (k / 32) as f64));
    } else if defines.contains(&"XS") {
        consts.push(("XSN", (k / 4) as f64));
    }
    let pipe = harness::pipe(gpu, "gemv_q8_0", &defs, path, &consts);
    let dev = &gpu.device;
    let (pbuf, xbuf) = (harness::params(gpu, &p), buffers::upload_f32(dev, "x", &x));
    let (ybuf, nbuf) = (
        buffers::upload_f32(dev, "y", &y0),
        buffers::upload_f32(dev, "nw", &nw),
    );
    let wbufs: Vec<wgpu::Buffer> = if multi {
        bytes.iter().map(|b| buffers::storage_init(dev, "w", b)).collect()
    } else {
        vec![buffers::storage_init(dev, "w", &bytes.concat())]
    };
    let mut e: Vec<(u32, &wgpu::Buffer)> = vec![(0, &pbuf), (1, &xbuf), (2, &ybuf), (3, &wbufs[0])];
    if multi {
        for i in 1..4u32 {
            e.push((3 + i, &wbufs[(i as usize).min(wbufs.len() - 1)]));
        }
    }
    if norm {
        e.push((7, &nbuf));
    }
    harness::run(gpu, &pipe, &e, harness::gemv_grid(p.rows.div_ceil(rg), 7));
    let got = harness::read(gpu, &ybuf);
    let mut worst = 0f32;
    for (o, w) in &want {
        let w: Vec<f32> = w.iter().zip(&y0[*o..]).map(|(a, b)| a + b).collect();
        let g = &got[*o..o + w.len()];
        // XSQ rounds x to int8 blocks: the worst error against the largest output, as
        // kernel_quantize_x holds quantize_x + XQ8 to (a sign or block bug gives tens of percent).
        let (e, tol) = if xsq {
            let scale = w.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = g.iter().zip(&w).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            (d / scale, 1e-2)
        } else {
            (quantref::rel_err(g, &w), 1e-4)
        };
        assert!(
            e <= tol,
            "RG={rg} WG={wg} {defs:?} K={k} {segs:?}: relative error {e}"
        );
        assert_eq!(
            &got[o + w.len()..o + w.len() + gap],
            &y0[o + w.len()..o + w.len() + gap],
            "wrote outside"
        );
        worst = worst.max(e);
    }
    worst
}

/// Row groups (RG) against the CPU reference on both paths, with both task sizes (half blocks up
/// to 64 threads a group, quarter blocks above): row counts off the grid, segments in one buffer
/// and in separate bindings, the fused norm, the accumulate, a 2-D grid.
#[test]
fn gemv_q8_0_row_groups() {
    use quantref::harness::Path;
    let Some(gpu) = common::gpu_or_skip() else { return };
    let shapes = [
        (32, 1),
        (64, 1),
        (128, 1),
        (256, 1),
        (64, 2),
        (128, 2),
        (128, 4),
        (256, 4),
        (256, 8),
        (96, 3),
    ];
    for path in Path::all(&gpu) {
        for (wg, rg) in shapes {
            let mut d: Vec<&str> = vec![];
            check_rg(&gpu, path, 32 * 37, &[(61, 0)], wg, rg, &d, false);
            check_rg(
                &gpu,
                path,
                1024,
                &[(13, 2), (6, 0), (1, 3), (22, 1)],
                wg,
                rg,
                &d,
                true,
            );
            d.push("FUSED_NORM");
            check_rg(&gpu, path, 32 * 3, &[(9, 1)], wg, rg, &d, false);
            check_rg(&gpu, path, 3584, &[(40, 0)], wg, rg, &d, false);
            d.push("ACCUM");
            check_rg(&gpu, path, 2048, &[(33, 0), (7, 5)], wg, rg, &d, false);
        }
    }
}

/// The staged input (XS: f32, XSQ: int8 blocks) for RG row groups: subgroups only (the staged
/// sum of squares is reduced over subgroups, the XSQ amax by shuffles).
#[test]
fn gemv_q8_0_staged_input() {
    use quantref::harness::Path;
    let Some(gpu) = common::gpu_or_skip() else { return };
    if !gpu.caps.subgroups {
        return;
    }
    for (wg, rg) in [(64, 1), (128, 2), (256, 4), (256, 8), (256, 2)] {
        for mode in [vec!["XS"], vec!["XS", "XSQ"]] {
            let mut d = mode.clone();
            check_rg(&gpu, Path::Device, 1024, &[(61, 0)], wg, rg, &d, false);
            check_rg(
                &gpu,
                Path::Device,
                1024,
                &[(13, 2), (6, 0), (1, 3), (22, 1)],
                wg,
                rg,
                &d,
                true,
            );
            check_rg(&gpu, Path::Device, 2048, &[(7, 0)], wg, rg, &d, false);
            d.push("FUSED_NORM");
            check_rg(&gpu, Path::Device, 32 * 3, &[(9, 1)], wg, rg, &d, false);
            check_rg(&gpu, Path::Device, 3584, &[(40, 0)], wg, rg, &d, false);
            check_rg(
                &gpu,
                Path::Device,
                1024,
                &[(13, 2), (6, 0), (1, 3), (22, 1)],
                wg,
                rg,
                &d,
                true,
            );
            d.push("ACCUM");
            check_rg(&gpu, Path::Device, 2048, &[(33, 0), (7, 5)], wg, rg, &d, false);
        }
    }
}
