//! Bandwidth check for the decode GEMVs: 200 back-to-back dispatches in one pass, timed with GPU
//! timestamps where the device has them (wall clock otherwise), reported as GB/s of weight + x + y.
#![allow(dead_code)]

use std::time::Instant;

use omnis_lens_core::device::Gpu;
use omnis_lens_core::plan::buffers;

use super::harness::{self, GemvParams, Path};
use super::{QType, random_weights};

const ITERS: u32 = 200;

/// Seconds per dispatch of `pipe`, cycling through `bgs` (one bind group means wgpu puts a barrier
/// between every pair of dispatches, as in a real decode chain; ITERS distinct outputs means none).
pub fn time_dispatch(gpu: &Gpu, pipe: &harness::Pipe, bgs: &[wgpu::BindGroup], wg: [u32; 3]) -> (f64, bool) {
    let ts = gpu.device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let qs = ts.then(|| {
        gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: None,
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        })
    });
    let resolve = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let mut best = f64::MAX;
    // The first rounds warm the clocks up (GPUs idle at low clocks between tests).
    let start = Instant::now();
    let mut round = 0;
    while round < 20 || start.elapsed().as_secs_f64() < 1.5 {
        round += 1;
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let tw = qs.as_ref().map(|q| wgpu::ComputePassTimestampWrites {
                query_set: q,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            });
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: tw,
            });
            pass.set_pipeline(&pipe.pipeline);
            for i in 0..ITERS as usize {
                pass.set_bind_group(0, &bgs[i % bgs.len()], &[]);
                pass.dispatch_workgroups(wg[0], wg[1], wg[2]);
            }
        }
        if let Some(q) = &qs {
            enc.resolve_query_set(q, 0..2, &resolve, 0);
        }
        let t0 = Instant::now();
        gpu.queue.submit([enc.finish()]);
        omnis_lens_core::plan::buffers::wait_bounded(&gpu.device).unwrap();
        let wall = t0.elapsed().as_secs_f64();
        let secs = if qs.is_some() {
            let raw = buffers::read_bytes_blocking(&gpu.device, &gpu.queue, &resolve);
            let t: [u64; 2] = bytemuck::pod_read_unaligned(&raw[..16]);
            t[1].saturating_sub(t[0]) as f64 * gpu.queue.get_timestamp_period() as f64 * 1e-9
        } else {
            wall
        };
        best = best.min(secs / ITERS as f64);
    }
    (best, ts)
}

/// Prints GB/s for the 4B model's FFN shapes (9216x2560, 2560x9216) and the 9B model's
/// (12288x4096, 4096x12288), with a barrier between dispatches ("chained") and without ("free").
pub fn gemv_bandwidth(gpu: &Gpu, kernel: &str, t: QType) {
    let wgs: Vec<f64> = std::env::var("OIL_BENCH_WG")
        .map(|v| v.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or_else(|_| vec![64.0, 128.0, 256.0]);
    // Define sets to compare, e.g. OIL_BENCH_DEFINES="ROWSPLIT;" (empty entry = the default).
    let sets: Vec<Vec<String>> = std::env::var("OIL_BENCH_DEFINES")
        .map(|v| {
            v.split(';')
                .map(|d| d.split(',').filter(|s| !s.is_empty()).map(String::from).collect())
                .collect()
        })
        .unwrap_or_else(|_| vec![vec![]]);
    for (rows, k) in [(9216usize, 2560usize), (2560, 9216), (12288, 4096), (4096, 12288)] {
        let k = k / t.block_len() * t.block_len();
        let w = random_weights(t, rows, k, 7);
        let dev = &gpu.device;
        let wbuf = buffers::storage_init(dev, "w", &w);
        let xbuf = buffers::upload_f32(dev, "x", &vec![0.5f32; k]);
        let ys: Vec<wgpu::Buffer> = (0..ITERS)
            .map(|_| buffers::storage(dev, "y", rows as u64 * 4))
            .collect();
        let pbuf = harness::params(gpu, &GemvParams::single(k as u32, rows as u32));
        let bytes = (w.len() + 4 * k + 4 * rows) as f64;
        for path in Path::all(gpu) {
            for (&wg, defs) in wgs.iter().flat_map(|w| sets.iter().map(move |d| (w, d))) {
                let defs: Vec<&str> = defs.iter().map(|s| s.as_str()).collect();
                let pipe = harness::pipe(gpu, kernel, &defs, path, &[("WG", wg)]);
                let bgs: Vec<wgpu::BindGroup> = ys
                    .iter()
                    .map(|y| harness::bind_group(gpu, &pipe, &[(0, &pbuf), (1, &xbuf), (2, y), (3, &wbuf)]))
                    .collect();
                let grid = harness::gemv_grid(rows as u32, 65535);
                let (chained, ts) = time_dispatch(gpu, &pipe, &bgs[..1], grid);
                let (free, _) = time_dispatch(gpu, &pipe, &bgs, grid);
                eprintln!(
                    "BW {kernel} {path:?} {defs:?} WG={wg} N={rows} K={k}: chained {:.1} us {:.0} GB/s, free {:.1} us {:.0} GB/s ({})",
                    chained * 1e6,
                    bytes / chained / 1e9,
                    free * 1e6,
                    bytes / free / 1e9,
                    if ts { "gpu timestamps" } else { "wall clock" }
                );
            }
        }
    }
}
