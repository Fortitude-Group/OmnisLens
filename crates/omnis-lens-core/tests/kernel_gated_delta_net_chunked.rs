//! Chunked Gated DeltaNet (T090) against the recurrent kernel it replaces in prefill: same
//! outputs and final state within tolerance, for prompts shorter than, equal to and longer than
//! one 64-token chunk, with a non-zero starting state and the 4B's head shapes.
//! `gdn_prefill_timing` (ignored) prints both kernels' times for a 512-token prompt.

mod common;

use std::time::Instant;

use omnis_lens_core::device::Gpu;
use omnis_lens_core::kernels::{Kernels, Variant};
use omnis_lens_core::plan::buffers;

const D: usize = 128;
/// f32 per (chunk, head) of scratch (SCR in the kernel).
const SCR: usize = 20672;

#[derive(Clone, Copy)]
struct Shape {
    hv: usize,
    hk: usize,
}

struct Inputs {
    qkv: Vec<f32>,
    ba: Vec<f32>,
    ssm_a: Vec<f32>,
    ssm_dt: Vec<f32>,
    state0: Vec<f32>,
}

fn inputs(s: Shape, t: usize, seed: u64) -> Inputs {
    let row = 2 * s.hk * D + s.hv * D;
    Inputs {
        qkv: common::rand_f32(t * row, seed, 1.0),
        ba: common::rand_f32(t * 2 * s.hv, seed + 1, 3.0),
        ssm_a: common::rand_f32(s.hv, seed + 3, 1.0)
            .iter()
            .map(|x| -(x * 1.5).exp())
            .collect(),
        ssm_dt: common::rand_f32(s.hv, seed + 4, 1.0),
        state0: common::rand_f32(s.hv * D * D, seed + 5, 0.1),
    }
}

struct Out {
    out: Vec<f32>,
    state: Vec<f32>,
    ms: f64,
}

/// Runs `t` tokens through the recurrent kernel (`chunked = false`) or prep + scan.
/// Which dispatches [`run`] records.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Recurrent,
    Chunked,
    PrepOnly,
    ScanOnly,
}

fn run(gpu: &Gpu, s: Shape, inp: &Inputs, t: usize, mode: Mode, reps: usize) -> Out {
    let dev = &gpu.device;
    let row = 2 * s.hk * D + s.hv * D;
    let ba_row = 2 * s.hv;
    let qkv = buffers::upload_f32(dev, "qkv", &inp.qkv);
    let ba = buffers::upload_f32(dev, "ba", &inp.ba);
    let ssm_a = buffers::upload_f32(dev, "ssm_a", &inp.ssm_a);
    let ssm_dt = buffers::upload_f32(dev, "ssm_dt", &inp.ssm_dt);
    let state = buffers::upload_f32(dev, "state", &inp.state0);
    let out = buffers::storage(dev, "out", (t * s.hv * D * 4) as u64);
    let chunks = t.div_ceil(64);
    let scr = buffers::storage(dev, "scratch", (chunks * s.hv * SCR * 4) as u64);
    let p: [u32; 16] = [
        t as u32,
        s.hv as u32,
        s.hk as u32,
        row as u32,
        0,
        (s.hk * D) as u32,
        (2 * s.hk * D) as u32,
        ba_row as u32,
        0,
        ba_row as u32,
        s.hv as u32,
        (s.hv * D) as u32,
        1e-6f32.to_bits(),
        (1.0 / (D as f32).sqrt()).to_bits(),
        0,
        0,
    ];
    let params = buffers::Params::new(dev, "p", 64);
    params.write(&gpu.queue, &p);
    let ks = Kernels::new(gpu);
    let base = vec![&params.buffer, &qkv, &ba, &ba, &ssm_a, &ssm_dt, &state, &out];
    let mut times = Vec::new();
    for _ in 0..reps {
        gpu.queue
            .write_buffer(&state, 0, bytemuck::cast_slice(&inp.state0));
        let mut enc = dev.create_command_encoder(&Default::default());
        if mode != Mode::Recurrent {
            let prep = ks.get(&Variant::new("gated_delta_net_chunked", "prep")).unwrap();
            let scan = ks.get(&Variant::new("gated_delta_net_chunked", "scan")).unwrap();
            // Each entry point's layout holds only the bindings it uses.
            let pb: Vec<(u32, &wgpu::Buffer)> = [0, 1, 2, 3, 4, 5]
                .into_iter()
                .map(|i| (i, base[i as usize]))
                .chain([(8, &scr)])
                .collect();
            let sb = vec![(0, base[0]), (1, base[1]), (6, base[6]), (7, base[7]), (8, &scr)];
            if mode != Mode::ScanOnly {
                dispatch(dev, &mut enc, &prep, &pb, [chunks as u32, s.hv as u32, 1]);
            }
            if mode != Mode::PrepOnly {
                dispatch(dev, &mut enc, &scan, &sb, [s.hv as u32, 4, 1]);
            }
        } else {
            let k = ks.get(&Variant::new("gated_delta_net", "main")).unwrap();
            buffers::dispatch_once(dev, &mut enc, &k, &base, [s.hv as u32, 4, 1]);
        }
        buffers::wait_bounded(dev).unwrap();
        let t0 = Instant::now();
        gpu.queue.submit([enc.finish()]);
        buffers::wait_bounded(dev).unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    // The fastest run: the GPU is shared, so slower runs mostly measure other work.
    times.sort_by(f64::total_cmp);
    Out {
        out: buffers::read_f32_blocking(dev, &gpu.queue, &out),
        state: buffers::read_f32_blocking(dev, &gpu.queue, &state),
        ms: times[0],
    }
}

fn dispatch(
    dev: &wgpu::Device,
    enc: &mut wgpu::CommandEncoder,
    k: &omnis_lens_core::kernels::Kernel,
    binds: &[(u32, &wgpu::Buffer)],
    grid: [u32; 3],
) {
    let entries: Vec<wgpu::BindGroupEntry> = binds
        .iter()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: *i,
            resource: b.as_entire_binding(),
        })
        .collect();
    let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &k.layout,
        entries: &entries,
    });
    let mut pass = enc.begin_compute_pass(&Default::default());
    pass.set_pipeline(&k.pipeline);
    pass.set_bind_group(0, &bg, &[]);
    pass.dispatch_workgroups(grid[0], grid[1], grid[2]);
}

/// Largest |a - b| over the largest |b|: both kernels are f32, so this stays near 1e-6 unless
/// the algebra is wrong.
fn scaled(a: &[f32], b: &[f32]) -> f32 {
    let m = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    common::max_abs_diff(a, b) / m
}

#[test]
fn chunked_equals_recurrent() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let s = Shape { hv: 4, hk: 2 };
    for (t, seed) in [(1, 1), (5, 2), (63, 3), (64, 4), (65, 5), (200, 6)] {
        let inp = inputs(s, t, seed);
        let r = run(&gpu, s, &inp, t, Mode::Recurrent, 1);
        let c = run(&gpu, s, &inp, t, Mode::Chunked, 1);
        let (eo, es) = (scaled(&c.out, &r.out), scaled(&c.state, &r.state));
        eprintln!("T={t}: out {eo:.1e}, state {es:.1e}");
        assert!(eo < 1e-4, "T={t}: outputs differ by {eo}");
        assert!(es < 1e-4, "T={t}: final states differ by {es}");
    }
}

/// `cargo test --release -p omnis-lens-core --test kernel_gated_delta_net_chunked -- --ignored --nocapture`
#[test]
#[ignore = "timing; run in release with --ignored --nocapture"]
fn gdn_prefill_timing() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    // Qwen3.5 4B: 32 value heads, 16 key heads.
    let s = Shape { hv: 32, hk: 16 };
    for t in [128, 512] {
        let inp = inputs(s, t, 7);
        let r = run(&gpu, s, &inp, t, Mode::Recurrent, 10);
        let c = run(&gpu, s, &inp, t, Mode::Chunked, 10);
        let p = run(&gpu, s, &inp, t, Mode::PrepOnly, 10);
        let q = run(&gpu, s, &inp, t, Mode::ScanOnly, 10);
        eprintln!(
            "PROVISIONAL gdn prefill T={t} on {}: recurrent {:.2} ms, chunked {:.2} ms (prep {:.2}, scan {:.2}; out diff {:.1e})",
            gpu.report.name,
            r.ms,
            c.ms,
            p.ms,
            q.ms,
            scaled(&c.out, &r.out)
        );
    }
}
