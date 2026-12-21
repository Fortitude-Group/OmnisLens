//! attention_topk (T057): the 32 most-attended positions per head from attention_decode's TRACE
//! softmax rows (weights copied bit-exact; the host rounds them to f16), and the mean sigmoid
//! output gate per head, against a CPU reference. Covers contexts shorter than 32, ties (lower position first), long rows read at a max_ctx stride, and
//! the `gate_mean_only` entry the memory trace uses on the z gate.
//! `attention_topk_timing` (ignored) prints provisional per-layer times.

mod common;
mod quantref;

use bytemuck::{Pod, Zeroable};
use omnis_lens_core::device::Gpu;
use omnis_lens_core::kernels::{Kernel, Kernels, Variant};
use omnis_lens_core::plan::buffers;

const K: usize = 32;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    ctx_len: u32,
    max_ctx: u32,
    k: u32,
    hd: u32,
    gate_off: u32,
    gate_head_stride: u32,
    has_gate: u32,
    _p: u32,
}

fn kernel(gpu: &Gpu, entry: &str) -> std::sync::Arc<Kernel> {
    Kernels::new(gpu)
        .get(&Variant::new("attention_topk", entry))
        .unwrap()
}

/// CPU top-k of one row: (pos, f32 weight bits), by weight desc then position asc, padded.
fn topk_ref(row: &[f32]) -> Vec<(u32, u32)> {
    let mut idx: Vec<usize> = (0..row.len()).collect();
    idx.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
    let mut out: Vec<(u32, u32)> = idx
        .iter()
        .take(K)
        .map(|&i| (i as u32, row[i].to_bits()))
        .collect();
    out.resize(K, (u32::MAX, 0));
    out
}

fn mean_sigmoid(g: &[f32]) -> f32 {
    (g.iter().map(|x| 1.0 / (1.0 + (-(*x as f64)).exp())).sum::<f64>() / g.len() as f64) as f32
}

/// Softmax-like positive rows: random logits through exp, normalised.
fn rows(hq: usize, ctx: usize, seed: u64) -> Vec<Vec<f32>> {
    (0..hq)
        .map(|h| {
            let e: Vec<f32> = common::rand_f32(ctx, seed + h as u64, 4.0)
                .iter()
                .map(|x| x.exp())
                .collect();
            let s: f32 = e.iter().sum();
            e.iter().map(|x| x / s).collect()
        })
        .collect()
}

struct Out {
    topk: Vec<(u32, u32)>,
    gate: Vec<f32>,
}

fn run(gpu: &Gpu, rows: &[Vec<f32>], max_ctx: usize, gate: Option<(&[f32], u32, u32, u32)>) -> Out {
    let hq = rows.len();
    let ctx = rows[0].len();
    let mut tr = vec![-1.0f32; hq * max_ctx]; // junk past ctx_len must be ignored
    for (h, r) in rows.iter().enumerate() {
        tr[h * max_ctx..h * max_ctx + ctx].copy_from_slice(r);
    }
    let (gv, hd, off, stride) = gate.unwrap_or((&[0.0; 4], 0, 0, 0));
    let p = Params {
        ctx_len: ctx as u32,
        max_ctx: max_ctx as u32,
        k: K as u32,
        hd,
        gate_off: off,
        gate_head_stride: stride,
        has_gate: gate.is_some() as u32,
        _p: 0,
    };
    let dev = &gpu.device;
    let params = buffers::Params::new(dev, "p", 32);
    params.write(&gpu.queue, &p);
    let tb = buffers::upload_f32(dev, "trace", &tr);
    let gb = buffers::upload_f32(dev, "gate", gv);
    let ob = buffers::storage(dev, "topk", (hq * K * 8) as u64);
    let gm = buffers::storage(dev, "gate_mean", (hq * 4) as u64);
    let k = kernel(gpu, "main");
    let mut enc = dev.create_command_encoder(&Default::default());
    buffers::dispatch_once(
        dev,
        &mut enc,
        &k,
        &[&params.buffer, &tb, &gb, &ob, &gm],
        [hq as u32, 1, 1],
    );
    gpu.queue.submit([enc.finish()]);
    let raw = buffers::read_u32_blocking(dev, &gpu.queue, &ob);
    Out {
        topk: raw.chunks(2).map(|c| (c[0], c[1])).collect(),
        gate: buffers::read_f32_blocking(dev, &gpu.queue, &gm),
    }
}

fn check(gpu: &Gpu, rows: &[Vec<f32>], max_ctx: usize) {
    let got = run(gpu, rows, max_ctx, None);
    for (h, r) in rows.iter().enumerate() {
        let want = topk_ref(r);
        assert_eq!(
            &got.topk[h * K..(h + 1) * K],
            &want[..],
            "head {h}, ctx {}",
            r.len()
        );
    }
}

#[test]
fn topk_matches_reference_over_context_lengths() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    for ctx in [1, 2, 5, 31, 32, 33, 255, 256, 257, 1000, 4097] {
        let max_ctx = ctx + 64;
        check(&gpu, &rows(3, ctx, ctx as u64), max_ctx);
    }
}

#[test]
fn topk_long_context_at_max_ctx_stride() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    check(&gpu, &rows(2, 40_000, 9), 65_536);
}

#[test]
fn ties_go_to_the_earlier_position() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    // Uniform attention (every weight equal), and a row with a block of equal maxima late on.
    let uniform = vec![1.0 / 300.0; 300];
    let mut blocks = vec![0.001f32; 2000];
    for i in (1500..1600).step_by(2) {
        blocks[i] = 0.25;
    }
    for i in [7, 1999] {
        blocks[i] = 0.25;
    }
    blocks[100] = 0.5;
    check(&gpu, &[uniform], 2048);
    check(&gpu, std::slice::from_ref(&blocks), 2048);
    let got = run(&gpu, &[blocks], 2048, None);
    assert_eq!(got.topk[0].0, 100);
    assert_eq!(got.topk[1].0, 7);
    assert_eq!(got.topk[2].0, 1500);
}

#[test]
fn gate_mean_in_qwen35_q_gate_layout() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let (hq, hd) = (8usize, 256usize);
    let qg = common::rand_f32(hq * 2 * hd, 11, 4.0);
    let got = run(
        &gpu,
        &rows(hq, 40, 2),
        128,
        Some((&qg, hd as u32, hd as u32, 2 * hd as u32)),
    );
    for h in 0..hq {
        let want = mean_sigmoid(&qg[h * 2 * hd + hd..(h + 1) * 2 * hd]);
        assert!(
            (got.gate[h] - want).abs() < 1e-5,
            "head {h}: {} vs {want}",
            got.gate[h]
        );
    }
}

#[test]
fn gate_mean_only_on_the_z_gate() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let (hv, dv) = (16usize, 128usize);
    let z = common::rand_f32(hv * dv, 21, 5.0);
    let p = Params {
        ctx_len: 0,
        max_ctx: 0,
        k: 0,
        hd: dv as u32,
        gate_off: 0,
        gate_head_stride: dv as u32,
        has_gate: 1,
        _p: 0,
    };
    let dev = &gpu.device;
    let params = buffers::Params::new(dev, "p", 32);
    params.write(&gpu.queue, &p);
    let zb = buffers::upload_f32(dev, "z", &z);
    let gm = buffers::storage(dev, "gm", (hv * 4) as u64);
    let k = kernel(&gpu, "gate_mean_only");
    let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &k.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: zb.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: gm.as_entire_binding(),
            },
        ],
    });
    let mut enc = dev.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&k.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(hv as u32, 1, 1);
    }
    gpu.queue.submit([enc.finish()]);
    let got = buffers::read_f32_blocking(dev, &gpu.queue, &gm);
    for h in 0..hv {
        let want = mean_sigmoid(&z[h * dv..(h + 1) * dv]);
        assert!((got[h] - want).abs() < 1e-5, "head {h}: {} vs {want}", got[h]);
    }
}

#[test]
#[ignore = "timing: run with --ignored --nocapture"]
fn attention_topk_timing() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let k = kernel(&gpu, "main");
    let pipe = quantref::harness::Pipe {
        pipeline: k.pipeline.clone(),
        layout: k.layout.clone(),
    };
    let dev = &gpu.device;
    for (hq, ctx) in [(8u32, 512u32), (16, 4096), (16, 32_768)] {
        let p = Params {
            ctx_len: ctx,
            max_ctx: ctx,
            k: K as u32,
            hd: 256,
            gate_off: 256,
            gate_head_stride: 512,
            has_gate: 1,
            _p: 0,
        };
        let params = buffers::Params::new(dev, "p", 32);
        params.write(&gpu.queue, &p);
        let tr: Vec<f32> = rows(hq as usize, ctx as usize, 1).concat();
        let tb = buffers::upload_f32(dev, "trace", &tr);
        let gb = buffers::upload_f32(dev, "gate", &common::rand_f32((hq * 512) as usize, 3, 2.0));
        let ob = buffers::storage(dev, "topk", (hq as usize * K * 8) as u64);
        let gm = buffers::storage(dev, "gm", (hq * 4) as u64);
        let bg = quantref::harness::bind_group(
            &gpu,
            &pipe,
            &[(0, &params.buffer), (1, &tb), (2, &gb), (3, &ob), (4, &gm)],
        );
        let (s, ts) = quantref::bench::time_dispatch(&gpu, &pipe, &[bg], [hq, 1, 1]);
        eprintln!(
            "PROVISIONAL attention_topk {} hq{hq} ctx{ctx}: {:.1} us ({})",
            gpu.report.name,
            s * 1e6,
            if ts { "timestamps" } else { "wall clock" }
        );
    }
}
