//! Attention kernels (T032): split-KV decode with combine, causal prefill, GQA 14:2 / 8:2 / 16:4,
//! f16 KV cache, the Qwen3.5 sigmoid output gate and the TRACE softmax output, against a CPU
//! reference that uses the same f16-rounded keys and values.

mod common;

use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use half::f16;
use omnis_lens_core::device::Gpu;
use omnis_lens_core::kernels::{Kernel, Kernels, Variant};
use omnis_lens_core::plan::buffers;
use omnis_lens_core::plan::ops_mixer::chunk_for;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DecodeParams {
    ctx_len: u32,
    max_ctx: u32,
    chunk: u32,
    n_chunks: u32,
    n_q_heads: u32,
    gate_off: u32,
    gate_head_stride: u32,
    has_gate: u32,
    write_final: u32,
    scale: f32,
    _p: [u32; 2],
}

fn bind_group(gpu: &Gpu, k: &Kernel, binds: &[(u32, &wgpu::Buffer)]) -> wgpu::BindGroup {
    let entries: Vec<_> = binds
        .iter()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: *i,
            resource: b.as_entire_binding(),
        })
        .collect();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &k.layout,
        entries: &entries,
    })
}

fn f16r(x: f32) -> f32 {
    f16::from_f32(x).to_f32()
}

fn pack(a: f32, b: f32) -> u32 {
    f16::from_f32(a).to_bits() as u32 | ((f16::from_f32(b).to_bits() as u32) << 16)
}

/// K/V for `n_pos` positions in the kernel layouts, plus the f16-rounded values [pos][kvh][hd].
struct Cache {
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    kf: Vec<f32>,
    vf: Vec<f32>,
}

fn make_cache(gpu: &Gpu, hkv: usize, hd: usize, max_ctx: usize, n_pos: usize, seed: u64) -> Cache {
    let kf: Vec<f32> = common::rand_f32(n_pos * hkv * hd, seed, 1.0)
        .into_iter()
        .map(f16r)
        .collect();
    let vf: Vec<f32> = common::rand_f32(n_pos * hkv * hd, seed + 1, 1.0)
        .into_iter()
        .map(f16r)
        .collect();
    let nb = hd / 8;
    let np = hd / 2;
    let mut ku = vec![0u32; hkv * nb * max_ctx * 4];
    let mut vu = vec![0u32; hkv * max_ctx * np];
    for p in 0..n_pos {
        for h in 0..hkv {
            let row = (p * hkv + h) * hd;
            for b in 0..nb {
                for w in 0..4 {
                    let d = row + b * 8 + w * 2;
                    ku[((h * nb + b) * max_ctx + p) * 4 + w] = pack(kf[d], kf[d + 1]);
                }
            }
            for i in 0..np {
                vu[(h * max_ctx + p) * np + i] = pack(vf[row + 2 * i], vf[row + 2 * i + 1]);
            }
        }
    }
    Cache {
        k: buffers::upload_u32(&gpu.device, "k", &ku),
        v: buffers::upload_u32(&gpu.device, "v", &vu),
        kf,
        vf,
    }
}

/// CPU attention of one query row over positions 0..ctx, in f64. Returns (out, softmax weights).
#[allow(clippy::too_many_arguments)]
fn attend(
    q: &[f32],
    c: &Cache,
    kvh: usize,
    hkv: usize,
    hd: usize,
    ctx: usize,
    gate: Option<&[f32]>,
) -> (Vec<f32>, Vec<f64>) {
    let scale = 1.0 / (hd as f64).sqrt();
    let s: Vec<f64> = (0..ctx)
        .map(|p| {
            let k = &c.kf[(p * hkv + kvh) * hd..][..hd];
            q.iter().zip(k).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * scale
        })
        .collect();
    let m = s.iter().cloned().fold(f64::MIN, f64::max);
    let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
    let l: f64 = e.iter().sum();
    let w: Vec<f64> = e.iter().map(|x| x / l).collect();
    let out = (0..hd)
        .map(|d| {
            let o: f64 = (0..ctx)
                .map(|p| w[p] * c.vf[(p * hkv + kvh) * hd + d] as f64)
                .sum();
            let g = gate.map_or(1.0, |g| 1.0 / (1.0 + (-(g[d] as f64)).exp()));
            (o * g) as f32
        })
        .collect();
    (out, w)
}

struct Decode {
    out: wgpu::Buffer,
    trace: Option<wgpu::Buffer>,
    bgs: Vec<(std::sync::Arc<Kernel>, wgpu::BindGroup, [u32; 3])>,
}

#[allow(clippy::too_many_arguments)]
fn setup_decode(
    gpu: &Gpu,
    ks: &Kernels,
    hq: u32,
    hkv: u32,
    hd: u32,
    ctx: u32,
    max_ctx: u32,
    chunk: u32,
    trace: bool,
    q: &wgpu::Buffer,
    gate: Option<&wgpu::Buffer>,
    c: &Cache,
) -> Decode {
    let g = hq / hkv;
    let mut v = Variant::new("attention_decode", "partial")
        .constant("HD", hd as f64)
        .constant("G", g as f64);
    if trace {
        v = v.define("TRACE");
    }
    if omnis_lens_core::plan::ops_mixer::v16(ks, hd) {
        v = v.define("V16");
    }
    let partial = ks.get(&v).unwrap();
    let mut vc = Variant::new("attention_decode", "combine")
        .constant("HD", hd as f64)
        .constant("G", g as f64);
    if trace {
        vc = vc.define("TRACE");
    }
    let combine = ks.get(&vc).unwrap();
    let n_chunks = ctx.div_ceil(chunk);
    let single = n_chunks == 1 && !trace;
    let p = DecodeParams {
        ctx_len: ctx,
        max_ctx,
        chunk,
        n_chunks,
        n_q_heads: hq,
        gate_off: hd,
        gate_head_stride: 2 * hd,
        has_gate: gate.is_some() as u32,
        write_final: single as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        _p: [0; 2],
    };
    let params = buffers::Params::new(&gpu.device, "p", 48);
    params.write(&gpu.queue, &p);
    let dev = &gpu.device;
    let out = buffers::storage(dev, "out", (hq * hd * 4) as u64);
    let po = buffers::storage(dev, "part_o", (hq * n_chunks * hd * 4) as u64);
    let pml = buffers::storage(dev, "part_ml", (hq * n_chunks * 8) as u64);
    let tr = trace.then(|| buffers::storage(dev, "trace", (hq * max_ctx * 4) as u64));
    let dummy = buffers::storage(dev, "dummy", 16);
    let gate = gate.unwrap_or(&dummy);
    let mut pb: Vec<(u32, &wgpu::Buffer)> = vec![
        (0, &params.buffer),
        (1, q),
        (2, &c.k),
        (3, &c.v),
        (4, gate),
        (5, &out),
        (6, &po),
        (7, &pml),
    ];
    if let Some(t) = &tr {
        pb.push((8, t));
    }
    let wg_y = hkv * g.div_ceil(4);
    let mut bgs = vec![(
        partial.clone(),
        bind_group(gpu, &partial, &pb),
        [n_chunks, wg_y, 1],
    )];
    if !single {
        let mut cb: Vec<(u32, &wgpu::Buffer)> =
            vec![(0, &params.buffer), (4, gate), (5, &out), (6, &po), (7, &pml)];
        if let Some(t) = &tr {
            cb.push((8, t));
        }
        bgs.push((combine.clone(), bind_group(gpu, &combine, &cb), [hq, hd / 64, 1]));
    }
    Decode { out, trace: tr, bgs }
}

fn record(gpu: &Gpu, d: &Decode, reps: usize) -> wgpu::CommandBuffer {
    record_timed(gpu, d, reps, None)
}

fn record_timed(gpu: &Gpu, d: &Decode, reps: usize, qs: Option<&wgpu::QuerySet>) -> wgpu::CommandBuffer {
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    {
        let tw = qs.map(|q| wgpu::ComputePassTimestampWrites {
            query_set: q,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: tw,
        });
        for _ in 0..reps {
            for (k, bg, wg) in &d.bgs {
                pass.set_pipeline(&k.pipeline);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wg[0], wg[1], wg[2]);
            }
        }
    }
    enc.finish()
}

/// GPU time per repetition from pass timestamps (falls back to wall time without the feature).
fn gpu_time_us(gpu: &Gpu, d: &Decode, reps: usize) -> f64 {
    if !gpu.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        let t = Instant::now();
        gpu.queue.submit([record(gpu, d, reps)]);
        omnis_lens_core::plan::buffers::wait_bounded(&gpu.device).unwrap();
        return t.elapsed().as_secs_f64() * 1e6 / reps as f64;
    }
    let qs = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
        label: None,
        ty: wgpu::QueryType::Timestamp,
        count: 2,
    });
    let resolve = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let mut best = f64::MAX;
    for _ in 0..3 {
        let cb = record_timed(gpu, d, reps, Some(&qs));
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.resolve_query_set(&qs, 0..2, &resolve, 0);
        gpu.queue.submit([cb, enc.finish()]);
        let raw = buffers::read_bytes_blocking(&gpu.device, &gpu.queue, &resolve);
        let t: &[u64] = bytemuck::cast_slice(&raw);
        let ns = t[1].wrapping_sub(t[0]) as f64 * gpu.queue.get_timestamp_period() as f64;
        best = best.min(ns / 1e3 / reps as f64);
    }
    best
}

fn check_decode(hq: u32, hkv: u32, hd: u32, ctx: u32, gated: bool, trace: bool, chunk: Option<u32>) {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let ks = Kernels::new(&gpu);
    let max_ctx = ctx.next_multiple_of(64) + 64;
    let (g, hdu, hkvu) = ((hq / hkv) as usize, hd as usize, hkv as usize);
    let c = make_cache(&gpu, hkvu, hdu, max_ctx as usize, ctx as usize, 7 + ctx as u64);
    let qv = common::rand_f32((hq * hd) as usize, 3, 1.0);
    // Qwen3.5 layout: gate g[h] sits right after q[h] in a [q | gate] pair per head.
    let gv = common::rand_f32((hq * hd) as usize, 5, 3.0);
    let mut qg = vec![0f32; (2 * hq * hd) as usize];
    for h in 0..hq as usize {
        let n = hd as usize;
        qg[2 * h * n + n..2 * h * n + 2 * n].copy_from_slice(&gv[h * n..(h + 1) * n]);
    }
    let q = buffers::upload_f32(&gpu.device, "q", &qv);
    let gbuf = buffers::upload_f32(&gpu.device, "qg", &qg);
    // The decode plan's own policy (short contexts split into 32-position chunks too).
    let wg = hkv * (hq / hkv).div_ceil(4);
    let chunk = chunk.unwrap_or_else(|| chunk_for(ctx, max_ctx, wg, 128));
    let d = setup_decode(
        &gpu,
        &ks,
        hq,
        hkv,
        hd,
        ctx,
        max_ctx,
        chunk,
        trace,
        &q,
        gated.then_some(&gbuf),
        &c,
    );
    gpu.queue.submit([record(&gpu, &d, 1)]);
    let got = buffers::read_f32_blocking(&gpu.device, &gpu.queue, &d.out);
    let tr = d
        .trace
        .as_ref()
        .map(|t| buffers::read_f32_blocking(&gpu.device, &gpu.queue, t));
    let mut want = Vec::new();
    for h in 0..hq as usize {
        let gate = gated.then(|| &gv[h * hdu..(h + 1) * hdu]);
        let qh = &qv[h * hdu..(h + 1) * hdu];
        let (o, w) = attend(qh, &c, h / g, hkvu, hdu, ctx as usize, gate);
        want.extend(o);
        if let Some(tr) = &tr {
            let row = &tr[h * max_ctx as usize..][..ctx as usize];
            for (a, b) in row.iter().zip(&w) {
                assert!((*a as f64 - b).abs() < 1e-5, "trace weight {a} vs {b}");
            }
        }
    }
    let err = common::max_abs_diff(&got[..want.len()], &want);
    eprintln!("decode {hq}:{hkv} hd{hd} ctx{ctx} chunk{chunk}: max abs err {err:.2e}");
    assert!(err < 1e-4, "max abs err {err}");
}

#[test]
fn decode_gqa_14_2_hd64() {
    for ctx in [1, 255, 4096] {
        check_decode(14, 2, 64, ctx, false, false, None);
    }
    check_decode(14, 2, 64, 255, false, false, Some(32));
}

#[test]
fn decode_gqa_16_4_hd256_gated() {
    for ctx in [1, 255, 4096] {
        check_decode(16, 4, 256, ctx, true, false, None);
    }
    check_decode(16, 4, 256, 255, true, false, Some(64));
    check_decode(16, 4, 256, 4096, true, false, Some(256));
    // Short and partly filled chunks around the 4B's depth-2048 shape.
    for (ctx, chunk) in [(2049, 32), (2049, 128), (300, 256), (33, 32)] {
        check_decode(16, 4, 256, ctx, true, false, Some(chunk));
    }
}

#[test]
fn decode_gqa_8_2_hd256_gated() {
    for ctx in [1, 255, 4096] {
        check_decode(8, 2, 256, ctx, true, false, None);
    }
    check_decode(8, 2, 256, 255, true, false, Some(128));
}

#[test]
fn decode_trace_writes_the_softmax_row() {
    check_decode(8, 2, 256, 300, true, true, Some(64));
    check_decode(14, 2, 64, 1, false, true, None);
}

#[test]
fn decode_timing() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let ks = Kernels::new(&gpu);
    for (hq, hkv, hd, name) in [
        (8u32, 2u32, 256u32, "Qwen3.5-0.8B/2B"),
        (16, 4, 256, "Qwen3.5-4B/9B"),
        (14, 2, 64, "Qwen2.5-0.5B"),
    ] {
        // OIL_ATTN_TIMING_CTX picks the context (4096 by default).
        let ctx: u32 = std::env::var("OIL_ATTN_TIMING_CTX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4096);
        let max_ctx = ctx.next_multiple_of(64) + 64;
        let c = make_cache(&gpu, hkv as usize, hd as usize, max_ctx as usize, ctx as usize, 1);
        let q = buffers::upload_f32(&gpu.device, "q", &common::rand_f32((hq * hd) as usize, 2, 1.0));
        let mut line = format!("{name} {hq}:{hkv} hd{hd} ctx {ctx}:");
        for chunk in [64u32, 128, 256] {
            let d = setup_decode(&gpu, &ks, hq, hkv, hd, ctx, max_ctx, chunk, false, &q, None, &c);
            gpu.queue.submit([record(&gpu, &d, 5)]);
            omnis_lens_core::plan::buffers::wait_bounded(&gpu.device).unwrap();
            let us = gpu_time_us(&gpu, &d, 100);
            let partial_only = Decode {
                out: d.out.clone(),
                trace: None,
                bgs: vec![d.bgs[0].clone()],
            };
            let up = gpu_time_us(&gpu, &partial_only, 100);
            let wgs = ctx.div_ceil(chunk) * hkv * (hq / hkv).div_ceil(4);
            line += &format!(" chunk {chunk} ({wgs} wg) {us:.1} us (partial {up:.1});");
        }
        eprintln!("{line}");
    }
}

/// The prefill kernels this device runs at head dim `hd`: attention_prefill always, and
/// attention_prefill_coop8 (with its 4-heads-a-workgroup grid) where `Caps::coopmat8` is set.
fn prefill_kernels(gpu: &Gpu, hq: u32, hd: u32) -> Vec<(Variant, u32)> {
    let plain = Variant::new("attention_prefill", "main").constant("HD", hd as f64);
    let mut v = vec![(plain, 1)];
    if gpu.caps.coopmat8 && hd == 256 && hq.is_multiple_of(4) {
        v.push((Variant::new("attention_prefill_coop8", "main"), 4));
    }
    v
}

/// attention_prefill holds 1e-4. The coop8 kernel rounds q * scale and the softmax weights to
/// f16 for the matrix units (the reference rounds neither): up to 1e-4 on the M2 here.
const COOP8_TOL: f32 = 5e-4;

fn check_prefill(hq: u32, hkv: u32, hd: u32, pos0: u32, t: u32, gated: bool) {
    check_prefill_ctx(hq, hkv, hd, pos0, t, gated, (pos0 + t).next_multiple_of(64));
}

/// As [`check_prefill`] with the cache `max_ctx` positions long (coop8 clamps blocks to it).
fn check_prefill_ctx(hq: u32, hkv: u32, hd: u32, pos0: u32, t: u32, gated: bool, max_ctx: u32) {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let ks = Kernels::new(&gpu);
    let total = pos0 + t;
    let (hkvu, hdu, g) = (hkv as usize, hd as usize, (hq / hkv) as usize);
    let c = make_cache(&gpu, hkvu, hdu, max_ctx as usize, total as usize, 11);
    let n = (t * hq * hd) as usize;
    let qv = common::rand_f32(n, 12, 1.0);
    let gv = common::rand_f32(n, 13, 3.0);
    // attention_prefill Params: n_tokens, pos0, max_ctx, Hq, Hkv, gate_off, gate_tok_stride,
    // gate_head_stride, has_gate, scale, pad, pad.
    let scale = (1.0 / (hd as f32).sqrt()).to_bits();
    let p = [
        t,
        pos0,
        max_ctx,
        hq,
        hkv,
        0,
        hq * hd,
        hd,
        gated as u32,
        scale,
        0,
        0,
    ];
    let params = buffers::Params::new(&gpu.device, "p", 48);
    params.write(&gpu.queue, &p);
    let q = buffers::upload_f32(&gpu.device, "q", &qv);
    let gbuf = buffers::upload_f32(&gpu.device, "g", &gv);
    let mut want = Vec::with_capacity(n);
    for tok in 0..t as usize {
        for h in 0..hq as usize {
            let r = (tok * hq as usize + h) * hdu;
            let gate = gated.then(|| &gv[r..r + hdu]);
            let ctx = pos0 as usize + tok + 1;
            want.extend(attend(&qv[r..r + hdu], &c, h / g, hkvu, hdu, ctx, gate).0);
        }
    }
    for (v, heads) in prefill_kernels(&gpu, hq, hd) {
        let k = ks.get(&v).unwrap();
        let out = buffers::storage(&gpu.device, "out", (n * 4) as u64);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        buffers::dispatch_once(
            &gpu.device,
            &mut enc,
            &k,
            &[&params.buffer, &q, &c.k, &c.v, &gbuf, &out],
            [t.div_ceil(8), hq / heads, 1],
        );
        gpu.queue.submit([enc.finish()]);
        let got = buffers::read_f32_blocking(&gpu.device, &gpu.queue, &out);
        let err = common::max_abs_diff(&got[..n], &want);
        let name = &v.kernel;
        eprintln!("{name} {hq}:{hkv} hd{hd} pos0 {pos0} T {t} ctx {max_ctx}: max abs err {err:.2e}");
        let tol = if heads == 4 { COOP8_TOL } else { 1e-4 };
        assert!(err < tol, "{name}: max abs err {err}");
    }
}

#[test]
fn prefill_causal_matches_cpu() {
    check_prefill(14, 2, 64, 0, 37, false);
    check_prefill(16, 4, 256, 20, 29, true);
    check_prefill(8, 2, 256, 0, 1, true);
    // The 0.8B's shape past the first key step, and a cache whose end isn't a multiple of 8.
    check_prefill(8, 2, 256, 70, 45, true);
    check_prefill_ctx(8, 2, 256, 30, 13, false, 43);
}
