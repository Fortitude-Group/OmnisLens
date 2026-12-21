//! Decode attention with the rope folded in (`attention_decode` ROPE) against the separate
//! `rope` dispatch followed by the plain partial: the same outputs and the same cache rows, for
//! Qwen3.5 (q/k norm, partial rotation, [q | gate] pairs) and Qwen2 (no norm, no gate) shapes, in
//! one pass (short context) and split with a combine (long context).

mod common;

use omnis_lens_core::device::Gpu;
use omnis_lens_core::kernels::Kernels;
use omnis_lens_core::plan::buffers;
use omnis_lens_core::plan::graph::Step;
use omnis_lens_core::plan::ops::Emit;
use omnis_lens_core::plan::ops_mixer::{AttnIo, max_chunks, rope_table};
use omnis_lens_core::plan::program::Program;

struct Shape {
    nq: u32,
    nkv: u32,
    hd: u32,
    n_rot: u32,
    qwen35: bool,
}

struct Outs {
    out: Vec<f32>,
    k: Vec<u8>,
    v: Vec<u8>,
}

/// Builds the decode attention for `s` (rope fused or not), runs it at position `pos` over a cache
/// pre-filled with `cache0`, and reads the output and both caches back.
fn run(gpu: &Gpu, s: &Shape, fused: bool, pos: u32, max_ctx: u32, cache0: &(Vec<u8>, Vec<u8>)) -> Outs {
    let dev = &gpu.device;
    let (nq, nkv, hd) = (s.nq, s.nkv, s.hd);
    // proj = [q (| gate) per head, k, v], as the decode GEMV writes it.
    let q_stride = if s.qwen35 { 2 * hd } else { hd };
    let (k_off, v_off) = (nq * q_stride, nq * q_stride + nkv * hd);
    let proj_len = (v_off + nkv * hd) as usize;
    let proj = buffers::upload_f32(dev, "proj", &common::rand_f32(proj_len, 7, 2.0));
    // The unfused path: the emitter keeps the rope dispatch when k and v live in another buffer
    // than q, so it gets a copy of `proj` for them.
    let proj2 = buffers::storage(dev, "proj2", proj_len as u64 * 4);
    let cs = buffers::upload_f32(dev, "cs", &rope_table(1e7, s.n_rot, max_ctx));
    let qn = buffers::upload_f32(dev, "qn", &common::rand_f32(hd as usize, 8, 1.0));
    let kn = buffers::upload_f32(dev, "kn", &common::rand_f32(hd as usize, 9, 1.0));
    let kc = buffers::storage_init(dev, "kc", &cache0.0);
    let vc = buffers::storage_init(dev, "vc", &cache0.1);
    let q_rot = buffers::storage(dev, "q_rot", (nq * hd * 4) as u64);
    let out = buffers::storage(dev, "out", (nq * hd * 4) as u64);
    let chunks = max_chunks(max_ctx) as u64;
    let part_o = buffers::storage(dev, "part_o", nq as u64 * chunks * hd as u64 * 4);
    let part_ml = buffers::storage(dev, "part_ml", nq as u64 * chunks * 8);
    let kv = if fused { &proj } else { &proj2 };
    let io = AttnIo {
        n_q: nq,
        n_kv: nkv,
        head_dim: hd,
        n_rot: s.n_rot,
        max_ctx,
        eps: 1e-6,
        cs: &cs,
        q: (&proj, 0, 0),
        q_head_stride: q_stride,
        k: (kv, k_off, 0),
        v: (kv, v_off, 0),
        qk_norm: s.qwen35.then_some((&qn, &kn)),
        gate_off: s.qwen35.then_some(hd),
        q_rot: &q_rot,
        kcache: &kc,
        vcache: &vc,
        out: &out,
        part_o: &part_o,
        part_ml: &part_ml,
    };
    let ks = Kernels::new(gpu);
    let mut e = Emit::new(&ks);
    e.attention(&io, false).unwrap();
    let labels: Vec<String> = e.g.dispatches().map(|d| d.label.clone()).collect();
    assert_eq!(labels.iter().any(|l| l == "rope"), !fused, "{labels:?}");
    let prog = Program::new(dev, &gpu.queue, e.g).unwrap();
    let step = Step::decode(pos);
    prog.write_params(&gpu.queue, &step);
    let mut enc = dev.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(&proj, 0, &proj2, 0, proj_len as u64 * 4);
    prog.record(&mut enc, &step);
    gpu.queue.submit([enc.finish()]);
    Outs {
        out: buffers::read_f32_blocking(dev, &gpu.queue, &out),
        k: buffers::read_bytes_blocking(dev, &gpu.queue, &kc),
        v: buffers::read_bytes_blocking(dev, &gpu.queue, &vc),
    }
}

/// Random finite f16 values (mantissa noise under a small exponent), as little-endian bytes.
fn f16_fill(halves: usize, seed: u64) -> Vec<u8> {
    common::rand_f32(halves, seed, 1.0)
        .iter()
        .flat_map(|x| {
            let sign = if *x < 0.0 { 0x8000u16 } else { 0 };
            (0x3000u16 | ((x.abs() * 1023.0) as u16 & 0x3ff) | sign).to_le_bytes()
        })
        .collect()
}

fn check(s: Shape) {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let max_ctx = 2112;
    let halves = (s.nkv * max_ctx * s.hd) as usize;
    for pos in [0u32, 200, 255, 300, 2047] {
        let cache0 = (
            f16_fill(halves, 11 + pos as u64),
            f16_fill(halves, 12 + pos as u64),
        );
        let a = run(&gpu, &s, false, pos, max_ctx, &cache0);
        let b = run(&gpu, &s, true, pos, max_ctx, &cache0);
        let n = (s.nq * s.hd) as usize;
        let err = common::max_abs_diff(&a.out[..n], &b.out[..n]);
        eprintln!("{}:{} hd{} pos {pos}: max abs diff {err:.2e}", s.nq, s.nkv, s.hd);
        assert!(err < 1e-4, "pos {pos}: out differs by {err}");
        // The appended rows may differ in the last f16 bit (reduction order of the k norm).
        let close = |x: &[u8], y: &[u8], what: &str| {
            let (x, y): (&[u16], &[u16]) = (bytemuck::cast_slice(x), bytemuck::cast_slice(y));
            let bad = x
                .iter()
                .zip(y)
                .filter(|(p, q)| (**p as i32 - **q as i32).abs() > 1)
                .count();
            assert_eq!(
                bad, 0,
                "pos {pos}: {bad} {what} cache halves differ by more than 1 ulp"
            );
        };
        close(&a.k, &b.k, "k");
        close(&a.v, &b.v, "v");
    }
}

#[test]
fn rope_fused_matches_separate_rope_qwen35() {
    check(Shape {
        nq: 8,
        nkv: 2,
        hd: 256,
        n_rot: 64,
        qwen35: true,
    });
}

#[test]
fn rope_fused_matches_separate_rope_qwen2() {
    check(Shape {
        nq: 14,
        nkv: 2,
        hd: 64,
        n_rot: 64,
        qwen35: false,
    });
}

/// The 4B's decode attention as the graph runs it (rope folded into the partial, the combine
/// folded into quantize_x of the output) at several positions: wall time a step over 200 steps
/// in one submit, best of 3. `OIL_ATTN_*` knobs pick the variant. Ignored: it's a measurement.
#[test]
#[ignore]
fn rope_fold_decode_timing() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    let dev = &gpu.device;
    let (nq, nkv, hd, max_ctx) = (16u32, 4u32, 256u32, 4160u32);
    let (k_off, v_off) = (nq * 2 * hd, nq * 2 * hd + nkv * hd);
    let proj_len = (v_off + nkv * hd) as usize;
    let proj = buffers::upload_f32(dev, "proj", &common::rand_f32(proj_len, 7, 2.0));
    let cs = buffers::upload_f32(dev, "cs", &rope_table(1e7, 64, max_ctx));
    let qn = buffers::upload_f32(dev, "qn", &common::rand_f32(hd as usize, 8, 1.0));
    let kn = buffers::upload_f32(dev, "kn", &common::rand_f32(hd as usize, 9, 1.0));
    let halves = (nkv * max_ctx * hd) as usize;
    let kc = buffers::storage_init(dev, "kc", &f16_fill(halves, 11));
    let vc = buffers::storage_init(dev, "vc", &f16_fill(halves, 12));
    let q_rot = buffers::storage(dev, "q_rot", (nq * hd * 4) as u64);
    let out = buffers::storage(dev, "out", (nq * hd * 4) as u64);
    let chunks = max_chunks(max_ctx) as u64;
    let part_o = buffers::storage(dev, "part_o", nq as u64 * chunks * hd as u64 * 4);
    let part_ml = buffers::storage(dev, "part_ml", nq as u64 * chunks * 8);
    let k = nq * hd;
    let xq = buffers::storage(dev, "xq", (k as u64 / 16 + k as u64 / 32) * 16);
    let io = AttnIo {
        n_q: nq,
        n_kv: nkv,
        head_dim: hd,
        n_rot: 64,
        max_ctx,
        eps: 1e-6,
        cs: &cs,
        q: (&proj, 0, 0),
        q_head_stride: 2 * hd,
        k: (&proj, k_off, 0),
        v: (&proj, v_off, 0),
        qk_norm: Some((&qn, &kn)),
        gate_off: Some(hd),
        q_rot: &q_rot,
        kcache: &kc,
        vcache: &vc,
        out: &out,
        part_o: &part_o,
        part_ml: &part_ml,
    };
    let ks = Kernels::new(&gpu);
    let mut e = Emit::new(&ks);
    e.attention(&io, false).unwrap();
    let folded = e.fold_attn_combine(&out, &xq);
    let prog = Program::new(dev, &gpu.queue, e.g).unwrap();
    let mut line = format!("4B attention (fold {folded}):");
    for pos in [600u32, 1100, 2080, 2600, 4095] {
        let step = Step::decode(pos);
        prog.write_params(&gpu.queue, &step);
        let mut best = f64::MAX;
        for _ in 0..4 {
            let mut enc = dev.create_command_encoder(&Default::default());
            for _ in 0..200 {
                prog.record(&mut enc, &step);
            }
            let t = std::time::Instant::now();
            gpu.queue.submit([enc.finish()]);
            buffers::wait_bounded(dev).unwrap();
            best = best.min(t.elapsed().as_secs_f64() * 1e6 / 200.0);
        }
        line += &format!(" pos {pos} {best:.1} us;");
    }
    eprintln!("{line}");
}
