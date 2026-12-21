//! The decode attention combine folded into quantize_x (quantize_x COMBINE) against the
//! separate `combine` dispatch followed by plain quantize_x: the same bits in the attention
//! output and in its int8 copy, in one pass (short context) and split (long context), with the
//! combine off (plain decode) and with it forced back on before the fused kernel, as a traced
//! token runs it.

mod common;

use omnis_lens_core::device::Gpu;
use omnis_lens_core::kernels::{Kernels, Variant};
use omnis_lens_core::plan::buffers;
use omnis_lens_core::plan::graph::{Bind, Dispatch, Grid, Node, Params, Step, pod_bytes};
use omnis_lens_core::plan::ops::Emit;
use omnis_lens_core::plan::ops_mixer::{AttnIo, max_chunks, rope_table};
use omnis_lens_core::plan::program::Program;

const NQ: u32 = 16;
const NKV: u32 = 4;
const HD: u32 = 256;
const MAX_CTX: u32 = 2112;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// combine, then plain quantize_x of its output.
    Separate,
    /// The fold, as plain decode runs it (combine skipped).
    Folded,
    /// The fold with the combine forced back on, as a traced token runs it.
    FoldedCombineOn,
}

/// Runs decode attention at `pos` (Qwen3.5 shape: q/k norm, [q | gate] pairs) and quantize_x of
/// its output; returns the f32 output and the int8 copy as raw bytes.
fn run(gpu: &Gpu, mode: Mode, pos: u32, cache0: &(Vec<u8>, Vec<u8>)) -> (Vec<u8>, Vec<u8>) {
    let dev = &gpu.device;
    let (k_off, v_off) = (NQ * 2 * HD, NQ * 2 * HD + NKV * HD);
    let proj_len = (v_off + NKV * HD) as usize;
    let proj = buffers::upload_f32(dev, "proj", &common::rand_f32(proj_len, 7, 2.0));
    let cs = buffers::upload_f32(dev, "cs", &rope_table(1e7, 64, MAX_CTX));
    let qn = buffers::upload_f32(dev, "qn", &common::rand_f32(HD as usize, 8, 1.0));
    let kn = buffers::upload_f32(dev, "kn", &common::rand_f32(HD as usize, 9, 1.0));
    let kc = buffers::storage_init(dev, "kc", &cache0.0);
    let vc = buffers::storage_init(dev, "vc", &cache0.1);
    let q_rot = buffers::storage(dev, "q_rot", (NQ * HD * 4) as u64);
    let out = buffers::storage(dev, "out", (NQ * HD * 4) as u64);
    let chunks = max_chunks(MAX_CTX) as u64;
    let part_o = buffers::storage(dev, "part_o", NQ as u64 * chunks * HD as u64 * 4);
    let part_ml = buffers::storage(dev, "part_ml", NQ as u64 * chunks * 8);
    let k = NQ * HD;
    let xq = buffers::storage(dev, "xq", (k as u64 / 16 + k as u64 / 32) * 16);
    let io = AttnIo {
        n_q: NQ,
        n_kv: NKV,
        head_dim: HD,
        n_rot: 64,
        max_ctx: MAX_CTX,
        eps: 1e-6,
        cs: &cs,
        q: (&proj, 0, 0),
        q_head_stride: 2 * HD,
        k: (&proj, k_off, 0),
        v: (&proj, v_off, 0),
        qk_norm: Some((&qn, &kn)),
        gate_off: Some(HD),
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
    if mode == Mode::Separate {
        let kernel = ks
            .get(&Variant::new("quantize_x", "main").define("QX_VEC"))
            .unwrap();
        e.g.push(Dispatch {
            label: "quantize_x".into(),
            layer: None,
            kernel,
            params: Params::Static(pod_bytes(&[k, 0, 0, 0])),
            binds: vec![(1, Bind::whole(&out)), (2, Bind::whole(&xq))],
            grid: Grid::Fixed([k.div_ceil(1024), 1, 1]),
        });
    } else {
        assert!(e.fold_attn_combine(&out, &xq), "the fold applies");
        assert!(!e.fold_attn_combine(&out, &xq), "and only once");
        if mode == Mode::FoldedCombineOn {
            // What swap_trace_kernels does (it also clears write_final, which only matters in one
            // pass; this mode runs split contexts only).
            for n in &mut e.g.nodes {
                if let Node::Dispatch(d) = n
                    && d.label.ends_with("attention_decode combine")
                {
                    d.grid = Grid::Fixed([NQ, HD / 64, 1]);
                }
            }
        }
    }
    let labels: Vec<String> = e.g.dispatches().map(|d| d.label.clone()).collect();
    assert!(
        labels.iter().any(|l| l.ends_with("attention_decode combine")),
        "{labels:?}"
    );
    let prog = Program::new(dev, &gpu.queue, e.g).unwrap();
    let step = Step::decode(pos);
    prog.write_params(&gpu.queue, &step);
    let mut enc = dev.create_command_encoder(&Default::default());
    let n = prog.record(&mut enc, &step);
    gpu.queue.submit([enc.finish()]);
    let split = pos >= 32;
    let want = match mode {
        Mode::Separate => 2 + split as u32,
        Mode::Folded => 2,
        Mode::FoldedCombineOn => 3,
    };
    assert_eq!(n, want, "dispatches at pos {pos}");
    (
        buffers::read_bytes_blocking(dev, &gpu.queue, &out),
        buffers::read_bytes_blocking(dev, &gpu.queue, &xq),
    )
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

#[test]
fn folded_combine_gives_the_same_bits() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    if !Kernels::new(&gpu).base_defines().contains("SUBGROUPS") {
        eprintln!("no subgroups: the fold is never offered");
        return;
    }
    let halves = (NKV * MAX_CTX * HD) as usize;
    for pos in [0u32, 20, 40, 300, 511, 2047] {
        let cache0 = (
            f16_fill(halves, 21 + pos as u64),
            f16_fill(halves, 22 + pos as u64),
        );
        let a = run(&gpu, Mode::Separate, pos, &cache0);
        let b = run(&gpu, Mode::Folded, pos, &cache0);
        assert!(a.0 == b.0, "pos {pos}: folded attention output differs");
        assert!(a.1 == b.1, "pos {pos}: folded int8 copy differs");
        if pos >= 32 {
            let c = run(&gpu, Mode::FoldedCombineOn, pos, &cache0);
            assert!(a.0 == c.0, "pos {pos}: combine-on output differs");
            assert!(a.1 == c.1, "pos {pos}: combine-on int8 copy differs");
        }
        eprintln!("pos {pos}: same bits");
    }
}
