//! embed_gather (T035, embedding part): gathers token rows of every weight type into f32,
//! reading the token ids from a GPU buffer, against the CPU dequantiser.

mod common;
mod quantref;

use omnis_lens_core::plan::buffers;
use quantref::harness::{self, Path};
use quantref::{QType, dequant_row, random_weights, rel_err};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    k: u32,
    tok_index: u32,
    out_off: u32,
    pad: u32,
}

/// Gathers `toks` from a `vocab` x `k` table and checks every element.
fn gather(gpu: &omnis_lens_core::device::Gpu, t: QType, vocab: usize, k: usize, toks: &[u32]) {
    let table = random_weights(t, vocab, k, (vocab + k) as u64);
    let rb = t.row_bytes(k);
    let pipe = harness::pipe(gpu, "embed_gather", &[t.define()], Path::Device, &[]);
    let dev = &gpu.device;
    // A junk id first, so tok_index = 1 is exercised; output starts at offset 7.
    let mut ids = vec![u32::MAX];
    ids.extend_from_slice(toks);
    let tok = buffers::upload_u32(dev, "tok", &ids);
    let off = 7usize;
    let y = buffers::upload_f32(dev, "y", &vec![-9.0; off + toks.len() * k + 3]);
    let w = buffers::storage_init(dev, "embd", &table);
    let p = buffers::Params::new(dev, "p", 16);
    p.write(
        &gpu.queue,
        &Params {
            k: k as u32,
            tok_index: 1,
            out_off: off as u32,
            pad: 0,
        },
    );
    let grid = [(k as u32).div_ceil(256), toks.len() as u32, 1];
    harness::run(gpu, &pipe, &[(0, &p.buffer), (1, &tok), (2, &y), (3, &w)], grid);
    let got = harness::read(gpu, &y);
    assert!(
        got[..off].iter().all(|v| *v == -9.0),
        "{t:?}: wrote before out_off"
    );
    assert!(
        got[off + toks.len() * k..].iter().all(|v| *v == -9.0),
        "{t:?}: wrote past the end"
    );
    for (j, &id) in toks.iter().enumerate() {
        let id = id as usize;
        let want = dequant_row(t, &table[id * rb..(id + 1) * rb], k);
        let g = &got[off + j * k..off + (j + 1) * k];
        let e = rel_err(g, &want);
        assert!(e <= 1e-5, "{t:?} K={k} token {id}: error {e}");
    }
}

const TYPES: [QType; 7] = [
    QType::Q4K,
    QType::Q5K,
    QType::Q6K,
    QType::Q80,
    QType::F32,
    QType::F16,
    QType::BF16,
];

#[test]
fn embed_gather_matches_reference_for_every_type() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    for t in TYPES {
        // One row, K a single block; then several tokens at the 4B and 9B hidden sizes.
        gather(&gpu, t, 3, t.block_len().max(2), &[2]);
        gather(&gpu, t, 40, 2560, &[0, 39, 17, 17]);
        gather(&gpu, t, 12, 4096, &[11, 5]);
    }
}

#[test]
fn embed_gather_reaches_the_last_row_of_a_full_vocab() {
    let Some(gpu) = common::gpu_or_skip() else { return };
    // 248320 rows, as in Qwen3.5's vocab; K cut to one block to keep the table small.
    for t in [QType::Q6K, QType::Q4K, QType::Q80] {
        gather(&gpu, t, 248_320, t.block_len(), &[248_319, 0, 131_072]);
    }
}
