//! Lossless load-time repack of Q6_K weights into word-aligned block pairs (`Q6P`).
//!
//! A Q6_K block is 210 bytes (`ql[128] qh[64] scales[16] d:f16`), so every odd block of a row
//! starts two bytes into a word and the kernels read each of its words as two aligned loads and
//! a funnel shift. The repack stores each pair of blocks (2p, 2p + 1) of a row as one 420-byte
//! unit with the fields of both blocks side by side:
//!
//! | bytes      | field              |
//! |------------|--------------------|
//! | 0..128     | `ql` of block 2p   |
//! | 128..256   | `ql` of block 2p+1 |
//! | 256..320   | `qh` of block 2p   |
//! | 320..384   | `qh` of block 2p+1 |
//! | 384..400   | scales of 2p       |
//! | 400..416   | scales of 2p+1     |
//! | 416..418   | `d` of 2p          |
//! | 418..420   | `d` of 2p+1        |
//!
//! Same bytes, same size, same row stride (rows stay `K / 256 * 210` bytes), so slices, row
//! offsets and VRAM are unchanged; only where a byte sits inside a row moves. With an even block
//! count per row every row starts on a word, so every field of every block is word-aligned.
//! It needs an even block count (K a multiple of 512); a model with any Q6_K matrix of odd
//! block count keeps the raw layout everywhere, since the layout is one kernel define (`Q6P`)
//! for every kernel that reads Q6_K: gemv_q6k, quant_dequant (lens_topk, embed_gather) and
//! matmul_dequant (prefill).
//!
//! `OIL_Q6K_REPACK=0` keeps the raw GGUF layout (for A/B runs).

use super::buffers::Pack;

/// Bytes in one raw Q6_K block.
pub const BLOCK: usize = 210;
/// Weights in one Q6_K block.
pub const BLOCK_LEN: u64 = 256;
/// The kernel define that selects the repacked layout.
pub const DEFINE: &str = "Q6P";

/// Where each raw field of block j (0 or 1) of a pair goes: (raw start, length, packed start).
const fn fields(j: usize) -> [(usize, usize, usize); 4] {
    [
        (0, 128, 128 * j),
        (128, 64, 256 + 64 * j),
        (192, 16, 384 + 16 * j),
        (208, 2, 416 + 2 * j),
    ]
}

/// The upload-time form of [`pack_into`], a block pair at a time.
pub const PACK: Pack<'static> = Pack {
    f: &pack_into,
    unit: 2 * BLOCK,
};

/// Whether the repack is switched on (`OIL_Q6K_REPACK`, default on).
pub fn enabled() -> bool {
    std::env::var("OIL_Q6K_REPACK").map_or(true, |v| v.trim() != "0")
}

/// Whether a Q6_K matrix with rows of `k` weights can take the paired layout.
pub fn fits(k: u64) -> bool {
    k.is_multiple_of(2 * BLOCK_LEN)
}

/// Repacks whole rows of raw Q6_K blocks (`k` weights a row) into the paired layout.
/// Panics if `k` doesn't [`fits`] or `raw` isn't whole rows.
pub fn pack(raw: &[u8], k: u64) -> Vec<u8> {
    assert!(fits(k), "Q6P needs K a multiple of 512, not {k}");
    let mut out = vec![0u8; raw.len()];
    pack_into(raw, &mut out);
    out
}

/// [`pack`] into `out` (same length as `raw`, whole rows of an even block count).
pub fn pack_into(raw: &[u8], out: &mut [u8]) {
    let pair = 2 * BLOCK;
    assert!(
        raw.len().is_multiple_of(pair),
        "Q6P: {} bytes is not whole block pairs",
        raw.len()
    );
    assert_eq!(raw.len(), out.len(), "Q6P: output length");
    for (src, dst) in raw.chunks_exact(pair).zip(out.chunks_exact_mut(pair)) {
        for j in 0..2 {
            let b = &src[j * BLOCK..(j + 1) * BLOCK];
            for (from, len, to) in fields(j) {
                dst[to..to + len].copy_from_slice(&b[from..from + len]);
            }
        }
    }
}

/// The inverse of [`pack`] (tests and CPU readers).
pub fn unpack(packed: &[u8]) -> Vec<u8> {
    let pair = 2 * BLOCK;
    assert!(
        packed.len().is_multiple_of(pair),
        "Q6P: {} bytes is not whole block pairs",
        packed.len()
    );
    let mut out = vec![0u8; packed.len()];
    for (src, dst) in packed.chunks_exact(pair).zip(out.chunks_exact_mut(pair)) {
        for j in 0..2 {
            let b = &mut dst[j * BLOCK..(j + 1) * BLOCK];
            for (from, len, to) in fields(j) {
                b[from..from + len].copy_from_slice(&src[to..to + len]);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_moves_every_byte_once_and_unpack_restores_it() {
        let raw: Vec<u8> = (0..BLOCK * 6).map(|i| (i * 7 + i / 251) as u8).collect();
        let p = pack(&raw, 512);
        assert_eq!(p.len(), raw.len());
        assert_ne!(p, raw);
        assert_eq!(unpack(&p), raw);
        // Block 1's d sits at 418, its ql at 128.
        assert_eq!(p[418..420], raw[BLOCK + 208..BLOCK + 210]);
        assert_eq!(p[128..256], raw[BLOCK..BLOCK + 128]);
        assert_eq!(p[384..400], raw[192..208]);
    }

    #[test]
    fn only_even_block_rows_fit() {
        assert!(fits(2560));
        assert!(fits(9216));
        assert!(!fits(256 * 3));
    }
}
