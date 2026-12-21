# Decode round 4: Q6_K weights repacked into word-aligned block pairs (lane J4)

RTX 3080 Ti, Vulkan, 2026-12-20, evening. Qwen3.5 4B Q4_K_M. Per-op times are `profile_decode`
timestamps at depth 2048 (µs a token, summed over layers); end to end is `oil bench --runs 5`.
Every GPU run held the shared lock; other lanes were building and benching between runs.

## Why Q6_K was slower than Q4_K

A Q6_K block is 210 bytes (`ql[128] qh[64] scales[16] d:f16`). 210 isn't a multiple of 4, so
every odd block of a row starts two bytes into a word. gemv_q6k therefore read every word as two
aligned loads plus a funnel shift (`qc_funnel`), even for the even blocks where the shift is zero,
since the shift is a runtime value. The 8-weight task path (Q6W8, the LM head and `ffn_down`)
read three words for every two it used. Q4_K blocks (144 bytes) are already word-aligned.

Before this change the three Q6_K GEMVs sat above the line every Q4_K GEMV fits (8.65 µs +
bytes / 802 GB/s, decode-round3-gemv-bw.md):

| op | dispatches | MB a dispatch | line, µs a token | measured, µs a token |
|---|---:|---:|---:|---:|
| `lm_head` (`token_embd`, tied) | 1 | 522.5 | 660 | 662-696 |
| `ffn_down` (K = 9216) | 16 | 19.4 | 525 | 543-568 |
| `q_gate_k_v` (the Q6_K V rows) | 8 | 2.2 | 91 | 100-114 |

## The layout (`plan/repack.rs`, define `Q6P`)

At load, each pair of blocks (2p, 2p + 1) of a row becomes one 420-byte unit with the two
blocks' fields side by side:

    0..128 ql(2p) | 128..256 ql(2p+1) | 256..320 qh(2p) | 320..384 qh(2p+1)
    384..400 sc(2p) | 400..416 sc(2p+1) | 416..418 d(2p) | 418..420 d(2p+1)

Same bytes, same tensor size, same row stride (`K / 256 * 210`), so slices, row offsets and VRAM
don't change. With an even block count per row (K a multiple of 512: every Qwen3.5 shape) every
row starts on a word, so every field of every block is word-aligned and each word is one load.
The repack is written straight into the mapped upload buffer a 4 MiB chunk at a time
(`buffers::GpuTensor::upload_with`), so the host never holds a second copy of the tensor
(this matters in the browser, which already holds the whole file).

Who reads Q6_K weight buffers, and so needs the layout (checked by grep over every kernel; only
these three files compute Q6_K block addresses):

- `gemv_q6k.wgsl`: decode GEMVs, and the trace's full lens (`trace/lens.rs` reuses it).
- `quant_dequant.wgsl`: `embed_gather` (the 4B's `token_embd` is Q6_K and is also its LM head)
  and `lens_topk`.
- `matmul_dequant.wgsl`: every prefill matmul (`matmul_quant`, `matmul_coop`, `matmul_coop8`).

So the layout is one define for all of them: `GpuWeights::load` repacks every Q6_K matrix when
all of them fit (and there is at least one), sets `GpuWeights::q6_repacked`, and the session
(and `profile_decode`) add `Q6P` to the kernels' base defines. A model with any odd-block Q6_K
matrix keeps the raw layout everywhere. The 0.8B (F32 + Q8_0 only, checked from its GGUF header)
has no Q6_K tensor and is untouched. `OIL_Q6K_REPACK=0` keeps the raw layout (A/B).

## Bit-exactness

The arithmetic is unchanged: the same words reach the same unpacking code in the same order;
only the address each word comes from differs. `tests/kernel_gemv_q6k.rs` runs each kernel twice,
over the raw blocks and over `repack::pack` of them with `Q6P`, and asserts the outputs are the
same bits, on both device paths (subgroups/f16 and the shared-memory fallback):

- gemv_q6k on the LM head at its real shape (248320 x 2560): XQ8 with Q6W8 NR4 RS2 (as decode
  runs it) and 4-weight tasks; f32 x with the fused norm, RS2 and not.
- `ffn_down` (2560 x 9216): XQ8 Q6W8 NR4 96 threads ACCUM YPRE (as decode runs it), XQ8 NR2,
  f32 x ACCUM at 64 and 256 threads.
- V rows (1024 x 2560): four segments in MULTI bindings at shuffled weight rows, fused norm,
  XQ8 NR2 and f32 x at RS1/RS2.
- matmul_quant (both paths) and matmul_coop (64 and 128 tiles), K = 9216 and 2560, row offset,
  ACCUM.
- embed_gather (quant_dequant) over a K = 2560 table, odd and even blocks and the last row.

End to end, `graph_qwen35`'s 4B tests (f32 and int8 activations, against the CPU reference,
layer by layer) print the same error for every layer and the logits with `OIL_Q6K_REPACK=0`
and with the repack on: the 4B reads its Q6_K `token_embd` through embed_gather and as the
LM head, so this covers the whole decode path. The 0.8B graph, batched prefill, session,
plan_decode, lens and matmul tests all pass.

The test is sensitive: breaking the odd block's `d` half-word select fails it at element 0. The
existing reference tests (raw layout) still pass, and `repack` has unit tests for the byte moves.

## Per op (timestamps, µs a token, depth 2048)

Four rounds, `OIL_Q6K_REPACK` alternated in one binary:

| op | raw | Q6P |
|---|---|---|
| `gemv_q6k lm_head` | 674 / 662 / 696 / 676 | 649 / 646 / 653 / 651 |
| `gemv_q6k ffn_down` | 546 / 568 / 554 / 544 | 525 / 519 / 541 / 531 |
| `gemv_q6k q_gate_k_v` | 114 / 100 / 103 / 105 | 94 / 92 / 99 / 98 |
| all Q6_K | 1334 / 1330 / 1353 / 1325 | 1268 / 1257 / 1292 / 1280 |
| untimed tok/s | 211.7 / 214.9 / 211.2 / 210.9 | 181.3* / 108.8* / 214.0 / 213.9 |

About 60 µs a token off the Q6_K GEMVs, and all three now sit on the Q4_K line above (660 / 525 /
91 µs): Q6_K no longer costs more per byte than Q4_K. What's left is the per-dispatch intercept
every GEMV pays, which isn't a Q6_K problem.

\* Two early Q6P runs had untimed rates of 181 and 109 tok/s while their own `--bench` runs in
the same process read 219-220 tok/s and their per-op timestamps were the fast ones. I didn't find
the cause; it didn't repeat in the two later
rounds, and `oil bench` never showed it.

Shapes re-tried with Q6P on (one run each, µs a token): Q6W8 for the V rows (`OIL_Q6K_WIDE=1`)
109 against 92; `OIL_Q6K_LONG=0` (`ffn_down` back to 4-weight tasks, NR2, 64 threads) 517
against 519, a wash, so round 3's shape stays; NR4 for every Q6_K GEMV 1303 against 1257 total.
No tuning change.

## End to end (`oil bench qwen3.5:4b --runs 5`, alternated)

| `OIL_Q6K_REPACK` | decode d0 | d512 | d2048 | prefill d0 | d512 | d2048 |
|---|---|---|---|---|---|---|
| 0 | 218.6 | 214.3 | 211.9 | 1812 | 1609 | 1109 |
| 1 | 221.6 | 218.0 | 214.9 | 1804 | 1597 | 1104 |
| 0 | 195.3 ± 22 | 214.0 | 212.6 | 1799 | 1598 | 1106 |
| 1 | 221.9 | 217.5 | 215.3 | 1811 | 1595 | 1103 |

Decode +1.4 to +1.7 % at every depth, both rounds (the 195.3 ± 22 is one disturbed run among
five). Prefill is flat within run-to-run spread (the Q6P address arithmetic in matmul_dequant is
a few integer ops a weight fetch, against loads that no longer straddle words).

The 0.8B has no Q6_K tensor, so its code path is the same either way (and no `Q6P` define is
added). Its bench in this window swung 362-600 tok/s run to run under other lanes' load, too
noisy to show anything, so it isn't tabled.

VRAM: unchanged (same bytes, same buffers). Load: the repack is a few byte copies per block on
the CPU, written into the upload mapping (no extra host memory).

## What lost or wasn't worth doing

- Q6W8 (8-weight tasks) for the V rows: slower (109 against 92 µs).
- NR4 for all Q6_K GEMVs: slower (1303 against 1257 µs).
- A whole-tensor structure-of-arrays layout (all `ql`, then all `qh`, ...) would make the regions
  16-byte aligned for vec4 loads, but needs each slice's row count in the kernel, and the warp
  already reads 256 contiguous `ql` bytes and 128 `qh` bytes per pair with the paired layout.
  With the GEMVs on the Q4_K line there's nothing left for wider loads to win, so it wasn't built.
- Q4_K: its 144-byte blocks are already word-aligned, so the same repack has nothing to remove.
