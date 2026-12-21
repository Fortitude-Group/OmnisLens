# Decode round 4: Q4_K GEMVs quantising their own x (lane J1)

RTX 3080 Ti, Vulkan, 2026-12-20. Qwen3.5 4B Q4_K_M, depth 2048. Goal: drop the `quantize_x`
dispatches in front of the Q4_K GEMVs by having the GEMV quantise x itself (consumer side).

**Result: it lost, so it ships off by default** (`OIL_XSTAGE=<ops>` or `all` turns it on). The
kernel is bit-exact and stays in as a measured A/B path.

## What was built

`XSTAGE` (gemv_q4k.wgsl + new include gemv_q4k_xstage.wgsl, host in plan/ops_gemv.rs, knobs in
kernels/tune.rs):

- Persistent workgroups (grid `OIL_XSTAGE_G`, `OIL_XSTAGE_G_<op>`, default 960) stride over the
  row groups the plain kernel gives one workgroup each.
- Each thread quantises the x of its own XQ8 task(s) into registers once: 16 values of each of
  two 32-blocks, with the other 16 of each block in lane ^ 1, so the block max and sum of
  squares take one subgroup shuffle each. No workgroup memory, except GNORM_IN's per-vec4 sums
  of squares (4 KB) for the head norm.
- Up to 4 passes (XP2..XP4) for K = 9216, written out by the preprocessor. A loop over an
  `array<Xs, XP>` spilled: `ffn_down` was 5x slower even with the staging stubbed out.
- Weight loads are software-pipelined: the first row group's loads are issued before staging,
  and each group's loads are issued before the previous group's arithmetic and reduction.
- The Q8_0 tail of `qkv_z_beta_alpha` quantises its whole blocks per row group in one thread.
- The host takes it for a lone Q4_K group over int8 x (so `q_gate_k_v`, which shares its
  quantize_x with a Q6_K group, and `lm_head` never do), with subgroups, and for GNORM_IN only
  with K <= 4096 and head size dividing 1024.

## Bit-exactness

`tests/kernel_gemv_q4k.rs::gemv_q4k_xstage_matches_quantize_x_bit_for_bit` runs quantize_x
(QX_VEC) + the XQ8 kernel and XSTAGE from the f32 x, and compares y bit for bit on the 4B
shapes: `ffn_gate_up` (18432 rows, SWIGLU, RMSNorm weight, NR2, 96 threads), `qkv_z_beta_alpha`
(8192 + 2048 Q4_K rows, 32 + 32 Q8_0 tail rows), `ssm_out` (K 4096, gated head norm, ACCUM +
YPRE, NR1, 128 threads), `ffn_down` (K 9216, three passes, ACCUM + YPRE), plus ragged row
counts, NR 1/2/4/8, 64-256 threads, an all-zero block and an outlier, each at the full grid,
7 workgroups and 1 workgroup. All match. The arithmetic follows QX_VEC term for term: the sum
of squares in its xor-tree order, the head sum in vec4 order, the same scale and rounding.

## Per-op profile (profile_decode, timestamps, µs a token)

All four ops on (`OIL_XSTAGE=ffn_gate_up,qkv_z_beta_alpha,ssm_out,ffn_down`), master as the
reference. "nostage" replaces the staging with constants (wrong numbers, timing only), so it
is the persistent loop's cost alone.

| op | master GEMV + its quantize_x | XSTAGE G=640 | nostage G=640 |
|---|---:|---:|---:|
| `ffn_gate_up` | 1330 + 227 | 1467 | 1395 |
| `qkv_z_beta_alpha` | 774 + 172 | 999 | 912 |
| `ssm_out` | 369 + 212 | 795 | 420 |
| `ffn_down` (Q4_K) | 366 + 113 | 534 | 411 |
| untimed tok/s | 206.9 | 189.3 | 213.7 |

So even with free staging the persistent loop only reaches +3 %, and the staging adds 72-375 µs
an op. Every workgroup reads the whole f32 x (and the norm weight, or z) at the same moment at
the start of the dispatch: 20 KB a workgroup at K = 2560, 36 KB at 9216, 48 KB for `ssm_out`.
`ssm_out` also pays a barrier and a 32-term serial head sum before its first quantise.

Grid sweep (all four ops, before and after pipelining):

| G | 160 | 320 | 640 | 1280 | one group a workgroup |
|---|---:|---:|---:|---:|---:|
| unpipelined, tok/s | | 141.2 | 143.0 | 119.3 | 83.5 |
| pipelined, tok/s | 138.1 | 177.1 | 189.3 | | |

Fewer workgroups stage less but the loop becomes latency-bound (`ffn_gate_up` 1748 µs at 320,
2734 at 160); more workgroups stage more and the later ones aren't resident.

`ffn_gate_up` alone, untimed tok/s, alternated (other lanes were benching and building, so the
machine swung 164-212 between identical base runs):

| config | round 1 | round 2 | GEMV µs |
|---|---:|---:|---:|
| master | 210.2 | 198.8 | 1332-1349 (+223-230 quantize_x) |
| G=480 | 206.3 | 205.1 | 1555 |
| G=640 | 208.6 | 194.8 | 1432-1490 |
| G=960 | 211.2 | (150.8, outlier) | 1422-1465 |
| G=1280 | 203.0 | 200.6 | 1723 |
| G=640, NR4 | 170.4 | 169.8 | 2612-2680 |

`oil bench qwen3.5:4b --runs 5`, same binary, alternated (23:29-23:45):

| config | d0 | d512 | d2048 |
|---|---|---|---|
| off (default) | 219.8 ± 0.7 | 174.4 ± 23.0 (disturbed) | 171.2 ± 14.0 (disturbed) |
| `OIL_XSTAGE=ffn_gate_up` | 217.8 ± 0.4 | 212.7 ± 0.8 | 208.0 ± 1.2 |
| off (default) | 215.5 ± 0.5 | 211.1 ± 0.2 | 212.1 ± 2.3 |
| `OIL_XSTAGE=ffn_gate_up` | 217.2 ± 0.4 | 211.9 ± 0.4 | 210.7 ± 0.5 |

Neutral at best, inside the noise either way. NR4 (two outputs an iteration) doubles the pipelined weight registers and
collapses.

## What lost, and why

- Persistent per-workgroup staging (this lane), as in round 2's "Q4_K quantising x itself in a
  persistent workgroup": staging plus loop overhead is about 4 µs a dispatch on `ffn_gate_up`
  (2.25 staging, 2 loop), against roughly 2.75 µs of critical path a quantize_x costs (round 2's
  stale-input bound: 129 dispatches for 211 -> 228 tok/s).
- One row group a workgroup (full grid, no persistence): the loop costs nothing (`ffn_gate_up`
  1335 µs nostage), but 9216 workgroups each reading 20 KB is 184 MB of L1/L2 traffic a dispatch:
  2466 µs.

## What I'd try next (not built)

The only shape left that avoids both costs is a handshake inside one dispatch: the lowest few
workgroups quantise (one 32-block per 8 lanes, QX_VEC's code), everyone else issues its weight
loads first and then waits for its x, so the quantise latency hides under the DRAM latency of
the weights. To be safe it needs:

- self-validating words, since WGSL atomics give no ordering between locations: store
  `q ^ 0x80808080` (never 0, as int8 x is never -128) and scales `^ 0xFFFFFFFF`, read them with
  `atomicLoad` and spin per word until non-zero;
- a per-token reset that doesn't need an end-of-dispatch counter (that tail is what lost round 3's
  SWIGLU_XQ): each such dispatch clears the region of the previous one in graph order, the first
  clears the last's, plus `Graph::reset` at request start. Position parity is not safe: a
  benchmark re-runs one position;
- a bounded spin with a uniform fallback to XSTAGE's local quantise (bit-exact, so a timeout or
  a false sentinel only costs time), since WebGPU promises no forward progress between
  workgroups.

Nothing here touches gemv_q6k, so `q_gate_k_v`'s and `lm_head`'s quantize_x stay unless lane J4's
Q6_K kernel grows the same path.
