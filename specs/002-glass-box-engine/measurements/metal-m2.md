# Apple M2 (Metal): matrix-unit prefill, matrix-unit attention, decode GEMV shape

Measured 2026-12-19 on the Mac mini test host: Apple M2 (8 GB), macOS 15.6, wgpu 31.0.1, Rust 1.96.1. Model:
`~/models/qwen3.5-0.8b.gguf` (Ollama's 812 MB qwen3.5:0.8b blob, every weight Q8_0). llama.cpp b13435 Metal
(`-ngl 99 -fa 1`) on the same file, in the same `oil bench` session as ours.

> The Mac wasn't fully idle. macOS's `mediaanalysisd` sat at 75-100 % of one core and Spotlight (`mds_stores`) at
> 25-60 % throughout, and we can't stop either. Before and after were run back to back under the same load, and
> llama.cpp's figures match the lead's idle-machine run to within 1-2 %, so the comparison holds.

## Results (`oil bench --against llamacpp:metal --runs 5`)

| | depth 0 | 512 | 2048 |
|---|---|---|---|
| prefill, before (tok/s) | 349 | 284 | 181 |
| prefill, after | 838 | 821 | 724 |
| prefill, llama.cpp | 1930 | 1887 | 1766 |
| decode, before (tok/s) | 55.7 | 55.1 | 54.2 |
| decode, after | 58.4 | 58.0 | 57.0 |
| decode, llama.cpp | 83.7 | 83.2 | 81.7 |
| TTFT, before (ms) | 1466 | 1802 | 2829 |
| TTFT, after | 611 | 624 | 707 |
| TTFT, llama.cpp (derived) | 265 | 271 | 290 |

Raw output on the Mac: `~/bench-out/metal-speed-before.{json,md}` (the HEAD binary) and
`~/bench-out/metal-speed-after.{json,md}`.

## What changed, and the evidence

### 1. matmul_coop8: prefill matmul on 8 x 8 simdgroup matrices (kept)

wgpu 31 offers `EXPERIMENTAL_COOPERATIVE_MATRIX` on Metal, MSL 2.3+ and Apple7+ (wgpu-hal `metal/adapter.rs` 1523-1526),
with only 8 x 8 x 8 shapes (f32/f32, f16/f16, f16 to f32; `adapter.rs` 1742-1772). naga's MSL backend turns
`coop_mat8x8` into `metal::simdgroup_{half,float}8x8`, `coopLoad`/`coopLoadT` into `simdgroup_load` and
`coopMultiplyAdd` into `simdgroup_multiply_accumulate` (naga 31 `back/msl/writer.rs` 239-247, 3249-3277, 4733-4755,
6959-7060). Metal reports subgroup sizes 4 to 64, so `device.rs` takes Metal as 32 wide. That holds on Apple GPUs, and
the kernel tests pass on the M2.

`matmul_coop8.wgsl` keeps matmul_coop's structure (8 subgroups, 64 x 64 tile, f16 staging, prefetch), and each subgroup
holds 2 x 4 accumulators of 8 x 8. The shared parts of both coop kernels moved to `matmul_coop_io.wgsl`. Timings come
from `kernel_matmul_coop -- --ignored coop_timing`, 512 tokens, fastest of 10:

| shape | matmul_coop8 64 | 128 (BIG) | 128 threads, 4 x 32 x 32 (dropped) |
|---|---:|---:|---:|
| Q8_0 3584 x 1024 (0.8B ffn_up) | **2.63 ms** | 4.04 | 3.02 |
| Q8_0 1024 x 3584 (0.8B ffn_down) | **2.70** | 4.62 | 3.11 |
| Q4_K 9216 x 2560 | **15.27** | 22.15 | 17.56 |
| Q6_K 2560 x 9216 | **17.60** | 28.70 | 22.73 |

So the plan never uses BIG with coop8. In the prefill profile (`profile_prefill`, 512 tokens, depth 0), the 0.8B's
matmuls take about 335 ms in all, against about 1020 ms on matmul_quant (ffn_up 176.9 to 57.5 ms over 24 layers).
That's 1.4 TFLOP/s against matmul_quant's 0.5.

### 2. attention_prefill_coop8 (kept)

Before, at depth 2048, `attention_prefill` took 1552 of 2820 ms of a 512-token prefill (55 %), about 37 GFLOP/s.
The new kernel puts four query heads in a workgroup (one subgroup each, 8 tokens). It reads K as column-major B tiles
and V as row-major B tiles straight out of the f16 cache, with no shared staging, and runs QK^T and PV on 8 x 8
matrices. WGSL can't scale a cooperative matrix row by row, so instead of an online softmax it makes two passes:
row maxima first, then exp, the sum and PV. Head dim 256 and Hq a multiple of 4; other shapes keep `attention_prefill`.

| prefill profile, 512 tokens | depth 0 | depth 2048 |
|---|---:|---:|
| attention_prefill, 6 layers | 181 ms | 1552 ms |
| attention_prefill_coop8 | under 26 ms (below the top six) | 122 ms |

Error against the f64 reference is at most 1e-4 (q and the softmax weights are rounded to f16).

### 3. Decode GEMV shape on Apple (kept, small)

Decode is GPU-bound: kernel time matches the untimed rate. 93 % of it is `gemv_q8_0`. Per-op µs per token
(`profile_decode --tokens 16`):

| op | WG 64 (before) | WG 32 | Apple key (32 at >= 512 workgroups) | WG 128 | WG 256 |
|---|---:|---:|---:|---:|---:|
| ffn_gate_up | 5343 | 5053 | 5053 | 6069 | 8227 |
| qkv_z_beta_alpha | 4571 | 4331 | 4329 | 5157 | 6720 |
| lm_head | 3500 | 3319 | 3317 | 4437 | 6868 |
| ffn_down | 1527 | 1447 | 1536 | 1498 | 1568 |
| ssm_out | 1050 | 1260 | 1047 | 1182 | 1562 |
| kernel time / token | 18390 | 17756 | **17642** | 20859 | 27812 |

`kernels/tune.rs` keys Apple on the Metal backend, since wgpu reports vendor id 0 there. NVIDIA and Intel shapes are
unchanged. Per-token CPU encode isn't the limit on Metal: the untimed back-to-back rate (57.4 tok/s) matches the summed
kernel time.

## What's left

- `gated_delta_net` is now the biggest prefill item: 228 ms of 596 ms at depth 0 (38 %), a token-by-token recurrence.
  `gated_delta_net_chunked.wgsl` and `prefill_plan::gdn_chunked` exist, but nothing calls them.
- Decode: the Q8_0 GEMV reaches 37 GB/s on the many-row matrices (K = 1024) against about 100 GB/s peak. Each
  workgroup's 4 rows are too little work for the fixed reduction. A kernel change (more rows per SIMD group, no shared
  reduction, as llama.cpp's `mul_mv_q8_0` does) is the next step. That's outside the launch-shape knobs.
- matmul_coop8 seems bound by dequant and staging rather than the matrix units (halving the subgroups made it slower).
