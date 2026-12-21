# Decode Q8_0 GEMV (wave E, lane B)

Measured 2026-12-19/20 on the RTX 3080 Ti (Vulkan, driver 610.47, 912 GB/s peak) and the Mac mini M2 (Metal, 8 GB).
Model: Qwen3.5 0.8B Q8_0 (Ollama blob 889ea3b9), where every weight is Q8_0, so the decode is nearly all `gemv_q8_0`.
Every 3080 Ti run held the machine-wide GPU lock.

## Results

`oil bench qwen3.5:0.8b --runs 5`, decode tok/s, median of the 5 runs (the first run of a set is sometimes a cold outlier
near 255 tok/s, which the mean keeps):

| | 3080 Ti d0 | 3080 Ti d2048 | M2 d0 | M2 d2048 |
|---|---:|---:|---:|---:|
| master kernel | 424.3 | 436.1 | 57.9 | 56.4 |
| this branch | 490.7 | 503.1 | 72.8 | 70.2 |
| change | +15.6 % | +15.4 % | +26 % | +25 % |
| llama.cpp (lead's baseline) | 472.9 (CUDA) | 473.3 (CUDA) | 82.5 (Metal) | |

The 3080 Ti rows are one A/B run under the lock (2026-12-20 03:15), master's `oil` (main checkout) and this
branch's `oil` interleaved twice; the second pair read 424.4 / 435.0 and 489.3 / 502.9, and every run's five samples
sat within 1 %. A separate battery run of this branch read 488.9 / 502.9. The M2 figures are the mean of 5 (`oil bench`
prints mean ± sd), twice each, agreeing within 0.3.

The M2 figures are the default checked shaders. With `OIL_UNCHECKED_SHADERS=1` this branch gets 77.1 / 74.5 on the M2;
see "Requests" below. So the 3080 Ti now beats llama.cpp's CUDA decode by 4-6 %, short of the 520 target; the M2 is
still 7-12 % behind llama.cpp's Metal.

### Per shape on the 3080 Ti

`cargo test --release -p omnis-lens-core --test kernel_gemv_q8_0 -- --ignored --nocapture q08b` times each 0.8B shape
on its own: 200 dispatches in one pass with a barrier between them (as in decode), cycling through enough weight
copies (48 MB) that every dispatch reads DRAM, not the 6 MB L2. µs per dispatch, best of 3 passes; the per-token sum
weights each shape by how often it runs:

| shape (rows x K, per token) | WG | master | + aligned words | + butterfly reduction | + half-block tasks |
|---|---:|---:|---:|---:|---:|
| qkv_z_beta_alpha 8224 x 1024 (18) | 64 | 16.08 | 15.09 | 13.72 | 13.30 |
| ssm_out 1024 x 2048 (18) | 256 | 6.48 | 6.07 | 5.45 | 5.40 |
| q_gate_k_v 5120 x 1024 (6) | 64 | 10.01 | 9.65 | 8.96 | 8.80 |
| attn_output 1024 x 2048 (6) | 256 | 6.47 | 6.08 | 5.45 | 5.41 |
| ffn_gate_up 7168 x 1024 (24) | 64 | 14.71 | 13.92 | 12.75 | 12.04 |
| ffn_down 1024 x 3584 (24) | 256 | 9.00 | 8.23 | 7.73 | 7.71 |
| lm_head 248320 x 1024 (1) | 64 | 378.4 | 332.9 | 318.4 | 311.1 |
| **per-token GEMV total** | | **1453** | **1340** | **1241** | **1207** |

The last column is the committed kernel, from the final battery run. lm_head now runs at 869 GB/s (95 % of peak). The rest are set by fixed cost per dispatch, not bandwidth (next section).

The 3080 Ti was shared with other lanes' work all night, and some timing windows ran 2-10x slow even under the lock
(the same 1024 x 2048 shape read 5.4 µs and 17 µs one pass apart). The bench now keeps each shape's best over 3 passes
spread across all shapes, and the table above uses only runs whose repeated passes agreed.

## What changed, and the evidence

### 1. Block words without funnel shifts (kept)

A Q8_0 block is 34 bytes, so the master kernel rebuilt every word with a variable funnel shift and read the f16 scale
through a second funnel (5 loads per 8 weights). But a row starts at `row * nb * 34`, always even, so a block starts on
a word or exactly half way into one: the scale is one half of one word, and the quants are either aligned words or a
fixed 16-bit shift of two. Each signed byte also lost one subtract: `(b ^ 0x80) | 2^23` is `2^23 + 128 + q` exactly, so
one subtract of 8388736 gives `q`. Per-token GEMV 1453 -> 1340 µs; decode 418.6 / 429.3 -> 444.9 / 448.5 tok/s on the
3080 Ti and 57.6 / 56.1 -> 65.2 / 63.5 on the M2.

### 2. Transposed butterfly reduction (kept)

`Q8_NORED` (each thread stores its own partial, no reduction; wrong results, timing only) took 1.2 µs off ffn_down,
1.7 µs off ffn_gate_up and 21 µs off lm_head. The reduction was four `subgroupAdd`s, 20 shuffles a subgroup, and
shuffles run at a quarter of FMA rate on Ampere: lm_head's 62080 workgroups x 2 subgroups x 20 shuffles is about 18 µs
of one-a-clock shuffle issue across 80 SMs, which matches. Now lanes trade halves of their four sums (xor 16 sends two
values, xor 8 one, then 4, 2, 1): 6 shuffles, and lanes 0, 8, 16, 24 end up holding rows 0-3. Subgroups under 32 lanes
keep the `subgroupAdd` path. Per-token GEMV 1340 -> 1241 µs; M2 65.2 -> 67.2.

### 3. Half-block tasks for small row groups (kept)

A task of 16 weights loads the scale word and 5 quant words (6 loads per 16 weights against 8 for two 8-weight tasks)
and one set of 4 x vectors serves all 4 rows. At K = 1024 with 64 threads that is exactly one task per thread. The
few-row GEMVs run 256 threads a row (K = 2048 is 128 half tasks), where half blocks would idle half the threads:
measured ssm_out 5.44 -> 6.45 µs and ffn_down 7.73 -> 8.39. So the kernel picks half blocks for row groups of up to 64
threads and quarter blocks above, through an override expression (`HALF = WG / RG <= 64`) so the driver drops the
other path. A runtime branch on K did the same job but cost 7 % on the M2 with unchecked shaders (77.1 -> 73.5),
because both paths' registers were live. On the M2 (32 threads a workgroup for many-row GEMVs) half blocks are the big
step: 67.2 -> 73.9 tok/s, since every load there carries a bounds clamp.

### 4. Row groups, `RG` (in the kernel, not used by the engine yet)

The per-dispatch floor is large. An empty dispatch of 256 workgroups costs 1.17 µs chained and of 2056 workgroups 2.28
µs; the kernel at K = 32 (no real work) costs 3.3 and 6.1 µs. So 2056 small workgroups pay about 1 µs of launch over 256.
`RG` splits a workgroup into RG groups of WG / RG threads, each doing what a workgroup did, so the grid shrinks RG-fold.
Measured (clean passes): ffn_gate_up 12.10 -> 11.70 µs at WG 128 / RG 2, qkv 13.45 -> 13.09 at WG 128 / RG 4, but
q_gate_k_v 8.83 -> 9.33 at RG 4 and few-row shapes always slower (fewer threads per row). About 10-15 µs a token at
best, inside the noise of an `oil bench` run, so the engine doesn't use it; it needs a host change (grid
`rows / (NR * RG)`, constant `RG`), see Requests. On the M2 RG 2 made no difference (71.8 vs 71.6 tok/s through a temporary host hook).

## What didn't work

| idea | result |
|---|---|
| Two tasks a thread per pass, loads hoisted (`U2`) | lm_head 333 -> 319 µs, but ssm_out 6.1 -> 7.4 (registers past one resident wave at 256 threads); superseded by half blocks |
| Whole-block tasks (32 weights, 9 loads) | 3080 Ti lm_head 312 -> 505 µs; M2 30.8 tok/s checked (the 9-word array went to memory) |
| 8 rows a thread (`RM = 2`, x loads shared by 8 rows) | 3080 Ti: no shape beat the RM = 1 kernel (ffn_gate_up 13.2 µs against 12.0); M2 65.2 against 72 tok/s |
| `unpack4xI8` + convert instead of the mantissa trick, M2 | 72.1 -> 71.4 (checked), 77.1 -> 76.0 (unchecked) |
| Barrier-free epilogue when the workgroup is one subgroup (M2's 32-thread shape) | 72.1 -> 72.3 checked, +1 % unchecked: not worth the code |
| WG 32 / 128 / 256 for the many-row shapes on the 3080 Ti | 64 stays best (WG 256 lm_head 567 µs) |

## Where the time goes now

Per token on the 3080 Ti at 490 tok/s: 2040 µs, of which the GEMVs take about 1207 µs (isolated microbench sum; in
the engine they may differ a little). At 865 GB/s (lm_head's rate) the
799 MB of weights would take 924 µs, so ~290 µs is left in the GEMVs, nearly all fixed cost per dispatch: 97 GEMV
dispatches each pay 1.2-2.3 µs of launch and a DRAM round trip plus the reduction before the next can start. The
few-row GEMVs (ffn_down, ssm_out, attn_output: 48 dispatches) are within ~2 µs of the empty-dispatch floor each.
Fewer dispatches (fusing across ops) is the remaining lever there, outside this kernel. The other ~830 µs are
non-GEMV kernels, gaps and submission (lane C's profile has the split).

## Requests (host-side, for lane A / the lead)

1. **Unchecked shaders on Metal by default** (`kernels/mod.rs`, T088): +6-7 % decode on the M2 (72.8 -> 77.1 at d0,
   70.2 -> 74.5 at d2048). wgpu's Metal backend clamps every buffer index (`BoundsCheckPolicy::Restrict`), which also
   stops the compiler merging neighbouring word loads. The kernels are trusted and tested; this is a policy call.
2. **Optional: row groups for many-row Q8_0 GEMVs on discrete GPUs.** Only `gemv_q8_0` declares `RG`. In the GEMV
   emitter, for `name == "gemv_q8_0"` on a discrete GPU with `rows / NR >= 1024`: threads 128, `RG` 2, grid
   `p.rows.div_ceil(NR * 2)`, `v.constant("RG", 2.0)`. Worth ~10-15 µs a token; only if it measures above noise.
3. `gemv_q8_0` assumes NR = 4 (`const_assert`); the NR1/NR2/NR8 choices in lane A's branch must stay off for Q8_0.
