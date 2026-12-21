# Decode round 3: GEMV bandwidth on the 4B (lane I1)

RTX 3080 Ti, Vulkan, 2026-12-20. Qwen3.5 4B Q4_K_M, depth 2048 unless stated. Per-op times are
`profile_decode` timestamps (µs a token, summed over layers); every GPU run held the shared lock.
Other lanes were building and benching all session, so the untimed rate swung 186-210 tok/s
between identical runs; the per-op timestamps held to about 3 %.

## Where the time goes: a fixed cost per dispatch, not slow streaming

Every Q4_K GEMV on the 4B fits one line, t = 8.65 µs + bytes / 802 GB/s (timestamps):

| op | MB a dispatch | µs a dispatch | line |
|---|---:|---:|---:|
| `ffn_gate_up` | 26.6 | 41.8 | 41.8 |
| `qkv_z_beta_alpha` | 18.2 | 32.0 | 31.3 |
| `ffn_down` (Q4_K) | 13.3 | 24.3 | 25.2 |
| `ssm_out` | 5.9 | 16.0 | 16.0 |
| `attn_output` | 5.9 | 16.2 | 16.0 |

So once going they all stream at about 88 % of peak; the "40 % of peak" of `ssm_out` and
`attn_output` is the intercept spread over few bytes. About 4 µs of the intercept is the
timestamp itself (a `quantize_x` that moves 30 KB reads 7 µs). What's left is ramp, drain and
the barrier, and most of what a kernel can do about it is shorten each workgroup's critical path.

## What won

1. **YPRE: read the residual at workgroup start.** An ACCUM GEMV (`ssm_out`, `attn_output`,
   both `ffn_down`s) ended every workgroup with `Y[o] = Y[o] + v`, a dependent global load after
   the reduction. The thread that later stores row r now loads its old y before the main loop
   (`qg_prefetch` in quant_gemv.wgsl, called from gemv_q4k and gemv_q6k; the 0.8B's Q8_0 kernels
   don't take it). Two rounds each, µs a token:

   | op | off | YPRE |
   |---|---:|---:|
   | `gemv_q4k ssm_out` | 410-424 | 364-366 |
   | `gemv_q4k attn_output` | 124 | 114-116 |
   | `gemv_q6k ffn_down` | 571-578 | 539-551 |
   | `gemv_q4k ffn_down` | 393 | 385-389 |

2. **96 threads for the K = 9216 Q4_K `ffn_down`**: three full passes over its 288 tasks
   instead of a half-empty fifth at 64. 386-393 -> 365-378 µs. The rule (tune.rs
   `xq8_q4k_threads`) picks, of 64, 96 and 128, the one with the fullest passes. That keeps 96 at
   K = 2560 and 128 at K = 4096.

3. **The Q6_K `ffn_down` (K = 9216) takes 8-weight tasks, 4 rows and 96 threads** (tune.rs
   `q6k_long_k`): 288 tasks in three full passes. 543-557 -> 529-538 µs in four rounds. Each part
   alone lost: 8-weight tasks at 2 rows 550, 4 rows at 64 threads 547, at 128 threads 583, 8 rows
   666, and 4-weight tasks at 96 threads 609. `oil bench`, alternated, in a quieter window:

   | `OIL_Q6K_LONG` | d0 | d512 | d2048 |
   |---|---|---|---|
   | on | 218.2 / 215.8 | 213.5 / 210.8 | 208.8 / 207.6 |
   | off | 216.2 / 215.4 | 211.7 / 210.5 | 208.2 / 207.6 |

## What lost

| try | result |
|---|---|
| Two tasks a thread, all loads first (`U2`), now at NR1 | `ssm_out` 385 -> 415-419, `ffn_down` 388 -> 403, `attn_output` 123 -> 136 |
| Row groups in gemv_q4k (RS2/RS4: more threads a workgroup, same registers a thread) | `ssm_out` 2,256,2 400, 2,128,2 400, 4,256,4 432 against 382-388 |
| NR2 for `ssm_out` (128 threads) / `attn_output` (64) | 402 / 121.5: flat to worse |
| Q6_K `ffn_down` NR1 at 96 threads, or row split 2 | 585-593 against 550-564 |
| Row groups for `ffn_gate_up` (NR2, RS2: one 80- or 96-thread group per row) | 1421-1428 (160 threads) and 1586 (192) against 1323-1326 |
| CONV epilogue of `qkv_z_beta_alpha` prefetched like YPRE (taps and rolling state) | 817-820 against 809-812 µs: lost, dropped |
| TAIL_Q6K: the attention V rows (Q6_K) as gemv_q4k workgroups in the q/k dispatch, 8 fewer dispatches | timed 301 -> 258-264 µs, but end to end 211.4/206.6/202.6 and 210.9/206.3/203.9 against 213.3/207.4/203.5 and 210.9/205.8/203.3 on: neutral, so removed |

Fewer, fatter workgroups don't help (RS), and more bytes in flight a thread doesn't either (U2):
neither occupancy nor memory-level parallelism is short. Split-K for `ssm_out`/`attn_output` would
only add workgroups to GEMVs that already have 2560 rows, so it wasn't built.

## End to end

`oil bench qwen3.5:4b --runs 5`, one binary, configs alternated (three rounds). Other lanes
were benching and building between rounds, so the whole machine sits 2-3 % under the lead's
quiet-window figures; compare columns, not against those. "master-like" switches off all three
changes (`OIL_YPRE=0`, 64 threads on `ffn_down`), plus TAIL_Q6K, which was still in the binary.

| config | d0 | d512 | d2048 |
|---|---|---|---|
| all on (with TAIL_Q6K) | 213.3 / 210.9 / 210.3 | 207.4 / 205.8 / 205.2 | 203.5 / 203.3 / 204.3 |
| TAIL_Q6K off (= this branch) | 211.4 / 210.9 | 206.6 / 206.3 | 202.6 / 203.9 |
| YPRE off | 209.5 / 209.2 | 204.2 / 204.7 | 201.8 / 201.7 |
| master-like | 210.3 / 209.2 | 205.7 / 204.6 | 201.6 / 201.6 |

So the branch is about +0.8 % on master at every depth. YPRE accounts for most of it; the
`ffn_down` threads change is within noise on its own.

## Branch against master, last session (15:27-15:33)

The same binary at 2612ddb, two rounds alternated. "master-like" is `OIL_YPRE=0 OIL_Q6K_LONG=0
OIL_SHAPE_ffn_down_q4k=1,64`, which restores master's shapes for every GEMV this branch changed.

| model | config | d0 | d512 | d2048 |
|---|---|---|---|---|
| 4B | branch | 219.4 / 215.9 | 214.3 / 211.2 | 210.1 / 207.8 |
| 4B | master-like | 215.0 / 214.3 | 207.4 ± 8.1 / 209.7 | 206.8 / 206.5 |
| 0.8B | branch | 591.9 | 590.3 | 581.3 |
| 0.8B | master-like | 592.4 | 590.9 | 582.3 |

The 4B gains 0.7-2 % at every depth (1.0-1.6 % at d2048). The 0.8B runs only Q8_0 GEMVs, so
none of this touches it; both rows are the same code path, 1 % under its quiet-machine 598/595/588.
