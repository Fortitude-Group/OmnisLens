# Decode GEMV tuning and the session loop (wave D: T086, T087, T089 verdicts)

> **PROVISIONAL.** Every number here came from a shared machine. Two other lanes were building and running GPU tests the
> whole time, and the CPU sat at 100 % load (16 logical cores) for most of it. Kernel times are GPU timestamps, so they
> suffer less, but they still moved by up to 20 % between rounds. Session tok/s figures moved by 3x or more between
> back-to-back runs of the same binary. The per-op deltas below held in every round, so they are the finding. The absolute
> figures aren't. The lead should re-run them on an idle machine.

Measured 2026-12-18 with `crates/omnis-lens-core/examples/profile_decode.rs` (the T084 profiler). Configs were A/B'd in
interleaved order in the same session, with tuning overrides switched by environment variable so the binary stayed the same.
RTX 3080 Ti (Vulkan, NVIDIA 610.47) and Intel UHD 750 (Vulkan), wgpu 31.0.1.

```text
profile_decode <model> --gpu RTX --tokens 48 [--depth N] [--bench --gen 128]
```

## What changed

| change | where | kept because |
|---|---|---|
| Q6_K row split (`RS2`): at K = 2560 the workgroup splits into two 32-thread halves, each doing 2 rows | `gemv_q6k.wgsl`, `quant_gemv.wgsl`, `kernels/tune.rs` | 4B `lm_head` 890-955 µs down to 814-825 µs, in every round |
| Few-row GEMVs on discrete GPUs get 128 or 256 threads per workgroup (about 64K threads per dispatch) | `kernels/tune.rs` | 0.8B `ffn_down` -28 %, `ssm_out` -20 %, `attn_output` -25 %. 4B `ssm_out` -8 % at 128 |
| Gated-norm input prepass spread over every thread, not one thread per head | `quant_input.wgsl` | 4B `ssm_out` 685 µs down to 637-643 µs. On the UHD it was most of the 0.8B's 25 % kernel-time cut |
| Fallback reduction folds a non-power-of-two workgroup first | `quant_gemv.wgsl` | correctness for 96- or 192-thread overrides (tested on both paths) |
| Session keeps 2 tokens queued past the one it reads (it was 1) | `session/generate.rs`, `session/bench.rs` | won every same-binary pair (below) |

The overrides for A/B runs are `OIL_GEMV_WG_Q4K`, `OIL_GEMV_WG_Q6K` and `OIL_GEMV_WG_Q80` (64 to 256, a multiple of 32),
plus `OIL_GEMV_RS_Q6K` (1, 2 or 4) and `OIL_DECODE_AHEAD` (1 to 3).

## Per-op A/B, 3080 Ti (µs per token, summed over layers, two interleaved rounds)

Qwen3.5 4B Q4_K_M, depth 0. The baseline is the master kernels (`RS=1`, 64 threads).

| op | baseline r1 / r2 | Q6_K RS2 | Q4_K RS2 | Q4_K RS4 (auto, first try) | Q4_K WG 96 |
|---|---:|---:|---:|---:|---:|
| `gemv_q4k ffn_gate_up` (K 2560) | 2204 / 2209 | 2248 / 2216 | **2440 / 2439** | **3361 / 3373** | 2320 / 2354 |
| `gemv_q4k qkv_z_beta_alpha` (K 2560) | 1627 / 1622 | 1623 / 1634 | 1844 / 1825 | 2269 / 2265 | 1658 / 1671 |
| `gemv_q6k lm_head` (K 2560) | 890 / 891 | **815 / 817** | 815 / 825 | 814 / 809 | 816 / 820 |
| `gemv_q4k ffn_down` (K 9216) | 486 / 490 | 485 / 487 | 510 / 510 | 499 / 503 | **448 / 455** |
| `gemv_q4k ssm_out` (K 4096) | 686 / 685 | 643 / 641 | 742 / 735 | 676 / 689 | 696 / 699 |

Few-row workgroup size. Qwen3.5 0.8B Q8_0 (1024-row GEMVs, 256 workgroups), depth 0:

| op | master r1 / r2 | new prepass, 64 threads (r2) | 128 threads r1 / r2 | 256 threads r1 / r2 |
|---|---:|---:|---:|---:|
| `ffn_down` (K 3584) | 497 / 513 | 494 | 568 / 426 | **353 / 356** |
| `ssm_out` (K 2048, gated-norm input) | 380 / 394 | 334 | 270 / 289 | **276 / 270** |
| `attn_output` (K 2048) | 93 / 95 | 92 | 77 / 80 | **71 / 69** |
| kernel total | 3102 / 3195 | 3036 | 3021 / 3057 | **2858 / 2782** |

The same rule on the 4B's 2560-row GEMVs (640 workgroups):

| op | 64 threads r1 / r2 | 128 r1 / r2 | 256 r1 / r2 |
|---|---:|---:|---:|
| `ssm_out` | 646 / 634 | **589 / 595** | 717 / 716 |
| `ffn_down` (Q4_K) | 444 / 445 | 451 / 465 | 538 / 552 |
| `attn_output` | 142 / 143 | 141 / 142 | 167 / 172 |

So the cut-offs are 256 threads below 512 workgroups, 128 below 1024, and 64 above that.

## UHD 750 (T086's second GPU)

Qwen3.5 0.8B, depth 0, kernel ms per token (the UHD has no timestamps inside passes, so it gets one pass per dispatch),
session tok/s from 3 bench runs:

| config | kernel r1 / r2 | session tok/s |
|---|---:|---|
| master kernels | 193 / 180 | 6.8 7.1 6.8 / 5.9 5.6 6.2 |
| new prepass, 64 threads, 1 ahead | **140 / 143** | 7.3 7.2 8.0 / 7.4 7.9 7.6 |
| new prepass, 256 threads (the discrete rule) | 203 / 159 | 6.4 7.0 7.6 / 7.0 7.5 7.3 |
| new prepass, 128 threads | 167 / 181 | 6.7 6.9 7.0 / 6.8 7.1 7.0 |

The few-row rule that wins on the 3080 Ti loses on the UHD. At 64 threads, 256 workgroups already fill its 32 EUs. So
the rule keys on `wgpu::DeviceType::DiscreteGpu`, and integrated GPUs keep 64. The build with that rule then read 140 ms
(session 7.4 7.7 7.8 tok/s) against 195 ms (6.8 6.7 6.6) for master, in the same session.

The Q6_K split, on the 4B on the UHD (one round, 6 timed tokens): `lm_head` took 64.4 ms split against 61.7 ms unsplit,
even though every other op ran 5 to 10 % faster in the split run (the load had eased). That's about 10 % worse once you
allow for the drift, so the split keys on discrete GPUs too.
The gated-norm prepass is the UHD's big win. The old prepass had one thread per head summing 128 values in series, and
every workgroup repeated it.

## T086 verdict: one device trait, no table, no autotune

The 3080 Ti and the UHD 750 disagree on exactly the two shape changes, the few-row workgroup size and the Q6_K split. Both
help the discrete card and hurt the integrated one, so both key on discrete versus integrated. A first-load autotune cached in the pipeline directory would have nothing to choose between on these two GPUs,
so none was committed. The rule lives in `crates/omnis-lens-core/src/kernels/tune.rs`, the file T086 names. Apple
M2 is still unmeasured (no Rust toolchain on the Mac, and the disk is full).

## The Q4_K task shape at K = 2560: the idle-thread theory is wrong

The T084 profile guessed that the Q4_K GEMV at K = 2560 lost time because its 80 tasks leave the second 64-thread pass
75 % idle. Three shapes that fill the workgroup all measured **slower**:

- RS4 fills it exactly (four 16-thread groups, 5 passes, one row each). `ffn_gate_up` got 52 % slower.
- RS2 fills 83 % (3 passes of 32 threads, 2 rows each). 10 % slower.
- 96 threads makes 1 pass, 83 % full. 5 % slower.

The thing these share is fewer rows per x load: RS4 loads x four times as often per row. So at K = 2560 the pace is set by
the x side (8 vec4 x loads, plus 8 norm-weight loads with the fused RMSNorm, per 16 bytes of weights per row), not by idle
lanes. The one shape that won was 96 threads at K = 9216 (Q4_K `ffn_down`: 3 full passes instead of 4.5, -8 %). The
few-row rule's 128 threads matches that (451/465 against 444/445 at 96), so 96 wasn't kept as a separate rule.

What would cut the x cost is what llama.cpp's CUDA `mmvq` does: quantise x to int8 once per workgroup and use
`dot4I8Packed` against the nibbles (Q4_K nibbles are already a packed 4x8 value after `& 0x0F0F0F0F`). That changes the
numerics (kernel tests compare at 1e-4 relative against f32), so it needs a tolerance decision first. It's an open item,
not something to slip in.

## The session loop: the CPU cost is wgpu's command encoding

A temporary timer split the per-token CPU work in `DecodePlan::submit`. 4B, 180 dispatches, three runs:

| part | µs per token |
|---|---:|
| `write_params` (one `write_buffer`) | 143-185 |
| `Program::record` (180 x set_pipeline / set_bind_group / dispatch) | 188-238 |
| `CommandEncoder::finish` | **3112-4855** |
| `queue.submit` | 528-859 |

wgpu 31 records commands lazily and does the real encoding (validation, usage tracking, barriers, the Vulkan calls) in
`finish`. That comes to 17 to 27 µs per dispatch on this loaded CPU. On the 0.8B (130 dispatches) `finish` took 2.0 to
3.7 ms, against 3.1 ms of kernel time. So the 0.8B is CPU-bound whenever the CPU is busy, and the 4B (7.5 ms of kernels)
has room to spare. In the quietest moment of the day the 4B session hit **124-128 tok/s** against 7.5 ms of kernel time.
That puts the session within 5 % of the kernels, so there is no readback or sync gap left to cut. The old 97.5 vs 122
tok/s gap came from the pre-fusion graph and its CPU cost.

With only one token queued, any stall in that CPU work leaves the GPU idle. Two queued tokens absorb the stall. Same binary,
same session, `OIL_DECODE_AHEAD=1` against the new default of 2 (bench tok/s, three runs each):

| model, depth | 1 ahead | 2 ahead |
|---|---|---|
| 4B, 0 (r1 / r2) | 30.7 36.4 29.3 / 30.2 20.7 16.2 | 63.5 53.7 32.2 / 44.4 55.2 94.0 |
| 4B, 512 | 67.8 50.0 50.4 | 61.1 72.1 87.0 |
| 4B, 2048 | 28.6 36.8 22.2 | 78.1 57.5 85.6 |
| 0.8B, 0 (r1 / r2) | 70.1 59.5 102.3 / 45.6 80.8 131.7 | 93.3 307.1 187.3 / 188.5 253.6 204.4 |
| 0.8B, 512 | 156.0 124.0 95.0 | 176.6 176.3 228.1 |
| 0.8B, 2048 | 40.6 83.7 50.5 | 253.3 164.1 138.8 |

An earlier pair on the 4B, with less load, timed the loop directly: 20.5 / 21.3 ms per token at 1 ahead, 13.8 / 13.4 ms
at 2 and 12.9 / 12.7 ms at 3. Two ahead was kept rather than 3. The ring has 4 slots, and a stop wastes at most 2 tokens.
Every wait is still bounded (`wait_for` with `GPU_WAIT_LIMIT`).

The figures also show that the LTO release build encodes noticeably faster than the no-LTO build used for quick iteration
(the master binary at 1 ahead beat the no-LTO build at 1 ahead in most pairs). Official session numbers have to come from
the release profile.

What would cut the encode cost itself: fewer dispatches (the fusion work), or recording the next token's command buffer on
a worker thread while the main thread waits. The second is worth trying once there's an idle machine to measure it on.

## T087 verdict (Q4_K repack): not worth doing

A repack changes how the weights are laid out. The experiments above held the weight access fixed and changed only the x
side and the thread shape, and those changes alone moved Q4_K time by 5 to 50 %. Meanwhile the weight reads already
coalesce: 8 adjacent threads read one block's 128 nibble bytes, so a warp reads 576 contiguous bytes per row. The prefill
matmul also reads the raw blocks, so a repack would mean a second copy of the weights. Nothing measured points at layout.

## T089 verdict (SPIR-V passthrough): not warranted

Nothing here points at naga's output. The GEMV inner loops respond to x-load count and thread shape, both written in WGSL,
and the session's remaining CPU cost is wgpu-core's encoding, which passthrough wouldn't touch. T088's unchecked modules
(already opt-in) are the cheap form of "less checking in the generated code".

## Before / after on the 3080 Ti (the full grid, from the final round)

Kernel µs per token (GPU timestamps), then session decode tok/s as the best of 3 bench runs (128 tokens each, the least
contended run). Before is the master kernels and master loop (LTO release build). After is this branch (no-LTO build, which
makes its CPU side slower than the release build would be).

| model | depth | before kernel | after kernel | before tok/s | after tok/s |
|---|---:|---:|---:|---:|---:|
| 4B | 0 | 9391 / 8283 | 7757 / 7642 | 47.4 / 83.0 | 63.5 / 94.0 |
| 4B | 512 | 7906 | 7543 | 70.6 | 87.0 |
| 4B | 2048 | 7974 | 8422 | 73.5 | 85.6 |
| 0.8B | 0 | 3246 / 3445 | 3124 / 3116 | 327.3 / 76.2 | 307.1 / 253.6 |
| 0.8B | 512 | 3513 | 3530 | 169.4 | 228.1 |
| 0.8B | 2048 | 3537 | 3172 | 122.9 | 253.3 |
| 0.8B on the UHD 750 | 0 | 195265 | 139839 | 6.8 | 7.8 |

The 0.8B at 512 and the 4B at 2048 show kernel-time rises in the single round there. The per-op tables (two rounds each) show no op got
slower, so read it as contention until an idle re-run says otherwise.
