# Decode profile: RTX 3080 Ti, Vulkan (T084)

> **PROVISIONAL.** These runs were on a shared machine with unlocked clocks. Other wave C lanes were building and running GPU
> tests, and a `llama-server` (the parity lane) was resident on the same card. The first 4B run under heavy contention read
> 20.4 ms of kernel time per token; the run below (less contention) read 8.2 ms. Treat the **shares and ratios** as the finding,
> not the absolute µs. The lead re-runs the official numbers on an idle machine.

Measured 2026-12-18. Tool: `crates/omnis-lens-core/examples/profile_decode.rs` over `plan::profile::profile_decode`, release
build, wgpu 31.0.1, NVIDIA 610.47.

```text
cargo run --release -p omnis-lens-core --example profile_decode -- qwen3.5:4b --gpu RTX --peak 912 --tokens 64 [--depth N] [--bench]
```

## How it measures

- It builds the same decode graph `model::build` gives the session, compiles it into its own `Program`, and records each token
  with a GPU timestamp before and after every dispatch (`TIMESTAMP_QUERY_INSIDE_PASSES`). Where a device has only pass
  timestamps (Metal), it uses one pass per dispatch and says so in the header.
- The timed tokens are submitted back to back, each with its own query set, and read once at the end, so the GPU never idles
  between them (an earlier version that read back after every token let the card drop to P8 and doubled every number).
- "untimed back-to-back decode" is the same graph with no timestamps and no readback: the GPU-bound decode rate.
- "est. MB" counts each distinct buffer a dispatch binds once. The KV cache and the split-KV partials count only the live
  context; RoPE counts one table row and one KV row; the embedding counts one row. GEMV bytes are exact (weights + x + y).
- Peak is 912 GB/s.

## Qwen3.5 4B Q4_K_M, depth 0, 64 timed tokens (baseline, before any T085 to T088 change)

- 284 dispatches per token, **8.75 per layer** (32 layers: 24 Gated DeltaNet, 8 full attention)
- kernel time 8197 µs per token, first-to-last timestamp 8508 µs (about 1 µs of barrier per dispatch)
- untimed back-to-back decode 122.6 tok/s in a quieter run (8.15 ms per token); `Session::bench` gave 97.5 tok/s in the
  earlier T046 baseline. The gap between the two is the session's per-token readback and recording, not the kernels.

| kernel | dispatches | µs/token | % of token | est. MB | GB/s | % of peak |
|---|---:|---:|---:|---:|---:|---:|
| gemv_q4k | 112 | 4779.7 | 58.3 | 1788.13 | 374 | 41 |
| gemv_q6k | 25 | 1623.0 | 19.8 | 850.66 | 524 | 57 |
| gemv_q8_0 | 24 | 594.5 | 7.3 | 5.86 | 10 | 1 |
| gated_delta_net | 24 | 350.7 | 4.3 | 52.71 | 150 | 16 |
| swiglu | 32 | 210.2 | 2.6 | 3.54 | 17 | 2 |
| rmsnorm | 24 | 172.6 | 2.1 | 1.20 | 7 | 1 |
| conv1d_silu | 24 | 170.2 | 2.1 | 7.48 | 44 | 5 |
| attention_decode | 8 | 161.8 | 2.0 | 0.69 | 4 | 0 |
| rope | 8 | 78.5 | 1.0 | 0.58 | 7 | 1 |
| sampler | 2 | 50.1 | 0.6 | 4.10 | 82 | 9 |
| embed_gather | 1 | 5.7 | 0.1 | 0.01 | 2 | 0 |

Top 5 ops (summed over layers):

| op | dispatches | µs/token | % of token | GB/s | % of peak |
|---|---:|---:|---:|---:|---:|
| gemv_q4k ffn_gate_up | 32 | 2182.7 | 26.6 | 391 | 43 |
| gemv_q4k qkv_z_beta_alpha | 24 | 1208.4 | 14.7 | 353 | 39 |
| gemv_q6k lm_head | 1 | 888.0 | 10.8 | 588 | 65 |
| gemv_q6k ffn_down | 16 | 605.8 | 7.4 | 512 | 56 |
| gemv_q8_0 qkv_z_beta_alpha | 24 | 594.5 | 7.3 | 10 | 1 |

## Qwen3.5 0.8B Q8_0, depth 0, 64 timed tokens (baseline)

- 190 dispatches per token, **7.75 per layer** (24 layers: 18 Gated DeltaNet, 6 full attention)
- kernel time 3350 µs per token, first-to-last timestamp 3556 µs; untimed back-to-back 189.3 tok/s

| kernel | dispatches | µs/token | % of token | est. MB | GB/s | % of peak |
|---|---:|---:|---:|---:|---:|---:|
| gemv_q8_0 | 97 | 2456.1 | 73.3 | 802.51 | 327 | 36 |
| gated_delta_net | 18 | 255.4 | 7.6 | 20.07 | 79 | 9 |
| swiglu | 24 | 152.7 | 4.6 | 1.03 | 7 | 1 |
| rmsnorm | 18 | 128.0 | 3.8 | 0.46 | 4 | 0 |
| conv1d_silu | 18 | 127.7 | 3.8 | 4.14 | 32 | 4 |
| attention_decode | 6 | 116.8 | 3.5 | 0.31 | 3 | 0 |
| rope | 6 | 55.5 | 1.7 | 0.27 | 5 | 1 |
| sampler | 2 | 51.9 | 1.5 | 4.10 | 79 | 9 |
| embed_gather | 1 | 5.7 | 0.2 | 0.00 | 1 | 0 |

Top 5 ops: `gemv_q8_0 ffn_gate_up` 632 µs (18.9 %, 33 % of peak), `ffn_down` 492 µs (14.7 %, **21 %** of peak),
`qkv_z_beta_alpha` 492 µs (14.7 %, 36 %), `lm_head` 366 µs (10.9 %, 81 %), `ssm_out` 273 µs (8.1 %, **16 %**).

## What the profile says

1. **GEMV efficiency is the 4B's gap, not dispatch count.** GEMVs are 85 % of the 4B token, and the Q4_K ones reach 35 to 49 %
   of peak (Q6_K 56 to 65 %). Fusing every small kernel away would save about 0.8 ms of 8.2.
2. **Q8_0 beta/alpha on the 4B is pure latency**: 64 rows (16 workgroups) at 24.8 µs each, 7.3 % of the token for 0.2 MB.
   Folding them into the Q4_K qkv dispatch removes that.
3. **Small kernels cost 6.5 to 7.2 µs each** whatever they do (swiglu, gated rmsnorm, conv, rope): the dispatch floor. On the
   0.8B they're 12 % of the token, so fusing them is worth it there.
4. **Few-row Q8_0 GEMVs on the 0.8B** (ffn_down, ssm_out, attn_output: 1024 rows, 256 workgroups) reach only 16 to 21 % of
   peak. They need more parallelism per row (split-K or more threads per row), not fusion.
5. Attention at depth 0 is small (2 %); GDN is 4 to 8 %.

## Workgroup size sweep (T086 input), same process build, two interleaved rounds

`OIL_GEMV_WG` applied to every GEMV (NR = 4 rows per workgroup). Kernel µs per token:

| model | WG 64 | WG 128 | WG 256 |
|---|---:|---:|---:|
| 4B round 1 / 2 | 8274 / 8101 | 8533 / 8126 | 10711 / 10611 |
| 0.8B round 1 / 2 | 3359 / 3324 | 3523 / 3149 | 3686 / 4195 |

64 threads (the default) is best or tied; 256 is 25 to 30 % slower. Workgroup size is not the lever.

## After T085 fusion (A/B, same build, interleaved)

Each fusion can be switched off with `OIL_NO_FUSE=tail,conv,gnorm,swiglu` (or `all`), so every row below is the same binary.
48 timed tokens per run, two rounds (`ab1`), kernel µs per token. Contention varied between rounds; compare within a round.

| config | 4B dispatches (per layer) | 4B r1 / r2 µs | 0.8B dispatches (per layer) | 0.8B r1 / r2 µs |
|---|---|---:|---|---:|
| unfused (`all` off) | 284 (8.75) | 12281 / 14736 | 190 (7.75) | 4012 / 4320 |
| **fused (all on)** | **180 (5.50)** | **8705 / 7802** | **130 (5.25)** | **3490 / 3553** |
| tail off | 204 (6.25) | 10300 / 9333 | 130 (5.25) | 3694 / 4482 |
| conv off | 204 (6.25) | 9164 / 10122 | 148 (6.00) | 3833 / 4847 |
| gnorm off | 204 (6.25) | 8999 / 10188 | 148 (6.00) | 3823 / 4758 |
| swiglu off | 212 (6.50) | 8901 / 9556 | 154 (6.25) | 4864 / 4465 |

- **T085 target met**: 5.50 dispatches per layer on the 4B and 5.25 on the 0.8B (at most 6; full layers past 256 positions add
  the attention combine pass).
- Fused beats unfused in every round on both models: about 30 % less kernel time on the 4B and 13 to 18 % on the 0.8B.
  Turning any single fusion off is slower in every round but one (0.8B tail off r1 is within noise; the 0.8B has no Q8_0 tail).
- The fusions: Q8_0 beta/alpha rows ride in the Q4_K qkv dispatch (`TAIL_Q80`); conv1d + SiLU in the qkv GEMV's store; the
  gated per-head RMSNorm on the `ssm_out` GEMV's input; SwiGLU in the gate/up GEMV's epilogue (gate and up rows paired per
  workgroup). On the 4B, the merged qkv dispatch costs 1.62 to 1.75 ms against 1.21 + 0.59 ms for the two it replaces.
- Correctness: `graph_qwen35` layer-by-layer against the CPU reference passes on the 0.8B (worst layer 3.7e-4) and the 4B
  (worst 1.2e-3, tolerance 5e-3); long-context batched vs token paths agree; parity (teacher-forced vs llama.cpp) and
  determinism pass.

## T086 GEMV tuning: nothing kept

| change | 4B r1 / r2 µs | 0.8B r1 / r2 µs | vs fused |
|---|---:|---:|---|
| WG 128 / 256 (unfused graph, sweep above) | see sweep | see sweep | equal or 25-30 % slower |
| NR = 8 rows per workgroup | 9753 / 10120 | 3960 / 5085 | slower |
| Q8_0 one block per thread (10 aligned loads per 32 weights) | 8717 / 8599 | 3572 / 6110 | no gain |

64 threads and 4 rows per workgroup stay. No per-vendor table and no autotune were committed: on the 3080 Ti the default won
every comparison, so there is nothing to tune towards yet. The UHD 750 sweep is open.

## T087 Q4_K repack: not done

Not attempted. Q4_K blocks are already 144 B (9 aligned vec4s) and 8 adjacent threads read one block's 128 nibble bytes, so a
warp reads 576 contiguous bytes per row: the loads already coalesce. The prefill matmul also reads the raw blocks, so a repack
would need a second copy of the weights or a matmul change in another lane's file. The profile points elsewhere (below).

## T088 unchecked shader modules: faster, kept opt-in

`OIL_UNCHECKED_SHADERS=1` builds modules with `create_shader_module_trusted(.., ShaderRuntimeChecks::unchecked())`; naga still
validates them. Fused graph, same build, same-round pairs (ab1 two rounds, ab2 three rounds):

| | 4B kernel µs (checked → unchecked) | 0.8B kernel µs (checked → unchecked) |
|---|---|---|
| ab1 r1 / r2 | 8705 → 7757 / 7802 → 9929 | 3490 → 3021 / 3553 → 2609 |
| ab2 r1 / r2 / r3 | 7849 → 7023 / 8049 → 7739 / 19734 → 19649 | 3173 → 2711 / 10059 → 6188 / 7908 → 8068 |

Unchecked is faster in 7 of 10 pairs; in the quieter rounds 10 to 15 % (the 0.8B's Q8_0 GEMV, whose every unaligned word load
carried a bounds check, goes 2.68 → 2.28 ms). The default stays checked until the lead confirms it on an idle machine.

## T089: not warranted by this profile

The gap is the GEMV inner loops (35 to 57 % of peak) and fixed per-dispatch cost, both addressable in WGSL. Nothing here
shows naga's output as the limit, so no SPIR-V/MSL passthrough was started.

## What to do next (from this profile)

1. Few-row GEMVs on the 0.8B (`ffn_down`, `ssm_out`, `attn_output`: 1024 rows, 16 to 21 % of peak) need split-K or more threads
   per row.
2. The Q4_K GEMV at K = 2560 runs 80 tasks per row on 64 threads (two passes, the second 25 % full). A task shape that fills
   the workgroup at K = 2560 is the next experiment for the 4B's largest op (`ffn_gate_up`, 27 % of the token).
3. Flip unchecked shaders on by default once confirmed idle.
4. The session's decode loop (readback ring) runs well below the untimed back-to-back rate (97.5 vs about 122 tok/s at
   baseline); that's the wire/session lane's `decode_plan.rs`, worth profiling CPU-side.

## Not measured

- Apple M2: Rust isn't installed on the Mac and the disk has 3.1 GB free; a toolchain plus a wgpu release build needs about
  3 GB, so it was skipped rather than delete anything.
