# Decode round 4: attention decode at depth (lane J6)

RTX 3080 Ti, Vulkan, 2026-12-21, 00:30 to 03:20, sharing the card with lane J5 through the GPU
lock (no ffmpeg in that window). Qwen3.5 4B Q4_K_M, branch from master 9f6924f.

**Result: nothing ships.** Seven variants of the attention partial, all correct (four of them
bit-exact), and none is faster in the graph. The kernel stays as it is and the default chunk
target stays at 32. What the branch keeps is measurement: an `OIL_ATTN_TARGET` knob for the V16
chunk target (default unchanged), a context knob on the standalone timing test, a timing test of
the graph-shaped pair (rope-folded partial plus the combine folded into quantize_x), and four
more chunk shapes in the correctness test.

## The starting point

`profile_decode qwen3.5:4b --depth 2048 --peak 912 --bench`, master:

| | µs a token | GB/s | % of peak |
|---|---:|---:|---:|
| attention_decode partial rope (8) | 199.2 | 382 | 42 |
| quantize_x attn_output (8, with the combine) | 74.3 | 235 | 26 |
| untimed / `--bench` | 215.7 / 219.4 tok/s | | |

GQA sharing was already right: one workgroup takes all 4 query heads of a KV head as the lanes of
a vec4, so each K and V row is read once per KV head, not once per query head.

## Where the partial's time goes

The standalone test (`kernel_attention decode_timing`, now with `OIL_ATTN_TIMING_CTX`) is very
repeatable, to 0.1-0.3 µs between runs, so most of the work below used it rather than graph
profiles (which moved by ±5% run to run). Partial alone, 4B shape, µs, chunks 64 / 128 / 256:

| ctx | workgroups | partial |
|---:|---|---|
| 600 | 40 / 20 / 12 | 8.0 / 10.4 / 15.5 |
| 1100 | 72 / 36 / 20 | 8.4 / 10.6 / 15.5 |
| 2080 | 132 / 68 / 36 | 16.6 / 15.6 / 18.5 |
| 4096 | 256 / 128 / 64 | 29.0 / 25.7 / 24.3 |

A 256-position workgroup takes about 13 µs whether 12 or 36 of them run, so at depth 2048 (9
chunks of 256, 36 workgroups) the partial is bound by how long one workgroup takes, not by DRAM.
A diagnostic build with the key loop or the value loop turned off (not kept) splits that time:
at ctx 2080, chunk 256, keys only 9.9 µs, values only 10.2, both 18.7. The two phases cost about
the same and run one after the other.

## What was tried

All with an env knob, A/B'd standalone first, then in the graph-shaped harness or a profile.

| variant | numerics | result |
|---|---|---|
| 2 or 1 query heads a workgroup (more workgroups on the same chunks, chunk count unchanged) | bit-exact | slower: ctx 4096 chunk 256 24.9 → 27.4 (2 heads), 51.7 (1). In the graph at d2048, 2 heads gave 201 µs against 199 |
| prefetch: first key step before the rope prologue, first value step before the softmax reductions | bit-exact | tie: graph-shaped pair within ±1.5 µs at every position, profile 205 vs 194 at d2048 |
| 512 / 1024-thread partial workgroups | within tolerance | much slower: ctx 2080 chunk 256 18.5 → 20.2 / 31.6. Register pressure, I assume |
| eight key blocks and value rows a step (round 2 and 3 tried it in the graph, this is the standalone check) | bit-exact | tie: 15.6 → 14.5 at ctx 1100 chunk 256, 18.5 → 18.7 at ctx 2080 |
| one head a workgroup with scalar arithmetic (H1, a quarter of the FMAs and shared loads per workgroup) | bit-exact | wins at ctx 600 with long chunks (10.9 against 15.5 at chunk 256), loses at depth: ctx 2080 23.2 against 18.5, ctx 4096 40.0 against 24.3. Four workgroups reading each KV row cost more than the arithmetic saved |
| f16 to f32 by moving bits, with 2^112 folded into q and the weights (tests whether the conversions are the bottleneck) | bit-exact on the tests (f16 denormals could differ on a device that flushes) | no faster (ctx 2080 chunk 256 19.9 against 18.5). The conversions aren't it |
| keys and values in the same pass: 64-position sub-chunks with an online softmax, each sub-chunk's value rows loaded before its keys | within tolerance (max abs err 5.6e-9) | slower: ctx 2080 chunk 256 27.2 against 17.8. Four rounds of reductions and barriers a chunk cost more than the overlap gives |

The graph-shaped harness (`kernel_attention_rope rope_fold_decode_timing`, ignored: partial plus
fused quantize_x, wall µs a step over 200 steps, best of 4, pass overhead included) at positions
600 / 1100 / 2080 / 2600 / 4095:

| config | µs a step |
|---|---|
| master (target 32) | 22.7-25.1 / 24.5-27.8 / 32.8-36.3 / 34.5-37.6 / 41.3-44.2 |
| target 16 | 23.9-24.6 / 28.3-30.0 / 32.8-33.3 / 34.4-34.7 / 41.2 |
| target 64 | 24.1-24.7 / 24.8 / 32.3-32.4 / 37.5-37.6 / 41.2 |
| target 128 | 24.0-27.3 / 28.9-29.5 / 36.1-36.2 / 41.7-41.8 / 45.3 |
| H1 | 27.4-27.6 / 31.1-31.5 / 41.3-45.0 / 49.6-50.5 / 56.5-59.0 |
| H1, target 16 | 23.2-23.5 / 26.8-27.0 / 36.9-37.2 / 43.1-43.7 / 54.2-54.4 |

## The chunk target again (the one lever with a timed win)

Profile at d2048: target 64 takes the partial from 194-199 to 173.5 µs a token, but quantize_x
with the folded combine goes from 74-75 to 86 (the walk over twice the chunks). Same as round 3.
End to end, `oil bench qwen3.5:4b --runs 5 --depths 0,512,2048,4096`, alternated, decode tok/s:

| run | d0 | d512 | d2048 | d4096 |
|---|---:|---:|---:|---:|
| target 32, round 1 | 224.8 | 221.7 | 215.9 | 211.9 |
| target 64, round 1 | 222.4 | 217.9 | 214.7 | 212.5 |
| target 32, round 2 | 221.8 | 218.3 | 214.8 | 212.1 |
| target 64, round 2 | 221.8 | 217.7 | 215.8 | 212.2 |
| **mean 32 / 64** | 223.3 / 222.1 | 220.0 / 217.8 | 215.4 / 215.3 | 212.0 / 212.4 |

A tie at d2048 and d4096 and a small loss at d512, so 32 stays. Round 1's target-32 cells ran
on a fresher card than the rest, which is most of the d0/d512 gap.

## Numerics

Nothing that ships changes a bit: the kernel, the emitter's defaults and the trace path are as
on master. The variants were checked as they went: `kernel_attention` (including a bit-for-bit
comparison where a variant claimed it), `kernel_attention_rope`, `kernel_attention_qx` (same
bits under every variant) and `kernel_registry`. Final gate on the branch, `--features
reference`: kernel_attention, _rope, _qx, _topk, kernel_registry, plan_decode, session_trace and
`graph_qwen35 -- --include-ignored` (6 of 6, including qwen35_4b_int8_decode_graph_matches_reference)
all pass, clippy clean native and wasm32.

## What I'd try next

- **Spread quantize_x COMBINE's chunk walk over more threads** (lane J5's file). It runs 4
  workgroups. If the walk over 17 chunks cost what the walk over 9 does now, target 64 would be
  worth about 20 µs a token at d2048 (the partial's timed saving), and more chunks would also
  pay at d4096 and beyond.
- **Pipeline the sub-chunk pass properly:** load sub-chunk u+1's keys and values while u is
  reduced and accumulated. The plain version lost to its barriers, a double-buffered one might
  not. It needs about 64 more registers a thread.
- Longer contexts are already in good shape: at ctx 4096 the partial streams 16.8 MB in 24 µs
  (about 700 GB/s, 77% of peak), so the depth fade from here on is mostly the KV bytes.
