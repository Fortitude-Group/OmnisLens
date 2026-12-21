# Decode round 4: the Gated DeltaNet decode kernel (lane J3)

RTX 3080 Ti, Vulkan, 2026-12-20, evening. Qwen3.5 4B Q4_K_M (32 value heads, 16 key heads,
dk = dv = 128, 24 linear layers) and 0.8B (16/16, 18 linear layers). Per-op times are
`profile_decode --depth 2048 --peak 912 --bench` timestamps (µs a token, summed over layers).
Every GPU run held the shared lock; other lanes were building all session, so untimed rates
swung by 1-2 % between identical runs.

**Result: `decode_v4` is about 1 µs a layer faster (28 µs a token on the 4B, 18 on the 0.8B), but
it isn't bit-exact with `decode_lb`, and that tips the 4B int8 graph test just over its limit.
So it's in, but opt-in (`OIL_GDN_V4=1`). The lead decides whether to flip it on (see the end).**

## Where the time goes

The state is 2 MB a layer on the 4B (32 x 128 x 128 f32), read and written every token, so
4.2 MB of traffic a layer. (`profile_decode`'s "est. MB" column counts it once, so its 18 % of
peak is really about 36 %.) At 24 dispatches the timed cost is 300 µs, 12.5 µs a dispatch, of
which about 7 µs is the timed intercept (a `quantize_x` that moves 30 KB reads 7-9 µs). The
standalone loop (`gdn_decode_timing`, 24 distinct states so nothing stays in L2, wall time) is a
better guide: `decode_lb` took 8.5 µs a layer against a plain read-and-write copy of the same
state at 7.4 (decode-round2-depth.md). So there was about 1 µs a layer to win in the kernel, and
that's what `decode_v4` takes. Everything left is the state's own bytes and the dispatch.

## What won (opt-in): `decode_v4`

Each thread holds 4 state rows of 4 adjacent columns as `vec4`s (128-thread workgroups, 16
columns each, 8 tiles a head as before), so the state moves in 16-byte loads and stores, a
quarter of the instructions. Column quad fastest in the lane layout, so three shuffle-xor steps
sum a subgroup's 8 row groups, and only 4 partials per subgroup go through shared memory. Two
barriers, as `decode_lb`. It's in its own include file (`gated_delta_net_v4.wgsl`) to keep
`gated_delta_net.wgsl` under 500 lines.

Standalone, µs a layer (two rounds each, same sitting):

| variant | 0.8B shape | 4B shape |
|---|---:|---:|
| `decode_lb` (default) | 6.54 / 6.54 | 8.48 / 8.44 |
| **`decode_v4`, 4 rows x 4 columns, 128 threads** | **5.62 / 5.63** | **7.45 / 7.44** |
| 2 rows a thread, 256 threads | 6.48 / 6.46 | 8.74 / 8.77 |
| 8 rows a thread, 64 threads | 5.38 / 5.37 | 7.61 / 7.62 |
| 2 column quads, 8 rows (one subgroup a workgroup, 16 tiles) | 5.71 / 5.81 | 7.56 / 7.67 |
| 8 column quads (32 columns, 4 tiles) | 5.98 / 5.99 | 7.87 / 7.87 |
| 8 column quads, 8 rows | 6.10 / 6.07 | 8.05 / 8.19 |
| 16 rows a thread (register spill) | 13.87 / 13.92 | 16.51 / 16.48 |
| one 256-thread workgroup a head (32 quads x 16 rows) | 15.53 / 15.53 | 17.22 / 17.15 |
| 8 rows, ordered shared-memory sums (bit-exact attempt) | 6.75 / 6.73 | 8.61 / 8.57 |

In the decode graph (timed µs a token, two rounds, alternated in one sitting):

| | 4B GDN | 0.8B GDN |
|---|---:|---:|
| `decode_lb` | 299.8 / 300.0 | 182.7 / 182.0 |
| `decode_v4` 4 rows | 270.9 / 273.5 | 163.9 / 164.0 |
| `decode_v4` 8 rows | 282.0 / 272.1 | 167.9 / 167.2 |
| `decode_v4` 2 rows | 301.2 / 295.2 | 170.1 / 169.2 |

End to end, `oil bench --runs 5`, decode tok/s, A/B alternated (`decode_v4` was the default in
that build, `OIL_NO_FUSE=gdn_v4` brought `decode_lb` back):

| run | d0 | d512 | d2048 |
|---|---|---|---|
| 0.8B lb, round 1 | 594.0 ± 1.5 | 591.0 ± 0.4 | 580.9 ± 1.5 |
| 0.8B v4, round 1 | 600.1 ± 0.6 | 595.5 ± 0.5 | 585.6 ± 0.6 |
| 0.8B lb, round 2 | 594.0 ± 1.2 | 589.3 ± 1.1 | 580.8 ± 2.1 |
| 0.8B v4, round 2 | 601.1 ± 0.5 | 595.4 ± 1.1 | 585.8 ± 0.6 |
| 4B lb, round 1 | 220.9 ± 0.7 | 215.8 ± 0.6 | 211.5 ± 1.2 |
| 4B v4, round 1 | 220.7 ± 0.6 | 215.5 ± 0.4 | 213.3 ± 1.4 |
| 4B lb, round 2 | 218.9 ± 0.3 | 213.6 ± 0.6 | 212.7 ± 0.8 |
| 4B v4, round 2 | 220.3 ± 0.8 | 214.2 ± 1.1 | 214.7 ± 0.5 |

The 0.8B gains 1.0 / 0.8 / 0.8 % in both rounds. On the 4B the means are 219.9 / 214.7 / 212.1
against 220.5 / 214.9 / 214.0 (+0.3 / +0.1 / +0.9 %): 28 µs is 0.6 % (1.3 tok/s), about the
run-to-run swing on a busy machine, so the timestamps are the firmer evidence there.

## Numerics

`decode_v4` sums rows in a different order (shuffle tree over 4-row partials against
`decode_lb`'s 8-row partials added in order), so the low bits move.

- Kernel tests: `decode_v4` against the f64 reference on both shapes over three chained calls,
  within the same 1e-3 as the other entries. All 7 kernel tests pass.
- Greedy 64 tokens (`plan_decode`'s prompt), `decode_v4` against `decode_lb`: identical token
  ids on both models, f32 and int8 activations.
- Teacher-forced perplexity over 2992 tokens of spec.md (`decode_int8_activation_perplexity`):

| | 0.8B f32 | 0.8B int8 | 4B f32 | 4B int8 |
|---|---:|---:|---:|---:|
| `decode_lb` | 14.9755 | 14.9654 | 9.3887 | 9.3419 |
| `decode_v4` | 14.9756 | 14.9778 | 9.3887 | 9.3614 |

  f32 is unchanged to four decimals. The int8 path moves by 0.1-0.2 %, in opposite directions
  on the two models: a different low bit flips a few int8 roundings downstream.
- `graph_qwen35 --ignored`: five of six pass. `qwen35_4b_int8_decode_graph_matches_reference`
  fails, deterministically: on the one-token prompt layer 27 (full attention) reads a scaled
  error of 0.11 against the test's 0.1 limit; `decode_lb` reads 0.087 there. Layer 22 (a GDN
  layer) improves (4.9e-3 with `decode_lb`, 1.8e-3 with `decode_v4`). The test's own
  comment documents 7.1e-2 as the worst layer when the limit was set; master is already at
  0.092, so any change to low bits anywhere upstream can tip it.

## What lost

- **Bit-exact `decode_v4`.** Same 8 rows a thread as `decode_lb`, partials added in row-group
  order through shared memory. It was no faster than `decode_lb` (8.57 against 8.48 µs a layer)
  and still not bit-exact: about 18 % of state entries differed after one token. The driver
  contracts multiplies and adds into FMAs differently for scalar and vector code; three
  explicit-`fma` patterns didn't reproduce `decode_lb`'s bits either. Dropped.
- **One workgroup a head** (the shape a GDN-plus-gated-norm-plus-quantise fusion would need, with
  no cross-workgroup step): 2x slower standalone (17 against 8.5 µs a layer), so it would cost
  more than the `quantize_x ssm_out` dispatch it removes. Not pursued; together with round 3's H1
  that closes off folding ssm_out's input quantisation into GDN.
- **More state per thread** (16 rows): spills, 2x slower.
- **f16 state**: not tried. The chunked prefill kernel (out of this lane's scope) reads and writes
  the same f32 state, so it would have to change with it, and halving the state's precision in a
  recurrence that runs for thousands of tokens needs a proper long-context check.

## For the lead

`OIL_GDN_V4=1` turns it on (Vulkan/Metal devices with exact 32-wide subgroups, gated on
COOPMAT/COOPMAT8). To make it the default: raise the 4B int8 graph test's layer limit (0.1 to,
say, 0.15, since master already sits at 0.092 and the margin is a coin toss), then flip the knob
to `OIL_NO_FUSE=gdn_v4`. Worth 28 µs a token on the 4B, 18 on the 0.8B.
