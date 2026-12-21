# Decode outside the GEMVs: RTX 3080 Ti, Vulkan (wave E, lane C)

Measured 2026-12-19/20 on an idle card: every GPU run took the machine-wide lock, so no other lane's run overlapped.
Release build, wgpu 31, NVIDIA 610.47. Tools: `examples/profile_decode.rs` (per-dispatch timestamps plus untimed
back-to-back tokens) and `oil bench` (`Session::bench`, readback included).

## 1. Why the 0.8B profile disagreed with the session

Before this lane, `profile_decode qwen3.5:0.8b` reported 190 tok/s untimed back to back, while `oil bench` measured 422 tok/s.
For the 4B the two agreed. There were three causes, each settled by a run under the lock:

1. **GPU clocks.** The untimed measurement was a single burst of 64 tokens straight after eight waited warm-up tokens. On
   the 0.8B that burst lasts about 150 ms, which ends before the card leaves its idle clocks. The 4B's burst lasts about
   450 ms, long enough to boost. Same binary, same process layout:

   | 0.8B, depth 0 | untimed tok/s |
   |---|---:|
   | no clock warm-up (`--warmup-ms 0 --rounds 1`, the old behaviour) | 270.3 |
   | 2 s warm-up, best of 3 rounds (new default) | 444.9 / 447.9 |
   | `oil bench` | 422 |

   The profiler now keeps the GPU busy for `--warmup-ms` (default 2000) before it measures anything, and reports the best of
   `--rounds` (default 3) untimed rounds.
2. **Timestamps inflate every dispatch by about 3.8 µs.** With warm clocks the sum of the per-dispatch times is 2736 µs
   against 2233 µs per token untimed: about 500 µs spread over 130 dispatches. A 3 µs kernel reads as 7. Small ops are now
   measured by their marginal cost: `--skip <label,...>` drops those dispatches from the graph (the values go wrong, the
   timing doesn't), and the change in the untimed rate is what the op costs.
3. **The sampler ran a different path.** The profiler never wrote the sampler's uniform, so the sampler saw `vocab = 0`,
   `top_k = 0` and ran its top-64 radix select (55 µs). It now writes the session's greedy settings, as `oil bench` uses
   (25 µs timed).

The corrected 0.8B per-op table went to omnis memory `profile/0.8b-fixed` for lanes A and B.

## 2. Gated DeltaNet decode

The recurrence ran the prefill kernel (`main`) at T = 1: 4 column tiles per head (64 workgroups on the 0.8B's 16 value heads,
fewer than the card's 80 SMs), with the state, q/k and gate loads spread over several barrier-separated phases. The new
`decode` entry issues every global load (its 8 state rows, q, k, v, beta, alpha) before the first barrier, so they overlap
in one memory round trip, and splits each head into 8 column tiles (128 / 256 workgroups). `main` stays for prefill and
the trace (`OIL_NO_FUSE=gdn_decode` brings it back for decode).

Timed GDN µs per token (sum over layers, depth 0, same build, A/B by environment):

| variant | 0.8B (18 layers) | 4B (24 layers) |
|---|---:|---:|
| `main`, 4 tiles (before) | 253.6 | 377.0 |
| `decode`, 8 tiles of 16 columns (kept) | 189.4 | 311.5 |
| `decode`, 16 tiles of 8 columns | 239.9 | 416.3 |
| `decode_sg`: registers + subgroup shuffles, no barriers, after llama.cpp's CUDA kernel | 490.5 | 855.9 |

The llama.cpp-style variant (each thread holds 32 rows of one column in registers, 4-lane shuffles for the dot products,
no shared memory) ran 2.6x slower through naga/Vulkan, so it was removed.

## 3. Attention: rope folded in, combine split, chunk policy

The decode step used to run three dispatches per full-attention layer: rope + KV append, the split-KV partial and the
combine. Now there are two.

- **Rope folded into the partial.** When q, k and v sit in one projection buffer, the partial reads q, k and v from it.
  It applies the q/k RMS norms and the rotation itself, and the last chunk's workgroup writes the new K/V row into the
  cache before scoring it. `OIL_NO_FUSE=rope` brings back the separate dispatch. The trace path swaps in the TRACE
  variant of the same fused kernel. `session_trace` and the `attention_topk` capture tests pass, and
  `tests/kernel_attention_rope.rs` checks the fused path against the separate one, on Qwen3.5 and Qwen2 shapes at five
  positions. Outputs match within 1e-4 and the cache halves within 1 ulp.
- **Combine split over head dims.** There is one workgroup per (head, 64 dims) instead of one per head, giving 4x the
  workgroups.
- **Chunk policy.** The policy now splits short contexts into 32-position chunks too. Before, a context under 256 ran
  as one chunk, which left the 0.8B with 2 workgroups. The partial buffers also hold up to 256 chunks of 32 positions,
  where they used to be capped at 64-position chunks. At depth 2560 with a 4096 cache, that allows 80 chunks instead of
  40.

Untimed tok/s (and timed partial µs), from `profile_decode` A/B runs by environment knob on the same build:

| step | 0.8B d512 | 0.8B d2560 | 4B d512 | 4B d2560 |
|---|---:|---:|---:|---:|
| fused rope, old chunk policy | 444.5 (139.1) | 419.8 (159.4) | 142.6 (196.4) | 139.4 |
| + 32-chunks at short contexts | 459.4 (101.8) | 445.0 (152.5) | 141.8 (145.7) | 139.3 (244.3) |
| + 256-chunk partial buffers (kept) | 462.0 (102.3) | 450.1 (125.0) | 142.4 (144.9) | 140.4 (244.9) |
| 16-position chunks | 460.7 (85.5) | 449.7 (125.2) | 142.1 (130.1) | 140.1 (219.3) |
| target 256 workgroups instead of 128 | 458.1 | 451.0 | 142.1 | 140.0 (219.4) |

The 16-position chunks and the 256-workgroup target cut the timed partial. The combine grew by about the same amount,
and the untimed rate didn't move, so both were dropped. With the rope folded in, the 4B's separate rope dispatch
(76.5 µs timed over 8 layers) is gone.

## 4. Host overhead and submits

`profile_decode` now also times tokens at one position, recorded one per submit and eight per command buffer. The two
come out the same: 2224.6 against 2224.2 µs per token on the 0.8B at depth 2560, and 7067.9 against 7097.7 µs on the 4B.
With the 3-deep readback ring and decode-ahead 2, the GPU doesn't wait on the host between tokens. So batching two tokens
into one submit (a `program.rs` change) wouldn't buy anything, and I haven't asked for it.

The `decode_ahead` sweep (1/2/3) ran while other lanes were compiling (±70 tok/s), so it settles nothing. Benches since
then wait until no rustc is running.

## 5. Result

`oil bench` decode tok/s on the 3080 Ti: prompt 512 then 128 generated, 5 runs, no rustc running.

| model | before (wave start) | after | llama.cpp CUDA | target |
|---|---:|---:|---:|---:|
| 0.8B Q8_0, depth 0 | 422 | 445.1 ± 1.5 | 473 | 520 |
| 0.8B Q8_0, depth 2048 | 433 | 458.9 ± 1.7 | 473 | 520 |
| 4B Q4_K_M, depth 0 | 142 | 145.0 ± 0.1 | 195 | 215 |
| 4B Q4_K_M, depth 2048 | 136 | 140.4 ± 0.2 | 193 | 215 |

With trace on, the 0.8B runs at 402.2 / 408.2 tok/s: 90% and 89% of untraced, against the 70% floor.

Timed non-GEMV µs per token after the changes (`profile_decode`, depth 512 / 2560):

| op | 0.8B | 4B |
|---|---:|---:|
| gated_delta_net | 188.9 / 190.1 | 309.8 / 312.4 |
| attention partial (rope folded in) | 101.1 / 125.0 | 143.7 / 242.4 |
| attention combine | 54.0 / 70.9 | 75.5 / 83.6 |
| sampler (greedy) | 24.1 / 24.3 | 24.5 / 24.8 |
| embed_gather | 6.2 / 5.8 | |

Marginal cost of the combine (`--skip combine`, 0.8B, depth 2560): 449.7 to 459.0 tok/s untimed, so about 45 µs per
token over 6 layers. That's the next non-GEMV item worth taking, by folding it into the attn_output GEMV (lane A's file:
see omnis memory `request/decode-rest`).

### What this lane can't reach

At depth 2560 the 0.8B's GEMVs are 2351 of 2767 timed µs (85%). Untimed, a token costs 2222 µs. Even if every non-GEMV
kernel cost nothing, the 0.8B would land at about 520-530 tok/s. The 520 and 215 targets have to come mostly from the
GEMVs. ssm_out runs at 16% of peak bandwidth, attn_output at 21%, ffn_down at 29% and ffn_gate_up at 32%, against 80%
for lm_head.
