# Decode round 2: GEMVs, quantize_x and the sampler (lane F)

RTX 3080 Ti, Vulkan, 2026-12-20. Qwen3.5 0.8B Q8_0 and 4B Q4_K_M. Target: 0.8B ≥ 545 and 4B ≥ 222
decode tok/s at d0, d512 and d2048.

## End to end

`oil bench qwen3.5:0.8b qwen3.5:4b --runs 5 --against llamacpp:cuda`, one session, lane F branch
merged with master b60bc87 (lane G's attention and GDN work, plus the cool-down-once harness).

| Model | Engine | d0 | d512 | d2048 |
|---|---|---|---|---|
| 0.8B | OmnisLens | 600.3 ± 1.1 | 597.0 ± 0.7 | 588.9 ± 2.2 |
| 0.8B | llama.cpp CUDA | 471.3 ± 5.0 | 484.5 ± 9.2 | 475.8 ± 10.4 |
| 4B | OmnisLens | 216.8 ± 0.4 | 212.6 ± 0.8 | 209.3 ± 0.4 |
| 4B | llama.cpp CUDA | 191.0 ± 0.8 | 191.9 ± 1.3 | 189.2 ± 1.3 |

The 0.8B is 23 to 27% ahead and clears 545 at every depth. The 4B is 10.6 to 13.5% ahead and still
short of 222.

## What changed

1. **Many-row Q8_0 GEMVs stage x as int8 once per workgroup (`XS` + `XSQ` in gemv_q8_0.wgsl).** Four
   row groups of 64 threads share one workgroup. They quantise x (with the RMSNorm weight) into
   workgroup memory, eight lanes to a 32-block, taking the block max with three subgroup shuffles.
   The XQ8 integer loop then runs over that copy. There's no quantize_x dispatch, and the x and
   norm-weight loads happen once per 16 rows instead of once per 4. This applies to qkv, ffn_gate_up
   and q_gate_k_v on the 0.8B, and only with int8 activations on a discrete GPU.
   One-per-submit time went from 1781 to 1700 µs a token.
2. **One segment switch per task (`wl6` in Q8_0, `wl2` in Q4_K).** All of a task's weight loads now
   sit under one `switch`. A switch per load had split them into separate branches. On the 0.8B
   this took the GEMVs from 1700 to 1645 µs (qkv 435 → 395 µs timed). It's neutral on the 4B.
3. **Greedy sampler.** It skips the use-count reads when no penalty is set and takes the argmax with
   subgroup shuffles instead of an eight-barrier tree. The top-64 tail is written in parallel.
   Sampler time on the 0.8B went from 23.5 to 19.4 µs (timestamps).
4. **quantize_x a thread per vec4 (`QX_VEC`).** The old form ran a thread per block and walked eight
   strided loads in series. The new one does one coalesced pass with shuffles. 4B quantize_x went
   from 1000 to 925 µs timed over 129 dispatches. End to end the gain is within noise (0 to +0.7%).

## Numerics of int8 x on Q8_0

These come from the plan_decode `decode_int8_activation_perplexity` test, run over
specs/002-glass-box-engine/spec.md (2992 tokens):

| Model | f32 x | int8 x | greedy 64 |
|---|---|---|---|
| Qwen3.5 0.8B | 14.9756 | 14.9734 | 64/64 |
| Qwen2.5 0.5B Q8_0 | 20.4211 | 20.4354 | 64/64 |

The layer-by-layer graph tests are held to the all-f32 limit (5e-3), and they now see int8
rounding. On the 0.8B, prompt[..1] gives worst layer 9.8e-3 and logits 2.1e-2. On Qwen2.5,
layer 22 reaches 0.13 (its outlier dimensions) and the logits 4.3e-2. All seven graph tests pass
with `OIL_XQ8=0`. The test changes they need are under omnis memory `request/gemv-fuse`: pin the
strict tests to `int8_activations: Some(false)` and add an int8 twin.

## What lost (all reverted)

- **Full quantize_x for Q8_0 (`OIL_XQ8_Q80=1`).** 534 tok/s against 545: the extra dispatches ate
  the GEMV savings.
- **Staging f32 x (`OIL_Q80_XSQ=0`).** 531 tok/s. The 16 KB of shared memory hurt occupancy. Eight
  row groups were also worse than four, and so was staging the few-row GEMVs.
- **Quantising x in the loop, by pairs (XQL).** No gain.
- **Q4_K row groups with staged int8 x.** This regressed about 2% at one group and was much worse
  at two (194 against 208 tok/s).
- **Q4_K quantising x itself in a persistent workgroup (grid-stride over row groups).** 164 tok/s
  at 640 workgroups and worse at other counts. Every workgroup stages before its first weight load,
  so DRAM sits idle for the staging time. ffn_down (K 9216) went from 388 to 1145 µs.
- **L2 prefetch of the next GEMV's first 1 to 3 MB by the last workgroups.** Even with sparse sink
  stores, 4B went from 210 to 202 tok/s (1 MB) and 193 tok/s (3 MB). The prefetch competes for the
  same DRAM bandwidth.
- **Per-op threads and rows on the 4B's few-row GEMVs.** ssm_out and attn_output at 64 threads,
  NR 2, and ffn_down at 128 or 256 threads were all within noise or worse.
- **Skipping int8 for ffn_down, ssm_out or attn_output (`OIL_XQ8_SKIP`).** Each lost 0.3 to 3%, so
  int8 x pays for its quantize_x on every 4B GEMV.

## What's left on the 4B

The GEMVs are about 85% of the token. Q4_K runs at about 63% of peak bandwidth and Q6_K at about
71%. Skipping all 129 quantize_x dispatches (stale input, so a bound, not a result) takes the 4B
from 211 to 228 tok/s. Most of quantize_x's cost is its place between two dependent GEMVs, not its
work. Three ways to take that out without in-GEMV staging:

- The GDN kernel could write ssm_out's int8 input itself, since a workgroup owns whole heads and
  the gated norm is per head. That removes 24 dispatches.
- The attention combine could fold into quantize_x for attn_output (lane G's request): 74 µs a
  token is spent on the combine dispatch. That's 8 dispatches. I estimate 30 to 50 µs, not 74,
  because the combine's reads move onto quantize_x's critical path.
- The ffn_gate_up epilogue could produce whole 32-blocks of the SwiGLU output if a workgroup owned
  32 output rows, so ffn_down's input would need no quantize_x.
