# Decode GEMVs over int8 x (wave E, lane A)

Measured 2026-12-19/20 on the RTX 3080 Ti (Vulkan, NVIDIA 610.47), wgpu 31.0.1, Qwen3.5 4B Q4_K_M, depth 0 unless
stated. Kernel times are GPU timestamps from `examples/profile_decode.rs` (64 timed tokens), µs per token summed over
layers. Every GPU run held the shared GPU lock. Three lanes were building and testing on the same machine throughout, so
the profiler's "untimed back-to-back" figure and session tok/s swung by up to 40 % between identical runs (CPU contention
starves the submit thread). Kernel timestamps held to about 2 % between rounds. The end-to-end figures at the bottom come
from a quiet window at 04:00 with `oil bench` at High priority, and agree run to run to within 0.5 %.

## The mechanism

On master the Q4_K GEMV was 70 % of the 4B token at 36 % of peak bandwidth. Each thread read 32 f32 x values (128 B), plus
32 norm weights with the fused RMSNorm, for every 16 B of nibbles, and reconverted nibbles to floats. The weights were a
third of the bytes each workgroup touched.

The change follows llama.cpp's CUDA MMVQ (MIT; idea only): quantise the GEMV input once per call to int8 blocks of 32
(`kernels/quantize_x.wgsl`, one small dispatch, the RMSNorm weight or gated head norm folded in), then let the Q4_K and
Q6_K GEMVs read int8 x and use `dot4I8Packed`. A Q4_K task now reads 16 B of nibbles and 32 B of x, and the inner loop
is eight integer dot products. naga 31 emits `OpSDot` on Vulkan when the device has `VK_KHR_shader_integer_dot_product`
(the 3080 Ti does), `dot4add_i8packed` on DX12 SM 6.4+, and a polyfill elsewhere (Metal, older DX12, WebGPU without the
feature), so the kernels build everywhere; the f32 path stays as the fallback (`OIL_XQ8=0`, and integrated/Apple GPUs,
which weren't measured).

With x in int8, a thread's registers rather than its x loads limit how many threads run at once, so the follow-up wins
were all about fewer rows per thread and fewer passes.

## Per-op, µs per token (timestamps)

| op | master | XQ8 (c4eebbd) | + Q8_0 tail first, 96 threads (203e7c5) | + fewer rows (c18d403) | + LM head 8-weight tasks, whole-block tail (6147a72, f99c3f3) |
|---|---:|---:|---:|---:|---:|
| `gemv_q4k ffn_gate_up` | 2230 | 1586 | 1385 | 1301-1320 | 1306 |
| `gemv_q4k qkv_z_beta_alpha` | 1650 | 1341 | 906 | 756-774 | 765 |
| `gemv_q6k lm_head` | 821 | 710 | 711 | 698-708 | 655-665 |
| `gemv_q6k ffn_down` | 629 | 587 | 593 | 534-542 | 543-548 |
| `gemv_q4k ssm_out` | 604 | 406 | 410 | 378-382 | 382 |
| `gemv_q4k ffn_down` | 453 | 401 | 398 | 382-385 | 382 |
| `gemv_q4k q_gate_k_v` | 341 | 237 | 208 | 196-199 | 198 |
| `gemv_q4k attn_output` | 142 | 128 | 129 | 121-122 | 121-123 |
| `gemv_q6k q_gate_k_v` | 112 | 106 | 104 | 95-97 | 96-98 |
| `quantize_x` (all) | - | 968 | 989 | 989 | 989 |
| kernel time per token | 7647 | 7120 | 6515 | 6099-6187 | 6117-6135 |
| untimed back to back, tok/s | 137-142 | | | | 201-203 |

`quantize_x` looks expensive in this table because timestamps inside a pass add about 3-4 µs to every dispatch (the
timed sum is ~1000 µs above the untimed rate). Skipping it outright (wrong output, timing only) cut timed kernel time by
910 µs but the untimed rate by only ~2 %: most of what the table charges it is the timestamp cost.

## What was tried and lost

| try | result |
|---|---|
| Two tasks a thread per pass, both loaded before use (`U2`) | every Q4_K op 10-25 % slower (registers) |
| 8 rows a workgroup (`NR8`) | `qkv` 906 -> 1299, `ffn_gate_up` 1385 -> 1523 |
| 1 row a workgroup for `qkv` | 807 vs 763 at 2 rows (kept 1 row only for the few-row non-SwiGLU GEMVs) |
| Q6_K 2 rows for the LM head | 705 -> 818 (it keeps 4 rows and its row split) |
| Q6_K 8-weight tasks everywhere | `ffn_down` +1 %, attention V rows +12 %; kept for the LM head only |
| Threads per workgroup 128-256 for the K = 9216 `ffn_down`s, Q4_K and Q6_K | flat or worse |
| Turning XQ8 off per op (`OIL_XQ8_SKIP=ffn_down`, `ssm_out,attn_output`) | timed sum ~90 µs lower, but each op itself 15-45 % slower; the untimed rate was within noise |

The whole-block Q8_0 tail (f99c3f3) doesn't show in its own row: the beta/alpha rows run first inside
`qkv_z_beta_alpha`, and the profile can't separate them. Disabling the tail fusion altogether (`OIL_NO_FUSE=tail`) costs
290 µs of timed kernel time and ~5 % untimed, so the fused tail is worth keeping.

## End to end

`oil bench`, prompt 512, generate 128, greedy, 3 warm-ups and 5 measured runs, decode tok/s (mean ± sd). Same binary
(f99c3f3), with `OIL_XQ8=0` selecting the f32 path, which is what master runs.

| model | depth | f32 x (`OIL_XQ8=0`) | int8 x (default) | llama.cpp CUDA (lead's baseline) | llama.cpp Vulkan |
|---|---:|---:|---:|---:|---:|
| Qwen3.5 4B Q4_K_M | 0 | 149.9 ± 0.2 | **208.2 ± 0.4** (repeat 206.4) | 194.7 | 176.8 |
| Qwen3.5 4B Q4_K_M | 2048 | 143.9 ± 0.2 | **199.2 ± 0.3** (repeat 197.9) | 192.7 | |
| Qwen3.5 0.8B | 0 | 423.7 ± 2.3 | 423.1 ± 1.2 | | |
| Qwen3.5 0.8B | 2048 | 436.3 ± 1.4 | 437.0 ± 0.8 | | |

So the 4B decodes +39 % against the f32 path and beats llama.cpp CUDA by 7 % at depth 0 and 3 % at depth 2048. That
falls short of the 215 tok/s (+10 %) target. The 0.8B doesn't move: every GEMV in it is Q8_0, which is lane B's kernel
and has no int8-x path here (`has_xq8` covers `gemv_q4k` and `gemv_q6k` only).

Noise warning. Earlier `oil bench` runs of this same build reported 166-169 tok/s for the 4B, consistently, while other
lanes were compiling. Instrumenting the session's decode loop showed it is GPU-bound when the machine is quiet (4.82 ms
a token, matching the profiler's untimed rate), so the low figures were contention, not the code. Headline numbers need
an idle machine.

## Numerics

The kernels compute exactly what the int8 x implies (`tests/kernel_quantize_x.rs`: within 1e-4 of a CPU GEMV over the
read-back int8 x, and within 1 % of max |y| against f32 x). Greedy `oil run` output is byte-identical with `OIL_XQ8` 0
and 1 on the 4B and 0.8B.

`graph_qwen35`'s 4B layer-by-layer check FAILS with the int8 path on: its tolerance is a scaled error (max abs diff over
max |ref|) of 5e-3, written for an all-f32 GPU path. With int8 x the worst layer is 7.1e-2 (layer 29) and the logits
1.5e-2; with `OIL_XQ8=0` the logits are 1.8e-4 and the test passes. Most of it is `ffn_down` (its SwiGLU input has a few
huge channels, so the other 31 values in their blocks lose precision): keeping `ffn_down` in f32 halves the worst layer to
3.0e-2, still over. This is the error llama.cpp's q8_1 activations carry too.

At the level that matters it doesn't show: teacher-forced perplexity of the 4B over 3069 tokens of `spec.md` (a scratch
`score_answer` loop) is 13.0070 with f32 x and 13.0079 with int8 x (+0.007 %); 12.9915 with `ffn_down` in f32. The
graph test isn't lane A's file, and the tolerance is not loosened here: that needs a decision (see the report).

## What's left

- Q8_0 over int8 x (the 0.8B, and the 4B's 64 beta/alpha rows are already done in the Q4_K tail). Needs `has_xq8` to take
  `gemv_q8_0` and lane B's kernel to read the XQ8 layout; lane B noted the tolerance question.
- `quantize_x` is 4 dispatches a layer. Folding it into the producers (the RMSNorm, the GDN output, the SwiGLU) would
  save the dispatches but needs a cross-workgroup amax per 32-block, or a different block shape.
- Lane C's two fusion requests (sampler top-k candidates in the LM head epilogue; the attention combine in the
  `attn_output` prologue) are worth 1-2 % each on the 4B by their numbers; not attempted.
- The remaining Q4_K GEMVs sit at 60-71 % of peak by timestamps. `ssm_out` (K = 4096, 2560 rows) is the outlier at 41 %:
  short dispatches where launch and tail dominate.
