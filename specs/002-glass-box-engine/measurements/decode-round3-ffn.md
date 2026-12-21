# Decode round 3: ffn_down's int8 input from ffn_gate_up (lane H2)

RTX 3080 Ti, Vulkan, 2026-12-20. Qwen3.5 4B Q4_K_M. Goal: drop the 32 `quantize_x ffn_down`
dispatches a token by having the gate/up GEMV write ffn_down's int8 input itself.

**Result: it lost, so it ships off by default** (`OIL_SWIGLU_XQ=1` turns it on).

## What was built

On the 4B the FFN is two dispatches: `gemv_q4k ffn_gate_up` (XQ8, SWIGLU epilogue, NR2, 96
threads, 9216 workgroups, one SwiGLU output each), then `quantize_x ffn_down` and the ffn_down
GEMV. SWIGLU_XQ (gemv_q4k.wgsl, `xo_epilogue`) adds to the gate/up workgroups:

- each workgroup stages its output's bits (xor a signalling-NaN tag, so 0 means empty) in a slot
  with `atomicStore`, then adds its output count to its 32-block's counter with `atomicAdd`;
- the workgroup that brings a counter to 32 quantises that block exactly as quantize_x's QX_VEC
  form does, writes the words, empties the slots and zeroes the counter (so no reset dispatch);
- it spins on each slot until that slot's value arrives, so correctness rests only on atomics to
  a single location (coherence) and the counter's RMW, not on ordering between locations, which
  WGSL doesn't promise. The spin is bounded at 10^6 loads.

The host (ops_gemv.rs) records the fresh copy in `Emit::xq_fresh`, and the next GEMV (ffn_down),
if its x and K match and it has no norm, binds that buffer and emits no quantize_x.

## Correctness

`tests/kernel_swiglu_xq.rs`: the int8 values, d, both d * sum q words and the sum of squares equal
quantize_x (QX_VEC) of the f32 SwiGLU output bit for bit, over NR 2/4/8, WG 64/96/128, F 256 to
9216, device and fallback paths; counters and slots are empty after every dispatch. A stress test
runs the 4B shape 1000 times over four alternating inputs, each checked bit for bit: all pass.

## Speed

`oil bench qwen3.5:4b --runs 5`, one session, alternating, CPU load 1-21%:

| SWIGLU_XQ | d0 | d512 | d2048 |
|---|---|---|---|
| off | 214.3 ± 0.6 | 210.7 ± 0.7 | 206.8 ± 0.6 |
| on | 210.6 ± 0.5 | 207.4 ± 0.3 | 202.5 ± 0.8 |
| off | 213.8 ± 0.4 | 210.4 ± 0.4 | 206.8 ± 0.8 |
| on | 210.7 ± 0.5 | 206.2 ± 0.8 | 203.1 ± 0.9 |

On is 1.5 to 2% slower at every depth. Not profiled per kernel (time-boxed). The likely cause:
9216 workgroups each now do an atomic store, a workgroup barrier, an L2 atomic add and a uniform
load after their reduction, and the gate/up GEMV is the 4B's largest dispatch, so that tail adds
more than the 32 quantize_x dispatches (and their dependency waits) cost.

## Not tried

- Workgroups that own whole 32-output blocks (64 weight rows), with no cross-workgroup step.
  That gives 288 workgroups for the 4B's F = 9216 and loses the NR2 occupancy lane F measured.
- Lighter elections: one atomic per 2 or 4 outputs (NR4/NR8 gate/up), which trades the
  epilogue cost against the NR2 win.
