# Decode round 3: the attention combine folded into quantize_x (lane I2)

RTX 3080 Ti, Vulkan, 2026-12-20, 13:15 to 14:40 (no ffmpeg; other lanes building and benchmarking
in turn, so every comparison below is alternated in one sitting). Qwen3.5 4B Q4_K_M and 0.8B Q8_0.

**Result: correct and bit-exact, but within noise end to end (+0.2% at d0 and d512, 0 at d2048).**
It removes 8 dispatches a token on the 4B and about 50 µs a token of timed kernel time, and that
doesn't show up in the untimed rate.

## What was done

The 4B's 8 full-attention layers ran three dispatches between the q/k/v GEMV and attn_output:
the split-KV partial (`attention_decode partial rope`), `attention_decode combine`, and
`quantize_x attn_output`. The combine's output is quantize_x's only input, so quantize_x COMBINE
(QX_VEC) now does both. A thread owns 4 output dims and walks the head's chunks itself, four
chunk loads a step, so one workgroup owns everything it reduces and there is no cross-workgroup
sync. It applies the gate, writes the f32 output back for anything else that reads it, and
quantises.

- `attention.rs` builds the fused dispatch next to the combine and offers it on `Emit::attn_qx`.
  The attn_output GEMV's quantize_x takes it (`Emit::fold_attn_combine`, a 3-line hook in
  `ops_gemv.rs`) and sets the combine's grid to skip. `OIL_NO_FUSE=attn_qx` turns it off.
- **Same bits.** The combine's sum of l used to be a tree, and now runs in chunk order, so the
  fused kernel repeats its arithmetic term for term (max, `exp(m_c - m)`, l in chunk order, the
  dims summed as 4 interleaved groups and then added in order, `o * inv_l * gate`).
  `kernel_attention_qx` checks that the f32 output and the int8 copy are bit-identical to combine
  followed by plain quantize_x, on the 4B shape at positions 0 to 2047, both in one pass and split.
- **Trace.** A traced token still runs the combine for the attention weights:
  `swap_trace_kernels` sets its grid back to Fixed, with no change to decode_plan.rs. The fused
  kernel then runs after it and writes the same bits. The test covers this ("combine forced on"),
  so nothing is applied twice. `session_trace` passes on the 0.8B and also with
  `OIL_QWEN35_08B_GGUF` pointed at the 4B, where the fold is live: trace on gives the same greedy
  tokens as trace off, and the plain list is unchanged by the trace code.
- **Steering** adds to the residual stream after a layer's last dispatch (`steer.rs`,
  `insert_after_layers`), and the vector is `hidden` long, not `n_q * head_dim`. Nothing touches
  the attention output between attention and attn_output, so there's nothing for the fold to miss.
- **Where the fold doesn't apply.** Without subgroups (no QX_VEC), with int8 activations off, or
  with an attn_output that has no int8 path (the 0.8B's Q8_0), quantize_x is never called for
  attn_output, so the combine runs as before. That covers the f32 path, integrated GPUs and
  the browser.

## Numbers

`oil bench qwen3.5:4b --runs 5`, one binary, alternated off/on three times (decode tok/s):

| Run | d0 | d512 | d2048 |
|---|---:|---:|---:|
| off 1 | 215.9 | 210.9 | 207.8 |
| on 1 | 215.4 | 211.1 | 207.1 |
| off 2 | 214.1 | 209.8 | 207.0 |
| on 2 | 215.2 | 210.4 | 207.5 |
| off 3 | 214.1 | 209.9 | 206.7 |
| on 3 | 214.8 | 210.0 | 207.0 |
| **mean off / on** | 214.7 / 215.1 | 210.2 / 210.5 | 207.2 / 207.2 |

0.8B, `oil bench qwen3.5:0.8b --runs 5` (no fold, so only the combine's reordered sum changed):
595.2 / 591.1 / 583.2 before, 593.1 / 591.1 / 581.0 after, one run each, within noise.

Per op, `profile_decode qwen3.5:4b --depth 2048 --peak 912` (timestamps in passes, µs a token):

| op | before | after |
|---|---:|---:|
| attention_decode partial rope | 190 to 194 | 187 to 197 |
| attention_decode combine | 74.9 | gone (skipped) |
| quantize_x attn_output | 54.0 | 73.6 (now with the combine) |
| dispatches a token | 309 | 301 |

At d512: combine 74.6 plus quantize_x 55.0 before, and 69 to 85 for the fused kernel after.

## What lost

- **Eight loads a step in the partial** (K blocks and V rows, up from four): partial rope
  197/196 µs vs 194/188 at d2048 and 124/123 vs 123/137 at d512. A tie, so it was reverted. The
  pass isn't waiting on load issue. At d512 the partial costs about 12 µs a dispatch, and most of
  that is fixed (the rope prologue, two norm reductions, the cache append and its barrier, and the
  softmax reductions), not bandwidth: from d512 to d2048 its time rises by only about
  0.05 µs a position.
- **More chunks now that the combine is folded** (the V16 workgroup target, 32 today, through a
  temporary env knob; one profile each, µs a token, then the untimed and `--bench` rates):

  | target | d2048 partial | d2048 fused qx | d2048 untimed / bench | d512 partial | d512 fused qx | d512 untimed / bench |
  |---:|---:|---:|---:|---:|---:|---:|
  | 32 (8 chunks) | 195.5 | 75.2 | 209.4 / 213.1 | 123.8 | 72.8 | 212.0 / 217.7 |
  | 64 (16) | 173.9 | 86.6 | 208.4 / 213.7 | 118.8 | 86.7 | 211.6 / 217.9 |
  | 128 (32) | 180.2 | 111.6 | 207.1 / 212.8 | 117.8 | 86.5 | 196.1 / 219.8 |

  Twice the workgroups take 22 µs off the d2048 partial (32 workgroups on 80 SMs was the reason
  it ran at 43% of peak), but the fused kernel's chunk walk gives half of that back, and the rate
  doesn't move, so 32 stays. If anyone tries again, spread the walk over more threads first: the
  fused kernel runs only 4 workgroups.
