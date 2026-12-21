# Decode round 3: the Gated DeltaNet kernel writes ssm_out's int8 input (lane H1)

RTX 3080 Ti, Vulkan, 2026-12-20, about 12:40 to 13:05 (CPU load 23%, no ffmpeg). Qwen3.5 4B Q4_K_M.

**Result: lost (within noise or slightly worse), so it isn't merged.** The code is kept as a patch,
not on master.

## What was tried

With int8 activations on, ssm_out's input is the gated per-head RMSNorm of the GDN output,
quantised by a `quantize_x` (QX_VEC GNORM_IN) dispatch: 24 dispatches a token on the 4B. A
`decode_lb` workgroup owns 16 of a head's 128 columns, and the norm needs the whole head, so:

- every workgroup published its columns with atomic stores and bumped a per-head arrival counter;
- the last workgroup to arrive reset the counter and quantised the head's 4 blocks of 32,
  mirroring QX_VEC expression for expression, so the bytes were the same as quantize_x's;
- ssm_out read that buffer directly (`Fuse::Xq`), and the quantize_x dispatch went.

A kernel test ran it over 1000 tokens on the 4B shape (200 on the 0.8B shape, 100 through the
traced `main`). It matched quantize_x of the same dispatch's f32 output **bit for bit** on every
token, and the f32 output and state matched plain `decode_lb` bit for bit. Breaking the norm
epsilon made it fail, so the test does bite. Memory-model caveat: WGSL atomics are relaxed, and
nothing in WGSL itself makes the other workgroups' stores visible to the last arriver. It relied on
naga emitting `storageBarrier` as a device-scope AcquireRelease control barrier.

## Numbers

`oil bench qwen3.5:4b --runs 5`, one binary, A/B by `OIL_NO_FUSE=gdn_xq`, alternated:

| Run | d0 | d512 | d2048 |
|---|---|---|---|
| off, round 1 | 216.3 ± 0.6 | 213.2 ± 0.4 | 208.6 ± 0.8 |
| on, round 1 | 216.0 ± 0.4 | 211.4 ± 0.8 | 208.3 ± 0.7 |
| off, round 2 | 157.2 ± 8.2 (disturbed) | 212.0 ± 1.0 | 208.0 ± 0.2 |
| on, round 2 | 214.8 ± 0.9 | 211.5 ± 0.9 | 207.4 ± 0.7 |

Dropping 24 quantize_x dispatches bought nothing. The likely reason: the last arriver's extra work
(barrier, atomic counter, a second dependent L2 round trip for the other workgroups' columns, then
the quantise) lands on the GDN kernel's own tail, which is just as much on the critical path as
quantize_x was. Lane F's 228 tok/s bound assumed the quantize_x work disappears for free. Here it
moves into the producer's tail along with a cross-workgroup handshake. I didn't take a per-op
profile before the time-box ran out.

## Not measured

- `decode_hd`: one 1024-thread workgroup a head, so it's spec-correct with no cross-workgroup step.
  It's written in the patch but was never compiled or timed. It gives only 32 workgroups on the
  4B (80 SMs), so GDN itself would likely slow down.
