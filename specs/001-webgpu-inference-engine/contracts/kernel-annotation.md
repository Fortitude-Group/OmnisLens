# Contract: Kernel Annotation Header

**Version:** 1.0.0. Every `src/kernels/*.wgsl` file MUST open with a structured comment
block in this shape. `src/kernels/annotations.ts` parses it; the demo's "view kernel
source" renders both the parsed annotation and the verbatim source. The annotation
*is* the documentation (FR-010) — so it is a contract, tested by a parser test that
asserts every shipped kernel has a complete, well-formed header.

## Required header shape

```wgsl
// @kernel     matmul_q4
// @summary    Tiled matrix multiply with int4 weights dequantised in the inner loop.
// @computes   C[m,n] = sum_k A[m,k] * dequant(Wq[n,k]) (+ bias[n])
// @workgroup  16 x 16 x 1        // product <= 256 (invocation floor)
// @shared     2048 bytes         // As(16x16) + Bs(16x16) f32; <= 16384 floor
// @features   none               // or: subgroups (fast-path variant only)
// @eli5       Multiply a stack of numbers by the model's weights — the core of every
// @eli5       layer. The weights are stored 4-bits-small and unpacked just in time,
// @eli5       so we move a quarter of the memory. This is "the inner loop".
// @note       Dequant happens INSIDE the k-loop: never store fp16 weights (bandwidth).
//
// (WGSL source follows)
enable f16;                        // guarded: only compiled when shader-f16 present
```

## Fields

| Tag | Required | Meaning |
|---|---|---|
| `@kernel` | yes | stable id (matches data-model Kernel.id) |
| `@summary` | yes | one line, what it computes |
| `@computes` | yes | the maths, in index notation |
| `@workgroup` | yes | dims + the invariant they satisfy (≤256) |
| `@shared` | yes | bytes + the invariant (≤16384) — asserted at pipeline build |
| `@features` | yes | `none` or required GPU features for this variant |
| `@eli5` | yes | 1–4 lines, plain-English for the talk/cheat-sheet audience |
| `@note` | optional | the one non-obvious detail (the "trick") |

## Rules (tested)

- Parser test: every `.wgsl` in `src/kernels/` has all required tags, non-empty.
- The `@workgroup` product and `@shared` bytes stated in the header MUST match what the
  pipeline actually uses; a mismatch fails the test (prevents the header drifting from
  the code — Constitution IV/XI).
- `@shared` ≤ 16384 and `@workgroup` product ≤ 256 for every **baseline** variant; a
  variant declaring `@features subgroups` or a higher limit is only selected when
  `CapabilityReport` confirms it.
