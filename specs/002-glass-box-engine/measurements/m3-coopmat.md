# M3: cooperative matrix support (T015)

Prefill relevance only. Decode is a matrix-vector product and doesn't use matrix units.
Measured 2026-12-17 on the dev machine, Windows 10, Vulkan instance 1.4.341.

| | RTX 3080 Ti | Intel UHD Graphics 750 |
|---|---|---|
| Vulkan driver | NVIDIA 610.47, API 1.4.341 | Intel 101.7040, API 1.4.323 |
| `VK_KHR_cooperative_matrix` | yes (revision 2), feature `cooperativeMatrix = true`, stage COMPUTE | **no** (no cooperative-matrix extension listed at all) |
| `VK_NV_cooperative_matrix` / `_matrix2` / `_vector` | yes / yes / yes (rev 1 / 1 / 4) | no |
| `shaderBFloat16CooperativeMatrix` | true | not listed |
| wgpu 31.0.1 `EXPERIMENTAL_COOPERATIVE_MATRIX` | **yes on Vulkan**, no on DX12 | no |

Shapes wgpu reports for the 3080 Ti on Vulkan (`adapter.cooperative_matrix_properties()`, run with
`cargo run --release -p omnis-lens-bench --example coopmat_probe`; raw output in
`results/raw/coopmat-probe.txt`). `ab` is the A/B element type, `cr` the C/result type:

| M x N x K | ab | cr |
|---|---|---|
| 16 x 16 x 16 | F16 | F16 |
| 16 x 8 x 16 | F16 | F16 |
| 16 x 8 x 8 | F16 | F16 |
| 16 x 16 x 16 | F16 | F32 |
| 16 x 8 x 16 | F16 | F32 |
| 16 x 8 x 8 | F16 | F32 |

Notes:

- Verified: the extension and feature lines come from `vulkaninfo` (full dump kept in the lead's
  scratchpad, not committed). `vulkaninfo` prints the feature but **not** the per-shape list, so the
  shape table comes from wgpu, which queries `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`.
  Only f16 inputs are listed through wgpu; integer and BF16 shapes may exist in the driver but
  wgpu 31 doesn't surface them (assumed, not checked).
- Consequence for prefill: the 3080 Ti can run f16 matrix-unit kernels through wgpu's experimental
  feature on Vulkan only. The UHD 750 and DX12 need a plain-shader (subgroup or tiled) prefill path.
  The feature is experimental in wgpu 31, so it stays a later prefill optimisation behind a flag.
