// @kernel     residual_add
// @summary    In-place residual add: res += x.
// @computes   res[i] = res[i] + x[i]  for i < n
// @workgroup  256 x 1 x 1        // product = 256 <= invocation floor
// @shared     0 bytes
// @features   none
// @eli5       Each layer adds what it worked out back onto the running total (the "residual
// @eli5       stream"), so information from earlier layers is never lost.
// @note       vec4 lanes, so n must be a multiple of 4. Most adds are fused into the GEMV that
// @note       produces x or into rmsnorm's RESIDUAL variant; this is the standalone fallback.
// @note       Dispatch (min(n/4 / 256, 65535), ceil(.. / 65535), 1).

struct Params {
  n   : u32,
  _p0 : u32,
  _p1 : u32,
  _p2 : u32,
};

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read>       x   : array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> res : array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
  let i = gid.x + gid.y * nwg.x * 256u;
  if (i < P.n / 4u) {
    res[i] = res[i] + x[i];
  }
}
