// @kernel     steer_add
// @summary    Activation steering: adds strength times a steering vector to the residual stream at one layer.
// @computes   x[x_off + i] += strength * v[i], i < n
// @workgroup  256 x 1 x 1        // product = 256
// @shared     0 bytes
// @features   none
// @eli5       Gives the model a gentle nudge in one direction (more formal, say) by adding a fixed
// @eli5       pattern to its working memory after one layer. Strength 0 means no nudge at all.
// @note       Dispatch (ceil(n / 256), 1, 1) on generated positions only. The host skips the dispatch
// @note       when strength is 0, so steering off is bit-exact (FR-016), never "add zero".

struct Params {
  n        : u32,
  x_off    : u32,
  strength : f32,
  _p       : u32,
};

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read>       v : array<f32>; // [hidden]
@group(0) @binding(2) var<storage, read_write> x : array<f32>; // the residual stream

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if (i < P.n) { x[P.x_off + i] = x[P.x_off + i] + P.strength * v[i]; }
}
