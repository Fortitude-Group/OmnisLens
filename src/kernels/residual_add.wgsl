// @kernel     residual_add
// @summary    In-place elementwise residual addition: x += y.
// @computes   x[i] = x[i] + y[i]
// @workgroup  256 x 1 x 1        // product = 256 <= invocation floor
// @shared     0 bytes
// @features   none
// @eli5       Add a layer's output back onto its input. These "skip connections" are what
// @eli5       let very deep networks train and keep information flowing straight through.
// @note       Done in place on the residual stream so no extra full-width buffer is needed.

struct Params { n : u32, _p0 : u32, _p1 : u32, _p2 : u32 };

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read_write> x : array<f32>;
@group(0) @binding(2) var<storage, read>       y : array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if (i >= P.n) { return; }
  x[i] = x[i] + y[i];
}
