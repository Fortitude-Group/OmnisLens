// @kernel     swiglu
// @summary    Fused SwiGLU feed-forward activation: silu(gate) elementwise-times up.
// @computes   out[i] = (gate[i] * sigmoid(gate[i])) * up[i]
// @workgroup  256 x 1 x 1        // product = 256 <= invocation floor
// @shared     0 bytes
// @features   none
// @eli5       Two big projections meet here: one acts as a soft gate on the other. It's
// @eli5       the non-linearity that lets the network represent curves, not just lines.
// @note       silu(x)=x*sigmoid(x). Fusing the gate*up multiply avoids a second pass over
// @note       the 4864-wide intermediate.

struct Params { n : u32, _p0 : u32, _p1 : u32, _p2 : u32 };

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read>       gate : array<f32>;
@group(0) @binding(2) var<storage, read>       up   : array<f32>;
@group(0) @binding(3) var<storage, read_write> out  : array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if (i >= P.n) { return; }
  let g = gate[i];
  let silu = g / (1.0 + exp(-g));
  out[i] = silu * up[i];
}
