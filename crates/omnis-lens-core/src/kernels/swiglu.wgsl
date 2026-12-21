// @kernel     swiglu
// @summary    SwiGLU over the concatenated [gate | up] output of the fused gate/up GEMV.
// @computes   out[t,i] = silu(gu[t,i]) * gu[t,F+i],  silu(x) = x * sigma(x)
// @workgroup  256 x 1 x 1        // product = 256 <= invocation floor
// @shared     0 bytes
// @features   none
// @eli5       The feed-forward block computes two versions of the same row. One goes through a
// @eli5       soft on/off switch (SiLU) and then scales the other, element by element.
// @note       Works on vec4s, so F must be a multiple of 4. Dispatch (ceil(F/4 / 256), T, 1).

struct Params {
  ffn    : u32, // F, elements per half
  tokens : u32,
  _p0    : u32,
  _p1    : u32,
};

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read>       gu  : array<vec4<f32>>; // [T, 2F]
@group(0) @binding(2) var<storage, read_write> out : array<vec4<f32>>; // [T, F]

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let f4 = P.ffn / 4u;
  let i = gid.x;
  let t = gid.y;
  if (i >= f4 || t >= P.tokens) { return; }
  let g = gu[t * 2u * f4 + i];
  let u = gu[t * 2u * f4 + f4 + i];
  out[t * f4 + i] = g / (vec4<f32>(1.0) + exp(-g)) * u;
}
