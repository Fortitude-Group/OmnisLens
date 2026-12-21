// @kernel     rope
// @summary    Rotary positional embedding (Llama/Qwen "rotate-half" convention) on q or k.
// @computes   for i in [0,d/2): out[i]=x[i]*cos-x[i+d/2]*sin; out[i+d/2]=x[i+d/2]*cos+x[i]*sin
//             where angle = pos * theta^(-2i/d), pos = posOffset + token
// @workgroup  64 x 1 x 1         // product = 64 <= invocation floor
// @shared     0 bytes
// @features   none
// @eli5       Spin each pair of numbers in a head by an angle that grows with the token's
// @eli5       position, so the model can tell "third word" from "tenth word".
// @note       One invocation per (token, head, dim-pair); rotate-half matches HF/Qwen2,
// @note       NOT the interleaved GPT-J layout. theta = 1e6 for Qwen2.5.

struct Params {
  nTokens   : u32,
  nHeads    : u32,
  headDim   : u32,
  posOffset : u32,
  theta     : f32,
  _p0 : u32, _p1 : u32, _p2 : u32,
};

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read>       x : array<f32>;
@group(0) @binding(2) var<storage, read_write> y : array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let half = P.headDim / 2u;
  let total = P.nTokens * P.nHeads * half;
  let idx = gid.x;
  if (idx >= total) { return; }

  let i = idx % half;          // dimension index within the first half
  let hd = idx / half;         // combined (token * nHeads + head) index
  let token = hd / P.nHeads;
  let pos = P.posOffset + token;

  let invFreq = pow(P.theta, -2.0 * f32(i) / f32(P.headDim));
  let angle = f32(pos) * invFreq;
  let c = cos(angle);
  let s = sin(angle);

  let base = hd * P.headDim;
  let x1 = x[base + i];
  let x2 = x[base + i + half];
  y[base + i] = x1 * c - x2 * s;
  y[base + i + half] = x2 * c + x1 * s;
}
