// @kernel     lens_topk
// @summary    Live logit lens: every layer's residual, final-normed, dotted with the LM-head rows of the final top-16 ids.
// @computes   out[l, i] = rsqrt(mean(r_l^2) + eps) * sum_k r_l[k] * nw[k] * W[id_i, k], for ids in this weight slice
// @workgroup  256 x 1 x 1        // one workgroup per (id, layer); product = 256
// @shared     2052 bytes         // 256 x vec2 reduction + the id
// @features   none
// @eli5       Asks every layer "how much do you already believe in the words the model finally
// @eli5       picked?". It only checks those 16 words, so it costs almost nothing per token.
// @note       Dispatch (n_ids, n_layers, 1) once per LM-head weight slice (GpuTensor::slices): a
// @note       workgroup whose id falls outside [row_base, row_base + rows) returns, so each output is
// @note       written by exactly one slice. ids are read at ids[i * id_stride] (2 for lens_full's
// @note       (id, prob) output); an id of 0xFFFFFFFF (vocab < n_ids) is never written.
// @note       Weight type by quant_dequant define (Q4K, Q5K, Q6K, Q80, WF32, WF16, WBF16).

struct Params {
  hidden       : u32,
  n_ids        : u32,
  id_stride    : u32,
  row_base     : u32, // first vocab row held by this weight slice
  rows         : u32, // rows held by this weight slice
  layer_stride : u32, // elements between layers in resid
  eps          : f32,
  _p           : u32,
};

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read>       resid : array<f32>; // [n_layers, layer_stride]
@group(0) @binding(2) var<storage, read>       nw    : array<f32>; // output_norm weight [hidden]
@group(0) @binding(3) var<storage, read>       ids   : array<u32>;
@group(0) @binding(4) var<storage, read>       QW    : array<u32>; // one LM-head slice, raw GGUF rows
@group(0) @binding(5) var<storage, read_write> out   : array<f32>; // [n_layers, n_ids]

#include "quant_dequant.wgsl"

const WG : u32 = 256u;

var<workgroup> sh_id : u32;
var<workgroup> red : array<vec2<f32>, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_index) t : u32) {
  let i = wid.x;
  let l = wid.y;
  if (t == 0u) { sh_id = ids[i * P.id_stride]; }
  let id = workgroupUniformLoad(&sh_id);
  if (id < P.row_base || id - P.row_base >= P.rows) { return; }
  let rb = (id - P.row_base) * qd_row_bytes(P.hidden);
  let xb = l * P.layer_stride;
  var acc = 0.0;
  var ss = 0.0;
  for (var k = t; k < P.hidden; k += WG) {
    let x = resid[xb + k];
    ss += x * x;
    acc += x * nw[k] * qd_dequant(rb, k);
  }
  red[t] = vec2<f32>(acc, ss);
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s = s >> 1u) {
    if (t < s) { red[t] = red[t] + red[t + s]; }
    workgroupBarrier();
  }
  if (t == 0u) {
    let r = red[0];
    out[l * P.n_ids + i] = r.x * inverseSqrt(r.y / f32(P.hidden) + P.eps);
  }
}
