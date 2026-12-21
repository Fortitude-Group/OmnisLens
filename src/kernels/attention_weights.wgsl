// @kernel     attention_weights
// @summary    Export the causal attention weights (head-averaged) for visualisation.
// @computes   out[q, j] = mean_h softmax_j( Q[q,h]·K[j,kv(h)] / sqrt(d) ), j <= pos(q)
// @workgroup  64 x 1 x 1         // product = 64 <= invocation floor
// @shared     0 bytes
// @features   none
// @eli5       The same relevance scores attention already computes, kept instead of
// @eli5       thrown away, so we can draw which earlier tokens each word looked at.
// @note       Off the hot path: one invocation per query token, three cheap passes per
// @note       head (max, sum, accumulate). Averaged over the query heads for a clean
// @note       single picture. Weights for j past the causal edge are left at zero.

const NEG_BIG : f32 = -3.0e38;

struct Params {
  nQ         : u32,
  nKV        : u32,
  nQHeads    : u32,
  nKVHeads   : u32,
  headDim    : u32,
  qPosOffset : u32,
  _p0 : u32, _p1 : u32,
};

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read>       Q   : array<f32>; // [nQ, nQHeads, headDim]
@group(0) @binding(2) var<storage, read>       K   : array<f32>; // [nKV, nKVHeads, headDim]
@group(0) @binding(3) var<storage, read_write> out : array<f32>; // [nQ, nKV]

fn score(qBase : u32, kBase : u32, d : u32) -> f32 {
  var s = 0.0;
  for (var i = 0u; i < d; i = i + 1u) { s = s + Q[qBase + i] * K[kBase + i]; }
  return s * (1.0 / sqrt(f32(d)));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let q = gid.x;
  if (q >= P.nQ) { return; }

  let d = P.headDim;
  let groupSize = P.nQHeads / P.nKVHeads;
  let absPos = P.qPosOffset + q;
  var jMax = absPos;
  if (jMax >= P.nKV) { jMax = P.nKV - 1u; }
  let invHeads = 1.0 / f32(P.nQHeads);

  for (var j = 0u; j < P.nKV; j = j + 1u) { out[q * P.nKV + j] = 0.0; }

  for (var h = 0u; h < P.nQHeads; h = h + 1u) {
    let kvh = h / groupSize;
    let qBase = (q * P.nQHeads + h) * d;

    var m = NEG_BIG;
    for (var j = 0u; j <= jMax; j = j + 1u) {
      m = max(m, score(qBase, (j * P.nKVHeads + kvh) * d, d));
    }
    var l = 0.0;
    for (var j = 0u; j <= jMax; j = j + 1u) {
      l = l + exp(score(qBase, (j * P.nKVHeads + kvh) * d, d) - m);
    }
    let invL = 1.0 / l;
    for (var j = 0u; j <= jMax; j = j + 1u) {
      let w = exp(score(qBase, (j * P.nKVHeads + kvh) * d, d) - m) * invL;
      out[q * P.nKV + j] = out[q * P.nKV + j] + w * invHeads;
    }
  }
}
