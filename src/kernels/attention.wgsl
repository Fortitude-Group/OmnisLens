// @kernel     attention
// @summary    Causal grouped-query attention with a single-pass (flash) online softmax.
// @computes   O[q,h] = sum_{j<=pos(q)} softmax_j( Q[q,h]·K[j,kv(h)] / sqrt(d) ) * V[j,kv(h)]
//             where kv(h) = h / (nQHeads/nKVHeads)  (7 query heads share each KV head)
// @workgroup  64 x 1 x 1         // product = 64 <= invocation floor
// @shared     0 bytes
// @features   none
// @eli5       Each new token looks back over everything so far, decides how much to borrow
// @eli5       from each past token, and mixes them. "Grouped-query" means several question
// @eli5       heads share one set of keys/values, which keeps the memory tiny.
// @note       Online softmax: one pass over the past, rescaling the running sum/accumulator
// @note       as a new maximum appears — the scores row is never materialised. One
// @note       invocation per (query token, query head). MAX_HEAD_DIM caps the register tile.

const MAX_HEAD_DIM : u32 = 64u;
const NEG_BIG : f32 = -3.0e38;

struct Params {
  nQ        : u32, // query tokens in this batch
  nKV       : u32, // total KV positions available
  nQHeads   : u32,
  nKVHeads  : u32,
  headDim   : u32,
  qPosOffset : u32, // absolute position of the first query token
  _p0 : u32, _p1 : u32,
};

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read>       Q : array<f32>; // [nQ, nQHeads, headDim]
@group(0) @binding(2) var<storage, read>       K : array<f32>; // [nKV, nKVHeads, headDim]
@group(0) @binding(3) var<storage, read>       V : array<f32>; // [nKV, nKVHeads, headDim]
@group(0) @binding(4) var<storage, read_write> O : array<f32>; // [nQ, nQHeads, headDim]

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let idx = gid.x;
  let total = P.nQ * P.nQHeads;
  if (idx >= total) { return; }

  let qh = idx % P.nQHeads;
  let qt = idx / P.nQHeads;
  let groupSize = P.nQHeads / P.nKVHeads;
  let kvh = qh / groupSize;

  let d = P.headDim;
  let qBase = (qt * P.nQHeads + qh) * d;
  let absPos = P.qPosOffset + qt;
  let scale = 1.0 / sqrt(f32(d));

  var acc : array<f32, 64>;
  for (var i = 0u; i < d; i = i + 1u) { acc[i] = 0.0; }

  var m = NEG_BIG; // running max score
  var l = 0.0;     // running sum of exp

  // Causal: attend to KV positions 0..absPos (clamped to available cache).
  var jMax = absPos;
  if (jMax >= P.nKV) { jMax = P.nKV - 1u; }

  for (var j = 0u; j <= jMax; j = j + 1u) {
    let kBase = (j * P.nKVHeads + kvh) * d;
    var s = 0.0;
    for (var i = 0u; i < d; i = i + 1u) { s = s + Q[qBase + i] * K[kBase + i]; }
    s = s * scale;

    let mNew = max(m, s);
    let corr = exp(m - mNew);
    let p = exp(s - mNew);
    l = l * corr + p;

    let vBase = (j * P.nKVHeads + kvh) * d;
    for (var i = 0u; i < d; i = i + 1u) {
      acc[i] = acc[i] * corr + p * V[vBase + i];
    }
    m = mNew;
  }

  let invL = 1.0 / l;
  for (var i = 0u; i < d; i = i + 1u) {
    O[qBase + i] = acc[i] * invL;
  }
}
