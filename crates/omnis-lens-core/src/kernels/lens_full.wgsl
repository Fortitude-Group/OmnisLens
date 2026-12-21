// @kernel     lens_full
// @summary    Full-vocabulary top-k (k <= 32) with softmax probabilities, in two dispatches: per slice, then merged.
// @computes   out[i] = (id_i, softmax(logits)[id_i]) for the k largest logits, sorted, ties to the lower id
// @workgroup  256 x 1 x 1        // product = 256 <= invocation floor
// @shared     4364 bytes         // lens_select 2316 + 256 x vec2 reduction
// @features   none
// @eli5       After the model scores every word in its vocabulary, this picks the 16 best and turns
// @eli5       their scores into percentages. It's used for the final answer and for asking any
// @eli5       earlier layer "what would you have said?" (the logit lens).
// @note       The norm and the LM-head GEMV are the existing gemv_* kernels with FUSED_NORM; this file
// @note       is the top-k. Entry `topk_slices`: dispatch (ceil(n / 4096), 1, 1); each workgroup keeps
// @note       its slice's top k as (orderable key, id) in cand[wg * k ..] and (max, sum exp(x - max))
// @note       in ml[wg]. Entry `topk_finish`: dispatch (1, 1, 1); selects over the n_wg * k survivors
// @note       (ties stay in id order because slices are in id order) and merges the softmax sums.
// @note       out[i] = (id, f32 prob bits); slots past n hold (0xFFFFFFFF, 0). Both entries bind 0-3
// @note       (`topk_finish` also 4): ls_fetch names both sources, so the layouts include them.

#include "lens_select.wgsl"

struct Params {
  n    : u32, // logits (vocab)
  k    : u32, // 1..=32
  n_wg : u32, // ceil(n / SLICE)
  _p   : u32,
};

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read>       logits : array<f32>;
@group(0) @binding(2) var<storage, read_write> cand   : array<vec2<u32>>; // [n_wg * k] (key, id)
@group(0) @binding(3) var<storage, read_write> ml     : array<vec2<f32>>; // [n_wg] (max, sum)
@group(0) @binding(4) var<storage, read_write> out    : array<vec2<u32>>; // [k] (id, prob bits)

const SLICE : u32 = 4096u;
const NONE : u32 = 0xFFFFFFFFu;

var<private> stage : u32;
var<private> base : u32;
var<workgroup> red : array<vec2<f32>, 256>;

fn ls_fetch(i : u32) -> u32 {
  if (stage == 0u) { return ls_orderable(logits[base + i]); }
  return cand[i].x;
}

// Tree reduction of (max, sum) pairs; returns the workgroup's (max of x, sum of y).
fn reduce_max_sum(v : vec2<f32>, t : u32) -> vec2<f32> {
  red[t] = v;
  workgroupBarrier();
  for (var s = LS_WG / 2u; s > 0u; s = s >> 1u) {
    if (t < s) {
      let a = red[t];
      let b = red[t + s];
      red[t] = vec2<f32>(max(a.x, b.x), a.y + b.y);
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

@compute @workgroup_size(256)
fn topk_slices(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_index) t : u32) {
  stage = 0u;
  base = wid.x * SLICE;
  let n = min(SLICE, P.n - wid.x * SLICE);
  let k = ls_select(n, P.k, t);
  let m = ls_value(ls_key[0]);
  var s = 0.0;
  for (var i = t; i < n; i += LS_WG) { s += exp(logits[base + i] - m); }
  let tot = reduce_max_sum(vec2<f32>(m, s), t);
  if (t < P.k) {
    var e = vec2<u32>(0u, NONE);
    if (t < k) { e = vec2<u32>(ls_key[t], base + ls_idx[t]); }
    cand[wid.x * P.k + t] = e;
  }
  if (t == 0u) { ml[wid.x] = vec2<f32>(m, tot.y); }
}

@compute @workgroup_size(256)
fn topk_finish(@builtin(local_invocation_index) t : u32) {
  stage = 1u;
  base = 0u;
  let k = ls_select(P.n_wg * P.k, P.k, t);
  var mx = -3.0e38;
  for (var i = t; i < P.n_wg; i += LS_WG) { mx = max(mx, ml[i].x); }
  let m = reduce_max_sum(vec2<f32>(mx, 0.0), t).x;
  var l = 0.0;
  for (var i = t; i < P.n_wg; i += LS_WG) {
    let e = ml[i];
    l += e.y * exp(e.x - m);
  }
  let total = reduce_max_sum(vec2<f32>(0.0, l), t).y;
  if (t < P.k) {
    var o = vec2<u32>(NONE, 0u);
    if (t < k) {
      let e = cand[ls_idx[t]];
      if (e.y != NONE) { o = vec2<u32>(e.y, bitcast<u32>(exp(ls_value(e.x) - m) / total)); }
    }
    out[t] = o;
  }
}
