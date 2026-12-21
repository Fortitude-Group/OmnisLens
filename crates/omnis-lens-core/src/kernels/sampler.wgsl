// @kernel     sampler
// @summary    On-GPU sampling: penalties, temperature, exact top-k (<= 64) by radix select, top-p, Philox draw.
// @computes   id = sample(softmax(topk((logits - presence*[c>0] - frequency*c) / T)) cut at top_p); counts[id] += 1
// @workgroup  256 x 1 x 1        // product = 256 <= invocation floor
// @shared     4912 bytes         // histogram + suffix scan + argmax tree + 64 candidates + flags
// @features   subgroups (the greedy argmax when SUBGROUPS is defined), none otherwise
// @eli5       Picks the next word. Penalties push down words already used, temperature flattens or
// @eli5       sharpens the odds, and only the 64 best (then the few covering top_p of the probability)
// @eli5       stay in the draw. A seeded random number generator makes every run repeatable.
// @note       Two dispatches: `topk_select` (ceil(V/2048) workgroups) keeps each slice's exact top-k by a
// @note       byte-wise radix select on (value, -index), so ties go to the lower id; `finish` (1
// @note       workgroup) does the same over the survivors, sorts them, samples, writes out_id, bumps
// @note       counts[id] and the step counter, and writes the top-64 (id, prob) list for the visualiser.
// @note       Philox 4x32-10, key = seed, counter = (step, 0, 0, 0). Greedy (k = 1) uses a plain argmax tree.

struct Params {
  vocab       : u32,
  top_k       : u32, // 1..=64 (0 means 64)
  n_wg        : u32, // select workgroups = ceil(vocab / 2048)
  greedy      : u32,
  temperature : f32,
  top_p       : f32,
  presence    : f32,
  frequency   : f32,
  seed_lo     : u32,
  seed_hi     : u32,
  _p0         : u32,
  _p1         : u32,
};

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read>       logits : array<f32>;
@group(0) @binding(2) var<storage, read_write> counts : array<u32>;       // per-token use counts
@group(0) @binding(3) var<storage, read_write> cand   : array<vec2<u32>>; // [n_wg * k] (key, id)
@group(0) @binding(4) var<storage, read_write> state  : array<u32>;       // [0] = step
@group(0) @binding(5) var<storage, read_write> out_id : array<u32>;       // [0] = sampled id
@group(0) @binding(6) var<storage, read_write> topk   : array<vec2<u32>>; // [64] (id, f32 prob bits)

const WG : u32 = 256u;
const SLICE : u32 = 2048u;
const IDX_MAX : u32 = 0xFFFFFFu;

var<workgroup> hist : array<atomic<u32>, 256>;
var<workgroup> suf : array<u32, 257>;
var<workgroup> pick : vec3<u32>;     // (digit, ties still needed, ties in that bin)
var<workgroup> nsel : atomic<u32>;
var<workgroup> sk : array<u32, 64>;
var<workgroup> si : array<u32, 64>;

fn orderable(f : f32) -> u32 {
  let u = bitcast<u32>(f);
  if ((u & 0x80000000u) != 0u) { return ~u; }
  return u | 0x80000000u;
}

fn from_orderable(k : u32) -> f32 {
  if ((k & 0x80000000u) != 0u) { return bitcast<f32>(k & 0x7FFFFFFFu); }
  return bitcast<f32>(~k);
}

fn k_eff() -> u32 {
  if (P.greedy != 0u) { return 1u; }
  if (P.top_k == 0u || P.top_k > 64u) { return 64u; }
  return P.top_k;
}

// Element i of this workgroup's set as (value key, IDX_MAX - id). mode 0 = logits slice, 1 = candidates.
fn fetch(mode : u32, base : u32, i : u32) -> vec2<u32> {
  if (mode == 0u) {
    let id = base + i;
    if (id >= P.vocab) { return vec2<u32>(0u, IDX_MAX - id); }
    var v = logits[id];
    // The use counts only matter with a penalty (greedy decoding has none): skip their reads.
    if (P.presence != 0.0 || P.frequency != 0.0) {
      let c = f32(counts[id]);
      v = v - P.frequency * c;
      if (c > 0.0) { v = v - P.presence; }
    }
    if (P.greedy == 0u) { v = v / P.temperature; }
    return vec2<u32>(orderable(v), IDX_MAX - id);
  }
  let c = cand[i];
  return vec2<u32>(c.x, IDX_MAX - c.y);
}

// Byte digit r (0..6) of the 56-bit composite (key:32, ik:24), most significant first.
fn digit(e : vec2<u32>, r : u32) -> u32 {
  if (r < 4u) { return (e.x >> (24u - 8u * r)) & 0xFFu; }
  return (e.y >> (16u - 8u * (r - 4u))) & 0xFFu;
}

// True when e matches the chosen prefix on all digits above r.
fn matches(e : vec2<u32>, r : u32, pk : u32, pi : u32) -> bool {
  if (r == 0u) { return true; }
  if (r <= 4u) {
    let m = 0xFFFFFFFFu << (32u - 8u * r);
    return (e.x & m) == pk;
  }
  let m = 0xFFFFFFu << (24u - 8u * (r - 4u));
  return e.x == pk && ((e.y & m) & IDX_MAX) == pi;
}

// Finds the k-th largest composite in the set; returns (key, ik) threshold. Every element >= it
// (exactly k of them, composites being unique) is selected.
fn radix_select(mode : u32, base : u32, n : u32, k : u32, t : u32) -> vec2<u32> {
  var pk = 0u;
  var pi = 0u;
  var need = k;
  for (var r = 0u; r < 7u; r = r + 1u) {
    atomicStore(&hist[t], 0u);
    workgroupBarrier();
    for (var i = t; i < n; i = i + WG) {
      let e = fetch(mode, base, i);
      if (matches(e, r, pk, pi)) { atomicAdd(&hist[digit(e, r)], 1u); }
    }
    workgroupBarrier();
    suf[t] = atomicLoad(&hist[t]);
    if (t == 0u) { suf[256] = 0u; }
    workgroupBarrier();
    for (var off = 1u; off < 256u; off = off << 1u) {
      var v = suf[t];
      if (t + off < 256u) { v = v + suf[t + off]; }
      workgroupBarrier();
      suf[t] = v;
      workgroupBarrier();
    }
    let above = suf[t + 1u];
    if (suf[t] >= need && above < need) { pick = vec3<u32>(t, need - above, suf[t] - above); }
    let p = workgroupUniformLoad(&pick);
    let ties = p.z;
    need = p.y;
    if (r < 4u) { pk = pk | (p.x << (24u - 8u * r)); } else { pi = pi | (p.x << (16u - 8u * (r - 4u))); }
    workgroupBarrier();
    // After the value bytes, stop if every tie fits (the common case).
    if (r == 3u && ties == need) { return vec2<u32>(pk, 0u); }
  }
  return vec2<u32>(pk, pi);
}

fn ge(e : vec2<u32>, th : vec2<u32>) -> bool {
  return e.x > th.x || (e.x == th.x && e.y >= th.y);
}

var<workgroup> rb : array<vec2<u32>, 256>;

#if SUBGROUPS
// The larger of e and lane (sl ^ m)'s composite.
fn sg_max(e : vec2<u32>, m : u32) -> vec2<u32> {
  let o = vec2<u32>(subgroupShuffleXor(e.x, m), subgroupShuffleXor(e.y, m));
  return select(e, o, ge(o, e) && !(o.x == e.x && o.y == e.y));
}
#endif

// Greedy fast path: the largest composite of the set, by subgroup shuffles then one pass over
// the subgroups' winners (or a tree reduction without subgroups).
fn wg_best(mode : u32, base : u32, n : u32, t : u32, sl : u32, sgid : u32, nsg : u32, sgsz : u32) -> vec2<u32> {
  var best = vec2<u32>(0u, 0u);
  for (var i = t; i < n; i = i + WG) {
    let e = fetch(mode, base, i);
    if (ge(e, best)) { best = e; }
  }
#if SUBGROUPS
  for (var m = 1u; m < sgsz; m <<= 1u) {
    best = sg_max(best, m);
  }
  if (sl == 0u) { rb[sgid] = best; }
  workgroupBarrier();
  var b = rb[0];
  for (var j = 1u; j < nsg; j++) {
    if (ge(rb[j], b)) { b = rb[j]; }
  }
  return b;
#else
  rb[t] = best;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s = s >> 1u) {
    if (t < s && ge(rb[t + s], rb[t])) { rb[t] = rb[t + s]; }
    workgroupBarrier();
  }
  return rb[0];
#endif
}

@compute @workgroup_size(256)
fn topk_select(
  @builtin(workgroup_id) wid : vec3<u32>,
  @builtin(local_invocation_index) t : u32,
#if SUBGROUPS
  @builtin(subgroup_invocation_id) sl : u32,
  @builtin(subgroup_id) sgid : u32,
  @builtin(num_subgroups) nsg : u32,
  @builtin(subgroup_size) sgsz : u32,
#endif
) {
#if SUBGROUPS
#else
  let sl = 0u;
  let sgid = 0u;
  let nsg = 0u;
  let sgsz = 0u;
#endif
  let k = k_eff();
  let base = wid.x * SLICE;
  if (k == 1u) {
    let b = wg_best(0u, base, SLICE, t, sl, sgid, nsg, sgsz);
    if (t == 0u) { cand[wid.x] = vec2<u32>(b.x, IDX_MAX - b.y); }
    return;
  }
  if (t == 0u) { atomicStore(&nsel, 0u); }
  let th = radix_select(0u, base, SLICE, k, t);
  for (var i = t; i < SLICE; i = i + WG) {
    let e = fetch(0u, base, i);
    if (ge(e, th)) {
      let s = atomicAdd(&nsel, 1u);
      if (s < k) { cand[wid.x * k + s] = vec2<u32>(e.x, IDX_MAX - e.y); }
    }
  }
}

// Philox 4x32-10.
fn mulhilo(a : u32, b : u32) -> vec2<u32> {
  let al = a & 0xFFFFu;
  let ah = a >> 16u;
  let bl = b & 0xFFFFu;
  let bh = b >> 16u;
  let ll = al * bl;
  let lh = al * bh;
  let hl = ah * bl;
  let mid = (ll >> 16u) + (lh & 0xFFFFu) + (hl & 0xFFFFu);
  let hi = ah * bh + (lh >> 16u) + (hl >> 16u) + (mid >> 16u);
  return vec2<u32>(hi, a * b);
}

fn philox(ctr : vec4<u32>, key : vec2<u32>) -> vec4<u32> {
  var c = ctr;
  var k = key;
  for (var r = 0u; r < 10u; r = r + 1u) {
    if (r > 0u) { k = k + vec2<u32>(0x9E3779B9u, 0xBB67AE85u); }
    let p0 = mulhilo(0xD2511F53u, c.x);
    let p1 = mulhilo(0xCD9E8D57u, c.z);
    c = vec4<u32>(p1.x ^ c.y ^ k.x, p1.y, p0.x ^ c.w ^ k.y, p0.y);
  }
  return c;
}

@compute @workgroup_size(256)
fn finish(
  @builtin(local_invocation_index) t : u32,
#if SUBGROUPS
  @builtin(subgroup_invocation_id) sl : u32,
  @builtin(subgroup_id) sgid : u32,
  @builtin(num_subgroups) nsg : u32,
  @builtin(subgroup_size) sgsz : u32,
#endif
) {
#if SUBGROUPS
#else
  let sl = 0u;
  let sgid = 0u;
  let nsg = 0u;
  let sgsz = 0u;
#endif
  let k = k_eff();
  let n = P.n_wg * k;
  if (k == 1u) {
    let b = wg_best(1u, 0u, n, t, sl, sgid, nsg, sgsz);
    if (t == 0u) { sk[0] = b.x; si[0] = IDX_MAX - b.y; }
  } else {
    if (t == 0u) { atomicStore(&nsel, 0u); }
    let th = radix_select(1u, 0u, n, k, t);
    for (var i = t; i < n; i = i + WG) {
      let e = fetch(1u, 0u, i);
      if (ge(e, th)) {
        let s = atomicAdd(&nsel, 1u);
        if (s < k) { sk[s] = e.x; si[s] = IDX_MAX - e.y; }
      }
    }
  }
  workgroupBarrier();
  // Rank sort, descending by (key, -id).
  var mk = 0u;
  var mi = 0u;
  var rank = 0u;
  if (t < k) {
    mk = sk[t];
    mi = si[t];
    for (var j = 0u; j < k; j = j + 1u) {
      let a = sk[j];
      if (a > mk || (a == mk && si[j] < mi)) { rank = rank + 1u; }
    }
  }
  workgroupBarrier();
  if (t < k) { sk[rank] = mk; si[rank] = mi; }
  workgroupBarrier();
  // The unused tail of the visualiser's top-64 list, written in parallel.
  if (t >= k && t < 64u) { topk[t] = vec2<u32>(0xFFFFFFFFu, 0u); }
  if (t != 0u) { return; }

  let v0 = from_orderable(sk[0]);
  var p : array<f32, 64>;
  var total = 0.0;
  for (var i = 0u; i < k; i = i + 1u) {
    var w = 0.0;
    if (si[i] < P.vocab) { w = exp(from_orderable(sk[i]) - v0); }
    p[i] = w;
    total = total + w;
  }
  var id = si[0];
  if (P.greedy == 0u) {
    var keep = k;
    var cum = 0.0;
    for (var i = 0u; i < k; i = i + 1u) {
      cum = cum + p[i];
      if (cum >= P.top_p * total) { keep = i + 1u; break; }
    }
    var kept = 0.0;
    for (var i = 0u; i < keep; i = i + 1u) { kept = kept + p[i]; }
    let step = state[0];
    let r = philox(vec4<u32>(step, 0u, 0u, 0u), vec2<u32>(P.seed_lo, P.seed_hi));
    let goal = f32(r.x >> 8u) * (1.0 / 16777216.0) * kept;
    var acc = 0.0;
    id = si[keep - 1u];
    for (var i = 0u; i < keep; i = i + 1u) {
      acc = acc + p[i];
      if (acc > goal) { id = si[i]; break; }
    }
  }
  for (var i = 0u; i < k; i = i + 1u) {
    topk[i] = vec2<u32>(si[i], bitcast<u32>(p[i] / total));
  }
  out_id[0] = id;
  counts[id] = counts[id] + 1u;
  state[0] = state[0] + 1u;
}
