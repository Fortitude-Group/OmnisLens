// @kernel     attention_decode
// @summary    Split-KV flash-decoding for one new token: GQA, f16 KV cache, fused sigmoid output gate.
// @computes   out[h,:] = sigma(gate[h,:]) * sum_j softmax_j(q[h]·K[j,h/G] * scale) * V[j,h/G], j < ctx_len
// @workgroup  256 x 1 x 1        // product = 256 <= invocation floor
// @shared     12288 bytes        // partial: q^T + chunk weights + reductions (4 KB each); combine 5 KB
// @features   none               // SUBGROUPS: subgroup reductions; V16 (HD 256 + subgroups): 16-byte V loads
// @eli5       The newest token asks every earlier token "how relevant are you?", turns the answers
// @eli5       into percentages, and blends their stored values. The history is cut into chunks that
// @eli5       run side by side on the GPU, then a second step stitches the chunk results together.
// @note       Entry `partial`: dispatch (n_chunks, Hkv * ceil(G/4), 1). A workgroup serves up to 4
// @note       query heads of one KV head, as the 4 lanes of a vec4, so each K/V row is read once for
// @note       them. chunk is 32, 64, 128 or 256 positions; 256/chunk threads share each score.
// @note       With n_chunks == 1 and write_final it writes the gated output and `combine` is skipped.
// @note       Entry `combine`: dispatch (Hq, HD/64, 1); merges <= 1024 chunk partials (log-sum-exp rule),
// @note       64 dims a workgroup, the chunks summed by 4 thread groups side by side. quantize_x
// @note       COMBINE repeats this arithmetic term for term (and replaces it outside the trace).
// @note       Overrides HD (head dim: 64, 128 or 256) and G (= Hq/Hkv). TRACE writes the scaled
// @note       scores to trace[h * max_ctx + j]; combine (always run when tracing) makes them weights.

override HD : u32 = 256u;
override G : u32 = 4u;

struct Params {
  ctx_len          : u32, // positions to attend (pos + 1)
  max_ctx          : u32,
  chunk            : u32, // positions per chunk: 32, 64, 128 or 256
  n_chunks         : u32,
  n_q_heads        : u32,
  gate_off         : u32, // element offset of the gate of head 0 in `gate`
  gate_head_stride : u32, // elements between heads' gates (2*hd for [q | gate] pairs)
  has_gate         : u32, // 0 = no output gate (qwen2)
  write_final      : u32, // partial writes `out` directly (n_chunks == 1)
  scale            : f32, // 1/sqrt(hd)
  _p0              : u32,
  _p1              : u32,
#if ROPE
  q_off            : u32, // element offset of q head 0 in `q` (the raw projection)
  q_head_stride    : u32,
  k_off            : u32, // k and v heads are HD apart
  v_off            : u32,
  n_rot            : u32,
  eps              : f32,
  _p2              : u32,
  _p3              : u32,
#endif
};

@group(0) @binding(0) var<uniform> P : Params;
#if ROPE
// ROPE (decode): q, k, v and the gate are read raw from one projection buffer; the q heads are
// normed (QK_NORM) and rotated here, and the last chunk's workgroups append this position's k
// and v to the caches, so the separate rope dispatch is gone.
@group(0) @binding(1) var<storage, read>       q      : array<f32>;        // the projection
@group(0) @binding(2) var<storage, read_write> kcache : array<vec4<u32>>;  // see rope.wgsl
#if V16
@group(0) @binding(3) var<storage, read_write> vcache : array<vec4<u32>>; // 4 f16 pairs
#else
@group(0) @binding(3) var<storage, read_write> vcache : array<u32>;
#endif
@group(0) @binding(9) var<storage, read>       cs     : array<vec2<f32>>;
#if QK_NORM
@group(0) @binding(10) var<storage, read>      qnw    : array<f32>;
@group(0) @binding(11) var<storage, read>      knw    : array<f32>;
#endif
fn gate_at(i : u32) -> f32 { return q[i]; }
#else
@group(0) @binding(1) var<storage, read>       q      : array<f32>;        // [Hq, HD]
@group(0) @binding(2) var<storage, read>       kcache : array<vec4<u32>>;  // see rope.wgsl
#if V16
@group(0) @binding(3) var<storage, read>       vcache : array<vec4<u32>>; // 4 f16 pairs
#else
@group(0) @binding(3) var<storage, read>       vcache : array<u32>;
#endif
@group(0) @binding(4) var<storage, read>       gate   : array<f32>;
fn gate_at(i : u32) -> f32 { return gate[i]; }
#endif
@group(0) @binding(5) var<storage, read_write> out    : array<f32>;        // [Hq, HD]
@group(0) @binding(6) var<storage, read_write> part_o : array<f32>;        // [Hq, n_chunks, HD]
@group(0) @binding(7) var<storage, read_write> part_ml: array<vec2<f32>>;  // [Hq, n_chunks] (max, sum)
#if TRACE
@group(0) @binding(8) var<storage, read_write> trace  : array<f32>;        // [Hq, max_ctx]
#endif

const WG : u32 = 256u;
const NEG : f32 = -3.0e38;
// One scratch array: q^T at [0, 256), chunk weights at [SC, SC + 256), reductions at [RED, RED + 256).
// The V-phase group reduction reuses [SC, SC + 512).
const SC : u32 = 256u;
const RED : u32 = 512u;
var<workgroup> sh : array<vec4<f32>, 768>;

fn sigmoid(x : f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }

#if SUBGROUPS
fn wg_reduce(v : vec4<f32>, t : u32, is_max : bool, sgi : u32, sid : u32, nsg : u32) -> vec4<f32> {
  var r : vec4<f32>;
  if (is_max) { r = subgroupMax(v); } else { r = subgroupAdd(v); }
  if (sgi == 0u) { sh[RED + sid] = r; }
  workgroupBarrier();
  var a = sh[RED];
  for (var i = 1u; i < nsg; i = i + 1u) {
    if (is_max) { a = max(a, sh[RED + i]); } else { a = a + sh[RED + i]; }
  }
  workgroupBarrier();
  return a;
}
#else
fn wg_reduce(v : vec4<f32>, t : u32, is_max : bool, sgi : u32, sid : u32, nsg : u32) -> vec4<f32> {
  sh[RED + t] = v;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s = s >> 1u) {
    if (t < s) {
      let a = sh[RED + t];
      let b = sh[RED + t + s];
      if (is_max) { sh[RED + t] = max(a, b); } else { sh[RED + t] = a + b; }
    }
    workgroupBarrier();
  }
  let r = sh[RED];
  workgroupBarrier();
  return r;
}
#endif

@compute @workgroup_size(256)
#if SUBGROUPS
fn partial(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_index) t : u32,
           @builtin(subgroup_invocation_id) sgi : u32, @builtin(subgroup_id) sid : u32,
           @builtin(num_subgroups) nsg : u32, @builtin(subgroup_size) sgsz : u32) {
#else
fn partial(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_index) t : u32) {
  let sgi = 0u;
  let sid = 0u;
  let nsg = 0u;
#endif
  let c = wid.x;
  let ngroups = (G + 3u) / 4u;
  let g = wid.y / ngroups;              // KV head
  let h0 = (wid.y % ngroups) * 4u;      // first query head of this workgroup, within the group
  let nh = min(4u, G - h0);
  let qh0 = g * G + h0;                 // its global query head
  let nb = HD / 8u;
  let np = HD / 2u;

  // q^T: sh[d] holds dim d of the (up to) 4 heads, pre-scaled.
#if ROPE
  // Every input is loaded up front (q heads, norm weights, the angles, and in the last chunk
  // this position's k and v), so they arrive in one memory round trip.
  let pos = P.ctx_len - 1u;
  let last = c == P.n_chunks - 1u;
  let half = P.n_rot / 2u;
  var qx = vec4<f32>(0.0);
  var kx = 0.0;
  var wq = 0.0;
  var wk = 0.0;
  var cv = vec2<f32>(1.0, 0.0);
  var vv = vec2<f32>(0.0);
  if (t < HD) {
    for (var i = 0u; i < 4u; i = i + 1u) {
      if (i < nh) { qx[i] = q[P.q_off + (qh0 + i) * P.q_head_stride + t]; }
    }
    if (t < P.n_rot) { cv = cs[pos * half + t % half]; }
    if (last) { kx = q[P.k_off + g * HD + t]; }
#if QK_NORM
    wq = qnw[t];
    wk = knw[t];
#endif
  }
  if (last && t < np) {
    let vo = P.v_off + g * HD + 2u * t;
    vv = vec2<f32>(q[vo], q[vo + 1u]);
  }
#if QK_NORM
  // Per-head RMSNorm of q (4 lanes) and k (the last chunk only; workgroup-uniform branch).
  let ssq = wg_reduce(qx * qx, t, false, sgi, sid, nsg);
  qx = qx * inverseSqrt(ssq / f32(HD) + vec4<f32>(P.eps)) * wq;
  if (last) {
    let ssk = wg_reduce(vec4<f32>(kx * kx, 0.0, 0.0, 0.0), t, false, sgi, sid, nsg);
    kx = kx * inverseSqrt(ssk.x / f32(HD) + P.eps) * wk;
  }
#endif
  // NeoX rotation: dim t pairs with t +- n_rot/2 (exchanged through shared memory).
  if (t < HD) {
    sh[SC + t] = qx;
    sh[t] = vec4<f32>(kx, 0.0, 0.0, 0.0);
  }
  workgroupBarrier();
  if (t < P.n_rot) {
    var pt = t - half;
    var sn = cv.y;
    if (t < half) {
      pt = t + half;
      sn = -cv.y;
    }
    qx = qx * cv.x + sh[SC + pt] * sn;
    kx = kx * cv.x + sh[pt].x * sn;
  }
  workgroupBarrier();
  if (t < HD) {
    sh[t] = qx * P.scale;
    sh[SC + t] = vec4<f32>(kx, 0.0, 0.0, 0.0);
  }
  if (last) {
    // Every workgroup of the last chunk writes the same k and v row; read back below.
    workgroupBarrier();
    if (t < nb) {
      let s0 = SC + t * 8u;
      kcache[(g * nb + t) * P.max_ctx + pos] = vec4<u32>(
        pack2x16float(vec2<f32>(sh[s0].x, sh[s0 + 1u].x)),
        pack2x16float(vec2<f32>(sh[s0 + 2u].x, sh[s0 + 3u].x)),
        pack2x16float(vec2<f32>(sh[s0 + 4u].x, sh[s0 + 5u].x)),
        pack2x16float(vec2<f32>(sh[s0 + 6u].x, sh[s0 + 7u].x)));
    }
#if V16
    // Whole 16-byte stores (a dynamic-lane store into a vec4 is very slow on NVIDIA).
    if (t < np / 4u) {
      let vo = P.v_off + g * HD + 8u * t;
      vcache[(g * P.max_ctx + pos) * (np / 4u) + t] = vec4<u32>(
        pack2x16float(vec2<f32>(q[vo], q[vo + 1u])), pack2x16float(vec2<f32>(q[vo + 2u], q[vo + 3u])),
        pack2x16float(vec2<f32>(q[vo + 4u], q[vo + 5u])), pack2x16float(vec2<f32>(q[vo + 6u], q[vo + 7u])));
    }
#else
    if (t < np) {
      vcache[(g * P.max_ctx + pos) * np + t] = pack2x16float(vv);
    }
#endif
    storageBarrier();
  }
#else
  for (var d = t; d < HD; d = d + WG) {
    var v = vec4<f32>(0.0);
    for (var i = 0u; i < 4u; i = i + 1u) {
      if (i < nh) { v[i] = q[(qh0 + i) * HD + d]; }
    }
    sh[d] = v * P.scale;
  }
#endif
  let cl = P.chunk;
  let start = c * cl;
  let n = min(start + cl, P.ctx_len) - start;
  let parts = WG / cl;
  let j = t % cl;
  let part = t / cl;
  workgroupBarrier();

  // Scores: K is block-major, so consecutive threads read consecutive positions.
#if V16
  // Four key blocks a step (nb = 32 is a multiple of 4 * parts), all loaded before any is used.
  var s = vec4<f32>(0.0);
  if (j < n) {
    let kb = g * nb * P.max_ctx + start + j;
    let ks = parts * P.max_ctx;
    for (var b = part; b < nb; b = b + 4u * parts) {
      let a = kb + b * P.max_ctx;
      let w0 = kcache[a];
      let w1 = kcache[a + ks];
      let w2 = kcache[a + 2u * ks];
      let w3 = kcache[a + 3u * ks];
      s = s + kdot(w0, b * 8u) + kdot(w1, (b + parts) * 8u) + kdot(w2, (b + 2u * parts) * 8u)
            + kdot(w3, (b + 3u * parts) * 8u);
    }
  }
#else
  var s = vec4<f32>(0.0);
  if (j < n) {
    let kb = g * nb * P.max_ctx + start + j;
    for (var b = part; b < nb; b = b + parts) {
      let w = kcache[kb + b * P.max_ctx];
      let k0 = unpack2x16float(w.x);
      let k1 = unpack2x16float(w.y);
      let k2 = unpack2x16float(w.z);
      let k3 = unpack2x16float(w.w);
      let qb = b * 8u;
      s = s + sh[qb] * k0.x + sh[qb + 1u] * k0.y + sh[qb + 2u] * k1.x + sh[qb + 3u] * k1.y
            + sh[qb + 4u] * k2.x + sh[qb + 5u] * k2.y + sh[qb + 6u] * k3.x + sh[qb + 7u] * k3.y;
    }
  }
#endif
  if (parts > 1u) {
    sh[RED + t] = s;
    workgroupBarrier();
    if (t < cl) {
      for (var p = 1u; p < parts; p = p + 1u) { s = s + sh[RED + p * cl + t]; }
    }
    workgroupBarrier();
  }
  let valid = t < n;
  var sv = vec4<f32>(NEG);
  if (valid) { sv = s; }
  let m = wg_reduce(sv, t, true, sgi, sid, nsg);
  var pr = vec4<f32>(0.0);
  if (valid) { pr = exp(s - m); }
  let l = wg_reduce(pr, t, false, sgi, sid, nsg);
  if (t < cl) { sh[SC + t] = pr; }
#if TRACE
  if (valid) {
    for (var i = 0u; i < nh; i = i + 1u) { trace[(qh0 + i) * P.max_ctx + start + t] = s[i]; }
  }
#endif
  workgroupBarrier();

#if V16
  {
    // V16 (head dim 256, subgroups): a thread owns 8 dims (one 16-byte load a position) of
    // one of 8 position groups, the groups being 8 lanes of a subgroup, summed with shuffles.
    let vt = sid * sgsz + sgi;
    let slot = vt / 8u;              // dims 8 slot .. 8 slot + 7
    let pg = vt % 8u;                // position group
    let rs = np / 4u;                // vec4s a V row
    let vb4 = (g * P.max_ctx + start) * rs + slot;
    var acc : array<vec4<f32>, 8>;   // constant indices only, so it stays in registers
    // Four positions a step, loaded before use. They stay below the chunk length (a multiple of
    // 32), past n the weight is 0 and the row index is clamped, so no branches.
    for (var j0 = pg; j0 < n; j0 = j0 + 32u) {
      let w0 = vcache[vb4 + j0 * rs];
      let w1 = vcache[vb4 + min(j0 + 8u, n - 1u) * rs];
      let w2 = vcache[vb4 + min(j0 + 16u, n - 1u) * rs];
      let w3 = vcache[vb4 + min(j0 + 24u, n - 1u) * rs];
      vfma(&acc, w0, sh[SC + j0]);
      vfma(&acc, w1, sh[SC + j0 + 8u]);
      vfma(&acc, w2, sh[SC + j0 + 16u]);
      vfma(&acc, w3, sh[SC + j0 + 24u]);
    }
    // Sum the 8 position groups (8 lanes); lane pg keeps dim 8 slot + pg.
    var o = red8(acc[0]);
    o = select(o, red8(acc[1]), pg == 1u);
    o = select(o, red8(acc[2]), pg == 2u);
    o = select(o, red8(acc[3]), pg == 3u);
    o = select(o, red8(acc[4]), pg == 4u);
    o = select(o, red8(acc[5]), pg == 5u);
    o = select(o, red8(acc[6]), pg == 6u);
    o = select(o, red8(acc[7]), pg == 7u);
    write_out(slot * 8u + pg, o, l, qh0, nh, c);
  }
#else
  v_shared(t, g, start, n, l, qh0, nh, c);
#endif
  if (t < nh && P.write_final == 0u) {
    part_ml[(qh0 + t) * P.n_chunks + c] = vec2<f32>(m[t], l[t]);
  }
}

#if V16
// q . (8 dims of one key) for the 4 heads; q^T sits in sh[qb .. qb + 8].
fn kdot(w : vec4<u32>, qb : u32) -> vec4<f32> {
  let k0 = unpack2x16float(w.x);
  let k1 = unpack2x16float(w.y);
  let k2 = unpack2x16float(w.z);
  let k3 = unpack2x16float(w.w);
  return sh[qb] * k0.x + sh[qb + 1u] * k0.y + sh[qb + 2u] * k1.x + sh[qb + 3u] * k1.y
       + sh[qb + 4u] * k2.x + sh[qb + 5u] * k2.y + sh[qb + 6u] * k3.x + sh[qb + 7u] * k3.y;
}

// acc[d] += p * (dim d of one V row), d < 8, for the 4 heads.
fn vfma(acc : ptr<function, array<vec4<f32>, 8>>, w : vec4<u32>, p : vec4<f32>) {
  let x = unpack2x16float(w.x);
  let y = unpack2x16float(w.y);
  let z = unpack2x16float(w.z);
  let e = unpack2x16float(w.w);
  (*acc)[0] += p * x.x;
  (*acc)[1] += p * x.y;
  (*acc)[2] += p * y.x;
  (*acc)[3] += p * y.y;
  (*acc)[4] += p * z.x;
  (*acc)[5] += p * z.y;
  (*acc)[6] += p * e.x;
  (*acc)[7] += p * e.y;
}

// Sum over the 8 lanes of a position-group set.
fn red8(v : vec4<f32>) -> vec4<f32> {
  var a = v + subgroupShuffleXor(v, 1u);
  a = a + subgroupShuffleXor(a, 2u);
  return a + subgroupShuffleXor(a, 4u);
}
#endif

// The finished output (or this chunk's partial) of dim d for the workgroup's heads.
fn write_out(d : u32, o : vec4<f32>, l : vec4<f32>, qh0 : u32, nh : u32, c : u32) {
  for (var i = 0u; i < nh; i = i + 1u) {
    let qh = qh0 + i;
    if (P.write_final != 0u) {
      var gv = 1.0;
      if (P.has_gate != 0u) { gv = sigmoid(gate_at(P.gate_off + qh * P.gate_head_stride + d)); }
      out[qh * HD + d] = o[i] / l[i] * gv;
    } else {
      part_o[(qh * P.n_chunks + c) * HD + d] = o[i];
    }
  }
}

#if V16
#else
// V, any head dim: a thread owns one f16 pair `dp` for one of `ngrp` interleaved position
// groups; the groups are summed through shared memory.
fn v_shared(t : u32, g : u32, start : u32, n : u32, l : vec4<f32>, qh0 : u32, nh : u32, c : u32) {
  let np = HD / 2u;
  let ngrp = WG / np;
  let dp = t % np;
  let grp = t / np;
  var ax = vec4<f32>(0.0);
  var ay = vec4<f32>(0.0);
  let vb = g * P.max_ctx + start;
  for (var jj = grp; jj < n; jj = jj + ngrp) {
    let v = unpack2x16float(vcache[(vb + jj) * np + dp]);
    let pj = sh[SC + jj];
    ax = ax + pj * v.x;
    ay = ay + pj * v.y;
  }
  workgroupBarrier();
  sh[SC + grp * HD + 2u * dp] = ax;
  sh[SC + grp * HD + 2u * dp + 1u] = ay;
  workgroupBarrier();
  for (var d = t; d < HD; d = d + WG) {
    var o = vec4<f32>(0.0);
    for (var gi = 0u; gi < ngrp; gi = gi + 1u) { o = o + sh[SC + gi * HD + d]; }
    write_out(d, o, l, qh0, nh, c);
  }
}
#endif

var<workgroup> cw : array<f32, 1024>;
var<workgroup> cred : array<f32, 256>;

fn tree(v : f32, t : u32, is_max : bool) -> f32 {
  cred[t] = v;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s = s >> 1u) {
    if (t < s) {
      if (is_max) { cred[t] = max(cred[t], cred[t + s]); } else { cred[t] = cred[t] + cred[t + s]; }
    }
    workgroupBarrier();
  }
  let r = cred[0];
  workgroupBarrier();
  return r;
}

const CD : u32 = 64u;      // combine: head dims per workgroup
const CG : u32 = WG / CD;  // combine: chunk groups summed side by side

@compute @workgroup_size(256)
fn combine(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_index) t : u32) {
  let qh = wid.x;
  let nc = P.n_chunks; // <= 1024
  var mx = NEG;
  for (var c = t; c < nc; c = c + WG) { mx = max(mx, part_ml[qh * nc + c].x); }
  let m = tree(mx, t, true);
  for (var c = t; c < nc; c = c + WG) {
    let ml = part_ml[qh * nc + c];
    let w = exp(ml.x - m);
    cw[c] = w;
  }
  workgroupBarrier();
  // The sum of l runs in chunk order (every thread reads the same words), in the same expression
  // quantize_x COMBINE uses, so the folded combine gives the same bits as this one.
  var ls = 0.0;
  for (var c = 0u; c < nc; c = c + 1u) { ls = ls + cw[c] * part_ml[qh * nc + c].y; }
  let inv_l = 1.0 / ls;
  // Workgroup y takes dims [64 y, 64 y + 64); its 4 thread groups sum interleaved chunks.
  let d = wid.y * CD + t % CD;
  let cg = t / CD;
  var o = 0.0;
  for (var c = cg; c < nc; c = c + CG) { o = o + cw[c] * part_o[(qh * nc + c) * HD + d]; }
  cred[t] = o;
  workgroupBarrier();
  if (cg == 0u) {
    o = cred[t] + cred[t + CD] + cred[t + 2u * CD] + cred[t + 3u * CD];
    var gv = 1.0;
    if (P.has_gate != 0u) { gv = sigmoid(gate_at(P.gate_off + qh * P.gate_head_stride + d)); }
    out[qh * HD + d] = o * inv_l * gv;
  }
#if TRACE
  if (wid.y != 0u) { return; }
  for (var j = t; j < P.ctx_len; j = j + WG) {
    let i = qh * P.max_ctx + j;
    trace[i] = exp(trace[i] - m) * inv_l;
  }
#endif
}
