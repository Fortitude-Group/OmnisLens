// @kernel     quantize_x
// @summary    Quantises a decode GEMV input to int8 blocks of 32 once, so the GEMVs that read it do integer dot products.
// @computes   u = x | x*nw (FUSED_NORM) | x*rs(head)*nw[i mod dv]*silu(z) (GNORM_IN); q[i] = round(u[i]/d), d = max|u|/127 per 32
// @workgroup  64 x 1 x 1         // one thread per 32-element block; QX_VEC: 256, one thread per vec4
// @shared     256 bytes with GNORM_IN (one partial sum per thread), else 0
// @features   packed_4x8_integer_dot_product (pack4xI8; WGSL core, polyfilled by naga where missing); subgroups (QX_VEC)
// @eli5       Before the big weight multiply, the input list is squeezed from 32-bit to 8-bit
// @eli5       numbers, 32 at a time with one shared scale. The weight kernels then read a quarter
// @eli5       of the bytes for it and multiply four numbers in one instruction.
// @note       As llama.cpp's Q8_1 activation format (MIT, idea only): per block d and d * sum(q).
// @note       Output binding 2, array<vec4<u32>>: vec4 [0, K/16) the int8 values, four to a word,
// @note       lowest byte first; then K/32 vec4 of f32 bits, one per block: (d, d * sum q[0..16],
// @note       d * sum q[16..32], sum of x^2 over the raw block). The last feeds the GEMV's FUSED_NORM
// @note       epilogue, which still applies rsqrt(mean(x^2) + eps), since one block can't see the rest.
// @note       Bindings: 0 {k, eps, aux, pad}, 1 x vec4<f32>[K/4], 7 nw, 8 z (GNORM_IN, as quant_input).
// @note       GNORM_IN needs aux (head size) a multiple of 32 dividing 64 * 32. Dispatch ceil(K/2048),
// @note       or with QX_VEC ceil(K/1024) (and aux dividing 1024).
// @note       COMBINE (QX_VEC): x is attention_decode's output, merged here from its split-KV partials
// @note       (bindings 3, 4, gates 5) with combine's arithmetic, so the combine dispatch is skipped.

struct QxParams {
  k : u32,
  eps : f32,
  aux : u32,
  pad : u32,
#if COMBINE
  n_chunks : u32,
  gate_off : u32,
  gate_head_stride : u32,
  has_gate : u32,
#endif
};

@group(0) @binding(0) var<uniform> Q : QxParams;
#if COMBINE
// COMBINE (QX_VEC only): x is decode attention's output, still in split-KV partials when
// n_chunks > 1. Each thread merges its 4 dims over the chunks itself (attention_decode
// `combine`'s arithmetic, term for term, so the bits match), applies the gate, writes x back
// for anything else that reads it, and quantises. aux is the head dim. With n_chunks == 1 the
// partial already wrote x and this is plain quantize_x.
@group(0) @binding(1) var<storage, read_write> X : array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> PO : array<vec4<f32>>;   // [Hq, n_chunks, HD]
@group(0) @binding(4) var<storage, read> PML : array<vec2<f32>>;  // [Hq, n_chunks] (max, sum)
@group(0) @binding(5) var<storage, read> GT : array<f32>;         // the gates

fn combined(j : u32, ok : bool) -> vec4<f32> {
  let nc = Q.n_chunks;
  if (nc <= 1u) { return X[j]; }
  let hd4 = Q.aux / 4u;
  let qh = j / hd4;
  let dv = j % hd4;
  let gb = Q.gate_off + qh * Q.gate_head_stride + 4u * dv;
  let g = vec4<f32>(GT[gb], GT[gb + 1u], GT[gb + 2u], GT[gb + 3u]);
  let b = qh * nc;
  let last = b + nc - 1u;
  // Four chunks a step, every load issued before any is used (indices clamped, extra terms
  // skipped), so the walk costs a memory round trip per four chunks rather than per chunk.
  var m = -3.0e38;
  for (var c = 0u; c < nc; c += 4u) {
    let x0 = PML[b + c].x;
    let x1 = PML[min(b + c + 1u, last)].x;
    let x2 = PML[min(b + c + 2u, last)].x;
    let x3 = PML[min(b + c + 3u, last)].x;
    m = max(m, max(max(x0, x1), max(x2, x3)));
  }
  // combine sums the chunks c = i mod 4 in group i, then the 4 groups in order; so does this
  // (chunk c + i of a step goes to o_i), and l in chunk order.
  var o0 = vec4<f32>(0.0);
  var o1 = vec4<f32>(0.0);
  var o2 = vec4<f32>(0.0);
  var o3 = vec4<f32>(0.0);
  var ls = 0.0;
  for (var c = 0u; c < nc; c += 4u) {
    let i1 = min(b + c + 1u, last);
    let i2 = min(b + c + 2u, last);
    let i3 = min(b + c + 3u, last);
    let m0 = PML[b + c];
    let m1 = PML[i1];
    let m2 = PML[i2];
    let m3 = PML[i3];
    let p0 = PO[(b + c) * hd4 + dv];
    let p1 = PO[i1 * hd4 + dv];
    let p2 = PO[i2 * hd4 + dv];
    let p3 = PO[i3 * hd4 + dv];
    let w0 = exp(m0.x - m);
    ls = ls + w0 * m0.y;
    o0 = o0 + w0 * p0;
    if (c + 1u < nc) {
      let w1 = exp(m1.x - m);
      ls = ls + w1 * m1.y;
      o1 = o1 + w1 * p1;
    }
    if (c + 2u < nc) {
      let w2 = exp(m2.x - m);
      ls = ls + w2 * m2.y;
      o2 = o2 + w2 * p2;
    }
    if (c + 3u < nc) {
      let w3 = exp(m3.x - m);
      ls = ls + w3 * m3.y;
      o3 = o3 + w3 * p3;
    }
  }
  let inv_l = 1.0 / ls;
  var r = o0 + o1 + o2 + o3;
  r = r * inv_l;
  if (Q.has_gate != 0u) {
    r = r * (vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-g)));
  }
  if (ok) { X[j] = r; }
  return r;
}
#else
@group(0) @binding(1) var<storage, read> X : array<vec4<f32>>;
#endif
@group(0) @binding(2) var<storage, read_write> XQ : array<vec4<u32>>;
#if FUSED_NORM
@group(0) @binding(7) var<storage, read> NW : array<vec4<f32>>;
#endif
#if GNORM_IN
@group(0) @binding(7) var<storage, read> NW : array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> Z : array<vec4<f32>>;
var<workgroup> hs : array<f32, 64>;
#endif

#if QX_VEC
// QX_VEC (needs SUBGROUPS): one thread a vec4, eight lanes a block, 256 threads a workgroup, so
// every load is one coalesced pass and block max and sums are three subgroup shuffles. This
// kernel sits between two GEMVs on the decode critical path, so its latency is what counts: the
// one-thread-a-block form above walks 8 strided loads in series. GNORM_IN needs aux | 1024.
#if GNORM_IN
var<workgroup> part : array<f32, 256>;
#endif

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(local_invocation_index) lid : u32) {
  let n4 = Q.k / 4u;
  let i = gid.x;
  let ok = i < n4;
  let j = min(i, n4 - 1u);
#if COMBINE
  let r = combined(j, ok);
#else
  let r = X[j];
#endif
  var v = r;
  var ss = select(0.0, dot(r, r), ok);
#if GNORM_IN
  part[lid] = ss;
  workgroupBarrier();
  let dv4 = Q.aux / 4u;
  let h0 = (lid / dv4) * dv4;
  var t = 0.0;
  for (var e = 0u; e < dv4; e++) {
    t += part[h0 + e];
  }
  let rs = inverseSqrt(t / f32(Q.aux) + Q.eps);
  let z = Z[j];
  v = v * rs * NW[j % dv4] * (z / (vec4<f32>(1.0) + exp(-z)));
#endif
#if FUSED_NORM
  v *= NW[j];
#endif
  let a4 = abs(v);
  var am = max(max(a4.x, a4.y), max(a4.z, a4.w));
  am = max(am, subgroupShuffleXor(am, 1u));
  am = max(am, subgroupShuffleXor(am, 2u));
  am = max(am, subgroupShuffleXor(am, 4u));
  let d = am / 127.0;
  let id = select(0.0, 1.0 / d, d > 0.0);
  let q = vec4<i32>(round(v * id));
  var sq = q.x + q.y + q.z + q.w;
  sq += subgroupShuffleXor(sq, 1u);
  sq += subgroupShuffleXor(sq, 2u);
  let shi = subgroupShuffleXor(sq, 4u);
  ss += subgroupShuffleXor(ss, 1u);
  ss += subgroupShuffleXor(ss, 2u);
  ss += subgroupShuffleXor(ss, 4u);
  if (ok) {
    XQ[i >> 2u][i & 3u] = pack4xI8(q);
    if ((i & 7u) == 0u) {
      XQ[Q.k / 16u + (i >> 3u)] = bitcast<vec4<u32>>(vec4<f32>(d, d * f32(sq), d * f32(shi), ss));
    }
  }
}
#else
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(local_invocation_index) lid : u32) {
  let b = gid.x;
  let nb = Q.k / 32u;
  let live = b < nb;
  var v : array<vec4<f32>, 8>;
  var ss = 0.0;
  if (live) {
    for (var i = 0u; i < 8u; i++) {
      let r = X[b * 8u + i];
      ss += dot(r, r);
      v[i] = r;
    }
  }
#if GNORM_IN
  // Head h covers blocks [h * bph, (h + 1) * bph); a workgroup holds whole heads.
  hs[lid] = ss;
  workgroupBarrier();
  let bph = Q.aux / 32u;
  let h0 = (lid / bph) * bph;
  var t = 0.0;
  for (var j = 0u; j < bph; j++) {
    t += hs[h0 + j];
  }
  let rs = inverseSqrt(t / f32(Q.aux) + Q.eps);
  let dv4 = Q.aux / 4u;
  if (live) {
    for (var i = 0u; i < 8u; i++) {
      let e = b * 8u + i;
      let z = Z[e];
      v[i] = v[i] * rs * NW[e % dv4] * (z / (vec4<f32>(1.0) + exp(-z)));
    }
  }
#endif
  if (!live) {
    return;
  }
#if FUSED_NORM
  for (var i = 0u; i < 8u; i++) {
    v[i] *= NW[b * 8u + i];
  }
#endif
  var m = vec4<f32>(0.0);
  for (var i = 0u; i < 8u; i++) {
    m = max(m, abs(v[i]));
  }
  let amax = max(max(m.x, m.y), max(m.z, m.w));
  let d = amax / 127.0;
  let id = select(0.0, 1.0 / d, d > 0.0);
  var w : array<u32, 8>;
  var s = vec2<i32>(0);
  for (var i = 0u; i < 8u; i++) {
    let q = vec4<i32>(round(v[i] * id));
    w[i] = pack4xI8(q);
    let qs = q.x + q.y + q.z + q.w;
    if (i < 4u) {
      s.x += qs;
    } else {
      s.y += qs;
    }
  }
  XQ[b * 2u] = vec4<u32>(w[0], w[1], w[2], w[3]);
  XQ[b * 2u + 1u] = vec4<u32>(w[4], w[5], w[6], w[7]);
  XQ[Q.k / 16u + b] = bitcast<vec4<u32>>(vec4<f32>(d, d * f32(s.x), d * f32(s.y), ss));
}
#endif
