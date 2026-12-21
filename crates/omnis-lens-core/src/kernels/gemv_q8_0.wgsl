// @kernel     gemv_q8_0
// @summary    Decode matrix-vector product straight over raw GGUF Q8_0 blocks (M = 1).
// @computes   y[n] = s * sum_k dequant(W[n,k]) * x[k] * nw[k], s = rsqrt(mean(x^2)+eps) with FUSED_NORM else 1, nw = 1 without
// @workgroup  64 x 1 x 1         // override WG (32 to 256) and RG (row groups); NR = 4 rows per group
// @shared     1408 bytes (subgroups) / 5248 bytes (fallback); + 1.5 K bytes (XSQ) or 4 K (XS)
// @features   subgroups (fast path when SUBGROUPS is defined), none otherwise; XQ8 / XSQ use dot4I8Packed
// @eli5       The same job for 8-bit weights: each group of 32 weights is 32 small whole
// @eli5       numbers and one shared multiplier.
// @note       Block = 34 B: f16 d + 32 int8. Rows start on an even byte, so a block starts either on
// @note       a word or half way into one: d is one half of one word, and the quants are either
// @note       word-aligned or a fixed 16-bit shift of two words. A task is half a block (16
// @note       weights, 6 loads) for row groups of up to 64 threads, a quarter (8 weights, 4 loads)
// @note       above. K must be a multiple of 32. Bindings: w0-w3 are array<u32>; else as gemv_q4k.
// @note       The epilogue (reduction, SWIGLU, store) is this file's own, since a row group's rows
// @note       are not the workgroup's; params, row mapping, CONV and qg_store come from quant_gemv.
// @note       XQ8: x is quantize_x's int8 blocks (binding 1). XS (subgroups only): the workgroup
// @note       stages its input once for all RG groups, as f32 (override XSN = K / 4) or, with XSQ,
// @note       as int8 blocks rounded as quantize_x does (XSW = K / 16, XSB = K / 32): XQ8's integer
// @note       loop with no extra dispatch. The staged sum of squares feeds FUSED_NORM.

#include "quant_common.wgsl"
#include "quant_gemv.wgsl"
#include "quant_input.wgsl"

@group(0) @binding(3) var<storage, read> W0 : array<u32>;
#if MULTI
@group(0) @binding(4) var<storage, read> W1 : array<u32>;
@group(0) @binding(5) var<storage, read> W2 : array<u32>;
@group(0) @binding(6) var<storage, read> W3 : array<u32>;
#endif

const BB : u32 = 34u; // bytes per block

fn wl(seg : u32, i : u32) -> u32 {
#if MULTI
  switch seg {
    case 1u: { return W1[i]; }
    case 2u: { return W2[i]; }
    case 3u: { return W3[i]; }
    default: { return W0[i]; }
  }
#else
  return W0[i];
#endif
}

// A half block's six words, the scale word wb and quant words i .. i + 4, with one segment
// switch around all six loads (wl's switch per load kept each load in its own branch).
fn wl6(seg : u32, wb : u32, i : u32) -> array<u32, 6> {
#if MULTI
  switch seg {
    case 1u: { return array<u32, 6>(W1[wb], W1[i], W1[i + 1u], W1[i + 2u], W1[i + 3u], W1[i + 4u]); }
    case 2u: { return array<u32, 6>(W2[wb], W2[i], W2[i + 1u], W2[i + 2u], W2[i + 3u], W2[i + 4u]); }
    case 3u: { return array<u32, 6>(W3[wb], W3[i], W3[i + 1u], W3[i + 2u], W3[i + 3u], W3[i + 4u]); }
    default: { return array<u32, 6>(W0[wb], W0[i], W0[i + 1u], W0[i + 2u], W0[i + 3u], W0[i + 4u]); }
  }
#else
  return array<u32, 6>(W0[wb], W0[i], W0[i + 1u], W0[i + 2u], W0[i + 3u], W0[i + 4u]);
#endif
}

// Four signed bytes of a word as floats, lowest first: the sign flip biases each by 128, the
// mantissa trick makes 2^23 + 128 + q exactly, and one subtract leaves q.
fn q8_i4(w : u32) -> vec4<f32> {
  let b = (vec4<u32>(w, w >> 8u, w >> 16u, w >> 24u) & vec4<u32>(0xFFu)) ^ vec4<u32>(0x80u);
  return bitcast<vec4<f32>>(b | vec4<u32>(QC_MAGIC)) - 8388736.0;
}

// Task u (0..3) of the block starting at byte bo (even) of segment s: d * (q[0..4].x0 + q[4..8].x1).
fn q8_task(s : u32, bo : u32, u : u32, x0 : vec4<f32>, x1 : vec4<f32>) -> f32 {
  let wb = bo >> 2u;
  let odd = (bo & 2u) != 0u; // the block starts half way into word wb
  let dw = unpack2x16float(wl(s, wb));
  let d = select(dw.x, dw.y, odd);
  let i = wb + 2u * u;
  let a = wl(s, i);
  let b = wl(s, i + 1u);
  let c = wl(s, i + 2u);
  // Even block: quants start at byte 2 of word i, so each quant word straddles two words.
  let q0 = select((a >> 16u) | (b << 16u), b, odd);
  let q1 = select((b >> 16u) | (c << 16u), c, odd);
  return d * (dot(q8_i4(q0), x0) + dot(q8_i4(q1), x1));
}

// Half block u (0..1) of the block at byte bo (even): 16 weights from 5 words and the scale word.
fn q8_half(s : u32, bo : u32, u : u32, x0 : vec4<f32>, x1 : vec4<f32>, x2 : vec4<f32>, x3 : vec4<f32>) -> f32 {
  let wb = bo >> 2u;
  let odd = (bo & 2u) != 0u;
  let w = wl6(s, wb, wb + 4u * u);
  let dw = unpack2x16float(w[0]);
  let d = select(dw.x, dw.y, odd);
  let w0 = w[1];
  let w1 = w[2];
  let w2 = w[3];
  let w3 = w[4];
  let w4 = w[5];
  let q0 = select((w0 >> 16u) | (w1 << 16u), w1, odd);
  let q1 = select((w1 >> 16u) | (w2 << 16u), w2, odd);
  let q2 = select((w2 >> 16u) | (w3 << 16u), w3, odd);
  let q3 = select((w3 >> 16u) | (w4 << 16u), w4, odd);
  return d * (dot(q8_i4(q0), x0) + dot(q8_i4(q1), x1) + dot(q8_i4(q2), x2) + dot(q8_i4(q3), x3));
}

#if XQ8 || XSQ
// XQ8 (int8 x from quantize_x) and XSQ (x quantised into workgroup memory): the same loads,
// then signed 4-byte integer dot products.
// Task u (0..3) of the block at byte bo against int8 x words x0, x1: d * integer dot.
fn q8_task_i(s : u32, bo : u32, u : u32, x0 : u32, x1 : u32) -> f32 {
  let wb = bo >> 2u;
  let odd = (bo & 2u) != 0u;
  let dw = unpack2x16float(wl(s, wb));
  let d = select(dw.x, dw.y, odd);
  let i = wb + 2u * u;
  let a = wl(s, i);
  let b = wl(s, i + 1u);
  let c = wl(s, i + 2u);
  let q0 = select((a >> 16u) | (b << 16u), b, odd);
  let q1 = select((b >> 16u) | (c << 16u), c, odd);
  return d * f32(dot4I8Packed(q0, x0) + dot4I8Packed(q1, x1));
}

// Half block u (0..1) of the block at byte bo against 16 int8 x values: d * integer dot.
fn q8_half_i(s : u32, bo : u32, u : u32, xw : vec4<u32>) -> f32 {
  let wb = bo >> 2u;
  let odd = (bo & 2u) != 0u;
  let w = wl6(s, wb, wb + 4u * u);
  let dw = unpack2x16float(w[0]);
  let d = select(dw.x, dw.y, odd);
  let w0 = w[1];
  let w1 = w[2];
  let w2 = w[3];
  let w3 = w[4];
  let w4 = w[5];
  let q0 = select((w0 >> 16u) | (w1 << 16u), w1, odd);
  let q1 = select((w1 >> 16u) | (w2 << 16u), w2, odd);
  let q2 = select((w2 >> 16u) | (w3 << 16u), w3, odd);
  let q3 = select((w3 >> 16u) | (w4 << 16u), w4, odd);
  return d * f32(dot4I8Packed(q0, xw.x) + dot4I8Packed(q1, xw.y) + dot4I8Packed(q2, xw.z) + dot4I8Packed(q3, xw.w));
}
#endif

#if XS
// XS: the input staged in workgroup memory (XSN = K / 4 vec4, set by the host), loaded from
// global memory once per workgroup instead of once per row group: the norm weight and x loads
// of the many-row GEMVs were most of their L2 traffic.
#if XSQ
// XSQ: staged as int8 blocks of 32 (quantize_x's rounding), XSW = K / 16 words of 16 values
// and XSB = K / 32 block scales; the loops then run XQ8's integer path over workgroup memory.
// (naga sizes workgroup arrays by a bare override only, not an expression.)
override XSW : u32 = 64u;
override XSB : u32 = 32u;
var<workgroup> xsq : array<vec4<u32>, XSW>;
var<workgroup> xsd : array<f32, XSB>;
fn qx_word4(i : u32) -> vec4<u32> {
  return xsq[i];
}
fn qx_scale(b : u32) -> vec4<f32> {
  return vec4<f32>(xsd[b], 0.0, 0.0, 0.0);
}
#else
override XSN : u32 = 256u;
var<workgroup> xs : array<vec4<f32>, XSN>;
fn xv(i : u32) -> vec4<f32> {
  return xs[i];
}
#endif
#else
#if XQ8
#else
fn xv(i : u32) -> vec4<f32> {
  return xin(i);
}
#endif
#endif

// Row groups per workgroup: the workgroup's WG threads split into RG groups of WG / RG, each doing
// NR rows as a whole workgroup would at RG = 1, so the grid has rows / (NR * RG) workgroups. With
// subgroups and RG > 1, each group must hold whole subgroups laid out in invocation order
// (WG / RG a multiple of the subgroup size), as every current driver does.
override RG : u32 = 1u;
const MAXRG : u32 = 8u;
// Half-block tasks (16 weights from 6 words) for row groups of up to 64 threads, quarter-block
// tasks (8 weights from 4 words) for larger ones: the few-row GEMVs that run 256 threads a row
// would leave half of them idle on half blocks at K = 2048. An override expression, so the
// driver drops the unused path (a runtime branch cost 7 % decode on the M2 unchecked).
override HALF : bool = WG / RG <= 64u;

#if SUBGROUPS
var<workgroup> q8_red : array<f32, (NR + 1u) * MAXSG>;
#else
var<workgroup> q8_red : array<f32, (NR + 1u) * 256u>;
#endif
var<workgroup> q8_tot : array<f32, NR * MAXRG>;

#if SUBGROUPS
// The subgroup's four row sums, for subgroups of 32 or more: lanes 0, 8, 16 and 24 return rows 0,
// 1, 2 and 3. A transposed butterfly: lanes trade halves of their sums instead of reducing each
// row separately, 6 shuffles where four subgroupAdds take 20; shuffles run at a quarter of FMA
// rate on NVIDIA and were the reduction's cost on the many-row GEMVs.
const_assert NR == 4u;
fn q8_rows(acc : array<f32, NR>, sl : u32, sgsz : u32) -> f32 {
  let h16 = (sl & 16u) != 0u;
  let a = select(acc[0], acc[2], h16) + subgroupShuffleXor(select(acc[2], acc[0], h16), 16u);
  let b = select(acc[1], acc[3], h16) + subgroupShuffleXor(select(acc[3], acc[1], h16), 16u);
  let h8 = (sl & 8u) != 0u;
  var v = select(a, b, h8) + subgroupShuffleXor(select(b, a, h8), 8u);
  v += subgroupShuffleXor(v, 4u);
  v += subgroupShuffleXor(v, 2u);
  v += subgroupShuffleXor(v, 1u);
  for (var m = 32u; m < sgsz; m <<= 1u) {
    v += subgroupShuffleXor(v, m);
  }
  return v;
}
#endif

// Reduces acc (and ss) over row group g and leaves the NR row totals (normed with FUSED_NORM) in
// q8_tot[g * NR + r]. Every invocation calls it (it has barriers).
fn q8_reduce(acc : array<f32, NR>, ss : f32, g : u32, gl : u32, gs : u32, lid : u32, sl : u32, sgid : u32, nsg : u32, sgsz : u32) {
#if SUBGROUPS
  if (sgsz >= 32u) {
    let v = q8_rows(acc, sl, sgsz);
    if ((sl & 7u) == 0u && sl < 32u) {
      q8_red[(sl >> 3u) * MAXSG + sgid] = v;
    }
  } else {
    for (var r = 0u; r < NR; r++) {
      let s = subgroupAdd(acc[r]);
      if (sl == 0u) {
        q8_red[r * MAXSG + sgid] = s;
      }
    }
  }
#if FUSED_NORM
  let s2 = subgroupAdd(ss);
  if (sl == 0u) {
    q8_red[NR * MAXSG + sgid] = s2;
  }
#endif
  workgroupBarrier();
  if (gl < NR) {
    let spg = nsg / RG;
    var t = 0.0;
    var q = 0.0;
    for (var j = g * spg; j < (g + 1u) * spg; j++) {
      t += q8_red[gl * MAXSG + j];
#if FUSED_NORM
#if XS
#else
      q += q8_red[NR * MAXSG + j];
#endif
#endif
    }
#if FUSED_NORM
#if XS
    // The staged sum of squares is spread over every subgroup of the workgroup.
    for (var j = 0u; j < nsg; j++) {
      q += q8_red[NR * MAXSG + j];
    }
#endif
#endif
#if FUSED_NORM
    t *= inverseSqrt(q / f32(P.k) + P.eps);
#endif
    q8_tot[g * NR + gl] = t;
  }
#else
  for (var r = 0u; r < NR; r++) {
    q8_red[r * 256u + lid] = acc[r];
  }
  q8_red[NR * 256u + lid] = ss;
  workgroupBarrier();
  // gs need not be a power of two: fold the part above the largest power of two first.
  let p2 = 1u << (31u - countLeadingZeros(gs));
  if (gl < gs - p2) {
    for (var r = 0u; r <= NR; r++) {
      q8_red[r * 256u + lid] += q8_red[r * 256u + lid + p2];
    }
  }
  workgroupBarrier();
  for (var s = p2 / 2u; s > 0u; s >>= 1u) {
    if (gl < s) {
      for (var r = 0u; r <= NR; r++) {
        q8_red[r * 256u + lid] += q8_red[r * 256u + lid + s];
      }
    }
    workgroupBarrier();
  }
  if (gl < NR) {
    var t = q8_red[gl * 256u + g * gs];
#if FUSED_NORM
    t *= inverseSqrt(q8_red[NR * 256u + g * gs] / f32(P.k) + P.eps);
#endif
    q8_tot[g * NR + gl] = t;
  }
#endif
  workgroupBarrier();
}

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wid : vec3<u32>,
  @builtin(num_workgroups) nwg : vec3<u32>,
  @builtin(local_invocation_index) lid : u32,
#if SUBGROUPS
  @builtin(subgroup_invocation_id) sl : u32,
  @builtin(subgroup_id) sgid : u32,
  @builtin(num_subgroups) nsg : u32,
  @builtin(subgroup_size) sgsz : u32,
#endif
) {
  let gs = WG / RG;
  let g = lid / gs;
  let gl = lid - g * gs;
  // qg_row0 of virtual workgroup v (the grid is flattened first: it is 2-D past 65535).
  let v = (wid.x + wid.y * nwg.x) * RG;
  if (!qg_live(qg_row0(vec3<u32>(v, 0u, 0u), nwg))) {
    return;
  }
  qi_prepass(lid);
#if XS
  // Stage the GEMV input (norm weight or gated norm applied) once for all RG row groups, and
  // with FUSED_NORM each thread's share of sum(x^2).
  var ss_st = 0.0;
#if XSQ
  // Eight consecutive threads hold one block: its amax takes three shuffles, in uniform flow.
  let n4 = P.k / 4u;
  for (var i0 = 0u; i0 < n4; i0 += WG) {
    let i = i0 + lid;
    let ok = i < n4;
    let x = select(vec4<f32>(0.0), xin(min(i, n4 - 1u)), ok);
#if FUSED_NORM
    let r = select(vec4<f32>(0.0), X[min(i, n4 - 1u)], ok);
    ss_st += dot(r, r);
#endif
    let m2 = max(abs(x.xy), abs(x.zw));
    var am = max(m2.x, m2.y);
    am = max(am, subgroupShuffleXor(am, 1u));
    am = max(am, subgroupShuffleXor(am, 2u));
    am = max(am, subgroupShuffleXor(am, 4u));
    let d = am / 127.0;
    let id = select(0.0, 1.0 / d, d > 0.0);
    if (ok) {
      xsq[i >> 2u][i & 3u] = pack4xI8(vec4<i32>(round(x * id)));
      if ((i & 7u) == 0u) {
        xsd[i >> 3u] = d;
      }
    }
  }
#else
  for (var i = lid; i < P.k / 4u; i += WG) {
    xs[i] = xin(i);
#if FUSED_NORM
    let r = X[i];
    ss_st += dot(r, r);
#endif
  }
#endif
  workgroupBarrier();
#endif
  let row0 = qg_row0(vec3<u32>(v + g, 0u, 0u), nwg);
  let live = qg_live(row0);
  let nb = P.k / 32u;
  var seg : array<u32, NR>;
  var base : array<u32, NR>;
  for (var r = 0u; r < NR; r++) {
    let sw = qg_wrow(qg_row(row0, r));
    seg[r] = sw.x;
    base[r] = sw.y * nb * BB;
  }
  var acc : array<f32, NR>;
  var ss = 0.0;
#if XS
  ss = ss_st;
#endif
  if (HALF) {
    let ntask = select(0u, nb * 2u, live);
    for (var t0 = 0u; t0 < ntask; t0 += gs) {
      let t = t0 + gl;
      if (t < ntask) {
        let b = t >> 1u;
        let u = t & 1u;
#if XQ8 || XSQ
        let xw = qx_word4(b * 2u + u);
        let sc = qx_scale(b);
#if FUSED_NORM
        ss += select(0.0, sc.w, u == 0u);
#endif
        for (var r = 0u; r < NR; r++) {
          acc[r] += sc.x * q8_half_i(seg[r], base[r] + b * BB, u, xw);
        }
#else
        let xi = b * 8u + u * 4u;
        let x0 = xv(xi);
        let x1 = xv(xi + 1u);
        let x2 = xv(xi + 2u);
        let x3 = xv(xi + 3u);
#if FUSED_NORM
#if XS
#else
        let r0 = X[xi];
        let r1 = X[xi + 1u];
        let r2 = X[xi + 2u];
        let r3 = X[xi + 3u];
        ss += dot(r0, r0) + dot(r1, r1) + dot(r2, r2) + dot(r3, r3);
#endif
#endif
        for (var r = 0u; r < NR; r++) {
          acc[r] += q8_half(seg[r], base[r] + b * BB, u, x0, x1, x2, x3);
        }
#endif
      }
    }
  } else {
    let ntask = select(0u, nb * 4u, live);
    for (var t0 = 0u; t0 < ntask; t0 += gs) {
      let t = t0 + gl;
      if (t < ntask) {
        let b = t >> 2u;
        let u = t & 3u;
#if XQ8 || XSQ
        let xv = qx_word4(b * 2u + (u >> 1u));
        let h = (u & 1u) * 2u;
        let x0 = xv[h];
        let x1 = xv[h + 1u];
        let sc = qx_scale(b);
#if FUSED_NORM
        ss += select(0.0, sc.w, u == 0u);
#endif
        for (var r = 0u; r < NR; r++) {
          acc[r] += sc.x * q8_task_i(seg[r], base[r] + b * BB, u, x0, x1);
        }
#else
        let xi = b * 8u + u * 2u;
        let x0 = xv(xi);
        let x1 = xv(xi + 1u);
#if FUSED_NORM
#if XS
#else
        let r0 = X[xi];
        let r1 = X[xi + 1u];
        ss += dot(r0, r0) + dot(r1, r1);
#endif
#endif
        for (var r = 0u; r < NR; r++) {
          acc[r] += q8_task(seg[r], base[r] + b * BB, u, x0, x1);
        }
#endif
      }
    }
  }
#if SUBGROUPS
  q8_reduce(acc, ss, g, gl, gs, lid, sl, sgid, nsg, sgsz);
#else
  q8_reduce(acc, ss, g, gl, gs, lid, 0u, 0u, 0u, 0u);
#endif
  if (!live) {
    return;
  }
#if SWIGLU
  // The group's rows are gate rows i, i + 1 and up rows i, i + 1 (qg_row).
  if (gl < NR / 2u && row0 + gl < P.seg_end.x) {
    let gt = q8_tot[g * NR + gl];
    Y[P.out_off.x + row0 + gl] = gt / (1.0 + exp(-gt)) * q8_tot[g * NR + gl + NR / 2u];
  }
#else
  if (gl < NR) {
    qg_store(row0 + gl, q8_tot[g * NR + gl]);
  }
#endif
}
