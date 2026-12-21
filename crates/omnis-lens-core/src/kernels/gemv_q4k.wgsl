// @kernel     gemv_q4k
// @summary    Decode matrix-vector product straight over raw GGUF Q4_K blocks (M = 1).
// @computes   y[n] = s * sum_k dequant(W[n,k]) * x[k] * nw[k], s = rsqrt(mean(x^2)+eps) with FUSED_NORM else 1, nw = 1 without
// @workgroup  64 x 1 x 1         // override WG (64, 128 or 256); NR = 4 rows per workgroup
// @shared     1280 bytes (subgroups) / 5120 bytes (fallback), from quant_gemv
// @features   subgroups (fast path when SUBGROUPS is defined), none otherwise
// @eli5       Generating one word means multiplying a long list of numbers by every row of a
// @eli5       huge table of weights. The weights stay packed at 4.5 bits each and are unpacked
// @eli5       on the fly, so the GPU reads a quarter of the memory it would for full floats.
// @note       Block = 144 B = 9 vec4<u32>: [d,dmin | 12 scale bytes] then 8 vec4 of nibbles. One
// @note       task = one qs vec4 (32 weights under one scale pair per nibble half), so 8 adjacent
// @note       threads sweep a block's 128 nibble bytes in one coalesced read (llama.cpp's Vulkan
// @note       mul_mat_vec_q4_k, MIT, splits blocks along similar lines; no code taken). Each thread
// @note       does all NR rows, so one x load serves 4 rows: sum (d*sc*q - dmin*m) x =
// @note       d*sc*sum(q x) - dmin*m*sum(x). Nibbles become floats by the 2^23 mantissa trick.
// @note       Bindings: 0 P (quant_gemv Params), 1 x vec4<f32>[K/4], 2 y f32 (rw), 3 w0, 4-6 w1-w3
// @note       (MULTI only), 7 norm weight vec4<f32>[K/4] (FUSED_NORM only). ACCUM makes y += result.
// @note       Dispatch: G = ceil(rows/4) workgroups as [min(G,65535), ceil(G/65535), 1].
// @note       TAIL_Q80: segments 2 and 3 hold Q8_0 rows (Qwen3.5 4B's beta/alpha beside its Q4_K
// @note       qkv/z). Workgroups past seg_end.y take the Q8_0 path, so mixed types share a dispatch;
// @note       seg_end.y must be a multiple of 4. Input modes and epilogues: quant_input, quant_gemv.
// @note       XQ8: x is quantize_x's int8 blocks and the inner products are dot4I8Packed (llama.cpp's
// @note       CUDA MMVQ idea): a quarter of the x bytes, and integer dots instead of nibble floats.

#include "quant_common.wgsl"
#include "quant_gemv.wgsl"
#include "quant_input.wgsl"

@group(0) @binding(3) var<storage, read> W0 : array<vec4<u32>>;
#if MULTI
@group(0) @binding(4) var<storage, read> W1 : array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> W2 : array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> W3 : array<vec4<u32>>;
#endif

const BLK : u32 = 9u; // vec4 words per block

fn wl(seg : u32, i : u32) -> vec4<u32> {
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

// A block's header word bi and quant word bi + 1 + v under one segment switch, so both loads
// share a branch (a switch per load kept each in its own).
fn wl2(seg : u32, bi : u32, v : u32) -> array<vec4<u32>, 2> {
#if MULTI
  switch seg {
    case 1u: { return array<vec4<u32>, 2>(W1[bi], W1[bi + 1u + v]); }
    case 2u: { return array<vec4<u32>, 2>(W2[bi], W2[bi + 1u + v]); }
    case 3u: { return array<vec4<u32>, 2>(W3[bi], W3[bi + 1u + v]); }
    default: { return array<vec4<u32>, 2>(W0[bi], W0[bi + 1u + v]); }
  }
#else
  return array<vec4<u32>, 2>(W0[bi], W0[bi + 1u + v]);
#endif
}

#if XQ8
// Task t's int8 x (XQ8): the 16 values under its low nibbles, the 16 under its high nibbles,
// and the two blocks' quantize_x scales, with the half (lo or hi 16 of each block) it covers.
struct Xs {
  lo : vec4<u32>,
  hi : vec4<u32>,
  slo : vec4<f32>,
  shi : vec4<f32>,
  half : u32,
};

fn xload(t : u32) -> Xs {
  let v = t & 7u;
  let blo = (t >> 3u) * 8u + (v >> 1u) * 2u;
  var o : Xs;
  o.half = v & 1u;
  o.lo = qx_word4(blo * 2u + o.half);
  o.hi = qx_word4(blo * 2u + 2u + o.half);
  o.slo = qx_scale(blo);
  o.shi = qx_scale(blo + 1u);
  return o;
}

#if FUSED_NORM
// The raw sum of squares of both blocks, counted once (by the half-0 task).
fn sumsq(xs : Xs) -> f32 {
  return select(xs.slo.w + xs.shi.w, 0.0, xs.half == 1u);
}
#endif

fn task(seg : u32, base : u32, t : u32, xs : Xs) -> f32 {
  let v = t & 7u;
  let g = v >> 1u;
  let bi = base + (t >> 3u) * BLK;
  let hq = wl2(seg, bi, v);
  let hd = hq[0];
  let q = hq[1];
  let dm = unpack2x16float(hd.x);
  let sm = qc_scale_min_pair(hd, g);
  let m4 = 0x0F0F0F0Fu;
  let il = dot4I8Packed(q.x & m4, xs.lo.x) + dot4I8Packed(q.y & m4, xs.lo.y)
    + dot4I8Packed(q.z & m4, xs.lo.z) + dot4I8Packed(q.w & m4, xs.lo.w);
  let ih = dot4I8Packed((q.x >> 4u) & m4, xs.hi.x) + dot4I8Packed((q.y >> 4u) & m4, xs.hi.y)
    + dot4I8Packed((q.z >> 4u) & m4, xs.hi.z) + dot4I8Packed((q.w >> 4u) & m4, xs.hi.w);
  let sl = select(xs.slo.y, xs.slo.z, xs.half == 1u);
  let sh = select(xs.shi.y, xs.shi.z, xs.half == 1u);
  return dm.x * (sm.x * xs.slo.x * f32(il) + sm.z * xs.shi.x * f32(ih)) - dm.y * (sm.y * sl + sm.w * sh);
}
#else
struct Xs {
  lo : array<vec4<f32>, 4>,
  hi : array<vec4<f32>, 4>,
  sum_lo : f32,
  sum_hi : f32,
};

fn xidx(t : u32) -> u32 {
  let v = t & 7u;
  return (t >> 3u) * 64u + (v >> 1u) * 16u + (v & 1u) * 4u;
}

// The 32 x values task t multiplies: 16 under the low nibbles, 16 under the high nibbles.
fn xload(t : u32) -> Xs {
  let xi = xidx(t);
  var o : Xs;
  for (var i = 0u; i < 4u; i++) {
    o.lo[i] = xin(xi + i);
    o.hi[i] = xin(xi + 8u + i);
  }
  let one = vec4<f32>(1.0);
  o.sum_lo = dot((o.lo[0] + o.lo[1]) + (o.lo[2] + o.lo[3]), one);
  o.sum_hi = dot((o.hi[0] + o.hi[1]) + (o.hi[2] + o.hi[3]), one);
  return o;
}

#if FUSED_NORM
fn sumsq(t : u32) -> f32 {
  let xi = xidx(t);
  var s = 0.0;
  for (var i = 0u; i < 4u; i++) {
    s += dot(X[xi + i], X[xi + i]) + dot(X[xi + 8u + i], X[xi + 8u + i]);
  }
  return s;
}
#endif

// Task t's contribution to the row whose first block is vec4 `base` of binding `seg`.
fn task(seg : u32, base : u32, t : u32, xs : Xs) -> f32 {
  let v = t & 7u;
  let g = v >> 1u;
  let bi = base + (t >> 3u) * BLK;
  let hq = wl2(seg, bi, v);
  let hd = hq[0];
  let q = hq[1];
  let dm = unpack2x16float(hd.x);
  let sm = qc_scale_min_pair(hd, g);
  let smlo = sm.xy;
  let smhi = sm.zw;
  let dlo = dot(qc_nib_lo(q.x), xs.lo[0]) + dot(qc_nib_lo(q.y), xs.lo[1]) + dot(qc_nib_lo(q.z), xs.lo[2])
    + dot(qc_nib_lo(q.w), xs.lo[3]);
  let dhi = dot(qc_nib_hi(q.x), xs.hi[0]) + dot(qc_nib_hi(q.y), xs.hi[1]) + dot(qc_nib_hi(q.z), xs.hi[2])
    + dot(qc_nib_hi(q.w), xs.hi[3]);
  return dm.x * (smlo.x * dlo + smhi.x * dhi) - dm.y * (smlo.y * xs.sum_lo + smhi.y * xs.sum_hi);
}

#endif

#if TAIL_Q80
// Word i of a Q8_0 binding declared as vec4 words.
fn wq(seg : u32, i : u32) -> u32 {
  return wl(seg, i >> 2u)[i & 3u];
}

// Words wb .. wb + 8 of a Q8_0 binding under one segment switch (w[9] left 0).
fn wq9(seg : u32, wb : u32) -> array<u32, 10> {
  var w : array<u32, 10>;
  switch seg {
    case 1u: { for (var i = 0u; i < 9u; i++) { w[i] = W1[(wb + i) >> 2u][(wb + i) & 3u]; } }
    case 2u: { for (var i = 0u; i < 9u; i++) { w[i] = W2[(wb + i) >> 2u][(wb + i) & 3u]; } }
    case 3u: { for (var i = 0u; i < 9u; i++) { w[i] = W3[(wb + i) >> 2u][(wb + i) & 3u]; } }
    default: { for (var i = 0u; i < 9u; i++) { w[i] = W0[(wb + i) >> 2u][(wb + i) & 3u]; } }
  }
  return w;
}

// gemv_q8_0's loop over this workgroup's rows (all in segments 2-3); returns (acc, ss).
fn tail_q80(row0 : u32, lid : u32) -> array<f32, NR + 1u> {
  let nb = P.k / 32u;
  var seg : array<u32, NR>;
  var base : array<u32, NR>;
  for (var r = 0u; r < NR; r++) {
    let sw = qg_wrow(row0 + r);
    seg[r] = sw.x;
    base[r] = sw.y * nb * 34u;
  }
  var acc : array<f32, NR + 1u>;
#if XQ8
  // One whole 34-byte block a task: 80 tasks at K = 2560 fit one pass, where the f32 path's
  // quarter blocks took four dependent passes and held up the whole dispatch.
  for (var t0 = 0u; t0 < nb; t0 += WG) {
    let b = t0 + lid;
    if (b < nb) {
      let x0 = qx_word4(b * 2u);
      let x1 = qx_word4(b * 2u + 1u);
      let xsc = qx_scale(b);
#if FUSED_NORM
      acc[NR] += xsc.w;
#endif
      for (var r = 0u; r < NR; r++) {
        let s = seg[r];
        let bo = base[r] + b * 34u;
        let wb = bo >> 2u;
        let sh = (bo & 3u) * 8u;
        // Bytes up to bo + 33: word 9 only when the block starts at byte 3 of a word, so the
        // last block of a binding is never read past.
        var w = wq9(s, wb);
        if (sh == 24u) {
          w[9] = wq(s, wb + 9u);
        }
        // Byte 0-1 d, bytes 2-33 the int8 weights: word j of them starts at byte 2 + 4j.
        let d = qc_f16(qc_funnel(w[0], w[1], sh));
        let s2 = sh + 16u;
        let o = s2 / 32u;
        let sh2 = s2 % 32u;
        var dq = 0;
        for (var j = 0u; j < 8u; j++) {
          let q = qc_funnel(w[o + j], w[o + j + 1u], sh2);
          let xv = select(x0, x1, j >= 4u);
          dq += dot4I8Packed(q, xv[j & 3u]);
        }
        acc[r] += d * xsc.x * f32(dq);
      }
    }
  }
#else
  let ntask = nb * 4u;
  for (var t0 = 0u; t0 < ntask; t0 += WG) {
    let t = t0 + lid;
    if (t < ntask) {
      let b = t >> 2u;
      let xi = b * 8u + (t & 3u) * 2u;
      let x0 = xin(xi);
      let x1 = xin(xi + 1u);
#if FUSED_NORM
      acc[NR] += dot(X[xi], X[xi]) + dot(X[xi + 1u], X[xi + 1u]);
#endif
      for (var r = 0u; r < NR; r++) {
        let s = seg[r];
        let bo = base[r] + b * 34u;
        let d = qc_f16(qc_funnel(wq(s, bo >> 2u), wq(s, (bo >> 2u) + 1u), (bo & 3u) * 8u));
        let off = bo + 2u + (t & 3u) * 8u;
        let wb = off >> 2u;
        let sh = (off & 3u) * 8u;
        let a = wq(s, wb);
        let bb = wq(s, wb + 1u);
        let c = wq(s, wb + 2u);
        acc[r] += d * (dot(qc_ibytes4(qc_funnel(a, bb, sh)), x0) + dot(qc_ibytes4(qc_funnel(bb, c, sh)), x1));
      }
    }
  }
#endif
  return acc;
}
#endif

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wid : vec3<u32>,
  @builtin(num_workgroups) nwg : vec3<u32>,
  @builtin(local_invocation_index) lid : u32,
#if SUBGROUPS
  @builtin(subgroup_invocation_id) sl : u32,
  @builtin(subgroup_id) sgid : u32,
  @builtin(num_subgroups) nsg : u32,
#endif
) {
#if TAIL_Q80
  // The Q8_0 tail's few workgroups take the lowest ids, so their slow serial loop overlaps the
  // Q4_K bulk instead of running alone at the end of the dispatch.
  let w = wid.x + wid.y * nwg.x;
  let ntail = (P.rows - P.seg_end.y + NR - 1u) / NR;
  let row0 = select((w - ntail) * NR, P.seg_end.y + w * NR, w < ntail);
#else
  let row0 = qg_row0(wid, nwg);
#endif
  if (!qg_live(row0)) {
    return;
  }
#if YPRE
  qg_prefetch(row0, lid);
#endif
  qi_prepass(lid);
#if TAIL_Q80
  if (row0 >= P.seg_end.y) {
    let a = tail_q80(row0, lid);
    var acc8 : array<f32, NR>;
    for (var r = 0u; r < NR; r++) {
      acc8[r] = a[r];
    }
#if SUBGROUPS
    qg_finish(acc8, a[NR], row0, lid, sl, sgid, nsg);
#else
    qg_finish(acc8, a[NR], row0, lid, 0u, 0u, 0u);
#endif
    return;
  }
#endif
  let nb = P.k / 256u;
  var seg : array<u32, NR>;
  var base : array<u32, NR>;
  for (var r = 0u; r < NR; r++) {
    let sw = qg_wrow(qg_row(row0, r));
    seg[r] = sw.x;
    base[r] = sw.y * nb * BLK;
  }
  var acc : array<f32, NR>;
  var ss = 0.0;
  let ntask = nb * 8u;
  for (var t0 = 0u; t0 < ntask; t0 += WG) {
    let t = t0 + lid;
    if (t < ntask) {
      let xs = xload(t);
#if FUSED_NORM
#if XQ8
      ss += sumsq(xs);
#else
      ss += sumsq(t);
#endif
#endif
      for (var r = 0u; r < NR; r++) {
        acc[r] += task(seg[r], base[r], t, xs);
      }
    }
  }
#if SUBGROUPS
  qg_finish(acc, ss, row0, lid, sl, sgid, nsg);
#else
  qg_finish(acc, ss, row0, lid, 0u, 0u, 0u);
#endif
}
