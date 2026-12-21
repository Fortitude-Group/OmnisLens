// @kernel     gemv_q6k
// @summary    Decode matrix-vector product straight over raw GGUF Q6_K blocks (M = 1).
// @computes   y[n] = s * sum_k dequant(W[n,k]) * x[k] * nw[k], s = rsqrt(mean(x^2)+eps) with FUSED_NORM else 1, nw = 1 without
// @workgroup  64 x 1 x 1         // override WG (64, 128 or 256); NR = 4 rows per workgroup
// @shared     1280 bytes (subgroups) / 5120 bytes (fallback), from quant_gemv
// @features   subgroups (fast path when SUBGROUPS is defined), none otherwise
// @eli5       The same job for 6.5-bit weights, which the model uses for its most sensitive
// @eli5       tables such as the final word-picking layer.
// @note       Block = 210 B: ql[128], qh[64], int8 scales[16], f16 d. 210 isn't a multiple of 4,
// @note       so a block can start mid-word: words are read as two aligned u32s and funnel-shifted
// @note       (qc_funnel). Task = 4 consecutive l in one 128-weight half: 3 words (ql, ql+32, qh)
// @note       give 16 weights at l, l+32, l+64, l+96. 16 tasks per block. Bindings: w0-w3 are
// @note       array<u32>; everything else as gemv_q4k, XQ8 (int8 x, dot4I8Packed) included.
// @note       Q6P: the weights were repacked at load into 420-byte block pairs (plan/repack.rs:
// @note       ql0 ql1 qh0 qh1 sc0 sc1 d0 d1). Rows have an even block count, so every field is
// @note       word-aligned and each word is one load, no funnel shift. Same bytes, same sums.

#include "quant_common.wgsl"
#include "quant_gemv.wgsl"
#include "quant_input.wgsl"

@group(0) @binding(3) var<storage, read> W0 : array<u32>;
#if MULTI
@group(0) @binding(4) var<storage, read> W1 : array<u32>;
@group(0) @binding(5) var<storage, read> W2 : array<u32>;
@group(0) @binding(6) var<storage, read> W3 : array<u32>;
#endif

const BB : u32 = 210u; // bytes per block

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

// The (possibly unaligned) word at block word `wb` + `i`, shifted by `sh` bits.
fn ld(seg : u32, wb : u32, i : u32, sh : u32) -> u32 {
  return qc_funnel(wl(seg, wb + i), wl(seg, wb + i + 1u), sh);
}

#if Q6P
// Word offsets of block b's fields from its row's first byte `rb` (Q6P: a multiple of 4).
// x = ql, y = qh, z = scales, w = the word holding d (in its low half for even b, high for odd).
fn q6p_words(rb : u32, b : u32) -> vec4<u32> {
  let pw = (rb >> 2u) + (b >> 1u) * 105u;
  let j = b & 1u;
  return vec4<u32>(pw + 32u * j, pw + 64u + 16u * j, pw + 96u + 4u * j, pw + 104u);
}

fn q6p_d(seg : u32, o : vec4<u32>, b : u32) -> f32 {
  return qc_f16(wl(seg, o.w) >> ((b & 1u) * 16u));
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
  let row0 = qg_row0(wid, nwg);
  if (!qg_live(row0)) {
    return;
  }
#if YPRE
  qg_prefetch(row0, lid);
#endif
  qi_prepass(lid);
  let nb = P.k / 256u;
  // Row group grp (of RS) does rows grp * NRS .. + NRS with its tg threads.
  let tg = WG / RS;
  let grp = lid / tg;
  let tl = lid - grp * tg;
  var seg : array<u32, NRS>;
  var base : array<u32, NRS>;
  for (var r = 0u; r < NRS; r++) {
    let sw = qg_wrow(qg_row(row0, grp * NRS + r));
    seg[r] = sw.x;
    base[r] = sw.y * nb * BB;
  }
  var acc_g : array<f32, NRS>;
  var ss = 0.0;
  let m4 = 0x0F0F0F0Fu;
  let m2 = 0x03030303u;
#if Q6W8
  // XQ8 only: a task is 8 consecutive l (2 words per stream), 8 tasks a block. Three aligned
  // words give both unaligned ones, so a row costs 14 loads per 24 weight bytes, not 12 per 12.
  let ntask = nb * 8u;
  let k6 = 0x60606060u;
  let k8 = 0x80808080u;
  for (var t0 = 0u; t0 < ntask; t0 += tg) {
    let t = t0 + tl;
    if (t < ntask) {
      let b = t >> 3u;
      let h = (t >> 2u) & 1u;
      let lg = t & 3u;
      let is = lg >> 1u;
      let xw = b * 64u + h * 32u + 2u * lg;
      var xv : array<vec2<u32>, 4>;
      for (var j = 0u; j < 4u; j++) {
        xv[j] = vec2<u32>(qx_word(xw + 8u * j), qx_word(xw + 8u * j + 1u));
      }
      let xb = b * 8u + h * 4u;
      let dx = vec4<f32>(qx_d(xb), qx_d(xb + 1u), qx_d(xb + 2u), qx_d(xb + 3u));
#if FUSED_NORM
      if (grp == 0u && lg == 0u) {
        ss += qx_scale(xb).w + qx_scale(xb + 1u).w + qx_scale(xb + 2u).w + qx_scale(xb + 3u).w;
      }
#endif
      for (var r = 0u; r < NRS; r++) {
        let s = seg[r];
#if Q6P
        let o = q6p_words(base[r], b);
        let ia = o.x + h * 16u + 2u * lg;
        let ic = ia + 8u;
        let iq = o.y + h * 8u + 2u * lg;
        let av = vec2<u32>(wl(s, ia), wl(s, ia + 1u));
        let cv = vec2<u32>(wl(s, ic), wl(s, ic + 1u));
        let hv = vec2<u32>(wl(s, iq), wl(s, iq + 1u));
        let s0 = wl(s, o.z + h * 2u);
        let s1 = wl(s, o.z + h * 2u + 1u);
        let d = q6p_d(s, o, b);
#else
        let bo = base[r] + b * BB;
        let wb = bo >> 2u;
        let sh = (bo & 3u) * 8u;
        let ia = wb + h * 16u + 2u * lg;
        let ic = ia + 8u;
        let iq = wb + 32u + h * 8u + 2u * lg;
        let a0 = wl(s, ia); let a1 = wl(s, ia + 1u); let a2 = wl(s, ia + 2u);
        let c0 = wl(s, ic); let c1 = wl(s, ic + 1u); let c2 = wl(s, ic + 2u);
        let h0 = wl(s, iq); let h1 = wl(s, iq + 1u); let h2 = wl(s, iq + 2u);
        let av = vec2<u32>(qc_funnel(a0, a1, sh), qc_funnel(a1, a2, sh));
        let cv = vec2<u32>(qc_funnel(c0, c1, sh), qc_funnel(c1, c2, sh));
        let hv = vec2<u32>(qc_funnel(h0, h1, sh), qc_funnel(h1, h2, sh));
        let s0 = ld(s, wb, 48u + h * 2u, sh);
        let s1 = ld(s, wb, 49u + h * 2u, sh);
        let d = qc_f16(ld(s, wb, 52u, sh));
#endif
        var i1 = 0;
        var i2 = 0;
        var i3 = 0;
        var i4 = 0;
        for (var e = 0u; e < 2u; e++) {
          let a = av[e];
          let c = cv[e];
          let qh = hv[e];
          i1 += dot4I8Packed((((a & m4) | ((qh & m2) << 4u)) + k6) ^ k8, xv[0][e]);
          i2 += dot4I8Packed((((c & m4) | (((qh >> 2u) & m2) << 4u)) + k6) ^ k8, xv[1][e]);
          i3 += dot4I8Packed(((((a >> 4u) & m4) | (((qh >> 4u) & m2) << 4u)) + k6) ^ k8, xv[2][e]);
          i4 += dot4I8Packed(((((c >> 4u) & m4) | (((qh >> 6u) & m2) << 4u)) + k6) ^ k8, xv[3][e]);
        }
        acc_g[r] += d * (qc_sbyte_i8(s0, is) * dx.x * f32(i1) + qc_sbyte_i8(s0, is + 2u) * dx.y * f32(i2)
          + qc_sbyte_i8(s1, is) * dx.z * f32(i3) + qc_sbyte_i8(s1, is + 2u) * dx.w * f32(i4));
      }
    }
  }
#else
  let ntask = nb * 16u;
  for (var t0 = 0u; t0 < ntask; t0 += tg) {
    let t = t0 + tl;
    if (t < ntask) {
      let b = t >> 4u;
      let h = (t >> 3u) & 1u;
      let lg = t & 7u;
      let is = lg >> 2u;
#if XQ8
      let xw = b * 64u + h * 32u + lg;
      let x0 = qx_word(xw);
      let x1 = qx_word(xw + 8u);
      let x2 = qx_word(xw + 16u);
      let x3 = qx_word(xw + 24u);
      let xb = b * 8u + h * 4u;
      let dx = vec4<f32>(qx_d(xb), qx_d(xb + 1u), qx_d(xb + 2u), qx_d(xb + 3u));
#if FUSED_NORM
      if (grp == 0u && lg == 0u) {
        ss += qx_scale(xb).w + qx_scale(xb + 1u).w + qx_scale(xb + 2u).w + qx_scale(xb + 3u).w;
      }
#endif
#else
      let xi = b * 64u + h * 32u + lg;
      let x0 = xin(xi);
      let x1 = xin(xi + 8u);
      let x2 = xin(xi + 16u);
      let x3 = xin(xi + 24u);
#if FUSED_NORM
      if (grp == 0u) {
        let r0 = X[xi]; let r1 = X[xi + 8u]; let r2 = X[xi + 16u]; let r3 = X[xi + 24u];
        ss += dot(r0, r0) + dot(r1, r1) + dot(r2, r2) + dot(r3, r3);
      }
#endif
#endif
      for (var r = 0u; r < NRS; r++) {
        let s = seg[r];
#if Q6P
        let o = q6p_words(base[r], b);
        let a = wl(s, o.x + h * 16u + lg);
        let c = wl(s, o.x + h * 16u + 8u + lg);
        let qh = wl(s, o.y + h * 8u + lg);
        let s0 = wl(s, o.z + h * 2u);
        let s1 = wl(s, o.z + h * 2u + 1u);
        let d = q6p_d(s, o, b);
#else
        let bo = base[r] + b * BB;
        let wb = bo >> 2u;
        let sh = (bo & 3u) * 8u;
        let a = ld(s, wb, h * 16u + lg, sh);
        let c = ld(s, wb, h * 16u + 8u + lg, sh);
        let qh = ld(s, wb, 32u + h * 8u + lg, sh);
        let s0 = ld(s, wb, 48u + h * 2u, sh);
        let s1 = ld(s, wb, 49u + h * 2u, sh);
        let d = qc_f16(ld(s, wb, 52u, sh));
#endif
#if XQ8
        // 6-bit q to signed q - 32 bytewise: q + 96 stays below 256, and flipping bit 7 of
        // that is q - 32 in two's complement for every q in 0..63.
        let k6 = 0x60606060u;
        let k8 = 0x80808080u;
        let q1 = (((a & m4) | ((qh & m2) << 4u)) + k6) ^ k8;
        let q2 = (((c & m4) | (((qh >> 2u) & m2) << 4u)) + k6) ^ k8;
        let q3 = ((((a >> 4u) & m4) | (((qh >> 4u) & m2) << 4u)) + k6) ^ k8;
        let q4 = ((((c >> 4u) & m4) | (((qh >> 6u) & m2) << 4u)) + k6) ^ k8;
        acc_g[r] += d * (qc_sbyte_i8(s0, is) * dx.x * f32(dot4I8Packed(q1, x0))
          + qc_sbyte_i8(s0, is + 2u) * dx.y * f32(dot4I8Packed(q2, x1))
          + qc_sbyte_i8(s1, is) * dx.z * f32(dot4I8Packed(q3, x2))
          + qc_sbyte_i8(s1, is + 2u) * dx.w * f32(dot4I8Packed(q4, x3)));
#else
        let q1 = qc_bytes4((a & m4) | ((qh & m2) << 4u)) - 32.0;
        let q2 = qc_bytes4((c & m4) | (((qh >> 2u) & m2) << 4u)) - 32.0;
        let q3 = qc_bytes4(((a >> 4u) & m4) | (((qh >> 4u) & m2) << 4u)) - 32.0;
        let q4 = qc_bytes4(((c >> 4u) & m4) | (((qh >> 6u) & m2) << 4u)) - 32.0;
        acc_g[r] += d * (qc_sbyte_i8(s0, is) * dot(q1, x0) + qc_sbyte_i8(s0, is + 2u) * dot(q2, x1)
          + qc_sbyte_i8(s1, is) * dot(q3, x2) + qc_sbyte_i8(s1, is + 2u) * dot(q4, x3));
#endif
      }
    }
  }
#endif
  let acc = qg_place(acc_g, grp);
#if SUBGROUPS
  qg_finish(acc, ss, row0, lid, sl, sgid, nsg);
#else
  qg_finish(acc, ss, row0, lid, 0u, 0u, 0u);
#endif
}
