// @kernel     gemv_q5k
// @summary    Decode matrix-vector product straight over raw GGUF Q5_K blocks (M = 1).
// @computes   y[n] = s * sum_k dequant(W[n,k]) * x[k] * nw[k], s = rsqrt(mean(x^2)+eps) with FUSED_NORM else 1, nw = 1 without
// @workgroup  64 x 1 x 1         // override WG (64, 128 or 256); NR = 4 rows per workgroup
// @shared     1280 bytes (subgroups) / 5120 bytes (fallback), from quant_gemv
// @features   subgroups (fast path when SUBGROUPS is defined), none otherwise
// @eli5       The same job as the 4-bit version, for weights stored at 5.5 bits each: the
// @eli5       fifth bit of every weight lives in a separate strip of bytes and is added back
// @eli5       as the weights are unpacked.
// @note       Block = 176 B = 11 vec4<u32>: [d,dmin | scales], 2 vec4 of qh, 8 vec4 of qs. A task
// @note       is one qs vec4 (32 weights); its fifth bits are qh vec4 (v & 1), bit 2g (low nibbles)
// @note       and 2g+1 (high nibbles). Same bindings, Params and dispatch as gemv_q4k.

#include "quant_common.wgsl"
#include "quant_gemv.wgsl"
#include "quant_input.wgsl"

@group(0) @binding(3) var<storage, read> W0 : array<vec4<u32>>;
#if MULTI
@group(0) @binding(4) var<storage, read> W1 : array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> W2 : array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> W3 : array<vec4<u32>>;
#endif

const BLK : u32 = 11u; // vec4 words per block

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

// Nibbles plus the fifth bit (bit `bit` of each qh byte) as four floats.
fn q5(nib : u32, qh : u32, bit : u32) -> vec4<f32> {
  return qc_bytes4(nib | (((qh >> bit) & 0x01010101u) << 4u));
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
#endif
) {
  let row0 = qg_row0(wid, nwg);
  if (!qg_live(row0)) {
    return;
  }
  qi_prepass(lid);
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
      let b = t >> 3u;
      let v = t & 7u;
      let g = v >> 1u;
      let xi = b * 64u + g * 16u + (v & 1u) * 4u;
      let l0 = xin(xi);
      let l1 = xin(xi + 1u);
      let l2 = xin(xi + 2u);
      let l3 = xin(xi + 3u);
      let h0 = xin(xi + 8u);
      let h1 = xin(xi + 9u);
      let h2 = xin(xi + 10u);
      let h3 = xin(xi + 11u);
#if FUSED_NORM
      let r0 = X[xi]; let r1 = X[xi + 1u]; let r2 = X[xi + 2u]; let r3 = X[xi + 3u];
      let r4 = X[xi + 8u]; let r5 = X[xi + 9u]; let r6 = X[xi + 10u]; let r7 = X[xi + 11u];
      ss += dot(r0, r0) + dot(r1, r1) + dot(r2, r2) + dot(r3, r3);
      ss += dot(r4, r4) + dot(r5, r5) + dot(r6, r6) + dot(r7, r7);
#endif
      let one = vec4<f32>(1.0);
      let sum_lo = dot((l0 + l1) + (l2 + l3), one);
      let sum_hi = dot((h0 + h1) + (h2 + h3), one);
      let blo = 2u * g;
      let bhi = 2u * g + 1u;
      for (var r = 0u; r < NR; r++) {
        let bi = base[r] + b * BLK;
        let hd = wl(seg[r], bi);
        let qh = wl(seg[r], bi + 1u + (v & 1u));
        let q = wl(seg[r], bi + 3u + v);
        let dm = unpack2x16float(hd.x);
        let sm = qc_scale_min_pair(hd, g);
        let smlo = sm.xy;
        let smhi = sm.zw;
        let m = 0x0F0F0F0Fu;
        let dlo = dot(q5(q.x & m, qh.x, blo), l0) + dot(q5(q.y & m, qh.y, blo), l1)
          + dot(q5(q.z & m, qh.z, blo), l2) + dot(q5(q.w & m, qh.w, blo), l3);
        let dhi = dot(q5((q.x >> 4u) & m, qh.x, bhi), h0) + dot(q5((q.y >> 4u) & m, qh.y, bhi), h1)
          + dot(q5((q.z >> 4u) & m, qh.z, bhi), h2) + dot(q5((q.w >> 4u) & m, qh.w, bhi), h3);
        acc[r] += dm.x * (smlo.x * dlo + smhi.x * dhi) - dm.y * (smlo.y * sum_lo + smhi.y * sum_hi);
      }
    }
  }
#if SUBGROUPS
  qg_finish(acc, ss, row0, lid, sl, sgid, nsg);
#else
  qg_finish(acc, ss, row0, lid, 0u, 0u, 0u);
#endif
}
