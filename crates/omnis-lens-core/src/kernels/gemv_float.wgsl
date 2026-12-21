// @kernel     gemv_float
// @summary    Decode matrix-vector product over unquantised F32, F16 or BF16 weight rows (M = 1).
// @computes   y[n] = s * sum_k W[n,k] * x[k] * nw[k], s = rsqrt(mean(x^2)+eps) with FUSED_NORM else 1, nw = 1 without
// @workgroup  64 x 1 x 1         // override WG (64, 128 or 256); NR = 4 rows per workgroup
// @shared     1280 bytes (subgroups) / 5120 bytes (fallback), from quant_gemv
// @features   subgroups (fast path when SUBGROUPS is defined), none otherwise
// @eli5       A few small tables in the model aren't packed at all. This multiplies by those
// @eli5       directly, reading plain 32-bit or 16-bit numbers.
// @note       Weight type by define: WF32 (array<f32>), WBF16 (u32 pairs, bf16 = high half of an
// @note       f32), otherwise F16 (u32 pairs via unpack2x16float, so shader-f16 isn't needed).
// @note       Task = 4 elements, any K for F32; F16/BF16 need even K so rows start on a word.
// @note       x and the norm weight are plain array<f32>. Bindings, Params, dispatch as gemv_q4k.

#include "quant_gemv.wgsl"

@group(0) @binding(1) var<storage, read> X : array<f32>;
#if WF32
@group(0) @binding(3) var<storage, read> W0 : array<f32>;
#if MULTI
@group(0) @binding(4) var<storage, read> W1 : array<f32>;
@group(0) @binding(5) var<storage, read> W2 : array<f32>;
@group(0) @binding(6) var<storage, read> W3 : array<f32>;
#endif
#else
@group(0) @binding(3) var<storage, read> W0 : array<u32>;
#if MULTI
@group(0) @binding(4) var<storage, read> W1 : array<u32>;
@group(0) @binding(5) var<storage, read> W2 : array<u32>;
@group(0) @binding(6) var<storage, read> W3 : array<u32>;
#endif
#endif
#if FUSED_NORM
@group(0) @binding(7) var<storage, read> NW : array<f32>;
#endif

#if WF32
fn wl(seg : u32, i : u32) -> f32 {
#else
fn wl(seg : u32, i : u32) -> u32 {
#endif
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

// Elements 4t..4t+3 of the row whose first element (F32) or word (F16/BF16) is `rb`; 0 past K.
fn wv(seg : u32, rb : u32, t : u32) -> vec4<f32> {
  var o = vec4<f32>(0.0);
#if WF32
  for (var i = 0u; i < 4u; i++) {
    if (4u * t + i < P.k) {
      o[i] = wl(seg, rb + 4u * t + i);
    }
  }
#else
  for (var i = 0u; i < 2u; i++) {
    if (4u * t + 2u * i < P.k) {
      let w = wl(seg, rb + 2u * t + i);
#if WBF16
      let p = vec2<f32>(bitcast<f32>(w << 16u), bitcast<f32>(w & 0xFFFF0000u));
#else
      let p = unpack2x16float(w);
#endif
      o[2u * i] = p.x;
      o[2u * i + 1u] = p.y;
    }
  }
#endif
  return o;
}

// Raw x[4t..4t+3], 0 past K.
fn xraw(t : u32) -> vec4<f32> {
  var o = vec4<f32>(0.0);
  for (var i = 0u; i < 4u; i++) {
    if (4u * t + i < P.k) {
      o[i] = X[4u * t + i];
    }
  }
  return o;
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
#if WF32
  let stride = P.k;
#else
  let stride = P.k / 2u;
#endif
  var seg : array<u32, NR>;
  var base : array<u32, NR>;
  for (var r = 0u; r < NR; r++) {
    let sw = qg_wrow(qg_row(row0, r));
    seg[r] = sw.x;
    base[r] = sw.y * stride;
  }
  var acc : array<f32, NR>;
  var ss = 0.0;
  let ntask = (P.k + 3u) / 4u;
  for (var t0 = 0u; t0 < ntask; t0 += WG) {
    let t = t0 + lid;
    if (t < ntask) {
      let xr = xraw(t);
#if FUSED_NORM
      ss += dot(xr, xr);
      var nw = vec4<f32>(0.0);
      for (var i = 0u; i < 4u; i++) {
        if (4u * t + i < P.k) {
          nw[i] = NW[4u * t + i];
        }
      }
      let x = xr * nw;
#else
      let x = xr;
#endif
      for (var r = 0u; r < NR; r++) {
        acc[r] += dot(wv(seg[r], base[r], t), x);
      }
    }
  }
#if SUBGROUPS
  qg_finish(acc, ss, row0, lid, sl, sgid, nsg);
#else
  qg_finish(acc, ss, row0, lid, 0u, 0u, 0u);
#endif
}
