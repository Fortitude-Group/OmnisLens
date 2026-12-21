// @kernel     quant_input
// @summary    Include-only GEMV input side for the quant kernels: x, the fused RMSNorm weight and the gated head-norm input.
// @computes   xin(i) = x[i] (plain) | x[i]*nw[i] (FUSED_NORM, scaled later) | x[i]*rs(head)*nw[i mod dv]*silu(z[i]) (GNORM_IN)
// @workgroup  n/a (include only; the including kernel sets its own size)
// @shared     1280 bytes with GNORM_IN (64 per-head scales, 256 partial sums), else 0
// @features   none
// @eli5       Before a weight kernel multiplies, it decides what the input vector is: the raw
// @eli5       numbers, the numbers with a normalising weight, or (for the linear-attention output)
// @eli5       each head's numbers normalised, weighted and switched by a gate, all on the fly.
// @note       Needs quant_gemv's Params (P) and WG. Bindings: 1 x vec4<f32>[K/4]; 7 nw vec4<f32>
// @note       (FUSED_NORM: K/4, GNORM_IN: dv/4); 8 z vec4<f32>[K/4] (GNORM_IN). GNORM_IN takes the
// @note       head size dv from P.aux and eps from P.eps; at most 64 heads. Call qi_prepass(lid)
// @note       once, in uniform control flow, before the first xin.
// @note       XQ8: binding 1 is instead quantize_x's int8 output (array<vec4<u32>>), read with
// @note       qx_word4 and qx_scale; quantize_x already applied the norm weight or gated norm, so
// @note       GNORM_IN is never set with it and FUSED_NORM only adds the rsqrt epilogue.

#if XQ8
@group(0) @binding(1) var<storage, read> XQ : array<vec4<u32>>;

// Int8 x values 16i .. 16i + 15, four to a word.
fn qx_word4(i : u32) -> vec4<u32> {
  return XQ[i];
}

// Int8 x values 4i .. 4i + 3 as one word.
fn qx_word(i : u32) -> u32 {
  return XQ[i >> 2u][i & 3u];
}

// Block b's d alone.
fn qx_d(b : u32) -> f32 {
  let i = P.k / 4u + b * 4u;
  return bitcast<f32>(XQ[i >> 2u][i & 3u]);
}

// Block b's (d, d * sum q[0..16], d * sum q[16..32], sum x^2) from quantize_x.
fn qx_scale(b : u32) -> vec4<f32> {
  return bitcast<vec4<f32>>(XQ[P.k / 16u + b]);
}
#else
@group(0) @binding(1) var<storage, read> X : array<vec4<f32>>;
#endif
#if XQ8
#else
#if FUSED_NORM
@group(0) @binding(7) var<storage, read> NW : array<vec4<f32>>;
#endif
#endif
#if GNORM_IN
@group(0) @binding(7) var<storage, read> NW : array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> Z : array<vec4<f32>>;
var<workgroup> qi_hs : array<f32, 64>;
var<workgroup> qi_part : array<f32, 256>;
#endif

// Per-head 1/rms of x into qi_hs (GNORM_IN); nothing otherwise. Every thread helps: head h gets
// tph = WG / nh threads (rounded down to a power of two), each summing a strided share of it.
fn qi_prepass(lid : u32) {
#if GNORM_IN
  let dv4 = P.aux / 4u;
  let nh = P.k / P.aux;
  var tph = 1u;
  while (tph * 2u * nh <= WG) {
    tph *= 2u;
  }
  let h = lid / tph;
  let j = lid - h * tph;
  var s = 0.0;
  if (h < nh) {
    for (var i = j; i < dv4; i += tph) {
      let v = X[h * dv4 + i];
      s += dot(v, v);
    }
  }
  qi_part[lid] = s;
  workgroupBarrier();
  if (lid < nh) {
    var t = 0.0;
    for (var i = 0u; i < tph; i++) {
      t += qi_part[lid * tph + i];
    }
    qi_hs[lid] = inverseSqrt(t / f32(P.aux) + P.eps);
  }
  workgroupBarrier();
#endif
}

#if XQ8
#else
fn xin(i : u32) -> vec4<f32> {
#if GNORM_IN
  let dv4 = P.aux / 4u;
  let z = Z[i];
  return X[i] * qi_hs[i / dv4] * NW[i % dv4] * (z / (vec4<f32>(1.0) + exp(-z)));
#else
#if FUSED_NORM
  return X[i] * NW[i];
#else
  return X[i];
#endif
#endif
}
#endif
