// @kernel     rmsnorm
// @summary    RMSNorm over rows, with fused residual-add and gated (·silu(z)) variants.
// @computes   out[r,i] = x[r,i] / sqrt(mean_i(x[r,:]^2) + eps) * w[i]  (· silu(z[r,i]) if GATED)
// @workgroup  256 x 1 x 1        // product = 256 <= invocation floor; one workgroup per row
// @shared     1024 bytes         // 256 f32 partial sums (fallback) or 64 (subgroups)
// @features   none               // SUBGROUPS define switches to a subgroupAdd reduction
// @eli5       Rescales each row of numbers so its average size is 1, then multiplies by a
// @eli5       learned per-channel weight. It keeps every layer's input on a steady scale.
// @note       Defines: RESIDUAL (res += delta, then norm res; writes both), GATED (multiply by
// @note       silu(z), the Gated DeltaNet output norm). Per-head q/k norm is the plain variant
// @note       with rows = heads and a row stride. Weights are used as stored: GGUF already
// @note       folds the +1 of Qwen3.5's zero-centred norms. n and strides must be multiples of 4.

struct Params {
  n          : u32, // row length (elements)
  rows       : u32,
  in_stride  : u32, // elements between rows of x / delta / res
  out_stride : u32, // elements between rows of out
  z_stride   : u32, // elements between rows of z (GATED)
  eps        : f32,
  _p0        : u32,
  _p1        : u32,
};

@group(0) @binding(0) var<uniform> P : Params;
#if RESIDUAL
@group(0) @binding(1) var<storage, read>       delta : array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>       w     : array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> res   : array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out   : array<vec4<f32>>;
#else
@group(0) @binding(1) var<storage, read>       x     : array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>       w     : array<vec4<f32>>;
#if GATED
@group(0) @binding(3) var<storage, read>       z     : array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out   : array<vec4<f32>>;
#else
@group(0) @binding(3) var<storage, read_write> out   : array<vec4<f32>>;
#endif
#endif

const WG : u32 = 256u;

#if SUBGROUPS
var<workgroup> red : array<f32, 64>;
fn block_sum(v : f32, lid : u32, sgi : u32, sid : u32, nsg : u32) -> f32 {
  let s = subgroupAdd(v);
  if (sgi == 0u) { red[sid] = s; }
  workgroupBarrier();
  var t = 0.0;
  for (var i = 0u; i < nsg; i = i + 1u) { t = t + red[i]; }
  return t;
}
#else
var<workgroup> red : array<f32, 256>;
fn block_sum(v : f32, lid : u32, sgi : u32, sid : u32, nsg : u32) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s = s >> 1u) {
    if (lid < s) { red[lid] = red[lid] + red[lid + s]; }
    workgroupBarrier();
  }
  return red[0];
}
#endif

fn silu4(v : vec4<f32>) -> vec4<f32> {
  return v / (vec4<f32>(1.0) + exp(-v));
}

@compute @workgroup_size(256)
#if SUBGROUPS
fn main(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_index) lid : u32,
        @builtin(subgroup_invocation_id) sgi : u32, @builtin(subgroup_id) sid : u32,
        @builtin(num_subgroups) nsg : u32) {
#else
fn main(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_index) lid : u32) {
  let sgi = 0u;
  let sid = 0u;
  let nsg = 0u;
#endif
  let r = wid.x + wid.y * 65535u;
  if (r >= P.rows) { return; } // workgroup-uniform
  let n4 = P.n / 4u;
  let ib = r * P.in_stride / 4u;
  let ob = r * P.out_stride / 4u;

  var ss = 0.0;
  for (var i = lid; i < n4; i = i + WG) {
#if RESIDUAL
    let v = res[ib + i] + delta[ib + i];
    res[ib + i] = v;
#else
    let v = x[ib + i];
#endif
    ss = ss + dot(v, v);
  }
  let inv = inverseSqrt(block_sum(ss, lid, sgi, sid, nsg) / f32(P.n) + P.eps);

  for (var i = lid; i < n4; i = i + WG) {
#if RESIDUAL
    let v = res[ib + i];
#else
    let v = x[ib + i];
#endif
    var o = v * inv * w[i];
#if GATED
    o = o * silu4(z[r * P.z_stride / 4u + i]);
#endif
    out[ob + i] = o;
  }
}
