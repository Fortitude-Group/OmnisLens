// @kernel     matmul_coop_io
// @summary    Include-only parts shared by matmul_coop (16 x 16 tiles) and matmul_coop8 (8 x 8 tiles).
// @computes   n/a (params, bindings, staging and write-out for the including kernel)
// @workgroup  n/a (include only; both includers run 256 threads, 8 subgroups of 32)
// @shared     10240 bytes (the f32 write-out staging, 8 x 16 x 20); the includer declares Xs and Ws
// @features   shader-f16
// @eli5       Both matrix-unit multiplies read the same inputs and write the same outputs, and only
// @eli5       differ in the block size the hardware multiplies, so that common part lives here.
// @note       The includer declares T, PER, Xs and Ws (f16, T x XS each) before this include.
// @note       Same defines, bindings and params as matmul_quant (TAIL included).

struct Params {
  m : u32,
  n : u32,
  k : u32,
  w_row : u32,
#if TAIL
  n_split : u32,
  tb_rows : u32,
  tb_row0 : u32,
  ta_row0 : u32,
#endif
};

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read> X : array<f32>;
@group(0) @binding(2) var<storage, read_write> Y : array<f32>;
@group(0) @binding(3) var<storage, read> QW : array<u32>;
#if BIAS
@group(0) @binding(4) var<storage, read> BV : array<f32>; // not B: that names the cooperative role
#endif
#if TAIL
@group(0) @binding(5) var<storage, read> QB : array<u32>;
@group(0) @binding(6) var<storage, read> QA : array<u32>;
#endif

const TK : u32 = 32u;
// Row strides of the staged tiles, padded off a power of two (and kept a multiple of 16 bytes,
// which cooperative loads need) so the 16 rows a load touches spread over the banks.
const XS : u32 = 40u;
const CS : u32 = 20u;
// One 16 x 16 f32 square per subgroup for writing tiles out.
var<workgroup> Cs : array<f32, 2560>; // 8 * 16 * CS

#include "matmul_dequant.wgsl"

// Activations k .. k + 7 of token row `row` (zero past M or K).
fn ldx8(row : u32, k : u32) -> W8 {
  let base = row * P.k + k;
  let last = arrayLength(&X) - 1u;
  let ok = row < P.m;
  let ka = vec4<u32>(k) + vec4<u32>(0u, 1u, 2u, 3u);
  let kb = ka + vec4<u32>(4u);
  let a = vec4<f32>(X[min(base, last)], X[min(base + 1u, last)], X[min(base + 2u, last)], X[min(base + 3u, last)]);
  let b = vec4<f32>(X[min(base + 4u, last)], X[min(base + 5u, last)], X[min(base + 6u, last)], X[min(base + 7u, last)]);
  return W8(
    select(vec4<f32>(0.0), a, vec4<bool>(ok) & (ka < vec4<u32>(P.k))),
    select(vec4<f32>(0.0), b, vec4<bool>(ok) & (kb < vec4<u32>(P.k)))
  );
}

// Stores eight activations and eight weights as f16 at element `o` of the staging tiles.
fn st8(o : u32, x : W8, w : W8) {
  let xh0 = vec4<f16>(x[0]);
  let xh1 = vec4<f16>(x[1]);
  let wh0 = vec4<f16>(w[0]);
  let wh1 = vec4<f16>(w[1]);
  Xs[o] = xh0.x;
  Xs[o + 1u] = xh0.y;
  Xs[o + 2u] = xh0.z;
  Xs[o + 3u] = xh0.w;
  Xs[o + 4u] = xh1.x;
  Xs[o + 5u] = xh1.y;
  Xs[o + 6u] = xh1.z;
  Xs[o + 7u] = xh1.w;
  Ws[o] = wh0.x;
  Ws[o + 1u] = wh0.y;
  Ws[o + 2u] = wh0.z;
  Ws[o + 3u] = wh0.w;
  Ws[o + 4u] = wh1.x;
  Ws[o + 5u] = wh1.y;
  Ws[o + 6u] = wh1.z;
  Ws[o + 7u] = wh1.w;
}

// Writes the subgroup's staged tile (rows m, columns n onward) to Y.
fn write_tile(cb : u32, lane : u32, m : u32, n : u32) {
  for (var q = 0u; q < 8u; q++) {
    let e = lane + 32u * q;
    let r = e / 16u;
    let c = e % 16u;
    let mm = m + r;
    let nn = n + c;
    if (mm < P.m && nn < P.n) {
      var v = Cs[cb + r * CS + c];
#if BIAS
      v += BV[nn];
#endif
#if ACCUM
      v += Y[mm * P.n + nn];
#endif
      Y[mm * P.n + nn] = v;
    }
  }
}
