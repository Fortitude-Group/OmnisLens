// @kernel     matmul_quant
// @summary    Prefill matrix multiply (M > 1 tokens) against quantised or float weight rows.
// @computes   Y[m, n] (=|+=) sum_k X[m, k] * dequant(W[w_row + n, k]) (+ B[n]), X is M x K, Y is M x N, row-major
// @workgroup  256 x 1 x 1        // 16 x 16 threads, each a 4 x 4 register block of a 64 x 64 tile
// @shared     16384 bytes (f32 tiles, 2 x 32 x 64) / 8192 bytes (F16 tiles)
// @features   none (shader-f16 only for the F16 variant)
// @eli5       Reading a whole prompt at once means multiplying many words by the weights
// @eli5       together. The work is cut into 64 by 64 tiles; each tile's weights are unpacked
// @eli5       once into fast on-chip memory and reused by all 64 words.
// @note       Weight type by define: Q4K, Q5K, Q6K, Q80, WF32, WF16, WBF16. With F16 the staged
// @note       X and W tiles are f16 (accumulation stays f32), halving shared memory.
// @note       Dequant-on-load: each thread unpacks 8 consecutive weights of one row per k-tile,
// @note       reading the block header (scale, min) once for all 8 and the quants as whole
// @note       words, instead of re-deriving the header per weight.
// @note       Tiles are k-major vec4s, so each thread reads its 4 tokens and 4 rows as two 16-byte loads.
// @note       Staging stores single lanes of those vec4s from different threads. Without
// @note       VEC4_LANE_STORES (Metal and the browser, where such stores clobber each other) the
// @note       tiles are scalar arrays in the same order instead, read as four scalars.
// @note       ACCUM makes Y += result (fused residual). BIAS adds B[n] (binding 4, f32) to every
// @note       row, so Qwen2's q/k/v biases need no extra pass.
// @note       TAIL (see matmul_dequant): rows from n_split on come from Q8_0 tensors at bindings
// @note       5 and 6; n_split must be a multiple of 64 so no tile mixes the two.
// @note       Bindings: 0 P {m, n, k, w_row[, n_split, tb_rows, tb_row0, ta_row0]}, 1 X f32,
// @note       2 Y f32 (rw), 3 W raw bytes (array<u32>), 4 B f32 (BIAS only), 5 QB and 6 QA
// @note       (TAIL only). Dispatch [ceil(N/64), ceil(M/64), 1].

#if F16
enable f16;
#endif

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
@group(0) @binding(4) var<storage, read> B : array<f32>;
#endif
#if TAIL
@group(0) @binding(5) var<storage, read> QB : array<u32>;
@group(0) @binding(6) var<storage, read> QA : array<u32>;
#endif

const TM : u32 = 64u;
const TN : u32 = 64u;
const TK : u32 = 32u;
const Q4 : u32 = 16u;    // vec4s per tile row (64 / 4)
const TILE4 : u32 = 512u; // TK * Q4

// k-major tiles of vec4s: Xs[kk * 16 + i] holds tokens 4i .. 4i+3 at k-offset kk, so a thread
// reads its four tokens (or four weight rows) with one 16-byte load.
#if VEC4_LANE_STORES
#if F16
var<workgroup> Xs : array<vec4<f16>, TILE4>;
var<workgroup> Ws : array<vec4<f16>, TILE4>;
#else
var<workgroup> Xs : array<vec4<f32>, TILE4>;
var<workgroup> Ws : array<vec4<f32>, TILE4>;
#endif
#else
#if F16
var<workgroup> Xs : array<f16, 2048>;
var<workgroup> Ws : array<f16, 2048>;
#else
var<workgroup> Xs : array<f32, 2048>;
var<workgroup> Ws : array<f32, 2048>;
#endif
#endif

#include "matmul_dequant.wgsl"

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_index) lid : u32) {
  let n0 = wid.x * TN;
  let m0 = wid.y * TM;
  // Output block: tokens m0 + 4ty .. +3, weight rows n0 + 4tx .. +3.
  let tx = lid % 16u;
  let ty = lid / 16u;
  let rbytes = row_bytes(P.k);
  // Staging: thread lid loads row lid / 4 of each tile, k columns (lid % 4) * 8 .. + 8.
  let sr = lid / 4u;
  let sk = (lid % 4u) * 8u;
  let s4 = sr / 4u;
  let sc = sr % 4u;
  let xrow = m0 + sr;
  let wrow = n0 + sr;
  let wrb = (P.w_row + wrow) * rbytes;
  var acc : array<vec4<f32>, 4>;
  for (var k0 = 0u; k0 < P.k; k0 += TK) {
    let kg = k0 + sk;
    let wv = wfetch8(wrow, wrb, kg);
    for (var i = 0u; i < 8u; i++) {
      var xv = 0.0;
      if (xrow < P.m && kg + i < P.k) {
        xv = X[xrow * P.k + kg + i];
      }
      let at = (sk + i) * Q4 + s4;
#if VEC4_LANE_STORES
#if F16
      Xs[at][sc] = f16(xv);
      Ws[at][sc] = f16(wv[i]);
#else
      Xs[at][sc] = xv;
      Ws[at][sc] = wv[i];
#endif
#else
#if F16
      Xs[at * 4u + sc] = f16(xv);
      Ws[at * 4u + sc] = f16(wv[i]);
#else
      Xs[at * 4u + sc] = xv;
      Ws[at * 4u + sc] = wv[i];
#endif
#endif
    }
    workgroupBarrier();
    // Sum each k-tile on its own, then add it in: two-level summation keeps the f32 error of a
    // 12288-long dot product within 1e-4 (one running sum drifts past it).
    var part : array<vec4<f32>, 4>;
    for (var kk = 0u; kk < TK; kk++) {
#if VEC4_LANE_STORES
      let a = vec4<f32>(Xs[kk * Q4 + ty]);
      let b = vec4<f32>(Ws[kk * Q4 + tx]);
#else
      let ai = (kk * Q4 + ty) * 4u;
      let bi = (kk * Q4 + tx) * 4u;
      let a = vec4<f32>(f32(Xs[ai]), f32(Xs[ai + 1u]), f32(Xs[ai + 2u]), f32(Xs[ai + 3u]));
      let b = vec4<f32>(f32(Ws[bi]), f32(Ws[bi + 1u]), f32(Ws[bi + 2u]), f32(Ws[bi + 3u]));
#endif
      part[0] += a.x * b;
      part[1] += a.y * b;
      part[2] += a.z * b;
      part[3] += a.w * b;
    }
    for (var i = 0u; i < 4u; i++) {
      acc[i] += part[i];
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i++) {
    let m = m0 + 4u * ty + i;
    if (m < P.m) {
      for (var j = 0u; j < 4u; j++) {
        let n = n0 + 4u * tx + j;
        if (n < P.n) {
          var v = acc[i][j];
#if BIAS
          v += B[n];
#endif
#if ACCUM
          v += Y[m * P.n + n];
#endif
          Y[m * P.n + n] = v;
        }
      }
    }
  }
}
