// @kernel     matmul_coop8
// @summary    Prefill matrix multiply on 8 x 8 cooperative matrices (Apple simdgroup matrices): matmul_coop's maths.
// @computes   Y[m, n] (=|+=) sum_k X[m, k] * dequant(W[w_row + n, k]) (+ B[n]), X is M x K, Y is M x N, row-major
// @workgroup  256 x 1 x 1        // 8 subgroups of 32; a 64 x 64 output tile (128 x 128 with BIG)
// @shared     20480 bytes (f16 X and W tiles 2 x 64 x 40, f32 staging 8 x 16 x 20) / 30720 with BIG
// @features   shader-f16, subgroups (builtins only), wgpu_cooperative_matrix (8 x 8 x 8, f16 A/B, f32 C)
// @eli5       The same prompt multiply as matmul_coop, for GPUs whose matrix units work on 8 by 8
// @eli5       blocks instead of 16 by 16 (Apple's M-series chips). Each subgroup keeps a grid of
// @eli5       small blocks where matmul_coop keeps a few big ones.
// @note       Native only (wgpu's EXPERIMENTAL_COOPERATIVE_MATRIX; on Metal, simdgroup_matrix, MSL
// @note       2.3 and Apple7 or later): the plan picks it when Caps::coopmat8 is set.
// @note       Needs exactly 8 subgroups per workgroup (subgroup size 32), laid out 4 (tokens) x 2
// @note       (weight rows). Each owns a 16 x 32 block (2 x 4 tiles of 8 x 8), or 32 x 64 (4 x 8)
// @note       with BIG. Control flow around every cooperative op is uniform.
// @note       Staging, f16 rounding, prefetch and write-out are as in matmul_coop (matmul_coop_io.wgsl).
// @note       Dispatch [ceil(N/T), ceil(M/T), 1] with T = 64, or 128 with BIG.

enable f16;
enable wgpu_cooperative_matrix;

#if BIG
const T : u32 = 128u;
// Values each thread stages per k-tile per matrix (128 rows x 32 k / 256 threads).
const PER : u32 = 16u;
var<workgroup> Xs : array<f16, 5120>; // T * XS
var<workgroup> Ws : array<f16, 5120>;
#else
const T : u32 = 64u;
const PER : u32 = 8u;
var<workgroup> Xs : array<f16, 2560>;
var<workgroup> Ws : array<f16, 2560>;
#endif

#include "matmul_coop_io.wgsl"

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wid : vec3<u32>,
  @builtin(local_invocation_index) lid : u32,
  @builtin(subgroup_id) sg : u32,
  @builtin(subgroup_invocation_id) lane : u32,
) {
  let n0 = wid.x * T;
  let m0 = wid.y * T;
  let rbytes = row_bytes(P.k);
  // Staging: thread lid loads row lid / (32 / PER) of each tile, PER k values from sk.
  let sr = lid / (TK / PER);
  let sk = (lid % (TK / PER)) * PER;
  let xrow = m0 + sr;
  let wrow = n0 + sr;
  let wrb = (P.w_row + wrow) * rbytes;
  // This subgroup's block: token rows tm .., weight rows tn .. (tile-local).
  let tm = (sg / 2u) * (T / 4u);
  let tn = (sg % 2u) * (T / 2u);
  let cb = sg * 16u * CS;
  // Accumulators start as a load of zeros (see matmul_coop).
  for (var e = lid; e < 8u * 16u * CS; e += 256u) {
    Cs[e] = 0.0;
  }
  workgroupBarrier();
  var c00 = coopLoadT<coop_mat8x8<f32, C>>(&Cs[cb], CS);
  var c01 = c00; var c02 = c00; var c03 = c00;
  var c10 = c00; var c11 = c00; var c12 = c00; var c13 = c00;
#if BIG
  var c04 = c00; var c05 = c00; var c06 = c00; var c07 = c00;
  var c14 = c00; var c15 = c00; var c16 = c00; var c17 = c00;
  var c20 = c00; var c21 = c00; var c22 = c00; var c23 = c00; var c24 = c00; var c25 = c00; var c26 = c00; var c27 = c00;
  var c30 = c00; var c31 = c00; var c32 = c00; var c33 = c00; var c34 = c00; var c35 = c00; var c36 = c00; var c37 = c00;
#endif
  let so = sr * XS + sk;
  var w0 = wfetch8v(wrow, wrb, sk);
  var x0 = ldx8(xrow, sk);
#if BIG
  var w1 = wfetch8v(wrow, wrb, sk + 8u);
  var x1 = ldx8(xrow, sk + 8u);
#endif
  for (var k0 = 0u; k0 < P.k; k0 += TK) {
    st8(so, x0, w0);
#if BIG
    st8(so + 8u, x1, w1);
#endif
    workgroupBarrier();
    // Fetch the next k-tile while the matrix units run (past K it reads zeros).
    let kn = k0 + TK + sk;
    w0 = wfetch8v(wrow, wrb, kn);
    x0 = ldx8(xrow, kn);
#if BIG
    w1 = wfetch8v(wrow, wrb, kn + 8u);
    x1 = ldx8(xrow, kn + 8u);
#endif
    for (var kk = 0u; kk < TK; kk += 8u) {
      let a0 = coopLoadT<coop_mat8x8<f16, A>>(&Xs[(tm + 0u) * XS + kk], XS);
      let a1 = coopLoadT<coop_mat8x8<f16, A>>(&Xs[(tm + 8u) * XS + kk], XS);
      let b0 = coopLoad<coop_mat8x8<f16, B>>(&Ws[(tn + 0u) * XS + kk], XS);
      let b1 = coopLoad<coop_mat8x8<f16, B>>(&Ws[(tn + 8u) * XS + kk], XS);
      let b2 = coopLoad<coop_mat8x8<f16, B>>(&Ws[(tn + 16u) * XS + kk], XS);
      let b3 = coopLoad<coop_mat8x8<f16, B>>(&Ws[(tn + 24u) * XS + kk], XS);
      c00 = coopMultiplyAdd(a0, b0, c00);
      c01 = coopMultiplyAdd(a0, b1, c01);
      c02 = coopMultiplyAdd(a0, b2, c02);
      c03 = coopMultiplyAdd(a0, b3, c03);
      c10 = coopMultiplyAdd(a1, b0, c10);
      c11 = coopMultiplyAdd(a1, b1, c11);
      c12 = coopMultiplyAdd(a1, b2, c12);
      c13 = coopMultiplyAdd(a1, b3, c13);
#if BIG
      let a2 = coopLoadT<coop_mat8x8<f16, A>>(&Xs[(tm + 16u) * XS + kk], XS);
      let a3 = coopLoadT<coop_mat8x8<f16, A>>(&Xs[(tm + 24u) * XS + kk], XS);
      let b4 = coopLoad<coop_mat8x8<f16, B>>(&Ws[(tn + 32u) * XS + kk], XS);
      let b5 = coopLoad<coop_mat8x8<f16, B>>(&Ws[(tn + 40u) * XS + kk], XS);
      let b6 = coopLoad<coop_mat8x8<f16, B>>(&Ws[(tn + 48u) * XS + kk], XS);
      let b7 = coopLoad<coop_mat8x8<f16, B>>(&Ws[(tn + 56u) * XS + kk], XS);
      c04 = coopMultiplyAdd(a0, b4, c04);
      c05 = coopMultiplyAdd(a0, b5, c05);
      c06 = coopMultiplyAdd(a0, b6, c06);
      c07 = coopMultiplyAdd(a0, b7, c07);
      c14 = coopMultiplyAdd(a1, b4, c14);
      c15 = coopMultiplyAdd(a1, b5, c15);
      c16 = coopMultiplyAdd(a1, b6, c16);
      c17 = coopMultiplyAdd(a1, b7, c17);
      c20 = coopMultiplyAdd(a2, b0, c20);
      c21 = coopMultiplyAdd(a2, b1, c21);
      c22 = coopMultiplyAdd(a2, b2, c22);
      c23 = coopMultiplyAdd(a2, b3, c23);
      c24 = coopMultiplyAdd(a2, b4, c24);
      c25 = coopMultiplyAdd(a2, b5, c25);
      c26 = coopMultiplyAdd(a2, b6, c26);
      c27 = coopMultiplyAdd(a2, b7, c27);
      c30 = coopMultiplyAdd(a3, b0, c30);
      c31 = coopMultiplyAdd(a3, b1, c31);
      c32 = coopMultiplyAdd(a3, b2, c32);
      c33 = coopMultiplyAdd(a3, b3, c33);
      c34 = coopMultiplyAdd(a3, b4, c34);
      c35 = coopMultiplyAdd(a3, b5, c35);
      c36 = coopMultiplyAdd(a3, b6, c36);
      c37 = coopMultiplyAdd(a3, b7, c37);
#endif
    }
    workgroupBarrier();
  }
  let m = m0 + tm;
  let n = n0 + tn;
  // Each 16 x 16 square (four 8 x 8 tiles): stage, write out, and wait before it is reused.
  coopStoreT(c00, &Cs[cb], CS);
  coopStoreT(c01, &Cs[cb + 8u], CS);
  coopStoreT(c10, &Cs[cb + 8u * CS], CS);
  coopStoreT(c11, &Cs[cb + 8u * CS + 8u], CS);
  workgroupBarrier();
  write_tile(cb, lane, m + 0u, n + 0u);
  workgroupBarrier();
  coopStoreT(c02, &Cs[cb], CS);
  coopStoreT(c03, &Cs[cb + 8u], CS);
  coopStoreT(c12, &Cs[cb + 8u * CS], CS);
  coopStoreT(c13, &Cs[cb + 8u * CS + 8u], CS);
  workgroupBarrier();
  write_tile(cb, lane, m + 0u, n + 16u);
#if BIG
  workgroupBarrier();
  coopStoreT(c04, &Cs[cb], CS);
  coopStoreT(c05, &Cs[cb + 8u], CS);
  coopStoreT(c14, &Cs[cb + 8u * CS], CS);
  coopStoreT(c15, &Cs[cb + 8u * CS + 8u], CS);
  workgroupBarrier();
  write_tile(cb, lane, m + 0u, n + 32u);
  workgroupBarrier();
  coopStoreT(c06, &Cs[cb], CS);
  coopStoreT(c07, &Cs[cb + 8u], CS);
  coopStoreT(c16, &Cs[cb + 8u * CS], CS);
  coopStoreT(c17, &Cs[cb + 8u * CS + 8u], CS);
  workgroupBarrier();
  write_tile(cb, lane, m + 0u, n + 48u);
  workgroupBarrier();
  coopStoreT(c20, &Cs[cb], CS);
  coopStoreT(c21, &Cs[cb + 8u], CS);
  coopStoreT(c30, &Cs[cb + 8u * CS], CS);
  coopStoreT(c31, &Cs[cb + 8u * CS + 8u], CS);
  workgroupBarrier();
  write_tile(cb, lane, m + 16u, n + 0u);
  workgroupBarrier();
  coopStoreT(c22, &Cs[cb], CS);
  coopStoreT(c23, &Cs[cb + 8u], CS);
  coopStoreT(c32, &Cs[cb + 8u * CS], CS);
  coopStoreT(c33, &Cs[cb + 8u * CS + 8u], CS);
  workgroupBarrier();
  write_tile(cb, lane, m + 16u, n + 16u);
  workgroupBarrier();
  coopStoreT(c24, &Cs[cb], CS);
  coopStoreT(c25, &Cs[cb + 8u], CS);
  coopStoreT(c34, &Cs[cb + 8u * CS], CS);
  coopStoreT(c35, &Cs[cb + 8u * CS + 8u], CS);
  workgroupBarrier();
  write_tile(cb, lane, m + 16u, n + 32u);
  workgroupBarrier();
  coopStoreT(c26, &Cs[cb], CS);
  coopStoreT(c27, &Cs[cb + 8u], CS);
  coopStoreT(c36, &Cs[cb + 8u * CS], CS);
  coopStoreT(c37, &Cs[cb + 8u * CS + 8u], CS);
  workgroupBarrier();
  write_tile(cb, lane, m + 16u, n + 48u);
#endif
}
