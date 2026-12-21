// @kernel     matmul_coop
// @summary    Prefill matrix multiply on cooperative matrices (tensor cores): matmul_quant's maths, f16 tiles in, f32 out.
// @computes   Y[m, n] (=|+=) sum_k X[m, k] * dequant(W[w_row + n, k]) (+ B[n]), X is M x K, Y is M x N, row-major
// @workgroup  256 x 1 x 1        // 8 subgroups of 32; a 64 x 64 output tile (128 x 128 with BIG)
// @shared     20480 bytes (f16 X and W tiles 2 x 64 x 40, f32 staging 8 x 16 x 20) / 30720 with BIG
// @features   shader-f16, subgroups (builtins only), wgpu_cooperative_matrix (16 x 16 x 16, f16 A/B, f32 C)
// @eli5       The same prompt multiply as matmul_quant, but the inner sums run on the GPU's
// @eli5       matrix units, which multiply whole 16 by 16 blocks in one instruction. The
// @eli5       weights are still unpacked into on-chip memory first, as plain 16-bit numbers.
// @note       Native only (wgpu's EXPERIMENTAL_COOPERATIVE_MATRIX, Vulkan): the plan picks it when
// @note       Caps::coopmat is set and falls back to matmul_quant everywhere else.
// @note       Needs exactly 8 subgroups per workgroup (subgroup size 32), laid out 4 (tokens) x 2
// @note       (weight rows). Each owns FM x FN 16 x 16 tiles: 1 x 2 of a 64 x 64 tile, or 2 x 4
// @note       of a 128 x 128 tile with BIG (half the staging per multiply-add, for wide matmuls).
// @note       Control flow around every cooperative op is uniform; the subgroup id only moves pointers.
// @note       The next k-tile's weights and activations are fetched into registers while the
// @note       matrix units work on the current one.
// @note       Staged X is rounded to f16 exactly as matmul_quant's F16 path does; the matrix
// @note       units accumulate in f32. Each finished 16 x 16 tile goes through the subgroup's own
// @note       staging square so ragged edges, BIAS and ACCUM are plain per-element writes.
// @note       Same defines, bindings and params as matmul_quant (TAIL included); dispatch
// @note       [ceil(N/T), ceil(M/T), 1] with T = 64, or 128 with BIG.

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
  // Accumulators start as a load of zeros rather than a zero-value constant, which would need
  // the driver to take OpConstantNull of a cooperative-matrix type.
  for (var e = lid; e < 8u * 16u * CS; e += 256u) {
    Cs[e] = 0.0;
  }
  workgroupBarrier();
  var c00 = coopLoadT<coop_mat16x16<f32, C>>(&Cs[cb], CS);
  var c01 = c00;
#if BIG
  var c02 = c00;
  var c03 = c00;
  var c10 = c00;
  var c11 = c00;
  var c12 = c00;
  var c13 = c00;
#endif
  // Registers holding the next k-tile: straight-line vec4s, no small loops (see W8).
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
    for (var kk = 0u; kk < TK; kk += 16u) {
      let a0 = coopLoadT<coop_mat16x16<f16, A>>(&Xs[tm * XS + kk], XS);
      let b0 = coopLoad<coop_mat16x16<f16, B>>(&Ws[tn * XS + kk], XS);
      let b1 = coopLoad<coop_mat16x16<f16, B>>(&Ws[(tn + 16u) * XS + kk], XS);
      c00 = coopMultiplyAdd(a0, b0, c00);
      c01 = coopMultiplyAdd(a0, b1, c01);
#if BIG
      let a1 = coopLoadT<coop_mat16x16<f16, A>>(&Xs[(tm + 16u) * XS + kk], XS);
      let b2 = coopLoad<coop_mat16x16<f16, B>>(&Ws[(tn + 32u) * XS + kk], XS);
      let b3 = coopLoad<coop_mat16x16<f16, B>>(&Ws[(tn + 48u) * XS + kk], XS);
      c02 = coopMultiplyAdd(a0, b2, c02);
      c03 = coopMultiplyAdd(a0, b3, c03);
      c10 = coopMultiplyAdd(a1, b0, c10);
      c11 = coopMultiplyAdd(a1, b1, c11);
      c12 = coopMultiplyAdd(a1, b2, c12);
      c13 = coopMultiplyAdd(a1, b3, c13);
#endif
    }
    workgroupBarrier();
  }
  let m = m0 + tm;
  let n = n0 + tn;
  // Each tile: stage, write out, and wait before the square is reused.
  coopStoreT(c00, &Cs[cb], CS);
  workgroupBarrier();
  write_tile(cb, lane, m, n);
  workgroupBarrier();
  coopStoreT(c01, &Cs[cb], CS);
  workgroupBarrier();
  write_tile(cb, lane, m, n + 16u);
#if BIG
  workgroupBarrier();
  coopStoreT(c02, &Cs[cb], CS);
  workgroupBarrier();
  write_tile(cb, lane, m, n + 32u);
  workgroupBarrier();
  coopStoreT(c03, &Cs[cb], CS);
  workgroupBarrier();
  write_tile(cb, lane, m, n + 48u);
  workgroupBarrier();
  coopStoreT(c10, &Cs[cb], CS);
  workgroupBarrier();
  write_tile(cb, lane, m + 16u, n);
  workgroupBarrier();
  coopStoreT(c11, &Cs[cb], CS);
  workgroupBarrier();
  write_tile(cb, lane, m + 16u, n + 16u);
  workgroupBarrier();
  coopStoreT(c12, &Cs[cb], CS);
  workgroupBarrier();
  write_tile(cb, lane, m + 16u, n + 32u);
  workgroupBarrier();
  coopStoreT(c13, &Cs[cb], CS);
  workgroupBarrier();
  write_tile(cb, lane, m + 16u, n + 48u);
#endif
}
