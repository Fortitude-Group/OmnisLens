// @kernel     matmul_gemv
// @summary    Decode-path matrix-vector product (M=1) with int4 weights, one output per thread.
// @computes   C[n] = sum_k A[k] * ((nibble(W,n,k) - 8) * scale[n, k/32])  (+ bias[n])
// @workgroup  256 x 1 x 1        // product = 256 <= invocation floor
// @shared     0 bytes
// @features   none
// @eli5       During generation we produce one token at a time, so the "matrix times matrix"
// @eli5       collapses to "matrix times vector". It's limited by how fast we can read the
// @eli5       weights, which is exactly why they're stored 4-bits-small.
// @note       M=1 is memory-bandwidth bound, a different kernel from the tiled GEMM: no A
// @note       tiling, each thread owns one output channel and streams that channel's weights.

struct Params { N : u32, K : u32, hasBias : u32, _p : u32 };

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read>       A       : array<f32>; // length K
@group(0) @binding(2) var<storage, read>       packedW : array<u32>;
@group(0) @binding(3) var<storage, read>       scales  : array<f32>;
@group(0) @binding(4) var<storage, read>       bias    : array<f32>;
@group(0) @binding(5) var<storage, read_write> C       : array<f32>; // length N

fn dequant(n : u32, k : u32, K : u32) -> f32 {
  let word = packedW[n * (K / 8u) + k / 8u];
  let nib = (word >> ((k % 8u) * 4u)) & 0xFu;
  let scale = scales[n * (K / 32u) + k / 32u];
  return (f32(nib) - 8.0) * scale;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let n = gid.x;
  if (n >= P.N) { return; }
  let K = P.K;
  var acc = 0.0;
  for (var k = 0u; k < K; k = k + 1u) {
    acc = acc + A[k] * dequant(n, k, K);
  }
  if (P.hasBias != 0u) { acc = acc + bias[n]; }
  C[n] = acc;
}
