// @kernel     matmul_q4
// @summary    Tiled matmul C = A · dequant(W)^T (+bias), int4 weights dequantised in-loop.
// @computes   C[m,n] = sum_k A[m,k] * ((nibble(W,n,k) - 8) * scale[n, k/32])  (+ bias[n])
// @workgroup  16 x 16 x 1        // 256 threads = invocation floor
// @shared     4096 bytes         // As[16*32] + Bs[16*32] f32; <= 16384 floor
// @features   none
// @eli5       Multiply the running activations by the model's weights — the core of every
// @eli5       layer. Weights are stored 4-bits-small and unpacked just in time, so we move
// @eli5       a quarter of the memory. THIS is the inner loop that's back.
// @note       BK=32 == one quant group, so every weight in a k-block shares one scale.
//             Dequant happens while filling the shared tile — weights are never
//             materialised as f32 in global memory (bandwidth is the decode bottleneck).

struct Params { M : u32, N : u32, K : u32, hasBias : u32 };

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read>       A       : array<f32>;
@group(0) @binding(2) var<storage, read>       packedW : array<u32>; // 8 nibbles / word
@group(0) @binding(3) var<storage, read>       scales  : array<f32>; // one per (channel, group)
@group(0) @binding(4) var<storage, read>       bias    : array<f32>;
@group(0) @binding(5) var<storage, read_write> C       : array<f32>;

const BM : u32 = 16u;
const BN : u32 = 16u;
const BK : u32 = 32u; // one quant group

var<workgroup> As : array<f32, 512>; // BM * BK
var<workgroup> Bs : array<f32, 512>; // BN * BK (dequantised)

// Dequantise weight W[n, k]: unpack the nibble and apply its group scale.
fn dequant(n : u32, k : u32, K : u32) -> f32 {
  let word = packedW[n * (K / 8u) + k / 8u];
  let shift = (k % 8u) * 4u;
  let nib = (word >> shift) & 0xFu;
  let scale = scales[n * (K / 32u) + k / 32u];
  return (f32(nib) - 8.0) * scale;
}

@compute @workgroup_size(16, 16)
fn main(
  @builtin(workgroup_id) wg : vec3<u32>,
  @builtin(local_invocation_id) lid : vec3<u32>,
) {
  let m = wg.y * BM + lid.y;
  let n = wg.x * BN + lid.x;
  let tIdx = lid.y * BN + lid.x; // 0..255

  var acc = 0.0;
  let numKBlocks = P.K / BK;

  for (var kb = 0u; kb < numKBlocks; kb = kb + 1u) {
    // Cooperatively load the A and dequantised-W tiles (512 elems each, 256 threads).
    for (var l = 0u; l < 2u; l = l + 1u) {
      let flat = tIdx + l * 256u; // 0..511
      let r = flat / BK;
      let c = flat % BK;
      let gM = wg.y * BM + r;
      let gK = kb * BK + c;
      As[flat] = select(0.0, A[gM * P.K + gK], gM < P.M);

      let gN = wg.x * BN + r;
      Bs[flat] = select(0.0, dequant(gN, gK, P.K), gN < P.N);
    }
    workgroupBarrier();

    for (var c = 0u; c < BK; c = c + 1u) {
      acc = acc + As[lid.y * BK + c] * Bs[lid.x * BK + c];
    }
    workgroupBarrier();
  }

  if (m < P.M && n < P.N) {
    if (P.hasBias != 0u) { acc = acc + bias[n]; }
    C[m * P.N + n] = acc;
  }
}
