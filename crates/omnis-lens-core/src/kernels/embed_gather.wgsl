// @kernel     embed_gather
// @summary    Copies one token's embedding row (any weight type) into an f32 hidden vector.
// @computes   y[out_off + j*K + i] = dequant(E[tok[tok_index + j], i]) for i < K, j = workgroup_id.y
// @workgroup  256 x 1 x 1        // product = 256 <= invocation floor
// @shared     0 bytes
// @features   none
// @eli5       Every word the model knows has its own list of numbers. This looks up the list
// @eli5       for the word just chosen and unpacks it, which is where each step begins.
// @note       The token id is read from a GPU buffer (the sampler writes it), so decode never
// @note       waits for the CPU. Type by define: Q4K, Q5K, Q6K, Q80, WF32, WF16, WBF16.
// @note       Bindings: 0 P {k, tok_index, out_off, _pad}, 1 tok array<u32>, 2 y f32 (rw), 3 E raw bytes.
// @note       Dispatch [ceil(K/256), T, 1] gathers T tokens tok[tok_index..+T] (prefill uses T > 1).
// @note       The whole table must be one binding: a 248320 x 4096 Q6_K table is 834 MB.

#include "quant_dequant.wgsl"

struct Params {
  k : u32,
  tok_index : u32,
  out_off : u32,
  _pad : u32,
};

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read> TOK : array<u32>;
@group(0) @binding(2) var<storage, read_write> Y : array<f32>;
@group(0) @binding(3) var<storage, read> QW : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if (i >= P.k) {
    return;
  }
  let tok = TOK[P.tok_index + gid.y];
  Y[P.out_off + gid.y * P.k + i] = qd_dequant(tok * qd_row_bytes(P.k), i);
}
