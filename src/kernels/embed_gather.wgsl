// @kernel     embed_gather
// @summary    Embedding lookup: dequantise one int4 weight row per input token.
// @computes   out[t, d] = (nibble(embed, tokenId[t], d) - 8) * scale[tokenId[t], d/32]
// @workgroup  64 x 1 x 1         // product = 64 <= invocation floor
// @shared     0 bytes
// @features   none
// @eli5       Turn each token id into its learned vector by looking up a row of the
// @eli5       embedding table — the model's dictionary. Same table is reused for the
// @eli5       final logits (weights are tied), so we only store it once.
// @note       The embedding is int4-quantised along the hidden dim like every weight, so
// @note       the lookup is a gather-plus-dequant rather than a plain copy.

struct Params { nTokens : u32, hidden : u32, _p0 : u32, _p1 : u32 };

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read>       tokenIds : array<u32>;
@group(0) @binding(2) var<storage, read>       packedW  : array<u32>;
@group(0) @binding(3) var<storage, read>       scales   : array<f32>;
@group(0) @binding(4) var<storage, read_write> out      : array<f32>; // [nTokens, hidden]

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let idx = gid.x;
  let total = P.nTokens * P.hidden;
  if (idx >= total) { return; }

  let t = idx / P.hidden;
  let d = idx % P.hidden;
  let tok = tokenIds[t];
  let K = P.hidden;

  let word = packedW[tok * (K / 8u) + d / 8u];
  let nib = (word >> ((d % 8u) * 4u)) & 0xFu;
  let scale = scales[tok * (K / 32u) + d / 32u];
  out[idx] = (f32(nib) - 8.0) * scale;
}
