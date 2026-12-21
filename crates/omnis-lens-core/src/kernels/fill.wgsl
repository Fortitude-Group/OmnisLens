// @kernel     fill
// @summary    Sets every element of a u32 buffer to one value (zeroes state between requests).
// @computes   out[i] = P.value for i < P.count
// @workgroup  256 x 1 x 1        // product = 256 <= invocation floor
// @shared     0 bytes
// @features   none
// @eli5       Wipes a block of GPU memory, for example the model's running memory before a
// @eli5       new conversation starts.
// @note       Works on raw u32 words, so it clears f32, f16 pairs and packed data alike.

struct Params {
  count : u32,
  value : u32,
  _pad0 : u32,
  _pad1 : u32,
};

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read_write> out : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
  let i = gid.x + gid.y * nwg.x * 256u;
  if (i < P.count) {
    out[i] = P.value;
  }
}
