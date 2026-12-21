// @kernel     lens_capture
// @summary    Copies a range of f32s between buffers inside a compute pass (the per-layer residual capture).
// @computes   dst[dst_off + i] = src[src_off + i], i < n
// @workgroup  256 x 1 x 1        // product = 256
// @shared     0 bytes
// @features   none
// @eli5       Takes a snapshot of the residual stream after a layer, so the logit lens can look at
// @eli5       what every layer was thinking once the token is done.
// @note       Dispatch (ceil(n / 256), 1, 1). A kernel rather than copy_buffer_to_buffer so the decode
// @note       plan can keep one compute pass per token. Only recorded while tracing.

struct Params {
  n       : u32,
  src_off : u32,
  dst_off : u32,
  _p      : u32,
};

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read>       src : array<f32>;
@group(0) @binding(2) var<storage, read_write> dst : array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if (i < P.n) { dst[P.dst_off + i] = src[P.src_off + i]; }
}
