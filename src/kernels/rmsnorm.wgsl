// @kernel     rmsnorm
// @summary    Root-mean-square LayerNorm over the hidden dimension, one row per workgroup.
// @computes   y[r,i] = x[r,i] * inverseSqrt(mean_i(x[r,i]^2) + eps) * w[i]
// @workgroup  256 x 1 x 1        // product = 256 <= invocation floor
// @shared     1024 bytes         // partial[256] f32; <= 16384 storage floor
// @features   none
// @eli5       Rescale each row of numbers so its typical size is 1, then stretch each
// @eli5       slot by a learned weight. It steadies the numbers before the heavy matmuls.
// @note       A shared-memory tree reduction sums the squares — no subgroup ops, so it
// @note       runs on the weakest target (Intel Gen-9 has no subgroups; research R4).

struct Params {
  hidden : u32,
  nRows  : u32,
  eps    : f32,
  _pad   : u32,
};

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read>       x : array<f32>;
@group(0) @binding(2) var<storage, read>       w : array<f32>;
@group(0) @binding(3) var<storage, read_write> y : array<f32>;

var<workgroup> partial : array<f32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wg : vec3<u32>,
  @builtin(local_invocation_id) lid : vec3<u32>,
) {
  let row = wg.x;
  let tid = lid.x;
  let H = P.hidden;
  let base = row * H;

  // Each thread accumulates the sum of squares over a strided slice of the row.
  var acc = 0.0;
  var i = tid;
  loop {
    if (i >= H) { break; }
    let v = x[base + i];
    acc = acc + v * v;
    i = i + 256u;
  }
  partial[tid] = acc;
  workgroupBarrier();

  // Tree reduction in shared memory → partial[0] holds the row's sum of squares.
  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) { partial[tid] = partial[tid] + partial[tid + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }

  let inv = inverseSqrt(partial[0] / f32(H) + P.eps);

  // Normalise and apply the per-channel weight.
  var j = tid;
  loop {
    if (j >= H) { break; }
    y[base + j] = x[base + j] * inv * w[j];
    j = j + 256u;
  }
}
