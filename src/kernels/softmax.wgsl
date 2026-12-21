// @kernel     softmax
// @summary    Numerically-stable row-wise softmax over the last dimension.
// @computes   y[r,i] = exp(x[r,i]-max_j x[r,j]) / sum_j exp(x[r,j]-max_j x[r,j])
// @workgroup  256 x 1 x 1        // product = 256 <= invocation floor
// @shared     1024 bytes         // red[256] f32; <= 16384 storage floor
// @features   none
// @eli5       Turn a row of scores into probabilities that add up to 1, subtracting the
// @eli5       biggest first so nothing overflows. This is how attention weights the past.
// @note       Shipped as a standalone annotated kernel because the brief names it; in the
// @note       hot path it is FUSED into attention (online softmax) so the scores row is
// @note       never materialised. Two shared reductions: max, then sum-of-exp.

struct Params { len : u32, nRows : u32, _p0 : u32, _p1 : u32 };

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read>       x : array<f32>;
@group(0) @binding(2) var<storage, read_write> y : array<f32>;

var<workgroup> red : array<f32, 256>;

// Below any realistic logit; kept safely inside f32's range (a literal at the true
// f32 max overflows and fails WGSL const-evaluation).
const NEG_BIG : f32 = -3.0e38;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wg : vec3<u32>,
  @builtin(local_invocation_id) lid : vec3<u32>,
) {
  let row = wg.x;
  let tid = lid.x;
  let L = P.len;
  let base = row * L;

  // --- row max ---
  var mx = NEG_BIG;
  var i = tid;
  loop {
    if (i >= L) { break; }
    mx = max(mx, x[base + i]);
    i = i + 256u;
  }
  red[tid] = mx;
  workgroupBarrier();
  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) { red[tid] = max(red[tid], red[tid + stride]); }
    workgroupBarrier();
    stride = stride / 2u;
  }
  let rowMax = red[0];
  workgroupBarrier(); // all threads read rowMax before red[] is reused

  // --- sum of exp ---
  var sm = 0.0;
  var j = tid;
  loop {
    if (j >= L) { break; }
    sm = sm + exp(x[base + j] - rowMax);
    j = j + 256u;
  }
  red[tid] = sm;
  workgroupBarrier();
  stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) { red[tid] = red[tid] + red[tid + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  let rowSum = red[0];
  workgroupBarrier();

  // --- normalise ---
  var k = tid;
  loop {
    if (k >= L) { break; }
    y[base + k] = exp(x[base + k] - rowMax) / rowSum;
    k = k + 256u;
  }
}
