// @kernel     sampling
// @summary    Greedy argmax over the logits — picks the single most likely next token.
// @computes   out[0] = argmax_n logits[n]   (as f32; exact for n < 2^24)
// @workgroup  256 x 1 x 1        // product = 256 <= invocation floor
// @shared     8 bytes            // two workgroup atomics (max, index)
// @features   none
// @eli5       Out of ~152,000 possible next tokens, find the one the model scored highest.
// @eli5       That's greedy decoding — deterministic, and what the correctness oracle checks.
// @note       Uses an IEEE-float→ordered-u32 map so a plain atomicMax finds the maximum;
//             a second pass atomicMins the index of any element hitting that max (lowest
//             index wins ties → deterministic). Robust across software and hardware adapters.
//             Temperature / top-k / top-p sampling is applied in the generation loop when
//             temperature > 0; this is the greedy fast path.

struct Params { N : u32, offset : u32, _p1 : u32, _p2 : u32 };

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read>       logits : array<f32>;
@group(0) @binding(2) var<storage, read_write> out    : array<f32>; // out[0] = argmax index

var<workgroup> gMax : atomic<u32>;
var<workgroup> gIdx : atomic<u32>;

// Map f32 to a u32 whose unsigned ordering matches the float ordering.
fn orderable(f : f32) -> u32 {
  let u = bitcast<u32>(f);
  if ((u & 0x80000000u) != 0u) { return ~u; }
  return u | 0x80000000u;
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid : vec3<u32>) {
  let tid = lid.x;
  if (tid == 0u) {
    atomicStore(&gMax, 0u);
    atomicStore(&gIdx, 0xFFFFFFFFu);
  }
  workgroupBarrier();

  // Per-thread local maximum, then one atomicMax into the workgroup max.
  var bv = 0x00000000u; // orderable(-inf) is 0
  var i = tid;
  loop {
    if (i >= P.N) { break; }
    bv = max(bv, orderable(logits[P.offset + i]));
    i = i + 256u;
  }
  atomicMax(&gMax, bv);
  workgroupBarrier();

  // The lowest index whose value equals the maximum wins.
  let m = atomicLoad(&gMax);
  var j = tid;
  loop {
    if (j >= P.N) { break; }
    if (orderable(logits[P.offset + j]) == m) { atomicMin(&gIdx, j); }
    j = j + 256u;
  }
  workgroupBarrier();

  if (tid == 0u) { out[0] = f32(atomicLoad(&gIdx)); }
}
