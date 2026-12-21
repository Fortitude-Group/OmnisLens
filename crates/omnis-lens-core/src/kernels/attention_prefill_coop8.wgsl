// @kernel     attention_prefill_coop8
// @summary    attention_prefill on 8 x 8 cooperative matrices (Apple simdgroup matrices), head dim 256.
// @computes   out[t,h,:] = sigma(gate[t,h,:]) * sum_{j <= pos0+t} softmax_j(q[t,h]·K[j,h/G] * scale) * V[j,h/G]
// @workgroup  128 x 1 x 1        // 4 subgroups of 32: 4 query heads, 8 tokens each
// @shared     24448 bytes (f16 Q 4 x 8 x 264, f32 scores 4 x 8 x 36, f16 weights 4 x 8 x 40, 1/l, zeros)
// @features   shader-f16, subgroups, wgpu_cooperative_matrix (8 x 8 x 8, f16 A/B, f32 C)
// @eli5       The prompt attention again, but the dot products and the weighted sums of values run
// @eli5       on the GPU's matrix units, which multiply 8 by 8 blocks in one go. It reads keys and
// @eli5       values straight from the cache, and goes over them twice: once for each row's largest
// @eli5       score, then for the weights and the sum, so nothing ever needs rescaling.
// @note       Same params and bindings as attention_prefill. Dispatch (ceil(T/8), Hq/4, 1); HD = 256.
// @note       Picked by the plan when Caps::coopmat8 is set (Metal on Apple7+), head dim is 256 and
// @note       Hq is a multiple of 4. Subgroup sg takes query head 4 * wid.y + sg.
// @note       Two passes over the keys: the first finds each row's maximum score, the second takes
// @note       exp(s - max) (stored f16) and accumulates P·V in f32 matrices. Matrices can't be scaled
// @note       per row in WGSL, which a one-pass (online) softmax would need.
// @note       Q * scale is rounded to f16 in shared memory, keys and values are the f16 cache.
// @note       Keys go in 8-position blocks; a block that would run past max_ctx loads from
// @note       max_ctx - 8 instead and masks the positions it repeats, so every load stays in bounds.
// @note       Control flow around every cooperative op is uniform; the subgroup id only moves pointers.

enable f16;
enable wgpu_cooperative_matrix;

struct Params {
  n_tokens         : u32,
  pos0             : u32,
  max_ctx          : u32,
  n_q_heads        : u32,
  n_kv_heads       : u32,
  gate_off         : u32,
  gate_tok_stride  : u32,
  gate_head_stride : u32,
  has_gate         : u32,
  scale            : f32,
  _p0              : u32,
  _p1              : u32,
};

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read>       q    : array<f32>; // [T, Hq, HD]
@group(0) @binding(2) var<storage, read>       kc   : array<f16>; // [Hkv][HD / 8][max_ctx][8]
@group(0) @binding(3) var<storage, read>       vc   : array<f16>; // [Hkv][max_ctx][HD]
@group(0) @binding(4) var<storage, read>       gate : array<f32>;
@group(0) @binding(5) var<storage, read_write> out  : array<f32>; // [T, Hq, HD]

const HD : u32 = 256u;
const NB : u32 = 32u;  // HD / 8
const BK : u32 = 32u;  // positions per step: four 8-position blocks
// Row strides (elements), multiples of 16 bytes and off a power of two.
const QS : u32 = 264u;
const SS : u32 = 36u;
const PS : u32 = 40u;
const NEG : f32 = -3.0e38;

var<workgroup> qs : array<f16, 8448>; // 4 * 8 * QS
var<workgroup> ss : array<f32, 1152>; // 4 * 8 * SS
var<workgroup> ps : array<f16, 1280>; // 4 * 8 * PS
var<workgroup> rl : array<f32, 32>;   // 1 / l per (subgroup, row)
var<workgroup> zs : array<f32, 64>;   // zeros: accumulators start as a load of them

fn sigmoid(x : f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }

// First cache position the 8-position block starting at `b0` loads (see the bounds note).
fn blk(b0 : u32) -> u32 { return min(b0, P.max_ctx - 8u); }

// Scores of this subgroup's 8 rows against positions k0 .. k0 + 31, into its square of ss.
fn scores(qb : u32, sb : u32, kvh : u32, k0 : u32) {
  var s0 = coopLoadT<coop_mat8x8<f32, C>>(&zs[0], 8u);
  var s1 = s0;
  var s2 = s0;
  var s3 = s0;
  let mc = P.max_ctx;
  let l0 = blk(k0);
  let l1 = blk(k0 + 8u);
  let l2 = blk(k0 + 16u);
  let l3 = blk(k0 + 24u);
  for (var db = 0u; db < NB; db++) {
    let a = coopLoadT<coop_mat8x8<f16, A>>(&qs[qb + db * 8u], QS);
    let kb = (kvh * NB + db) * mc;
    s0 = coopMultiplyAdd(a, coopLoad<coop_mat8x8<f16, B>>(&kc[(kb + l0) * 8u], 8u), s0);
    s1 = coopMultiplyAdd(a, coopLoad<coop_mat8x8<f16, B>>(&kc[(kb + l1) * 8u], 8u), s1);
    s2 = coopMultiplyAdd(a, coopLoad<coop_mat8x8<f16, B>>(&kc[(kb + l2) * 8u], 8u), s2);
    s3 = coopMultiplyAdd(a, coopLoad<coop_mat8x8<f16, B>>(&kc[(kb + l3) * 8u], 8u), s3);
  }
  coopStoreT(s0, &ss[sb], SS);
  coopStoreT(s1, &ss[sb + 8u], SS);
  coopStoreT(s2, &ss[sb + 16u], SS);
  coopStoreT(s3, &ss[sb + 24u], SS);
}

// Writes out dims 32 g .. 32 g + 31 of this subgroup's rows from its square of ss.
fn emit(sb : u32, lane : u32, sg : u32, t0 : u32, h : u32, g : u32) {
  let r = lane / 4u;
  let cq = lane % 4u;
  let tr = t0 + r;
  if (tr >= P.n_tokens || h >= P.n_q_heads) { return; }
  let inv_l = rl[sg * 8u + r];
  for (var c = 0u; c < 8u; c++) {
    let d = g * 32u + cq * 8u + c;
    var v = ss[sb + r * SS + cq * 8u + c] * inv_l;
    if (P.has_gate != 0u) {
      v *= sigmoid(gate[P.gate_off + tr * P.gate_tok_stride + h * P.gate_head_stride + d]);
    }
    out[(tr * P.n_q_heads + h) * HD + d] = v;
  }
}

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wid : vec3<u32>,
  @builtin(local_invocation_index) lid : u32,
  @builtin(subgroup_id) sg : u32,
  @builtin(subgroup_invocation_id) lane : u32,
) {
  let t0 = wid.x * 8u;
  let h = wid.y * 4u + sg;
  let hr = min(h, P.n_q_heads - 1u);
  let kvh = hr / (P.n_q_heads / P.n_kv_heads);
  let qb = sg * 8u * QS;
  let sb = sg * 8u * SS;
  let pb = sg * 8u * PS;
  for (var e = lane; e < 8u * HD; e += 32u) {
    let row = e / HD;
    let tok = t0 + row;
    var v = 0.0;
    if (tok < P.n_tokens) { v = q[(tok * P.n_q_heads + hr) * HD + e % HD] * P.scale; }
    qs[qb + row * QS + e % HD] = f16(v);
  }
  if (lid < 64u) { zs[lid] = 0.0; }
  workgroupBarrier();
  // Lane owns row r, and columns 8 cq .. 8 cq + 7 (that is, key block cq) of each step.
  let r = lane / 4u;
  let cq = lane % 4u;
  let tr = t0 + r;
  let my_max = P.pos0 + tr;
  let live = tr < P.n_tokens;
  let maxpos = P.pos0 + min(t0 + 8u, P.n_tokens) - 1u;
  var m = NEG;
  for (var k0 = 0u; k0 <= maxpos; k0 += BK) {
    scores(qb, sb, kvh, k0);
    workgroupBarrier();
    let b0 = k0 + 8u * cq;
    let l0 = blk(b0);
    for (var c = 0u; c < 8u; c++) {
      let pos = l0 + c;
      if (live && pos >= b0 && pos <= my_max) { m = max(m, ss[sb + r * SS + cq * 8u + c]); }
    }
    workgroupBarrier();
  }
  m = max(m, subgroupShuffleXor(m, 1u));
  m = max(m, subgroupShuffleXor(m, 2u));
  var l = 0.0;
  var o0 = coopLoadT<coop_mat8x8<f32, C>>(&zs[0], 8u);
  var o1 = o0; var o2 = o0; var o3 = o0; var o4 = o0;
  var o5 = o0; var o6 = o0; var o7 = o0; var o8 = o0;
  var o9 = o0; var o10 = o0; var o11 = o0; var o12 = o0;
  var o13 = o0; var o14 = o0; var o15 = o0; var o16 = o0;
  var o17 = o0; var o18 = o0; var o19 = o0; var o20 = o0;
  var o21 = o0; var o22 = o0; var o23 = o0; var o24 = o0;
  var o25 = o0; var o26 = o0; var o27 = o0; var o28 = o0;
  var o29 = o0; var o30 = o0; var o31 = o0;
  for (var k0 = 0u; k0 <= maxpos; k0 += BK) {
    scores(qb, sb, kvh, k0);
    workgroupBarrier();
    let b0 = k0 + 8u * cq;
    let l0 = blk(b0);
    for (var c = 0u; c < 8u; c++) {
      let pos = l0 + c;
      var p = 0.0;
      if (live && pos >= b0 && pos <= my_max) { p = exp(ss[sb + r * SS + cq * 8u + c] - m); }
      // l sums the rounded weights, the ones P·V multiplies by.
      let ph = f16(p);
      l += f32(ph);
      ps[pb + r * PS + cq * 8u + c] = ph;
    }
    workgroupBarrier();
    for (var j = 0u; j < 4u; j++) {
      let pa = coopLoadT<coop_mat8x8<f16, A>>(&ps[pb + j * 8u], PS);
      let vb = (kvh * P.max_ctx + blk(k0 + 8u * j)) * HD;
      o0 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 0u], HD), o0);
      o1 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 8u], HD), o1);
      o2 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 16u], HD), o2);
      o3 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 24u], HD), o3);
      o4 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 32u], HD), o4);
      o5 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 40u], HD), o5);
      o6 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 48u], HD), o6);
      o7 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 56u], HD), o7);
      o8 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 64u], HD), o8);
      o9 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 72u], HD), o9);
      o10 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 80u], HD), o10);
      o11 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 88u], HD), o11);
      o12 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 96u], HD), o12);
      o13 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 104u], HD), o13);
      o14 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 112u], HD), o14);
      o15 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 120u], HD), o15);
      o16 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 128u], HD), o16);
      o17 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 136u], HD), o17);
      o18 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 144u], HD), o18);
      o19 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 152u], HD), o19);
      o20 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 160u], HD), o20);
      o21 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 168u], HD), o21);
      o22 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 176u], HD), o22);
      o23 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 184u], HD), o23);
      o24 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 192u], HD), o24);
      o25 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 200u], HD), o25);
      o26 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 208u], HD), o26);
      o27 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 216u], HD), o27);
      o28 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 224u], HD), o28);
      o29 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 232u], HD), o29);
      o30 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 240u], HD), o30);
      o31 = coopMultiplyAdd(pa, coopLoadT<coop_mat8x8<f16, B>>(&vc[vb + 248u], HD), o31);
    }
    workgroupBarrier();
  }
  l += subgroupShuffleXor(l, 1u);
  l += subgroupShuffleXor(l, 2u);
  if (cq == 0u) { rl[sg * 8u + r] = 1.0 / l; }
  // Four output tiles at a time through the ss square: 32 dims per round.
  workgroupBarrier();
  coopStoreT(o0, &ss[sb], SS);
  coopStoreT(o1, &ss[sb + 8u], SS);
  coopStoreT(o2, &ss[sb + 16u], SS);
  coopStoreT(o3, &ss[sb + 24u], SS);
  workgroupBarrier();
  emit(sb, lane, sg, t0, h, 0u);
  workgroupBarrier();
  coopStoreT(o4, &ss[sb], SS);
  coopStoreT(o5, &ss[sb + 8u], SS);
  coopStoreT(o6, &ss[sb + 16u], SS);
  coopStoreT(o7, &ss[sb + 24u], SS);
  workgroupBarrier();
  emit(sb, lane, sg, t0, h, 1u);
  workgroupBarrier();
  coopStoreT(o8, &ss[sb], SS);
  coopStoreT(o9, &ss[sb + 8u], SS);
  coopStoreT(o10, &ss[sb + 16u], SS);
  coopStoreT(o11, &ss[sb + 24u], SS);
  workgroupBarrier();
  emit(sb, lane, sg, t0, h, 2u);
  workgroupBarrier();
  coopStoreT(o12, &ss[sb], SS);
  coopStoreT(o13, &ss[sb + 8u], SS);
  coopStoreT(o14, &ss[sb + 16u], SS);
  coopStoreT(o15, &ss[sb + 24u], SS);
  workgroupBarrier();
  emit(sb, lane, sg, t0, h, 3u);
  workgroupBarrier();
  coopStoreT(o16, &ss[sb], SS);
  coopStoreT(o17, &ss[sb + 8u], SS);
  coopStoreT(o18, &ss[sb + 16u], SS);
  coopStoreT(o19, &ss[sb + 24u], SS);
  workgroupBarrier();
  emit(sb, lane, sg, t0, h, 4u);
  workgroupBarrier();
  coopStoreT(o20, &ss[sb], SS);
  coopStoreT(o21, &ss[sb + 8u], SS);
  coopStoreT(o22, &ss[sb + 16u], SS);
  coopStoreT(o23, &ss[sb + 24u], SS);
  workgroupBarrier();
  emit(sb, lane, sg, t0, h, 5u);
  workgroupBarrier();
  coopStoreT(o24, &ss[sb], SS);
  coopStoreT(o25, &ss[sb + 8u], SS);
  coopStoreT(o26, &ss[sb + 16u], SS);
  coopStoreT(o27, &ss[sb + 24u], SS);
  workgroupBarrier();
  emit(sb, lane, sg, t0, h, 6u);
  workgroupBarrier();
  coopStoreT(o28, &ss[sb], SS);
  coopStoreT(o29, &ss[sb + 8u], SS);
  coopStoreT(o30, &ss[sb + 16u], SS);
  coopStoreT(o31, &ss[sb + 24u], SS);
  workgroupBarrier();
  emit(sb, lane, sg, t0, h, 7u);
}
