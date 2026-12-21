// @kernel     attention_prefill
// @summary    Causal tiled attention for a block of prompt tokens over the f16 KV cache, with output gate.
// @computes   out[t,h,:] = sigma(gate[t,h,:]) * sum_{j <= pos0+t} softmax_j(q[t,h]·K[j,h/G] * scale) * V[j,h/G]
// @workgroup  64 x 1 x 1         // product = 64 <= invocation floor
// @shared     26304 bytes        // 8 padded query rows f32 (8.1 KB) + one padded 32-position K or V tile (16.5 KB) + stats
// @features   none
// @eli5       Like the one-token attention, but for a whole prompt at once: each token may only look
// @eli5       at itself and the tokens before it. Work is cut into 8-token by 32-position tiles that
// @eli5       fit in the GPU's fast on-chip memory.
// @note       Dispatch (ceil(T/8), Hq, 1). Online softmax across key tiles, so the score matrix is
// @note       never stored. Reads the cache written by rope.wgsl (append all T tokens first).
// @note       Override HD (head dim, multiple of 16, <= 256). Key tiles are 32 positions (BK8: 8, the
// @note       old size), so a long context takes a quarter of the tile loads and barriers.

override HD : u32 = 256u;

struct Params {
  n_tokens         : u32,
  pos0             : u32, // absolute position of token 0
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
@group(0) @binding(1) var<storage, read>       q      : array<f32>;        // [T, Hq, HD]
@group(0) @binding(2) var<storage, read>       kcache : array<vec4<u32>>;
@group(0) @binding(3) var<storage, read>       vcache : array<vec4<u32>>;  // V rows viewed as 8-f16 blocks
@group(0) @binding(4) var<storage, read>       gate   : array<f32>;
@group(0) @binding(5) var<storage, read_write> out    : array<f32>;        // [T, Hq, HD]

const BQ : u32 = 8u;
#if BK8
const BK : u32 = 8u;
#else
const BK : u32 = 32u;
#endif
const NEG : f32 = -3.0e38;

var<workgroup> qs : array<f32, 2080>;       // BQ x QP
var<workgroup> kv : array<vec4<u32>, BK * 33u>;  // BK x KP
var<workgroup> pw : array<f32, BQ * BK>;    // BQ x BK
var<workgroup> m_run : array<f32, 8>;
var<workgroup> l_run : array<f32, 8>;
var<workgroup> corr : array<f32, 8>;

fn sigmoid(x : f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_index) lid : u32) {
  let t0 = wid.x * BQ;
  let qh = wid.y;
  let kvh = qh / (P.n_q_heads / P.n_kv_heads);
  let nb = HD / 8u;
  // Row pitches padded off a multiple of 32 banks: the 8 threads of a row read 8 different
  // key rows (and 8 query rows), which unpadded all land in the same bank.
  let kp = nb + 1u;
  let qp = HD + 4u;
  let r = lid / 8u;     // query row of this thread
  let jj = lid % 8u;    // key columns jj + 8c (scores) / dim slice (P·V)
  let tr = t0 + r;

  for (var e = lid; e < BQ * HD; e = e + 64u) {
    let row = e / HD;
    let tok = t0 + row;
    var v = 0.0;
    if (tok < P.n_tokens) { v = q[(tok * P.n_q_heads + qh) * HD + e % HD] * P.scale; }
    qs[row * qp + e % HD] = v;
  }
  if (lid < BQ) { m_run[lid] = NEG; l_run[lid] = 0.0; }
  var acc : array<vec2<f32>, 16>;
  for (var i = 0u; i < 16u; i = i + 1u) { acc[i] = vec2<f32>(0.0); }

  let last_tok = min(t0 + BQ, P.n_tokens) - 1u;
  let maxpos = P.pos0 + last_tok;
  let my_max = P.pos0 + tr; // causal limit of this row
  workgroupBarrier();

  for (var k0 = 0u; k0 <= maxpos; k0 = k0 + BK) {
    for (var e = lid; e < BK * nb; e = e + 64u) {
      let j = e / nb;
      let b = e % nb;
      let p = min(k0 + j, P.max_ctx - 1u);
      kv[j * kp + b] = kcache[(kvh * nb + b) * P.max_ctx + p];
    }
    workgroupBarrier();
    for (var c = 0u; c < BK / 8u; c = c + 1u) {
      let j = jj + 8u * c;
      var s = NEG;
      if (tr < P.n_tokens && k0 + j <= my_max) {
        var a = 0.0;
        for (var b = 0u; b < nb; b = b + 1u) {
          let w = kv[j * kp + b];
          let qb = r * qp + b * 8u;
          a = a + dot(vec4<f32>(qs[qb], qs[qb + 1u], qs[qb + 2u], qs[qb + 3u]),
                      vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)))
                + dot(vec4<f32>(qs[qb + 4u], qs[qb + 5u], qs[qb + 6u], qs[qb + 7u]),
                      vec4<f32>(unpack2x16float(w.z), unpack2x16float(w.w)));
        }
        s = a;
      }
      pw[r * BK + j] = s;
    }
    workgroupBarrier();
    if (lid < BQ) {
      var mt = NEG;
      for (var j = 0u; j < BK; j = j + 1u) { mt = max(mt, pw[lid * BK + j]); }
      let mn = max(m_run[lid], mt);
      let cr = exp(m_run[lid] - mn);
      var l = 0.0;
      for (var j = 0u; j < BK; j = j + 1u) {
        let i = lid * BK + j;
        var p = 0.0;
        if (pw[i] > NEG) { p = exp(pw[i] - mn); }
        pw[i] = p;
        l = l + p;
      }
      l_run[lid] = l_run[lid] * cr + l;
      m_run[lid] = mn;
      corr[lid] = cr;
    }
    // Swap the K tile for the V tile (row-major V rows, 8 f16 per vec4).
    for (var e = lid; e < BK * nb; e = e + 64u) {
      let j = e / nb;
      let p = min(k0 + j, P.max_ctx - 1u);
      kv[j * kp + e % nb] = vcache[(kvh * P.max_ctx + p) * nb + e % nb];
    }
    workgroupBarrier();
    let cr = corr[r];
    // Constant trip counts (16 = HD / 16 at the largest HD) so the compiler can unroll and keep
    // acc in registers; HD is an override, and loops bounded by it indexed acc dynamically.
    for (var i = 0u; i < 16u; i = i + 1u) { acc[i] = acc[i] * cr; }
    let lane = jj % 4u;
    for (var j = 0u; j < BK; j = j + 1u) {
      let p = pw[r * BK + j];
      if (p == 0.0) { continue; }
      let row = j * kp + jj / 4u;
      for (var i = 0u; i < 16u; i = i + 1u) {
        if (i < HD / 16u) {
          // f16 pair jj + 8i of the row: vec4 (jj + 8i) / 4 = jj / 4 + 2i, component jj % 4.
          let w = kv[row + 2u * i];
          acc[i] = acc[i] + p * unpack2x16float(w[lane]);
        }
      }
    }
    workgroupBarrier();
  }

  if (tr < P.n_tokens) {
    let inv_l = 1.0 / l_run[r];
    for (var i = 0u; i < HD / 16u; i = i + 1u) {
      let d = 2u * (jj + 8u * i);
      var g = vec2<f32>(1.0);
      if (P.has_gate != 0u) {
        let gb = P.gate_off + tr * P.gate_tok_stride + qh * P.gate_head_stride + d;
        g = vec2<f32>(sigmoid(gate[gb]), sigmoid(gate[gb + 1u]));
      }
      let o = (tr * P.n_q_heads + qh) * HD + d;
      let v = acc[i] * inv_l * g;
      out[o] = v.x;
      out[o + 1u] = v.y;
    }
  }
}
