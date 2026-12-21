// @kernel     rope
// @summary    Fused per-head q/k RMSNorm + NeoX RoPE (partial or full) + f16 KV-cache append.
// @computes   y = rope(norm(x[t,h]) * w, pos0 + t); q heads -> qout, k heads -> Kcache, v heads -> Vcache
// @workgroup  64 x 1 x 1         // product = 64 <= invocation floor; one workgroup per (head row, token)
// @shared     1280 bytes         // one head row (256 f32) + 64 f32 partial sums
// @features   none               // SUBGROUPS define switches to a subgroupAdd reduction
// @eli5       Before attention, every query and key gets a "where am I in the sentence" twist:
// @eli5       pairs of numbers are rotated by an angle that grows with the token's position.
// @eli5       Keys and values are then saved, at half precision, into the model's memory of the past.
// @note       NeoX pairing: element i (< n_rot/2) pairs with i + n_rot/2; elements >= n_rot pass
// @note       through. Angles come from a CPU-built table cs[pos * n_rot/2 + j] = (cos, sin) of
// @note       pos * theta^(-2j/n_rot). QK_NORM fuses Qwen3.5's per-head q/k RMSNorm. Dispatch
// @note       (Hq + 2*Hkv, T, 1): x < Hq is a q head, then Hkv k heads, then Hkv v heads.
// @note       K cache: vec4<u32> (8 f16) at [(kvh * hd/8 + b) * max_ctx + pos], block-major so the
// @note       decode kernel reads it coalesced. V cache: u32 (2 f16) at [(kvh * max_ctx + pos) * hd/2 + i].

struct Params {
  n_q_heads     : u32,
  n_kv_heads    : u32,
  head_dim      : u32, // <= 256, multiple of 8
  n_rot         : u32, // rotated dims (even, <= head_dim); 0 = no rotation
  pos0          : u32, // absolute position of token 0
  max_ctx       : u32, // cache capacity in positions
  n_tokens      : u32,
  eps           : f32,
  q_off         : u32, // element offset of head 0 of token 0 in qsrc
  q_tok_stride  : u32, // elements between tokens in qsrc
  q_head_stride : u32, // elements between heads in qsrc (2*hd for Qwen3.5's [q | gate] pairs)
  k_off         : u32,
  k_tok_stride  : u32, // k heads are head_dim apart
  v_off         : u32,
  v_tok_stride  : u32, // v heads are head_dim apart
  _p0           : u32,
};

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read>       cs     : array<vec2<f32>>;
@group(0) @binding(2) var<storage, read>       qsrc   : array<f32>;
@group(0) @binding(3) var<storage, read>       ksrc   : array<f32>;
@group(0) @binding(4) var<storage, read>       vsrc   : array<f32>;
@group(0) @binding(5) var<storage, read_write> qout   : array<f32>;       // [T, Hq, hd]
@group(0) @binding(6) var<storage, read_write> kcache : array<vec4<u32>>;
@group(0) @binding(7) var<storage, read_write> vcache : array<u32>;
#if QK_NORM
@group(0) @binding(8) var<storage, read>       qnw    : array<f32>;       // [hd]
@group(0) @binding(9) var<storage, read>       knw    : array<f32>;       // [hd]
#endif

const WG : u32 = 64u;
var<workgroup> row : array<f32, 256>;

#if SUBGROUPS
var<workgroup> red : array<f32, 64>;
fn block_sum(v : f32, lid : u32, sgi : u32, sid : u32, nsg : u32) -> f32 {
  let s = subgroupAdd(v);
  if (sgi == 0u) { red[sid] = s; }
  workgroupBarrier();
  var t = 0.0;
  for (var i = 0u; i < nsg; i = i + 1u) { t = t + red[i]; }
  return t;
}
#else
var<workgroup> red : array<f32, 64>;
fn block_sum(v : f32, lid : u32, sgi : u32, sid : u32, nsg : u32) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s = s >> 1u) {
    if (lid < s) { red[lid] = red[lid] + red[lid + s]; }
    workgroupBarrier();
  }
  return red[0];
}
#endif

@compute @workgroup_size(64)
#if SUBGROUPS
fn main(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_index) lid : u32,
        @builtin(subgroup_invocation_id) sgi : u32, @builtin(subgroup_id) sid : u32,
        @builtin(num_subgroups) nsg : u32) {
#else
fn main(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_index) lid : u32) {
  let sgi = 0u;
  let sid = 0u;
  let nsg = 0u;
#endif
  let h = wid.x;
  let t = wid.y;
  let hd = P.head_dim;
  let hq = P.n_q_heads;
  let hkv = P.n_kv_heads;
  // Role is uniform across the workgroup: 0 = q, 1 = k, 2 = v.
  var role = 0u;
  var hh = h;
  var base = P.q_off + t * P.q_tok_stride + h * P.q_head_stride;
  if (h >= hq + hkv) {
    role = 2u;
    hh = h - hq - hkv;
    base = P.v_off + t * P.v_tok_stride + hh * hd;
  } else if (h >= hq) {
    role = 1u;
    hh = h - hq;
    base = P.k_off + t * P.k_tok_stride + hh * hd;
  }

  var ss = 0.0;
  for (var i = lid; i < hd; i = i + WG) {
    var v = 0.0;
    if (role == 0u) { v = qsrc[base + i]; } else if (role == 1u) { v = ksrc[base + i]; } else { v = vsrc[base + i]; }
    row[i] = v;
    ss = ss + v * v;
  }
#if QK_NORM
  if (role != 2u) {
    let inv = inverseSqrt(block_sum(ss, lid, sgi, sid, nsg) / f32(hd) + P.eps);
    for (var i = lid; i < hd; i = i + WG) {
      var wv = 0.0;
      if (role == 0u) { wv = qnw[i]; } else { wv = knw[i]; }
      row[i] = row[i] * inv * wv;
    }
  }
#endif
  workgroupBarrier();

  let pos = P.pos0 + t;
  if (role != 2u && P.n_rot > 0u) {
    let half = P.n_rot / 2u;
    var o : array<f32, 4>;
    for (var e = 0u; e < 4u; e = e + 1u) {
      let i = lid + e * WG;
      o[e] = 0.0;
      if (i < hd) {
        o[e] = row[i];
        if (i < P.n_rot) {
          let j = i % half;
          let c = cs[pos * half + j];
          if (i < half) {
            o[e] = row[i] * c.x - row[i + half] * c.y;
          } else {
            o[e] = row[i] * c.x + row[i - half] * c.y;
          }
        }
      }
    }
    workgroupBarrier();
    for (var e = 0u; e < 4u; e = e + 1u) {
      let i = lid + e * WG;
      if (i < hd) { row[i] = o[e]; }
    }
    workgroupBarrier();
  }

  if (role == 0u) {
    let ob = (t * hq + h) * hd;
    for (var i = lid; i < hd; i = i + WG) { qout[ob + i] = row[i]; }
  } else if (role == 1u) {
    let nb = hd / 8u;
    for (var b = lid; b < nb; b = b + WG) {
      let s = b * 8u;
      kcache[(hh * nb + b) * P.max_ctx + pos] = vec4<u32>(
        pack2x16float(vec2<f32>(row[s], row[s + 1u])),
        pack2x16float(vec2<f32>(row[s + 2u], row[s + 3u])),
        pack2x16float(vec2<f32>(row[s + 4u], row[s + 5u])),
        pack2x16float(vec2<f32>(row[s + 6u], row[s + 7u])));
    }
  } else {
    let np = hd / 2u;
    for (var i = lid; i < np; i = i + WG) {
      vcache[(hh * P.max_ctx + pos) * np + i] = pack2x16float(vec2<f32>(row[2u * i], row[2u * i + 1u]));
    }
  }
}
