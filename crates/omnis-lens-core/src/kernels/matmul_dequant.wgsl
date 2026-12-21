// @kernel     matmul_dequant
// @summary    Include-only weight fetch for the prefill matmuls: 8 dequantised weights of one row.
// @computes   n/a (functions over the including kernel's P, QW and, with TAIL, QB and QA)
// @workgroup  n/a (include only; matmul_quant and matmul_coop set their own size)
// @shared     0 bytes
// @features   none
// @eli5       The prefill multiply needs the model's packed weights as plain numbers. These
// @eli5       helpers unpack eight at a time, whichever packing the weights use.
// @note       Weight type by define: Q4K, Q5K, Q6K, Q80, WF32, WF16, WBF16; Q6P with Q6K reads
// @note       the load-time repacked block pairs (plan/repack.rs).
// @note       TAIL: output rows from P.n_split on come from two extra Q8_0 tensors, QB (rows
// @note       [n_split, n_split + tb_rows)) and QA (the rest), so Qwen3.5's beta and alpha
// @note       projections ride along with the qkv matmul instead of launching 8-workgroup grids.
// @note       The including kernel declares P {m, n, k, w_row[, n_split, tb_rows, tb_row0, ta_row0]},
// @note       QW and, with TAIL, QB and QA.

fn rd_byte(off : u32) -> u32 {
  return (QW[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}

// Four bytes from any byte offset (Q6_K and Q8_0 blocks are not word aligned).
fn rd_u32(off : u32) -> u32 {
  let w = off >> 2u;
  let s = (off & 3u) * 8u;
  let lo = QW[w];
  if (s == 0u) {
    return lo;
  }
  return (lo >> s) | (QW[w + 1u] << (32u - s));
}

fn rd_f16(off : u32) -> f32 {
  return unpack2x16float(rd_byte(off) | (rd_byte(off + 1u) << 8u)).x;
}

// ggml get_scale_min_k4 for sub-block j from the 12 scale bytes at `s`.
fn scale_min(s : u32, j : u32) -> vec2<f32> {
  if (j < 4u) {
    return vec2<f32>(f32(rd_byte(s + j) & 63u), f32(rd_byte(s + j + 4u) & 63u));
  }
  let a = rd_byte(s + j + 4u);
  let sc = (a & 0xFu) | ((rd_byte(s + j - 4u) >> 6u) << 4u);
  let m = (a >> 4u) | ((rd_byte(s + j) >> 6u) << 4u);
  return vec2<f32>(f32(sc), f32(m));
}

fn row_bytes(k : u32) -> u32 {
#if Q4K
  return k / 256u * 144u;
#endif
#if Q5K
  return k / 256u * 176u;
#endif
#if Q6K
  return k / 256u * 210u;
#endif
#if Q80
  return k / 32u * 34u;
#endif
#if WF32
  return k * 4u;
#endif
#if WF16
  return k * 2u;
#endif
#if WBF16
  return k * 2u;
#endif
}

// Byte shifts of the four lanes of a vec4 built from one word.
const SH4 : vec4<u32> = vec4<u32>(0u, 8u, 16u, 24u);

// The four signed bytes of a word as floats, lowest first.
fn sbytes4(w : u32) -> vec4<f32> {
  return vec4<f32>((vec4<i32>(bitcast<i32>(w)) << (vec4<u32>(24u) - SH4)) >> vec4<u32>(24u));
}

// Eight weights as two vec4s (lanes 0-3, 4-7). The quant paths are straight-line vector code:
// with runtime checks on, naga bounds every loop, which stops the driver unrolling small loops
// and pushes their arrays out to local memory.
alias W8 = array<vec4<f32>, 2>;

// Weights k0 .. k0 + 7 of the row starting at byte rb (k0 a multiple of 8, all < K for quants).
fn dequant8v(rb : u32, k0 : u32) -> W8 {
  var o : W8;
#if Q4K
  let b = rb + (k0 / 256u) * 144u;
  let kk = k0 % 256u;
  let j = kk / 32u;
  let sm = scale_min(b + 4u, j);
  let dd = unpack2x16float(QW[b >> 2u]);
  let d = dd.x * sm.x;
  let mn = dd.y * sm.y;
  let qo = (b + 16u + 32u * (j / 2u) + kk % 32u) >> 2u;
  let sh = SH4 + vec4<u32>(4u * (j & 1u));
  o[0] = d * vec4<f32>((vec4<u32>(QW[qo]) >> sh) & vec4<u32>(0xFu)) - mn;
  o[1] = d * vec4<f32>((vec4<u32>(QW[qo + 1u]) >> sh) & vec4<u32>(0xFu)) - mn;
#endif
#if Q5K
  let b = rb + (k0 / 256u) * 176u;
  let kk = k0 % 256u;
  let j = kk / 32u;
  let l = kk % 32u;
  let sm = scale_min(b + 4u, j);
  let dd = unpack2x16float(QW[b >> 2u]);
  let d = dd.x * sm.x;
  let mn = dd.y * sm.y;
  let qo = (b + 48u + 32u * (j / 2u) + l) >> 2u;
  let ho = (b + 16u + l) >> 2u;
  let sh = SH4 + vec4<u32>(4u * (j & 1u));
  let hs = SH4 + vec4<u32>(j);
  let n0 = ((vec4<u32>(QW[qo]) >> sh) & vec4<u32>(0xFu)) | (((vec4<u32>(QW[ho]) >> hs) & vec4<u32>(1u)) << vec4<u32>(4u));
  let n1 = ((vec4<u32>(QW[qo + 1u]) >> sh) & vec4<u32>(0xFu))
    | (((vec4<u32>(QW[ho + 1u]) >> hs) & vec4<u32>(1u)) << vec4<u32>(4u));
  o[0] = d * vec4<f32>(n0) - mn;
  o[1] = d * vec4<f32>(n1) - mn;
#endif
#if Q6K
  let kk = k0 % 256u;
  let h = kk / 128u;
  let r = kk % 128u;
  let quarter = r / 32u;
  let l = r % 32u;
#if Q6P
  // Repacked block pairs (plan/repack.rs): field starts of block j of the pair.
  let pb = rb + (k0 / 512u) * 420u;
  let j = (k0 / 256u) & 1u;
  let o_ql = pb + 128u * j;
  let o_qh = pb + 256u + 64u * j;
  let o_sc = pb + 384u + 16u * j;
  let o_d = pb + 416u + 2u * j;
#else
  let b = rb + (k0 / 256u) * 210u;
  let o_ql = b;
  let o_qh = b + 128u;
  let o_sc = b + 192u;
  let o_d = b + 208u;
#endif
  let d = rd_f16(o_d)
    * f32(extractBits(bitcast<i32>(rd_byte(o_sc + 8u * h + l / 16u + 2u * quarter)), 0u, 8u));
  let lo_off = o_ql + 64u * h + l + (quarter & 1u) * 32u;
  let hi_off = o_qh + 32u * h + l;
  let ns = SH4 + vec4<u32>(select(0u, 4u, quarter >= 2u));
  let hs = SH4 + vec4<u32>(2u * quarter);
  let q0 = ((vec4<u32>(rd_u32(lo_off)) >> ns) & vec4<u32>(0xFu))
    | (((vec4<u32>(rd_u32(hi_off)) >> hs) & vec4<u32>(3u)) << vec4<u32>(4u));
  let q1 = ((vec4<u32>(rd_u32(lo_off + 4u)) >> ns) & vec4<u32>(0xFu))
    | (((vec4<u32>(rd_u32(hi_off + 4u)) >> hs) & vec4<u32>(3u)) << vec4<u32>(4u));
  o[0] = d * (vec4<f32>(q0) - 32.0);
  o[1] = d * (vec4<f32>(q1) - 32.0);
#endif
#if Q80
  let b = rb + (k0 / 32u) * 34u;
  let d = rd_f16(b);
  let qo = b + 2u + k0 % 32u;
  o[0] = d * sbytes4(rd_u32(qo));
  o[1] = d * sbytes4(rd_u32(qo + 4u));
#endif
#if WF32
  for (var i = 0u; i < 8u; i++) {
    if (k0 + i < P.k) {
      o[i / 4u][i % 4u] = bitcast<f32>(QW[(rb >> 2u) + k0 + i]);
    }
  }
#endif
#if WF16
  for (var i = 0u; i < 8u; i++) {
    if (k0 + i < P.k) {
      o[i / 4u][i % 4u] = rd_f16(rb + 2u * (k0 + i));
    }
  }
#endif
#if WBF16
  for (var i = 0u; i < 8u; i++) {
    let off = rb + 2u * (k0 + i);
    if (k0 + i < P.k) {
      o[i / 4u][i % 4u] = bitcast<f32>((rd_byte(off) | (rd_byte(off + 1u) << 8u)) << 16u);
    }
  }
#endif
  return o;
}

#if TAIL
// Four bytes at any byte offset of QB (a) or QA (!a).
fn tail_u32(a : bool, off : u32) -> u32 {
  let w = off >> 2u;
  let s = (off & 3u) * 8u;
  var lo : u32;
  var hi : u32;
  if (a) {
    lo = QB[w];
    hi = QB[min(w + 1u, arrayLength(&QB) - 1u)];
  } else {
    lo = QA[w];
    hi = QA[min(w + 1u, arrayLength(&QA) - 1u)];
  }
  if (s == 0u) {
    return lo;
  }
  return (lo >> s) | (hi << (32u - s));
}

// Q8_0 weights k0 .. k0 + 7 of tail row t (0-based from n_split).
fn tail8(t : u32, k0 : u32) -> W8 {
  let in_b = t < P.tb_rows;
  let row = select(P.ta_row0 + t - P.tb_rows, P.tb_row0 + t, in_b);
  let b = row * (P.k / 32u * 34u) + (k0 / 32u) * 34u;
  let d = unpack2x16float(tail_u32(in_b, b) & 0xFFFFu).x;
  let qo = b + 2u + k0 % 32u;
  return W8(d * sbytes4(tail_u32(in_b, qo)), d * sbytes4(tail_u32(in_b, qo + 4u)));
}
#endif

// Weights kg .. kg + 7 of output row `wrow` (zero past N or K). `wrb` is the main tensor's byte
// offset of that row, used when the row isn't a tail row.
fn wfetch8v(wrow : u32, wrb : u32, kg : u32) -> W8 {
  var wv : W8;
  if (wrow < P.n && kg < P.k) {
#if TAIL
    if (wrow >= P.n_split) {
      return tail8(wrow - P.n_split, kg);
    }
#endif
    wv = dequant8v(wrb, kg);
  }
  return wv;
}

// [`wfetch8v`] as eight scalars.
fn wfetch8(wrow : u32, wrb : u32, kg : u32) -> array<f32, 8> {
  let v = wfetch8v(wrow, wrb, kg);
  return array<f32, 8>(v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w);
}
