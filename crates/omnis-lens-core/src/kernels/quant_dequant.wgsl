// @kernel     quant_dequant
// @summary    Include-only: dequantise any single weight of a row, for kernels that gather or tile.
// @computes   qd_dequant(rb, k) = W[row, k] as f32, where rb = the row's first byte in QW
// @workgroup  n/a (include only; the including kernel sets its own size)
// @shared     0 bytes
// @features   none
// @eli5       Sometimes a kernel needs just one weight, or a small tile of them, rather than a
// @eli5       whole row. This works out a single weight from the packed bytes.
// @note       The includer declares `QW : array<u32>` (raw GGUF bytes) and defines exactly one of
// @note       Q4K, Q5K, Q6K, Q80, WF32, WF16, WBF16. Byte offsets are u32, so a bound tensor
// @note       must be under 4 GiB (bindings are capped at 1 GiB anyway). Q6P with Q6K: the
// @note       blocks were repacked at load into word-aligned pairs (plan/repack.rs).

fn qd_byte(off : u32) -> u32 {
  return (QW[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}

fn qd_u16(off : u32) -> u32 {
  return qd_byte(off) | (qd_byte(off + 1u) << 8u);
}

fn qd_f16(off : u32) -> f32 {
  return unpack2x16float(qd_u16(off)).x;
}

// ggml get_scale_min_k4 over the 12 scale bytes starting at byte `s`.
fn qd_scale_min(s : u32, j : u32) -> vec2<f32> {
  if (j < 4u) {
    return vec2<f32>(f32(qd_byte(s + j) & 63u), f32(qd_byte(s + j + 4u) & 63u));
  }
  let a = qd_byte(s + j + 4u);
  let sc = (a & 0xFu) | ((qd_byte(s + j - 4u) >> 6u) << 4u);
  let m = (a >> 4u) | ((qd_byte(s + j) >> 6u) << 4u);
  return vec2<f32>(f32(sc), f32(m));
}

// Bytes in one row of `k` weights.
fn qd_row_bytes(k : u32) -> u32 {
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

// Weight k of the row starting at byte rb.
fn qd_dequant(rb : u32, k : u32) -> f32 {
#if Q4K
  let b = rb + (k / 256u) * 144u;
  let kk = k % 256u;
  let g = kk / 64u;
  let hi = (kk / 32u) & 1u;
  let q = qd_byte(b + 16u + 32u * g + kk % 32u);
  let nib = select(q & 0xFu, q >> 4u, hi == 1u);
  let sm = qd_scale_min(b + 4u, 2u * g + hi);
  return qd_f16(b) * sm.x * f32(nib) - qd_f16(b + 2u) * sm.y;
#endif
#if Q5K
  let b = rb + (k / 256u) * 176u;
  let kk = k % 256u;
  let g = kk / 64u;
  let hi = (kk / 32u) & 1u;
  let l = kk % 32u;
  let q = qd_byte(b + 48u + 32u * g + l);
  let j = 2u * g + hi;
  let nib = select(q & 0xFu, q >> 4u, hi == 1u) + ((qd_byte(b + 16u + l) >> j) & 1u) * 16u;
  let sm = qd_scale_min(b + 4u, j);
  return qd_f16(b) * sm.x * f32(nib) - qd_f16(b + 2u) * sm.y;
#endif
#if Q6K
  let kk = k % 256u;
  let h = kk / 128u;
  let r = kk % 128u;
  let quarter = r / 32u;
  let l = r % 32u;
#if Q6P
  // Repacked block pairs (plan/repack.rs): field starts of block j of the pair.
  let pb = rb + (k / 512u) * 420u;
  let j = (k / 256u) & 1u;
  let o_ql = pb + 128u * j;
  let o_qh = pb + 256u + 64u * j;
  let o_sc = pb + 384u + 16u * j;
  let o_d = pb + 416u + 2u * j;
#else
  let b = rb + (k / 256u) * 210u;
  let o_ql = b;
  let o_qh = b + 128u;
  let o_sc = b + 192u;
  let o_d = b + 208u;
#endif
  let ql = qd_byte(o_ql + 64u * h + l + (quarter & 1u) * 32u);
  let nib = select(ql & 0xFu, ql >> 4u, quarter >= 2u);
  let qh = (qd_byte(o_qh + 32u * h + l) >> (2u * quarter)) & 3u;
  let q = f32(nib | (qh << 4u)) - 32.0;
  let sc = f32(extractBits(bitcast<i32>(qd_byte(o_sc + 8u * h + l / 16u + 2u * quarter)), 0u, 8u));
  return qd_f16(o_d) * sc * q;
#endif
#if Q80
  let b = rb + (k / 32u) * 34u;
  let q = f32(extractBits(bitcast<i32>(qd_byte(b + 2u + k % 32u)), 0u, 8u));
  return qd_f16(b) * q;
#endif
#if WF32
  return bitcast<f32>(QW[(rb >> 2u) + k]);
#endif
#if WF16
  return qd_f16(rb + 2u * k);
#endif
#if WBF16
  return bitcast<f32>(qd_u16(rb + 2u * k) << 16u);
#endif
}
