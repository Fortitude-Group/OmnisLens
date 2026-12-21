// @kernel     quant_common
// @summary    Include-only helpers that unpack GGUF quant bytes: nibbles, 6-bit scales, f16, unaligned words.
// @computes   n/a (pure functions on u32 words; no bindings, no entry point)
// @workgroup  n/a (include only; the including kernel sets its own size)
// @shared     0 bytes
// @features   none
// @eli5       The model's weights are packed tightly, several numbers to a byte. These little
// @eli5       helpers pull the numbers back out so the other kernels can do maths with them.
// @note       Pure functions only, so any kernel can include this whatever its bindings are called.

// 2^23 as f32: OR-ing an integer n < 2^23 into its mantissa gives exactly 2^23 + n.
const QC_MAGIC : u32 = 0x4B000000u;

// Four unsigned bytes of a word as floats, lowest byte first. Uses the mantissa trick (an OR
// and an add, both full rate) instead of int-to-float conversion, which NVIDIA runs at 1/8
// of FMA rate: one conversion per weight was the Q4_K GEMV's limit, not memory.
fn qc_bytes4(w : u32) -> vec4<f32> {
  let b = vec4<u32>(w, w >> 8u, w >> 16u, w >> 24u) & vec4<u32>(0xFFu);
  return bitcast<vec4<f32>>(b | vec4<u32>(QC_MAGIC)) - 8388608.0;
}

// Low nibble of each byte of a word, as four floats.
fn qc_nib_lo(w : u32) -> vec4<f32> {
  return qc_bytes4(w & 0x0F0F0F0Fu);
}

// High nibble of each byte of a word, as four floats.
fn qc_nib_hi(w : u32) -> vec4<f32> {
  return qc_bytes4((w >> 4u) & 0x0F0F0F0Fu);
}

// Both (scale, min) pairs of 64-weight group g (0..3) of a Q4_K/Q5_K header: pairs 2g and 2g+1
// as (sc_lo, m_lo, sc_hi, m_hi). ggml get_scale_min_k4 for j = 2g, 2g+1, two at a time.
fn qc_scale_min_pair(h : vec4<u32>, g : u32) -> vec4<f32> {
  let s = (g & 1u) * 16u;
  let y = h.y >> s;
  let z = h.z >> s;
  let w = h.w >> s;
  let lo = vec4<u32>(y, z, y >> 8u, z >> 8u) & vec4<u32>(63u);
  let hi = (vec4<u32>(w, w >> 4u, w >> 8u, w >> 12u) & vec4<u32>(15u))
    | (vec4<u32>(y >> 2u, z >> 2u, y >> 10u, z >> 10u) & vec4<u32>(48u));
  let v = select(lo, hi, g >= 2u);
  return bitcast<vec4<f32>>(v | vec4<u32>(QC_MAGIC)) - 8388608.0;
}

// The 32-bit word starting `sh` bits into `lo` (sh is 0, 8, 16 or 24): reads data that starts
// mid-word, as Q6_K (210-byte) and Q8_0 (34-byte) blocks do.
fn qc_funnel(lo : u32, hi : u32, sh : u32) -> u32 {
  return select((lo >> sh) | (hi << (32u - sh)), lo, sh == 0u);
}

// Signed byte i (0..3) of a word.
fn qc_sbyte_i8(w : u32, i : u32) -> f32 {
  return f32(extractBits(bitcast<i32>(w), i * 8u, 8u));
}

// Four signed bytes of a word as floats: flip the sign bits to bias by 128, then subtract it.
fn qc_ibytes4(w : u32) -> vec4<f32> {
  return qc_bytes4(w ^ 0x80808080u) - 128.0;
}

// The f16 in the low half of a word, as f32.
fn qc_f16(w : u32) -> f32 {
  return unpack2x16float(w).x;
}
