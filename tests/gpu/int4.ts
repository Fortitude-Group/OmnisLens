// int4 group-32 symmetric quantisation, matching contracts/weight-format.md exactly,
// in the GPU-buffer layout the kernels consume: packed weights as u32 (8 nibbles each,
// low nibble = even index) and per-(channel,group) scales as f32. The loader performs
// the same file→GPU transform; here it lets kernel tests build inputs the kernel's
// dequant path must reproduce.

export interface QuantWeights {
  packed: Uint32Array; // N * (K/8) words
  scales: Float32Array; // N * (K/32)
}

const GROUP = 32;

/** Quantise a row-major [N, K] weight matrix (K % 32 === 0). */
export function quantizeInt4G32(w: Float32Array, N: number, K: number): QuantWeights {
  if (K % GROUP !== 0) throw new Error('K must be a multiple of 32');
  const groupsPerRow = K / GROUP;
  const packed = new Uint32Array(N * (K / 8));
  const scales = new Float32Array(N * groupsPerRow);

  for (let n = 0; n < N; n++) {
    for (let g = 0; g < groupsPerRow; g++) {
      let maxAbs = 0;
      for (let j = 0; j < GROUP; j++) {
        maxAbs = Math.max(maxAbs, Math.abs(w[n * K + g * GROUP + j]!));
      }
      const scale = maxAbs / 7;
      scales[n * groupsPerRow + g] = scale;
      for (let j = 0; j < GROUP; j++) {
        const k = g * GROUP + j;
        let u4 = 8; // q=0 → u4=8 when scale is 0
        if (scale > 0) {
          const q = Math.max(-8, Math.min(7, Math.round(w[n * K + k]! / scale)));
          u4 = q + 8;
        }
        const wordIdx = n * (K / 8) + (k >> 3);
        const shift = (k % 8) * 4;
        packed[wordIdx]! |= u4 << shift;
      }
    }
  }
  return { packed, scales };
}

/** Dequantise back to fp32 — mirrors the kernel's dequant `(u4-8)*scale`. */
export function dequantInt4G32(q: QuantWeights, N: number, K: number): Float32Array {
  const groupsPerRow = K / GROUP;
  const out = new Float32Array(N * K);
  for (let n = 0; n < N; n++) {
    for (let k = 0; k < K; k++) {
      const word = q.packed[n * (K / 8) + (k >> 3)]!;
      const nib = (word >> ((k % 8) * 4)) & 0xf;
      const scale = q.scales[n * groupsPerRow + (k >> 5)]!;
      out[n * K + k] = (nib - 8) * scale;
    }
  }
  return out;
}
