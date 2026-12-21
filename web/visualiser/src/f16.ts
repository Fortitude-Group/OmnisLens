// IEEE 754 half precision to f32. A 64K table is built on first use, so converting a whole
// prefill matrix is one array read per value.

let table: Float32Array | null = null;

function slow(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const exp = (h >> 10) & 0x1f;
  const man = h & 0x3ff;
  if (exp === 0) return sign * man * 2 ** -24;
  if (exp === 0x1f) return man ? NaN : sign * Infinity;
  return sign * (1 + man / 1024) * 2 ** (exp - 15);
}

export function f16ToF32(h: number): number {
  if (!table) {
    table = new Float32Array(65536);
    for (let i = 0; i < 65536; i++) table[i] = slow(i);
  }
  return table[h & 0xffff] ?? 0;
}
