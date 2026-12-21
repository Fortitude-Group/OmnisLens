import { describe, it, expect, beforeAll } from 'vitest';
import matmulWgsl from '../../src/kernels/matmul_q4.wgsl?raw';
import { getGpuDevice, runKernel, maxAbsDiff } from './harness.js';
import { quantizeInt4G32, dequantInt4G32 } from './int4.js';

let device: GPUDevice;
beforeAll(async () => {
  device = await getGpuDevice();
});

// CPU reference: C[m,n] = sum_k A[m,k] * Wdeq[n,k] (+ bias[n]).
function matmulRef(
  a: Float32Array,
  wDeq: Float32Array,
  bias: Float32Array | null,
  M: number,
  N: number,
  K: number,
): Float32Array {
  const c = new Float32Array(M * N);
  for (let m = 0; m < M; m++) {
    for (let n = 0; n < N; n++) {
      let acc = 0;
      for (let k = 0; k < K; k++) acc += a[m * K + k]! * wDeq[n * K + k]!;
      c[m * N + n] = acc + (bias ? bias[n]! : 0);
    }
  }
  return c;
}

async function runMatmul(
  a: Float32Array,
  w: Float32Array,
  bias: Float32Array | null,
  M: number,
  N: number,
  K: number,
) {
  const q = quantizeInt4G32(w, N, K);
  const biasBuf = bias ?? new Float32Array(N);
  const out = await runKernel(device, {
    code: matmulWgsl,
    bindings: [
      { kind: 'uniform', data: new Uint32Array([M, N, K, bias ? 1 : 0]) },
      { kind: 'in', data: a },
      { kind: 'in', data: q.packed },
      { kind: 'in', data: q.scales },
      { kind: 'in', data: biasBuf },
      { kind: 'out', length: M * N },
    ],
    dispatch: [Math.ceil(N / 16), Math.ceil(M / 16)],
  });
  const ref = matmulRef(a, dequantInt4G32(q, N, K), bias, M, N, K);
  return { got: out[5]!, ref };
}

describe('matmul_q4 kernel', () => {
  it('matches a dequantised-weight matmul (M,N not multiples of 16)', async () => {
    const M = 3;
    const N = 40;
    const K = 128;
    const a = new Float32Array(M * K);
    const w = new Float32Array(N * K);
    for (let i = 0; i < a.length; i++) a[i] = Math.sin(i * 0.021) * 1.5;
    for (let i = 0; i < w.length; i++) w[i] = Math.cos(i * 0.013) * 0.8 - 0.1;

    const { got, ref } = await runMatmul(a, w, null, M, N, K);
    // Kernel and ref use identical dequantised weights → only fp-order error.
    expect(maxAbsDiff(got, ref)).toBeLessThan(1e-3);
  });

  it('adds bias when hasBias is set', async () => {
    const M = 2;
    const N = 20;
    const K = 96;
    const a = new Float32Array(M * K).map((_, i) => Math.sin(i * 0.03));
    const w = new Float32Array(N * K).map((_, i) => Math.cos(i * 0.017) * 0.5);
    const bias = new Float32Array(N).map((_, i) => i * 0.1 - 1);

    const { got, ref } = await runMatmul(a, w, bias, M, N, K);
    expect(maxAbsDiff(got, ref)).toBeLessThan(1e-3);
  });

  it('handles the real attention projection shape (K=896)', async () => {
    const M = 4;
    const N = 128; // e.g. a KV projection width
    const K = 896;
    const a = new Float32Array(M * K).map((_, i) => Math.sin(i * 0.005) - 0.2);
    const w = new Float32Array(N * K).map((_, i) => Math.cos(i * 0.002) * 0.3);

    const { got, ref } = await runMatmul(a, w, null, M, N, K);
    expect(maxAbsDiff(got, ref)).toBeLessThan(2e-3);
  });
});
