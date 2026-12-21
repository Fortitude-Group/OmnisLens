import { describe, it, expect, beforeAll } from 'vitest';
import softmaxWgsl from '../../src/kernels/softmax.wgsl?raw';
import gemvWgsl from '../../src/kernels/matmul_gemv.wgsl?raw';
import samplingWgsl from '../../src/kernels/sampling.wgsl?raw';
import { getGpuDevice, runKernel, maxAbsDiff } from './harness.js';
import { quantizeInt4G32, dequantInt4G32 } from './int4.js';

let device: GPUDevice;
beforeAll(async () => {
  device = await getGpuDevice();
});

describe('softmax kernel', () => {
  function softmaxRef(x: Float32Array, nRows: number, len: number): Float32Array {
    const y = new Float32Array(x.length);
    for (let r = 0; r < nRows; r++) {
      let mx = -Infinity;
      for (let i = 0; i < len; i++) mx = Math.max(mx, x[r * len + i]!);
      let sum = 0;
      for (let i = 0; i < len; i++) sum += Math.exp(x[r * len + i]! - mx);
      for (let i = 0; i < len; i++) y[r * len + i] = Math.exp(x[r * len + i]! - mx) / sum;
    }
    return y;
  }

  for (const len of [896, 1000]) {
    it(`matches the reference (len ${len})`, async () => {
      const nRows = 3;
      const x = new Float32Array(nRows * len);
      for (let i = 0; i < x.length; i++) x[i] = Math.sin(i * 0.05) * 6 - 1;

      const out = await runKernel(device, {
        code: softmaxWgsl,
        bindings: [
          { kind: 'uniform', data: new Uint32Array([len, nRows, 0, 0]) },
          { kind: 'in', data: x },
          { kind: 'out', length: nRows * len },
        ],
        dispatch: [nRows],
      });
      const ref = softmaxRef(x, nRows, len);
      expect(maxAbsDiff(out[2]!, ref)).toBeLessThan(1e-5);
      // each row sums to 1
      for (let r = 0; r < nRows; r++) {
        let s = 0;
        for (let i = 0; i < len; i++) s += out[2]![r * len + i]!;
        expect(s).toBeCloseTo(1, 4);
      }
    });
  }
});

describe('matmul_gemv kernel (decode M=1)', () => {
  it('matches a dequantised-weight GEMV, with bias', async () => {
    const N = 100;
    const K = 896;
    const a = new Float32Array(K).map((_, i) => Math.sin(i * 0.01) - 0.1);
    const w = new Float32Array(N * K).map((_, i) => Math.cos(i * 0.003) * 0.4);
    const bias = new Float32Array(N).map((_, i) => i * 0.02 - 1);
    const q = quantizeInt4G32(w, N, K);

    const out = await runKernel(device, {
      code: gemvWgsl,
      bindings: [
        { kind: 'uniform', data: new Uint32Array([N, K, 1, 0]) },
        { kind: 'in', data: a },
        { kind: 'in', data: q.packed },
        { kind: 'in', data: q.scales },
        { kind: 'in', data: bias },
        { kind: 'out', length: N },
      ],
      dispatch: [Math.ceil(N / 256)],
    });

    const wDeq = dequantInt4G32(q, N, K);
    const ref = new Float32Array(N);
    for (let n = 0; n < N; n++) {
      let acc = 0;
      for (let k = 0; k < K; k++) acc += a[k]! * wDeq[n * K + k]!;
      ref[n] = acc + bias[n]!;
    }
    expect(maxAbsDiff(out[5]!, ref)).toBeLessThan(1e-3);
  });
});

describe('sampling kernel (greedy argmax)', () => {
  for (const N of [1000, 151936]) {
    it(`finds the argmax (N ${N})`, async () => {
      const logits = new Float32Array(N);
      for (let i = 0; i < N; i++) logits[i] = Math.sin(i * 0.001);
      const peak = Math.floor(N * 0.37);
      logits[peak] = 99; // unique maximum

      const out = await runKernel(device, {
        code: samplingWgsl,
        bindings: [
          { kind: 'uniform', data: new Uint32Array([N, 0, 0, 0]) },
          { kind: 'in', data: logits },
          { kind: 'out', length: 1 },
        ],
        dispatch: [1],
      });
      expect(out[2]![0]).toBe(peak);
    });
  }
});
