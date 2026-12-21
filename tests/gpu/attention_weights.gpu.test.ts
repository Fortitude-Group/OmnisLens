import { describe, it, expect, beforeAll } from 'vitest';
import weightsWgsl from '../../src/kernels/attention_weights.wgsl?raw';
import { getGpuDevice, runKernel, maxAbsDiff } from './harness.js';

let device: GPUDevice;
beforeAll(async () => {
  device = await getGpuDevice();
});

// CPU reference: head-averaged causal softmax attention weights [nQ, nKV].
function weightsRef(
  Q: Float32Array,
  K: Float32Array,
  nQ: number,
  nKV: number,
  nQHeads: number,
  nKVHeads: number,
  d: number,
  qPosOffset: number,
): Float32Array {
  const out = new Float32Array(nQ * nKV);
  const groupSize = nQHeads / nKVHeads;
  const scale = 1 / Math.sqrt(d);
  for (let q = 0; q < nQ; q++) {
    const jMax = Math.min(qPosOffset + q, nKV - 1);
    for (let h = 0; h < nQHeads; h++) {
      const kvh = Math.floor(h / groupSize);
      const qBase = (q * nQHeads + h) * d;
      const scores: number[] = [];
      let mx = -Infinity;
      for (let j = 0; j <= jMax; j++) {
        let s = 0;
        for (let i = 0; i < d; i++) s += Q[qBase + i]! * K[(j * nKVHeads + kvh) * d + i]!;
        s *= scale;
        scores.push(s);
        mx = Math.max(mx, s);
      }
      let sum = 0;
      for (const s of scores) sum += Math.exp(s - mx);
      for (let j = 0; j <= jMax; j++)
        out[q * nKV + j] = out[q * nKV + j]! + Math.exp(scores[j]! - mx) / sum / nQHeads;
    }
  }
  return out;
}

describe('attention_weights kernel', () => {
  it('matches head-averaged causal softmax weights, rows sum to 1', async () => {
    const nQ = 4,
      nKV = 4,
      nQHeads = 14,
      nKVHeads = 2,
      d = 64;
    const Q = new Float32Array(nQ * nQHeads * d).map((_, i) => Math.sin(i * 0.002));
    const K = new Float32Array(nKV * nKVHeads * d).map((_, i) => Math.cos(i * 0.003));

    const out = await runKernel(device, {
      code: weightsWgsl,
      bindings: [
        { kind: 'uniform', data: new Uint32Array([nQ, nKV, nQHeads, nKVHeads, d, 0, 0, 0]) },
        { kind: 'in', data: Q },
        { kind: 'in', data: K },
        { kind: 'out', length: nQ * nKV },
      ],
      dispatch: [Math.ceil(nQ / 64)],
    });

    const ref = weightsRef(Q, K, nQ, nKV, nQHeads, nKVHeads, d, 0);
    expect(maxAbsDiff(out[3]!, ref)).toBeLessThan(1e-5);

    // Each row sums to 1 over the causal prefix, and is 0 beyond it.
    for (let q = 0; q < nQ; q++) {
      let s = 0;
      for (let j = 0; j < nKV; j++) {
        const w = out[3]![q * nKV + j]!;
        if (j > q) expect(w).toBe(0);
        s += w;
      }
      expect(s).toBeCloseTo(1, 4);
    }
  });
});
