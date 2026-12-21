import { describe, it, expect, beforeAll } from 'vitest';
import attnWgsl from '../../src/kernels/attention.wgsl?raw';
import { getGpuDevice, runKernel, maxAbsDiff } from './harness.js';

let device: GPUDevice;
beforeAll(async () => {
  device = await getGpuDevice();
});

// CPU reference: causal GQA attention with standard (stable) softmax.
function attnRef(
  Q: Float32Array,
  K: Float32Array,
  V: Float32Array,
  nQ: number,
  nKV: number,
  nQHeads: number,
  nKVHeads: number,
  d: number,
  qPosOffset: number,
): Float32Array {
  const O = new Float32Array(nQ * nQHeads * d);
  const groupSize = nQHeads / nKVHeads;
  const scale = 1 / Math.sqrt(d);
  for (let qt = 0; qt < nQ; qt++) {
    const absPos = qPosOffset + qt;
    const jMax = Math.min(absPos, nKV - 1);
    for (let qh = 0; qh < nQHeads; qh++) {
      const kvh = Math.floor(qh / groupSize);
      const qBase = (qt * nQHeads + qh) * d;
      const scores: number[] = [];
      let mx = -Infinity;
      for (let j = 0; j <= jMax; j++) {
        const kBase = (j * nKVHeads + kvh) * d;
        let s = 0;
        for (let i = 0; i < d; i++) s += Q[qBase + i]! * K[kBase + i]!;
        s *= scale;
        scores.push(s);
        mx = Math.max(mx, s);
      }
      let sum = 0;
      for (const s of scores) sum += Math.exp(s - mx);
      for (let i = 0; i < d; i++) {
        let acc = 0;
        for (let j = 0; j <= jMax; j++) {
          const vBase = (j * nKVHeads + kvh) * d;
          acc += (Math.exp(scores[j]! - mx) / sum) * V[vBase + i]!;
        }
        O[qBase + i] = acc;
      }
    }
  }
  return O;
}

function params(
  nQ: number,
  nKV: number,
  nQHeads: number,
  nKVHeads: number,
  d: number,
  qPosOffset: number,
) {
  return new Uint32Array([nQ, nKV, nQHeads, nKVHeads, d, qPosOffset, 0, 0]);
}

async function run(
  Q: Float32Array,
  K: Float32Array,
  V: Float32Array,
  nQ: number,
  nKV: number,
  nQHeads: number,
  nKVHeads: number,
  d: number,
  qPosOffset: number,
) {
  const out = await runKernel(device, {
    code: attnWgsl,
    bindings: [
      { kind: 'uniform', data: params(nQ, nKV, nQHeads, nKVHeads, d, qPosOffset) },
      { kind: 'in', data: Q },
      { kind: 'in', data: K },
      { kind: 'in', data: V },
      { kind: 'out', length: nQ * nQHeads * d },
    ],
    dispatch: [Math.ceil((nQ * nQHeads) / 64)],
  });
  const ref = attnRef(Q, K, V, nQ, nKV, nQHeads, nKVHeads, d, qPosOffset);
  return { got: out[4]!, ref };
}

function fill(n: number, f: (i: number) => number) {
  const a = new Float32Array(n);
  for (let i = 0; i < n; i++) a[i] = f(i);
  return a;
}

describe('attention kernel', () => {
  it('prefill, causal, GQA group 2 (small headDim)', async () => {
    const nQ = 4,
      nKV = 4,
      nQHeads = 2,
      nKVHeads = 1,
      d = 8;
    const Q = fill(nQ * nQHeads * d, (i) => Math.sin(i * 0.1));
    const K = fill(nKV * nKVHeads * d, (i) => Math.cos(i * 0.07));
    const V = fill(nKV * nKVHeads * d, (i) => Math.sin(i * 0.05) - 0.2);
    const { got, ref } = await run(Q, K, V, nQ, nKV, nQHeads, nKVHeads, d, 0);
    expect(maxAbsDiff(got, ref)).toBeLessThan(1e-5);
  });

  it('decode step (nQ=1) attending the whole cache', async () => {
    const nQ = 1,
      nKV = 6,
      nQHeads = 2,
      nKVHeads = 1,
      d = 8;
    const Q = fill(nQ * nQHeads * d, (i) => Math.cos(i * 0.2));
    const K = fill(nKV * nKVHeads * d, (i) => Math.sin(i * 0.03));
    const V = fill(nKV * nKVHeads * d, (i) => Math.cos(i * 0.04));
    const { got, ref } = await run(Q, K, V, nQ, nKV, nQHeads, nKVHeads, d, nKV - 1);
    expect(maxAbsDiff(got, ref)).toBeLessThan(1e-5);
  });

  it('real GQA shape (14 query : 2 KV heads, headDim 64)', async () => {
    const nQ = 5,
      nKV = 5,
      nQHeads = 14,
      nKVHeads = 2,
      d = 64;
    const Q = fill(nQ * nQHeads * d, (i) => Math.sin(i * 0.001) * 0.5);
    const K = fill(nKV * nKVHeads * d, (i) => Math.cos(i * 0.002) * 0.5);
    const V = fill(nKV * nKVHeads * d, (i) => Math.sin(i * 0.0015));
    const { got, ref } = await run(Q, K, V, nQ, nKV, nQHeads, nKVHeads, d, 0);
    expect(maxAbsDiff(got, ref)).toBeLessThan(1e-4);
  });
});
