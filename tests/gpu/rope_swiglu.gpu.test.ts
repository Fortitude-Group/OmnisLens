import { describe, it, expect, beforeAll } from 'vitest';
import ropeWgsl from '../../src/kernels/rope.wgsl?raw';
import swigluWgsl from '../../src/kernels/swiglu.wgsl?raw';
import { getGpuDevice, runKernel, maxAbsDiff } from './harness.js';

let device: GPUDevice;
beforeAll(async () => {
  device = await getGpuDevice();
});

// --- RoPE reference (rotate-half) ---
function ropeRef(
  x: Float32Array,
  nTokens: number,
  nHeads: number,
  headDim: number,
  posOffset: number,
  theta: number,
): Float32Array {
  const y = new Float32Array(x.length);
  const half = headDim / 2;
  for (let t = 0; t < nTokens; t++) {
    const pos = posOffset + t;
    for (let h = 0; h < nHeads; h++) {
      const base = (t * nHeads + h) * headDim;
      for (let i = 0; i < half; i++) {
        const invFreq = Math.pow(theta, (-2 * i) / headDim);
        const angle = pos * invFreq;
        const c = Math.cos(angle);
        const s = Math.sin(angle);
        const x1 = x[base + i]!;
        const x2 = x[base + i + half]!;
        y[base + i] = x1 * c - x2 * s;
        y[base + i + half] = x2 * c + x1 * s;
      }
    }
  }
  return y;
}

function ropeParams(nTokens: number, nHeads: number, headDim: number, posOffset: number, theta: number) {
  const buf = new ArrayBuffer(32);
  const dv = new DataView(buf);
  dv.setUint32(0, nTokens, true);
  dv.setUint32(4, nHeads, true);
  dv.setUint32(8, headDim, true);
  dv.setUint32(12, posOffset, true);
  dv.setFloat32(16, theta, true);
  return new Uint8Array(buf);
}

describe('rope kernel', () => {
  it('matches the rotate-half reference (headDim 64, θ=1e6)', async () => {
    const nTokens = 5;
    const nHeads = 2;
    const headDim = 64;
    const theta = 1e6;
    const posOffset = 3;
    const x = new Float32Array(nTokens * nHeads * headDim);
    for (let i = 0; i < x.length; i++) x[i] = Math.sin(i * 0.031) - 0.2;

    const out = await runKernel(device, {
      code: ropeWgsl,
      bindings: [
        { kind: 'uniform', data: ropeParams(nTokens, nHeads, headDim, posOffset, theta) },
        { kind: 'in', data: x },
        { kind: 'out', length: x.length },
      ],
      dispatch: [Math.ceil((nTokens * nHeads * (headDim / 2)) / 64)],
    });

    const ref = ropeRef(x, nTokens, nHeads, headDim, posOffset, theta);
    expect(maxAbsDiff(out[2]!, ref)).toBeLessThan(1e-4);
  });
});

describe('swiglu kernel', () => {
  it('matches silu(gate)*up', async () => {
    const n = 4864 * 2; // two rows of the real intermediate width
    const gate = new Float32Array(n);
    const up = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      gate[i] = Math.sin(i * 0.05) * 3;
      up[i] = Math.cos(i * 0.02) * 2;
    }
    const ref = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const g = gate[i]!;
      ref[i] = (g / (1 + Math.exp(-g))) * up[i]!;
    }

    const out = await runKernel(device, {
      code: swigluWgsl,
      bindings: [
        { kind: 'uniform', data: new Uint32Array([n, 0, 0, 0]) },
        { kind: 'in', data: gate },
        { kind: 'in', data: up },
        { kind: 'out', length: n },
      ],
      dispatch: [Math.ceil(n / 256)],
    });

    expect(maxAbsDiff(out[3]!, ref)).toBeLessThan(1e-4);
  });
});
