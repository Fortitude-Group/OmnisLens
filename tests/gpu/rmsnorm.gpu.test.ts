import { describe, it, expect, beforeAll } from 'vitest';
import rmsnormWgsl from '../../src/kernels/rmsnorm.wgsl?raw';
import { getGpuDevice, runKernel, maxAbsDiff } from './harness.js';

// CPU reference: RMSNorm per row.
function rmsnormRef(x: Float32Array, w: Float32Array, nRows: number, hidden: number, eps: number) {
  const y = new Float32Array(nRows * hidden);
  for (let r = 0; r < nRows; r++) {
    let sumSq = 0;
    for (let i = 0; i < hidden; i++) {
      const v = x[r * hidden + i]!;
      sumSq += v * v;
    }
    const inv = 1 / Math.sqrt(sumSq / hidden + eps);
    for (let i = 0; i < hidden; i++) {
      y[r * hidden + i] = x[r * hidden + i]! * inv * w[i]!;
    }
  }
  return y;
}

function paramsBuffer(hidden: number, nRows: number, eps: number): ArrayBuffer {
  const buf = new ArrayBuffer(16);
  const dv = new DataView(buf);
  dv.setUint32(0, hidden, true);
  dv.setUint32(4, nRows, true);
  dv.setFloat32(8, eps, true);
  return buf;
}

let device: GPUDevice;
beforeAll(async () => {
  device = await getGpuDevice();
});

describe('rmsnorm kernel', () => {
  const eps = 1e-6;

  it('matches the CPU reference on the real hidden size (896)', async () => {
    const hidden = 896;
    const nRows = 3;
    const x = new Float32Array(nRows * hidden);
    const w = new Float32Array(hidden);
    for (let i = 0; i < x.length; i++) x[i] = Math.sin(i * 0.017) * 2 - 0.3;
    for (let i = 0; i < w.length; i++) w[i] = 0.5 + 0.5 * Math.cos(i * 0.09);

    const out = await runKernel(device, {
      code: rmsnormWgsl,
      bindings: [
        { kind: 'uniform', data: new Uint8Array(paramsBuffer(hidden, nRows, eps)) },
        { kind: 'in', data: x },
        { kind: 'in', data: w },
        { kind: 'out', length: nRows * hidden },
      ],
      dispatch: [nRows],
    });

    const ref = rmsnormRef(x, w, nRows, hidden, eps);
    expect(maxAbsDiff(out[3]!, ref)).toBeLessThan(1e-4);
  });

  it('handles a hidden size not divisible by the workgroup size (900)', async () => {
    const hidden = 900; // 900 / 256 = 3.51 → exercises the strided tail
    const nRows = 2;
    const x = new Float32Array(nRows * hidden);
    const w = new Float32Array(hidden).fill(1);
    for (let i = 0; i < x.length; i++) x[i] = ((i * 37) % 11) - 5;

    const out = await runKernel(device, {
      code: rmsnormWgsl,
      bindings: [
        { kind: 'uniform', data: new Uint8Array(paramsBuffer(hidden, nRows, eps)) },
        { kind: 'in', data: x },
        { kind: 'in', data: w },
        { kind: 'out', length: nRows * hidden },
      ],
      dispatch: [nRows],
    });

    const ref = rmsnormRef(x, w, nRows, hidden, eps);
    expect(maxAbsDiff(out[3]!, ref)).toBeLessThan(1e-4);
  });
});
