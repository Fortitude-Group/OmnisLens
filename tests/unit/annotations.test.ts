import { describe, it, expect } from 'vitest';
import { parseAnnotation, workgroupProduct, sharedBytes } from '../../src/kernels/annotations.js';

import rmsnorm from '../../src/kernels/rmsnorm.wgsl?raw';
import rope from '../../src/kernels/rope.wgsl?raw';
import softmax from '../../src/kernels/softmax.wgsl?raw';
import swiglu from '../../src/kernels/swiglu.wgsl?raw';
import sampling from '../../src/kernels/sampling.wgsl?raw';
import matmulQ4 from '../../src/kernels/matmul_q4.wgsl?raw';
import matmulGemv from '../../src/kernels/matmul_gemv.wgsl?raw';
import attention from '../../src/kernels/attention.wgsl?raw';
import attentionWeights from '../../src/kernels/attention_weights.wgsl?raw';
import embedGather from '../../src/kernels/embed_gather.wgsl?raw';
import residualAdd from '../../src/kernels/residual_add.wgsl?raw';

// The WebGPU guaranteed floors (research R4) — every baseline kernel must fit these.
const INVOCATION_FLOOR = 256;
const SHARED_FLOOR = 16384;

const kernels: Record<string, string> = {
  rmsnorm,
  rope,
  softmax,
  swiglu,
  sampling,
  matmul_q4: matmulQ4,
  matmul_gemv: matmulGemv,
  attention,
  attention_weights: attentionWeights,
  embed_gather: embedGather,
  residual_add: residualAdd,
};

describe('kernel annotations', () => {
  for (const [name, source] of Object.entries(kernels)) {
    it(`${name} has a complete header within the WebGPU floor`, () => {
      const a = parseAnnotation(source);
      // @kernel id matches the filename.
      expect(a.kernel).toBe(name);
      // all required prose fields present and non-trivial.
      for (const field of ['summary', 'computes', 'eli5'] as const) {
        expect(a[field].length, `${name}.${field}`).toBeGreaterThan(3);
      }
      // stays within the guaranteed hardware floor.
      expect(workgroupProduct(a), `${name} workgroup`).toBeLessThanOrEqual(INVOCATION_FLOOR);
      expect(sharedBytes(a), `${name} shared`).toBeLessThanOrEqual(SHARED_FLOOR);
    });
  }

  it('throws on a header missing a required tag', () => {
    expect(() => parseAnnotation('// @kernel foo\n// @summary bar\n')).toThrow(/missing @/);
  });
});
