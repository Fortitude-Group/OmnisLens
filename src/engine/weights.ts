// Runtime weight representation: GPU buffers grouped per layer. The loader (T012)
// builds this from the weight file; the engine consumes it. Tensor names in the file
// are the verbatim HF names (see convert.py); this store is the resolved GPU form.

import type { ModelConfig } from './types.js';

/** An int4 group-32 weight matrix [rows=N (output), cols=K (input)] on the GPU. */
export interface Int4Tensor {
  kind: 'int4';
  packed: GPUBuffer; // N * (K/8) u32 words
  scales: GPUBuffer; // N * (K/32) f32
  rows: number; // N (output channels)
  cols: number; // K (input dim), multiple of 32
}

/** A small full-precision vector (RMSNorm weight, projection bias). */
export interface F32Tensor {
  kind: 'f32';
  buffer: GPUBuffer;
  length: number;
}

export interface LayerWeights {
  inputNorm: F32Tensor;
  qProj: Int4Tensor;
  qBias: F32Tensor;
  kProj: Int4Tensor;
  kBias: F32Tensor;
  vProj: Int4Tensor;
  vBias: F32Tensor;
  oProj: Int4Tensor;
  postNorm: F32Tensor;
  gate: Int4Tensor;
  up: Int4Tensor;
  down: Int4Tensor;
}

export interface WeightStore {
  config: ModelConfig;
  embed: Int4Tensor; // [vocab, hidden]; tied → also the lm_head
  finalNorm: F32Tensor;
  layers: LayerWeights[];
}
