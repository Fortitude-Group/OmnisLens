// Weight-file loader (task T012): parses the FOWGPU01 format that convert.py emits
// (contracts/weight-format.md) and builds the GPU-resident WeightStore the engine
// consumes. Tensor names are verbatim HF names.

import type { ModelConfig } from './types.js';
import { EngineError } from './types.js';
import type { WeightStore, Int4Tensor, F32Tensor, LayerWeights } from './weights.js';
import { storageBuffer, checkBindingSize } from './buffers.js';

const MAGIC = 'FOWGPU01';
const SUPPORTED_MAJOR = 1;

interface TensorInfo {
  name: string;
  shape: number[];
  dtype: 'int4-g32' | 'fp16';
  dataOffset: number;
  dataBytes: number;
  scaleOffset?: number;
  scaleBytes?: number;
  groupSize?: number;
}

interface Manifest {
  formatVersion: string;
  quant: string;
  config: ModelConfig;
  tensors: TensorInfo[];
}

export interface ParsedWeights {
  manifest: Manifest;
  dataStart: number;
  buffer: ArrayBuffer;
}

const align16 = (n: number) => Math.ceil(n / 16) * 16;

/** fp16 (IEEE half) → f32. */
function halfToFloat(h: number): number {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 0x1f) return f ? NaN : (s ? -1 : 1) * Infinity;
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

function fp16ToF32(dv: DataView, byteOffset: number, count: number): Float32Array {
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) out[i] = halfToFloat(dv.getUint16(byteOffset + i * 2, true));
  return out;
}

/** Parse the container header + manifest (no GPU work). */
export function parseWeightsFile(buffer: ArrayBuffer): ParsedWeights {
  const dv = new DataView(buffer);
  const magic = new TextDecoder().decode(new Uint8Array(buffer, 0, 8));
  if (magic !== MAGIC) {
    throw new EngineError('FORMAT_VERSION', `bad magic "${magic}" (expected ${MAGIC})`);
  }
  const headerLen = dv.getUint32(8, true);
  const manifestBytes = new Uint8Array(buffer, 12, headerLen);
  const manifest = JSON.parse(new TextDecoder().decode(manifestBytes)) as Manifest;
  const major = Number(manifest.formatVersion.split('.')[0]);
  if (major !== SUPPORTED_MAJOR) {
    throw new EngineError(
      'FORMAT_VERSION',
      `weight format ${manifest.formatVersion} not supported (need ${SUPPORTED_MAJOR}.x)`,
    );
  }
  const dataStart = align16(12 + headerLen);
  return { manifest, dataStart, buffer };
}

/** Load a weight file into GPU buffers, grouped per layer. */
export function loadWeightStore(device: GPUDevice, buffer: ArrayBuffer): WeightStore {
  const { manifest, dataStart } = parseWeightsFile(buffer);
  const dv = new DataView(buffer);
  const byName = new Map<string, TensorInfo>();
  for (const t of manifest.tensors) byName.set(t.name, t);
  const maxBinding = device.limits.maxStorageBufferBindingSize;

  const int4 = (name: string): Int4Tensor => {
    const t = byName.get(name);
    if (!t || t.dtype !== 'int4-g32') throw new EngineError('FORMAT_VERSION', `missing int4 tensor ${name}`);
    checkBindingSize(t.dataBytes, maxBinding, name);
    const packedBytes = new Uint8Array(buffer, dataStart + t.dataOffset, t.dataBytes);
    const scales = fp16ToF32(dv, dataStart + t.scaleOffset!, t.scaleBytes! / 2);
    return {
      kind: 'int4',
      packed: storageBuffer(device, packedBytes),
      scales: storageBuffer(device, scales),
      rows: t.shape[0]!,
      cols: t.shape[1]!,
    };
  };
  const f32 = (name: string): F32Tensor => {
    const t = byName.get(name);
    if (!t || t.dtype !== 'fp16') throw new EngineError('FORMAT_VERSION', `missing fp16 tensor ${name}`);
    const arr = fp16ToF32(dv, dataStart + t.dataOffset, t.dataBytes / 2);
    return { kind: 'f32', buffer: storageBuffer(device, arr), length: arr.length };
  };

  const config = manifest.config;
  const layers: LayerWeights[] = [];
  for (let i = 0; i < config.numLayers; i++) {
    const p = `model.layers.${i}.`;
    layers.push({
      inputNorm: f32(p + 'input_layernorm.weight'),
      qProj: int4(p + 'self_attn.q_proj.weight'),
      qBias: f32(p + 'self_attn.q_proj.bias'),
      kProj: int4(p + 'self_attn.k_proj.weight'),
      kBias: f32(p + 'self_attn.k_proj.bias'),
      vProj: int4(p + 'self_attn.v_proj.weight'),
      vBias: f32(p + 'self_attn.v_proj.bias'),
      oProj: int4(p + 'self_attn.o_proj.weight'),
      postNorm: f32(p + 'post_attention_layernorm.weight'),
      gate: int4(p + 'mlp.gate_proj.weight'),
      up: int4(p + 'mlp.up_proj.weight'),
      down: int4(p + 'mlp.down_proj.weight'),
    });
  }

  return {
    config,
    embed: int4('model.embed_tokens.weight'),
    finalNorm: f32('model.norm.weight'),
    layers,
  };
}
