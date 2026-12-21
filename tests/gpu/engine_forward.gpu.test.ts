import { describe, it, expect, beforeAll } from 'vitest';
import { getGpuDevice, maxAbsDiff } from './harness.js';
import { quantizeInt4G32, dequantInt4G32 } from './int4.js';
import { storageBuffer, readbackF32 } from '../../src/engine/buffers.js';
import { Kernels } from '../../src/engine/kernels.js';
import { forward, createKVCache, sampleGreedy } from '../../src/engine/forward.js';
import type { ModelConfig } from '../../src/engine/types.js';
import type { WeightStore, Int4Tensor, F32Tensor, LayerWeights } from '../../src/engine/weights.js';

let device: GPUDevice;
let kernels: Kernels;
beforeAll(async () => {
  device = await getGpuDevice();
  kernels = new Kernels(device);
});

// Deterministic PRNG so the test is reproducible.
function mulberry32(seed: number) {
  let a = seed;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296 - 0.5;
  };
}

// Build an int4 GPU tensor from fp32 weights [N,K]; return it plus the dequantised
// values so the CPU reference uses identical numbers.
function makeInt4(w: Float32Array, N: number, K: number): { tensor: Int4Tensor; deq: Float32Array } {
  const q = quantizeInt4G32(w, N, K);
  const tensor: Int4Tensor = {
    kind: 'int4',
    packed: storageBuffer(device, q.packed),
    scales: storageBuffer(device, q.scales),
    rows: N,
    cols: K,
  };
  return { tensor, deq: dequantInt4G32(q, N, K) };
}
function makeF32(arr: Float32Array): F32Tensor {
  return { kind: 'f32', buffer: storageBuffer(device, arr), length: arr.length };
}

// --- CPU reference transformer (fp64) ---
function rmsnorm(x: number[], w: Float32Array, eps: number): number[] {
  let s = 0;
  for (const v of x) s += v * v;
  const inv = 1 / Math.sqrt(s / x.length + eps);
  return x.map((v, i) => v * inv * w[i]!);
}
function matvec(a: number[], W: Float32Array, N: number, K: number, bias: Float32Array | null): number[] {
  const out = new Array<number>(N);
  for (let n = 0; n < N; n++) {
    let acc = 0;
    for (let k = 0; k < K; k++) acc += a[k]! * W[n * K + k]!;
    out[n] = acc + (bias ? bias[n]! : 0);
  }
  return out;
}
function ropeInPlace(vec: number[], nHeads: number, headDim: number, pos: number, theta: number) {
  const half = headDim / 2;
  for (let h = 0; h < nHeads; h++) {
    const base = h * headDim;
    for (let i = 0; i < half; i++) {
      const inv = Math.pow(theta, (-2 * i) / headDim);
      const ang = pos * inv;
      const c = Math.cos(ang);
      const s = Math.sin(ang);
      const x1 = vec[base + i]!;
      const x2 = vec[base + i + half]!;
      vec[base + i] = x1 * c - x2 * s;
      vec[base + i + half] = x2 * c + x1 * s;
    }
  }
}

interface RefWeights {
  embed: Float32Array;
  finalNorm: Float32Array;
  layers: {
    inputNorm: Float32Array;
    qW: Float32Array;
    qB: Float32Array;
    kW: Float32Array;
    kB: Float32Array;
    vW: Float32Array;
    vB: Float32Array;
    oW: Float32Array;
    postNorm: Float32Array;
    gateW: Float32Array;
    upW: Float32Array;
    downW: Float32Array;
  }[];
}

function refForward(
  tokens: number[],
  w: RefWeights,
  c: ModelConfig,
): { hidden: number[][]; logits: number[][] } {
  const { hiddenSize: H, numHeads: QH, numKVHeads: KVH, headDim: HD, intermediateSize: IM, vocabSize: V } = c;
  const qDim = QH * HD;
  const kvDim = KVH * HD;
  const groupSize = QH / KVH;
  const scale = 1 / Math.sqrt(HD);

  const x = tokens.map((tok) => Array.from(w.embed.slice(tok * H, tok * H + H)));
  const kCache: number[][] = [];
  const vCache: number[][] = [];

  for (const L of w.layers) {
    const qAll: number[][] = [];
    for (let t = 0; t < tokens.length; t++) {
      const normed = rmsnorm(x[t]!, L.inputNorm, c.rmsNormEps);
      const q = matvec(normed, L.qW, qDim, H, L.qB);
      const k = matvec(normed, L.kW, kvDim, H, L.kB);
      const v = matvec(normed, L.vW, kvDim, H, L.vB);
      ropeInPlace(q, QH, HD, t, c.ropeTheta);
      ropeInPlace(k, KVH, HD, t, c.ropeTheta);
      qAll.push(q);
      kCache.push(k);
      vCache.push(v);
    }
    for (let t = 0; t < tokens.length; t++) {
      const attnOut = new Array<number>(qDim).fill(0);
      for (let h = 0; h < QH; h++) {
        const kvh = Math.floor(h / groupSize);
        const scores: number[] = [];
        let mx = -Infinity;
        for (let j = 0; j <= t; j++) {
          let s = 0;
          for (let i = 0; i < HD; i++) s += qAll[t]![h * HD + i]! * kCache[j]![kvh * HD + i]!;
          s *= scale;
          scores.push(s);
          mx = Math.max(mx, s);
        }
        let sum = 0;
        for (const s of scores) sum += Math.exp(s - mx);
        for (let i = 0; i < HD; i++) {
          let acc = 0;
          for (let j = 0; j <= t; j++) acc += (Math.exp(scores[j]! - mx) / sum) * vCache[j]![kvh * HD + i]!;
          attnOut[h * HD + i] = acc;
        }
      }
      const o = matvec(attnOut, L.oW, H, qDim, null);
      for (let i = 0; i < H; i++) x[t]![i] = x[t]![i]! + o[i]!;
      const normed2 = rmsnorm(x[t]!, L.postNorm, c.rmsNormEps);
      const gate = matvec(normed2, L.gateW, IM, H, null);
      const up = matvec(normed2, L.upW, IM, H, null);
      const hAct = gate.map((g, i) => (g / (1 + Math.exp(-g))) * up[i]!);
      const down = matvec(hAct, L.downW, H, IM, null);
      for (let i = 0; i < H; i++) x[t]![i] = x[t]![i]! + down[i]!;
    }
    // reset caches per layer (they are layer-local here)
    kCache.length = 0;
    vCache.length = 0;
  }

  const hidden = x.map((xt) => xt.slice());
  const logits = x.map((xt) => {
    const nf = rmsnorm(xt, w.finalNorm, c.rmsNormEps);
    return matvec(nf, w.embed, V, H, null);
  });
  return { hidden, logits };
}

async function buildAndRun(
  numLayers: number,
  zero: 'none' | 'attn' | 'mlp' = 'none',
): Promise<{ maxDiff: number; hiddenDiff: number; gpuArg: number; refArg: number }> {
    const config: ModelConfig = {
      hiddenSize: 32,
      numLayers,
      numHeads: 4,
      numKVHeads: 2,
      headDim: 8,
      intermediateSize: 64,
      vocabSize: 48,
      maxContext: 64,
      ropeTheta: 1e6,
      rmsNormEps: 1e-6,
      qkvBias: true,
      tiedEmbeddings: true,
      eosTokenId: 47,
    };
    const rnd = mulberry32(12345);
    const rw = (n: number) => {
      const a = new Float32Array(n);
      for (let i = 0; i < n; i++) a[i] = rnd();
      return a;
    };
    const { hiddenSize: H, numHeads: QH, numKVHeads: KVH, headDim: HD, intermediateSize: IM, vocabSize: V } = config;
    const qDim = QH * HD;
    const kvDim = KVH * HD;

    // Build GPU store + parallel dequantised ref weights.
    const embed = makeInt4(rw(V * H), V, H);
    const finalNorm = rw(H).map((v) => v + 1) as Float32Array;
    const refLayers: RefWeights['layers'] = [];
    const gpuLayers: LayerWeights[] = [];
    for (let l = 0; l < config.numLayers; l++) {
      const inputNorm = rw(H).map((v) => v + 1) as Float32Array;
      const postNorm = rw(H).map((v) => v + 1) as Float32Array;
      const qW = makeInt4(rw(qDim * H), qDim, H);
      const kW = makeInt4(rw(kvDim * H), kvDim, H);
      const vW = makeInt4(rw(kvDim * H), kvDim, H);
      const oW = makeInt4(zero === 'attn' ? new Float32Array(H * qDim) : rw(H * qDim), H, qDim);
      const gateW = makeInt4(rw(IM * H), IM, H);
      const upW = makeInt4(rw(IM * H), IM, H);
      const downW = makeInt4(zero === 'mlp' ? new Float32Array(H * IM) : rw(H * IM), H, IM);
      const qB = rw(qDim);
      const kB = rw(kvDim);
      const vB = rw(kvDim);
      gpuLayers.push({
        inputNorm: makeF32(inputNorm),
        qProj: qW.tensor,
        qBias: makeF32(qB),
        kProj: kW.tensor,
        kBias: makeF32(kB),
        vProj: vW.tensor,
        vBias: makeF32(vB),
        oProj: oW.tensor,
        postNorm: makeF32(postNorm),
        gate: gateW.tensor,
        up: upW.tensor,
        down: downW.tensor,
      });
      refLayers.push({
        inputNorm,
        qW: qW.deq,
        qB,
        kW: kW.deq,
        kB,
        vW: vW.deq,
        vB,
        oW: oW.deq,
        postNorm,
        gateW: gateW.deq,
        upW: upW.deq,
        downW: downW.deq,
      });
    }

    const store: WeightStore = {
      config,
      embed: embed.tensor,
      finalNorm: makeF32(finalNorm),
      layers: gpuLayers,
    };
    const refWeights: RefWeights = { embed: embed.deq, finalNorm, layers: refLayers };

    const tokens = [5, 12, 7, 30, 2];
    const kv = createKVCache(device, kvDim, config.maxContext, config.numLayers);
    const res = forward(device, kernels, store, new Uint32Array(tokens), kv);
    const gpuLogits = await readbackF32(device, res.logits, tokens.length * V);
    const gpuHidden = await readbackF32(device, res.hidden, tokens.length * H);
    const gpuArg = await sampleGreedy(device, kernels, res.logits, V, tokens.length - 1);
    res.logits.destroy();
    res.hidden.destroy();
    res.free();

    const ref = refForward(tokens, refWeights, config);
    const flatRefLogits = new Float32Array(tokens.length * V);
    for (let t = 0; t < tokens.length; t++) for (let n = 0; n < V; n++) flatRefLogits[t * V + n] = ref.logits[t]![n]!;
    const flatRefHidden = new Float32Array(tokens.length * H);
    for (let t = 0; t < tokens.length; t++) for (let n = 0; n < H; n++) flatRefHidden[t * H + n] = ref.hidden[t]![n]!;

    const lastRowRef = ref.logits[tokens.length - 1]!;
    let refArg = 0;
    for (let n = 1; n < V; n++) if (lastRowRef[n]! > lastRowRef[refArg]!) refArg = n;

    return {
      maxDiff: maxAbsDiff(gpuLogits, flatRefLogits),
      hiddenDiff: maxAbsDiff(gpuHidden, flatRefHidden),
      gpuArg,
      refArg,
    };
}

describe('engine forward pass (tiny model vs CPU reference)', () => {
  for (const nLayers of [0, 1, 2]) {
    it(`prefill logits match the CPU reference (${nLayers} layers)`, async () => {
      const { maxDiff, hiddenDiff, gpuArg, refArg } = await buildAndRun(nLayers);
      expect(hiddenDiff, 'hidden state').toBeLessThan(2e-2);
      expect(maxDiff, 'logits').toBeLessThan(2e-2);
      expect(gpuArg, 'greedy argmax').toBe(refArg);
    });
  }
});
