// The transformer forward pass: wires the kernels into a 24-layer Qwen2 forward and
// the autoregressive generation loop (tasks T025–T026). One command encoder per
// forward; each kernel dispatch is its own compute pass (automatic barriers).

import { Kernels } from './kernels.js';
import type { WeightStore, Int4Tensor, F32Tensor } from './weights.js';
import { emptyStorage, uniformBuffer, storageBuffer, readbackF32 } from './buffers.js';

const ceil = (a: number, b: number) => Math.ceil(a / b);

export interface KVCache {
  k: GPUBuffer[]; // one buffer per layer
  v: GPUBuffer[];
  maxSeq: number;
  kvDim: number;
  length: number;
}

export function createKVCache(
  device: GPUDevice,
  kvDim: number,
  maxSeq: number,
  numLayers: number,
): KVCache {
  const k: GPUBuffer[] = [];
  const v: GPUBuffer[] = [];
  for (let i = 0; i < numLayers; i++) {
    k.push(emptyStorage(device, maxSeq * kvDim * 4, GPUBufferUsage.COPY_DST));
    v.push(emptyStorage(device, maxSeq * kvDim * 4, GPUBufferUsage.COPY_DST));
  }
  return { k, v, maxSeq, kvDim, length: 0 };
}

/** Free every per-layer cache buffer. */
export function destroyKVCache(kv: KVCache): void {
  kv.k.forEach((b) => b.destroy());
  kv.v.forEach((b) => b.destroy());
}

export interface ForwardResult {
  logits: GPUBuffer; // [nQ, vocab]
  hidden: GPUBuffer; // [nQ, hidden] — residual stream after the final norm's input (pre-norm)
  nQ: number;
  attnWeights?: GPUBuffer; // [nQ, nKV] head-averaged weights for captureLayer, if set
  attnNKV?: number;
  free: () => void;
}

/** Run one forward over `tokenIds`, appending K/V to `kv`. Returns the logits buffer.
 *  If `captureLayer` is set, also exports that layer's head-averaged attention weights. */
export function forward(
  device: GPUDevice,
  kernels: Kernels,
  weights: WeightStore,
  tokenIds: Uint32Array,
  kv: KVCache,
  captureLayer?: number,
): ForwardResult {
  const c = weights.config;
  const nQ = tokenIds.length;
  const H = c.hiddenSize;
  const QH = c.numHeads;
  const KVH = c.numKVHeads;
  const HD = c.headDim;
  const IM = c.intermediateSize;
  const V = c.vocabSize;
  const qDim = QH * HD;
  const kvDim = KVH * HD;
  const pastLen = kv.length;
  const nKV = pastLen + nQ;

  const trash: GPUBuffer[] = [];
  const tmp = (bytes: number, usage: GPUBufferUsageFlags = 0) => {
    const b = emptyStorage(device, bytes, usage);
    trash.push(b);
    return b;
  };
  const uni = (arr: ArrayBufferView) => {
    const b = uniformBuffer(device, arr);
    trash.push(b);
    return b;
  };
  const dummyBias = tmp(4); // bound where a projection has no bias (never read)

  const enc = device.createCommandEncoder();

  const rmsnorm = (x: GPUBuffer, w: F32Tensor, out: GPUBuffer) =>
    kernels.dispatch(
      enc,
      'rmsnorm',
      [uni(paramRms(H, nQ, c.rmsNormEps)), x, w.buffer, out],
      [nQ],
    );
  const matmul = (
    a: GPUBuffer,
    w: Int4Tensor,
    bias: F32Tensor | null,
    out: GPUBuffer,
    M: number,
    N: number,
    K: number,
  ) =>
    kernels.dispatch(
      enc,
      'matmul_q4',
      [
        uni(new Uint32Array([M, N, K, bias ? 1 : 0])),
        a,
        w.packed,
        w.scales,
        bias ? bias.buffer : dummyBias,
        out,
      ],
      [ceil(N, 16), ceil(M, 16)],
    );
  const rope = (src: GPUBuffer, out: GPUBuffer, heads: number) =>
    kernels.dispatch(
      enc,
      'rope',
      [uni(paramRope(nQ, heads, HD, pastLen, c.ropeTheta)), src, out],
      [ceil(nQ * heads * (HD / 2), 64)],
    );
  const residual = (x: GPUBuffer, y: GPUBuffer, n: number) =>
    kernels.dispatch(enc, 'residual_add', [uni(new Uint32Array([n, 0, 0, 0])), x, y], [ceil(n, 256)]);

  // Embedding lookup → residual stream x.
  const tokBuf = storageBuffer(device, tokenIds);
  trash.push(tokBuf);
  const x = emptyStorage(device, nQ * H * 4, GPUBufferUsage.COPY_SRC); // residual stream (returned)
  kernels.dispatch(
    enc,
    'embed_gather',
    [uni(new Uint32Array([nQ, H, 0, 0])), tokBuf, weights.embed.packed, weights.embed.scales, x],
    [ceil(nQ * H, 64)],
  );

  // Scratch reused across layers.
  const normed = tmp(nQ * H * 4);
  const q = tmp(nQ * qDim * 4);
  const k = tmp(nQ * kvDim * 4);
  const vv = tmp(nQ * kvDim * 4, GPUBufferUsage.COPY_SRC);
  const qR = tmp(nQ * qDim * 4);
  const kR = tmp(nQ * kvDim * 4, GPUBufferUsage.COPY_SRC);
  const attnOut = tmp(nQ * qDim * 4);
  const oProj = tmp(nQ * H * 4);
  const normed2 = tmp(nQ * H * 4);
  const gate = tmp(nQ * IM * 4);
  const up = tmp(nQ * IM * 4);
  const hAct = tmp(nQ * IM * 4);
  const down = tmp(nQ * H * 4);
  const attnBuf =
    captureLayer !== undefined
      ? emptyStorage(device, nQ * nKV * 4, GPUBufferUsage.COPY_SRC)
      : null;

  weights.layers.forEach((L, li) => {
    const kCache = kv.k[li]!;
    const vCache = kv.v[li]!;
    rmsnorm(x, L.inputNorm, normed);
    matmul(normed, L.qProj, L.qBias, q, nQ, qDim, H);
    matmul(normed, L.kProj, L.kBias, k, nQ, kvDim, H);
    matmul(normed, L.vProj, L.vBias, vv, nQ, kvDim, H);
    rope(q, qR, QH);
    rope(k, kR, KVH);
    // Append roped K and (unrotated) V to this layer's cache at the current position.
    enc.copyBufferToBuffer(kR, 0, kCache, pastLen * kvDim * 4, nQ * kvDim * 4);
    enc.copyBufferToBuffer(vv, 0, vCache, pastLen * kvDim * 4, nQ * kvDim * 4);
    kernels.dispatch(
      enc,
      'attention',
      [uni(new Uint32Array([nQ, nKV, QH, KVH, HD, pastLen, 0, 0])), qR, kCache, vCache, attnOut],
      [ceil(nQ * QH, 64)],
    );
    if (attnBuf && li === captureLayer) {
      kernels.dispatch(
        enc,
        'attention_weights',
        [uni(new Uint32Array([nQ, nKV, QH, KVH, HD, pastLen, 0, 0])), qR, kCache, attnBuf],
        [ceil(nQ, 64)],
      );
    }
    matmul(attnOut, L.oProj, null, oProj, nQ, H, qDim);
    residual(x, oProj, nQ * H);
    rmsnorm(x, L.postNorm, normed2);
    matmul(normed2, L.gate, null, gate, nQ, IM, H);
    matmul(normed2, L.up, null, up, nQ, IM, H);
    kernels.dispatch(enc, 'swiglu', [uni(new Uint32Array([nQ * IM, 0, 0, 0])), gate, up, hAct], [
      ceil(nQ * IM, 256),
    ]);
    matmul(hAct, L.down, null, down, nQ, H, IM);
    residual(x, down, nQ * H);
  });

  const normedF = tmp(nQ * H * 4);
  rmsnorm(x, weights.finalNorm, normedF);
  const logits = emptyStorage(device, nQ * V * 4, GPUBufferUsage.COPY_SRC);
  matmul(normedF, weights.embed, null, logits, nQ, V, H);

  device.queue.submit([enc.finish()]);
  kv.length = nKV;
  const result: ForwardResult = {
    logits,
    hidden: x,
    nQ,
    free: () => trash.forEach((b) => b.destroy()),
  };
  if (attnBuf) {
    result.attnWeights = attnBuf;
    result.attnNKV = nKV;
  }
  return result;
}

function paramRms(hidden: number, nRows: number, eps: number): ArrayBufferView {
  const buf = new ArrayBuffer(16);
  const dv = new DataView(buf);
  dv.setUint32(0, hidden, true);
  dv.setUint32(4, nRows, true);
  dv.setFloat32(8, eps, true);
  return new Uint8Array(buf);
}

function paramRope(
  nTokens: number,
  nHeads: number,
  headDim: number,
  posOffset: number,
  theta: number,
): ArrayBufferView {
  const buf = new ArrayBuffer(32);
  const dv = new DataView(buf);
  dv.setUint32(0, nTokens, true);
  dv.setUint32(4, nHeads, true);
  dv.setUint32(8, headDim, true);
  dv.setUint32(12, posOffset, true);
  dv.setFloat32(16, theta, true);
  return new Uint8Array(buf);
}

/**
 * Greedy autoregressive generation: prefill the prompt, then decode one token at a
 * time (feeding only the new token; the per-layer KV cache carries the rest). Yields
 * each generated token id; stops at EOS or maxNewTokens.
 */
export interface GenerateOptions {
  /** Capture head-averaged attention weights from this layer (0..numLayers-1). */
  captureLayer?: number;
  /** Called with the attention weights (over the whole context) for each token. */
  onAttention?: (weights: number[]) => void;
  /** Called once after the prefill pass with the full [nQ x nKV] head-averaged matrix. */
  onPrefillAttention?: (rows: number[][], n: number) => void;
  /** Greedy repetition penalty (CTRL-style) over already-generated tokens; 1 = off.
   *  Keeps decoding deterministic while stopping small-model repetition loops. */
  repetitionPenalty?: number;
}

/** Argmax of a logits row after down-weighting tokens already generated. */
function argmaxPenalized(row: Float32Array, seen: Set<number>, penalty: number): number {
  for (const id of seen) {
    const v = row[id]!;
    row[id] = v > 0 ? v / penalty : v * penalty;
  }
  let best = 0;
  let bestV = -Infinity;
  for (let i = 0; i < row.length; i++) {
    if (row[i]! > bestV) {
      bestV = row[i]!;
      best = i;
    }
  }
  return best;
}

export async function* generateGreedy(
  device: GPUDevice,
  kernels: Kernels,
  weights: WeightStore,
  promptIds: Uint32Array,
  maxNewTokens: number,
  opts: GenerateOptions = {},
): AsyncGenerator<number> {
  const c = weights.config;
  const kvDim = c.numKVHeads * c.headDim;
  const kv = createKVCache(device, kvDim, c.maxContext, c.numLayers);
  const penalty = opts.repetitionPenalty ?? 1;
  const seen = new Set<number>();
  try {
    let ids = promptIds;
    for (let step = 0; step < maxNewTokens; step++) {
      const res = forward(device, kernels, weights, ids, kv, opts.captureLayer);
      let tok: number;
      if (penalty !== 1 && seen.size) {
        // Penalise repeats on the CPU: read the next-token row, down-weight seen ids, argmax.
        const row = await readbackF32(device, res.logits, c.vocabSize, (res.nQ - 1) * c.vocabSize);
        tok = argmaxPenalized(row, seen, penalty);
      } else {
        tok = await sampleGreedy(device, kernels, res.logits, c.vocabSize, res.nQ - 1);
      }
      seen.add(tok);
      if ((opts.onAttention || opts.onPrefillAttention) && res.attnWeights && res.attnNKV) {
        const nKV = res.attnNKV;
        const all = await readbackF32(device, res.attnWeights, res.nQ * nKV);
        if (opts.onAttention) {
          // The last query row's weights over the whole context so far.
          const start = (res.nQ - 1) * nKV;
          opts.onAttention(Array.from(all.slice(start, start + nKV)));
        }
        // On the prefill pass nQ spans the whole prompt, so this is the full
        // prompt-vs-prompt attention matrix. Later steps feed one token (nQ === 1).
        if (opts.onPrefillAttention && step === 0 && res.nQ > 1) {
          const rows: number[][] = [];
          for (let q = 0; q < res.nQ; q++) rows.push(Array.from(all.slice(q * nKV, q * nKV + nKV)));
          opts.onPrefillAttention(rows, nKV);
        }
      }
      res.attnWeights?.destroy();
      res.logits.destroy();
      res.hidden.destroy();
      res.free();
      yield tok;
      if (tok === c.eosTokenId) break;
      ids = new Uint32Array([tok]); // decode: only the new token, cache carries history
    }
  } finally {
    destroyKVCache(kv);
  }
}

/** Greedy argmax over the logits of query row `row`. Returns the token id. */
export async function sampleGreedy(
  device: GPUDevice,
  kernels: Kernels,
  logits: GPUBuffer,
  vocab: number,
  row: number,
): Promise<number> {
  const out = emptyStorage(device, 4, GPUBufferUsage.COPY_SRC);
  const params = uniformBuffer(device, new Uint32Array([vocab, row * vocab, 0, 0]));
  const enc = device.createCommandEncoder();
  kernels.dispatch(enc, 'sampling', [params, logits, out], [1]);
  device.queue.submit([enc.finish()]);
  const arr = await readbackF32(device, out, 1);
  out.destroy();
  params.destroy();
  return Math.round(arr[0]!);
}
