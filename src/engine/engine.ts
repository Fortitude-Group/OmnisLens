// Public engine: load weights + tokeniser from URLs and stream generated tokens.
// Ties together device acquisition, the loader, the kernels, the tokeniser, and the
// greedy generation loop (contracts/engine-api.md; the load signature is extended to
// take the tokeniser file URLs the byte-level BPE needs).

import type {
  Engine,
  GenOptions,
  Token,
  ModelConfig,
  CapabilityReport,
  LoadOptions,
  DisplayToken,
} from './types.js';
import { EngineError } from './types.js';
import { acquireDevice, probeCapabilities } from './device.js';
import { loadWeightStore } from './loader.js';
import { Kernels } from './kernels.js';
import {
  generateGreedy,
  forward,
  createKVCache,
  destroyKVCache,
  type GenerateOptions,
} from './forward.js';
import { readbackF32 } from './buffers.js';
import type { WeightStore } from './weights.js';
import { BpeTokeniser } from '../tokeniser/bpe.js';
import { formatMessages, type ChatMessage } from '../tokeniser/chatml.js';

export { DEFAULT_SYSTEM } from '../tokeniser/chatml.js';

const SPECIAL_LABELS: Record<number, string> = {
  151643: '⟨eot⟩',
  151644: '⟨im_start⟩',
  151645: '⟨im_end⟩',
};

export { probeCapabilities } from './device.js';

export interface LoadUrls {
  weightsUrl: string;
  vocabUrl: string;
  mergesUrl: string;
}

// The weights (~350MB) are too big for the browser's HTTP cache to hold reliably, so
// we keep them in Cache Storage instead. That copy is shared across both pages and
// survives reloads, so the model downloads once per browser. Bump the version tag if
// the weight or tokeniser files ever change, to force a fresh fetch.
const MODEL_CACHE = 'fowgpu-model-v1';

async function openModelCache(): Promise<Cache | null> {
  try {
    if (typeof caches === 'undefined') return null;
    return await caches.open(MODEL_CACHE);
  } catch {
    return null; // storage blocked (private window, etc.); fall back to plain fetch
  }
}

async function readWithProgress(
  resp: Response,
  onFrac: ((frac: number) => void) | undefined,
): Promise<ArrayBuffer> {
  const total = Number(resp.headers.get('content-length') ?? 0);
  if (!resp.body || !total) return resp.arrayBuffer();

  const reader = resp.body.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onFrac?.(received / total);
  }
  const out = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out.buffer;
}

async function fetchWithProgress(
  url: string,
  onFrac: ((frac: number) => void) | undefined,
  signal: AbortSignal | undefined,
): Promise<ArrayBuffer> {
  const cache = await openModelCache();
  const hit = cache ? await cache.match(url).catch(() => undefined) : undefined;
  if (hit) return readWithProgress(hit, onFrac);

  let resp: Response;
  try {
    resp = await fetch(url, signal ? { signal } : {});
  } catch (e) {
    throw new EngineError('DOWNLOAD_FAILED', `fetch failed for ${url}`, e);
  }
  if (!resp.ok) throw new EngineError('DOWNLOAD_FAILED', `${resp.status} for ${url}`);
  const total = resp.headers.get('content-length');
  const buf = await readWithProgress(resp, onFrac);
  if (cache) {
    // Keep the bytes for the other page and future loads. Best-effort: a failed put
    // (over quota, blocked) must not stop the model from loading now.
    const headers = new Headers();
    if (total) headers.set('content-length', total);
    await cache.put(url, new Response(buf, { headers })).catch(() => {});
  }
  return buf;
}

async function fetchText(url: string): Promise<string> {
  const cache = await openModelCache();
  const hit = cache ? await cache.match(url).catch(() => undefined) : undefined;
  if (hit) return hit.text();

  const resp = await fetch(url);
  if (!resp.ok) throw new EngineError('DOWNLOAD_FAILED', `${resp.status} for ${url}`);
  if (cache) await cache.put(url, resp.clone()).catch(() => {});
  return resp.text();
}

/** Acquire a device, fetch + load weights and tokeniser, and return a ready Engine. */
export async function load(urls: LoadUrls, opts: LoadOptions = {}): Promise<Engine> {
  const { device } = await acquireDevice();

  const [weightsBuf, vocabTxt, mergesTxt] = await Promise.all([
    fetchWithProgress(urls.weightsUrl, (f) => opts.onProgress?.({ phase: 'download', frac: f }), opts.signal),
    fetchText(urls.vocabUrl),
    fetchText(urls.mergesUrl),
  ]);

  opts.onProgress?.({ phase: 'upload', frac: 0 });
  const weights = loadWeightStore(device, weightsBuf);
  const kernels = new Kernels(device);
  const tok = new BpeTokeniser({
    vocab: JSON.parse(vocabTxt) as Record<string, number>,
    merges: mergesTxt.split('\n').filter((l) => l && !l.startsWith('#')).map((l) => l.trim()),
  });
  const report = await probeCapabilities();
  opts.onProgress?.({ phase: 'upload', frac: 1 });
  return new EngineImpl(device, kernels, weights, tok, report);
}

class EngineImpl implements Engine {
  readonly config: ModelConfig;
  readonly capabilities: CapabilityReport;
  readonly eosTokenId: number;

  constructor(
    private readonly device: GPUDevice,
    private readonly kernels: Kernels,
    private readonly weights: WeightStore,
    private readonly tok: BpeTokeniser,
    capabilities: CapabilityReport,
  ) {
    this.config = weights.config;
    this.capabilities = capabilities;
    this.eosTokenId = weights.config.eosTokenId;
  }

  /** Teacher-forced total log-probability the model assigns to `answerIds` given
   *  `contextIds`. One prefill over the joined sequence; reads the answer-predicting
   *  rows. Used to measure causal influence by ablating context tokens. */
  async scoreAnswer(contextIds: number[], answerIds: number[]): Promise<number> {
    if (answerIds.length === 0 || contextIds.length === 0) return 0;
    const V = this.config.vocabSize;
    const seq = new Uint32Array(contextIds.length + answerIds.length);
    seq.set(contextIds, 0);
    seq.set(answerIds, contextIds.length);
    const kvDim = this.config.numKVHeads * this.config.headDim;
    const kv = createKVCache(this.device, kvDim, seq.length, this.config.numLayers);
    try {
      const res = forward(this.device, this.kernels, this.weights, seq, kv);
      const ansLen = answerIds.length;
      // Rows [ctxLen-1 .. seqLen-2] predict the answer tokens; contiguous at the tail.
      const firstRow = contextIds.length - 1;
      const rows = await readbackF32(this.device, res.logits, ansLen * V, firstRow * V);
      res.logits.destroy();
      res.hidden.destroy();
      res.free();
      let logp = 0;
      for (let k = 0; k < ansLen; k++) {
        const base = k * V;
        let max = -Infinity;
        for (let v = 0; v < V; v++) if (rows[base + v]! > max) max = rows[base + v]!;
        let sum = 0;
        for (let v = 0; v < V; v++) sum += Math.exp(rows[base + v]! - max);
        logp += rows[base + answerIds[k]!]! - (max + Math.log(sum));
      }
      return logp;
    } finally {
      destroyKVCache(kv);
    }
  }

  /** Build the ChatML context token ids for a prompt + system-prompt option. */
  private idsFor(prompt: string, system: string | null | undefined): number[] {
    const user: ChatMessage = { role: 'user', content: prompt };
    if (system === null) return formatMessages([user], this.tok, { defaultSystem: null });
    if (typeof system === 'string')
      return formatMessages([{ role: 'system', content: system }, user], this.tok, {
        defaultSystem: null,
      });
    return formatMessages([user], this.tok, {}); // undefined → Qwen default
  }

  contextTokens(prompt: string, opts: { system?: string | null } = {}): DisplayToken[] {
    const ids = this.idsFor(prompt, opts.system);
    return ids.map((id) => {
      const special = id >= 151643;
      const text = special ? (SPECIAL_LABELS[id] ?? `⟨${id}⟩`) : this.tok.decode([id]);
      return { id, text, special };
    });
  }

  async *generate(prompt: string, opts: GenOptions = {}): AsyncIterable<Token> {
    const ids = opts.raw ? this.tok.encode(prompt) : this.idsFor(prompt, opts.system);
    const promptIds = new Uint32Array(ids);
    const maxNew = opts.maxNewTokens ?? 256;

    let lastAttention: number[] | undefined;
    const genOpts: GenerateOptions =
      opts.captureAttentionLayer !== undefined
        ? {
            captureLayer: opts.captureAttentionLayer,
            onAttention: (w) => {
              lastAttention = w;
            },
            ...(opts.onPrefillAttention ? { onPrefillAttention: opts.onPrefillAttention } : {}),
          }
        : {};
    if (opts.repetitionPenalty !== undefined) genOpts.repetitionPenalty = opts.repetitionPenalty;

    const t0 = performance.now();
    let index = 0;
    let prevText = '';
    const generated: number[] = [];

    for await (const tokId of generateGreedy(
      this.device,
      this.kernels,
      this.weights,
      promptIds,
      maxNew,
      genOpts,
    )) {
      if (tokId === this.config.eosTokenId) break;
      generated.push(tokId);
      const text = this.tok.decode(generated);
      const delta = text.slice(prevText.length);
      prevText = text;
      const token: Token = { id: tokId, text: delta, index: index++, timeMs: performance.now() - t0 };
      if (lastAttention) token.attention = lastAttention;
      yield token;
    }
  }

  dispose(): void {
    this.device.destroy();
  }
}
