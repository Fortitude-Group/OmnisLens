import { describe, it, expect, beforeAll } from 'vitest';
import { getGpuDevice } from './harness.js';
import { loadWeightStore } from '../../src/engine/loader.js';
import { Kernels } from '../../src/engine/kernels.js';
import { generateGreedy } from '../../src/engine/forward.js';
import type { WeightStore } from '../../src/engine/weights.js';
import { BpeTokeniser } from '../../src/tokeniser/bpe.js';
import { formatMessages, EOS_TOKEN_ID } from '../../src/tokeniser/chatml.js';

// End-to-end on the REAL Qwen2.5-0.5B int4 weights produced by convert.py.
// Skips cleanly if the weights aren't present (they're gitignored / machine-local).
// Served to the headless-headed browser via Vite's /@fs/ path.

declare const __REPO_ROOT__: string;
const WEIGHTS_FS = `/@fs/${__REPO_ROOT__}/weights/weights.int4.bin`;
const HF = 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main';

let device: GPUDevice;
let kernels: Kernels;
let weights: WeightStore | null = null;
let tok: BpeTokeniser | null = null;

beforeAll(async () => {
  device = await getGpuDevice();
  kernels = new Kernels(device);
  try {
    const resp = await fetch(WEIGHTS_FS);
    if (!resp.ok) return;
    const buf = await resp.arrayBuffer();
    weights = loadWeightStore(device, buf);
    const [vocab, merges] = await Promise.all([
      fetch(`${HF}/vocab.json`).then((r) => r.json()),
      fetch(`${HF}/merges.txt`).then((r) => r.text()),
    ]);
    tok = new BpeTokeniser({
      vocab: vocab as Record<string, number>,
      merges: (merges as string).split('\n').filter((l) => l && !l.startsWith('#')).map((l) => l.trim()),
    });
  } catch {
    weights = null;
  }
}, 120000);

async function gen(prompt: string, maxNew: number): Promise<{ ids: number[]; text: string }> {
  const promptIds = new Uint32Array(formatMessages([{ role: 'user', content: prompt }], tok!));
  const ids: number[] = [];
  for await (const t of generateGreedy(device, kernels, weights!, promptIds, maxNew)) {
    if (t === EOS_TOKEN_ID) break;
    ids.push(t);
  }
  return { ids, text: tok!.decode(ids) };
}

describe('real Qwen2.5-0.5B int4 (end to end)', () => {
  it('generates coherent, deterministic greedy text', async () => {
    if (!weights || !tok) {
      console.warn('[skip] real weights not found at dist/weights/weights.int4.bin — run convert.py');
      return;
    }
    const prompt = 'What is the capital of France? Answer in one word.';
    const a = await gen(prompt, 12);
    console.log(`[real model] "${prompt}" -> "${a.text}"`);

    expect(a.ids.length).toBeGreaterThan(0);
    // The greedy answer to this prompt should mention Paris.
    expect(a.text.toLowerCase()).toContain('paris');

    // Greedy is deterministic: a second run yields identical tokens.
    const b = await gen(prompt, 12);
    expect(b.ids).toEqual(a.ids);
  }, 180000);
});
