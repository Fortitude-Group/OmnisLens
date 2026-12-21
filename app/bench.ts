// transformers.js (ONNX Runtime Web, WebGPU) running the same model, so the demo can
// race the hand-written engine against a framework on identical work. Lazy-loaded: the
// ONNX weights only download when the visitor asks for a race.
import { pipeline, TextStreamer, env } from '@huggingface/transformers';

env.allowLocalModels = false; // pull the ONNX build from the hub

const MODEL = 'onnx-community/Qwen2.5-0.5B-Instruct';

type Generator = Awaited<ReturnType<typeof pipeline>>;
let generatorP: Promise<Generator> | null = null;

export interface BenchProgress {
  status: string;
  frac?: number;
}

/** Load the transformers.js text-generation pipeline once (int4 weights, WebGPU),
 *  then warm it up so a timed race measures steady state, not one-off shader compile. */
export function loadBench(onProgress?: (p: BenchProgress) => void): Promise<Generator> {
  generatorP ??= (async () => {
    const generator = await pipeline('text-generation', MODEL, {
      device: 'webgpu',
      dtype: 'q4',
      progress_callback: (x: { status: string; loaded?: number; total?: number }) => {
        if (x.status === 'progress' && x.total) {
          onProgress?.({ status: 'download', frac: (x.loaded ?? 0) / x.total });
        } else {
          onProgress?.({ status: x.status });
        }
      },
    } as Parameters<typeof pipeline>[2]);
    onProgress?.({ status: 'warming up' });
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    await (generator as any)([{ role: 'user', content: 'Hi' }], { max_new_tokens: 1 });
    return generator;
  })();
  return generatorP;
}

export interface BenchResult {
  text: string;
  ttftMs: number;
  tps: number;
  tokens: number;
}

/** Greedy generation with the same chat context, timed the same way as our engine. */
export async function runBench(
  generator: Generator,
  prompt: string,
  system: string | null,
  maxNewTokens: number,
  onToken: (chunk: string) => void,
): Promise<BenchResult> {
  const messages: { role: string; content: string }[] = [];
  if (system) messages.push({ role: 'system', content: system });
  messages.push({ role: 'user', content: prompt });

  let tokens = 0;
  let firstMs = 0;
  let text = '';
  const start = performance.now();
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const g = generator as any;
  const streamer = new TextStreamer(g.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (chunk: string) => {
      if (!chunk) return;
      if (tokens === 0) firstMs = performance.now();
      tokens++;
      text += chunk;
      onToken(chunk);
    },
  });
  await g(messages, { max_new_tokens: maxNewTokens, do_sample: false, streamer });

  const end = performance.now();
  const ttftMs = firstMs ? firstMs - start : 0;
  const genMs = firstMs ? end - firstMs : 0;
  const tps = tokens > 1 && genMs > 0 ? ((tokens - 1) / genMs) * 1000 : 0;
  return { text: text.trim(), ttftMs, tps, tokens };
}
