// The OmnisLens Rust core running in the browser (wasm32 + WebGPU), wrapped as an async API.
//
// The wasm package is built by scripts/wasm/build.ps1 into target/wasm-pkg/ (git-ignored). It is
// found with import.meta.glob so the app still type-checks and builds without it, and fails
// at runtime with a message saying how to build it. The core never blocks: generation is a
// step machine, and this file awaits a macrotask whenever a step reports PENDING, because a
// GPU readback completes only once the browser's event loop runs.

/** The parts of the wasm-bindgen module this app uses (see crates/omnis-lens-core/src/wasm.rs). */
interface OpenGpu {
  poll(): boolean;
  take(): LensGpu;
  free(): void;
}
interface LensGpu {
  reportJson(): string;
}
interface GgufBytes {
  push(chunk: Uint8Array): void;
  readonly length: number;
}
interface WasmEngine {
  readonly arch: string;
  readonly maxCtx: number;
  readonly weightBytes: number;
  reportJson(): string;
  encode(text: string, parseSpecial: boolean): Uint32Array;
  decode(ids: Uint32Array): string;
  chatPrompt(user: string, system?: string | null): string;
  begin(ids: Uint32Array, maxTokens: number, temperature: number, topK: number, topP: number, seed: number): void;
  step(): number;
  cancel(): void;
  readonly tokenId: number;
  readonly tokenText: string;
  readonly reasoning: boolean;
  readonly tail: boolean;
  readonly finishReason: string;
}
interface WasmModule {
  default: () => Promise<unknown>;
  openGpu(): OpenGpu;
  GgufBytes: new (expectedLen: number) => GgufBytes;
  Engine: { load(gpu: LensGpu, bytes: GgufBytes, maxCtx: number): WasmEngine };
}

const STEP_PENDING = 0;
const STEP_TOKEN = 1;

/** Longest a step may stay PENDING, as the native GPU_WAIT_LIMIT (Constitution XIII). */
const GPU_WAIT_MS = 60_000;
const OPEN_WAIT_MS = 30_000;

const pkg = import.meta.glob<WasmModule>('../../target/wasm-pkg/omnis_lens_core.js');
let modP: Promise<WasmModule> | null = null;

function wasmModule(): Promise<WasmModule> {
  modP ??= (async () => {
    const loader = pkg['../../target/wasm-pkg/omnis_lens_core.js'];
    if (!loader) {
      throw new Error('the OmnisLens wasm package is missing: run scripts/wasm/build.ps1 first');
    }
    const mod = await loader();
    await mod.default();
    return mod;
  })();
  return modP;
}

// A macrotask yield. setTimeout(0) is clamped to 4 ms after a few nestings; a MessageChannel
// round trip isn't, which matters when it runs once per token.
const waiters: Array<() => void> = [];
let channel: MessageChannel | null = null;
export function tick(): Promise<void> {
  if (!channel) {
    channel = new MessageChannel();
    channel.port1.onmessage = () => waiters.shift()?.();
  }
  const ch = channel;
  return new Promise((resolve) => {
    waiters.push(resolve);
    ch.port2.postMessage(0);
  });
}

export interface GenerateOptions {
  maxNewTokens?: number;
  /** System turn; null for none, undefined for the template's default. */
  system?: string | null;
  /** 0 (default) is greedy. */
  temperature?: number;
  topK?: number;
  topP?: number;
  seed?: number;
  /** Treat the prompt as raw text (no chat template). */
  raw?: boolean;
  signal?: AbortSignal;
}

export interface GeneratedToken {
  id: number;
  text: string;
  reasoning: boolean;
  /** Held-back text flushed at the end with the last id again; not a new token. */
  tail: boolean;
  /** performance.now() when the token was read back. */
  timeMs: number;
}

export interface LoadProgress {
  phase: 'download' | 'upload';
  frac: number;
}

export class LensEngine {
  private busy = false;
  lastFinish = '';

  private constructor(private readonly core: WasmEngine) {}

  get arch(): string {
    return this.core.arch;
  }
  get maxCtx(): number {
    return this.core.maxCtx;
  }
  get weightBytes(): number {
    return this.core.weightBytes;
  }
  /** The adapter's capability report (name, backend, features, limits). */
  report(): Record<string, unknown> {
    return JSON.parse(this.core.reportJson()) as Record<string, unknown>;
  }

  encode(text: string, parseSpecial = true): number[] {
    return Array.from(this.core.encode(text, parseSpecial));
  }
  decode(ids: number[]): string {
    return this.core.decode(Uint32Array.from(ids));
  }
  chatPrompt(user: string, system?: string | null): string {
    return this.core.chatPrompt(user, system ?? undefined);
  }

  /** Opens the GPU and loads a GGUF, its bytes pushed through `fill`. */
  static async load(
    size: number,
    fill: (push: (chunk: Uint8Array) => void) => Promise<void>,
    maxCtx = 2048,
    onProgress?: (p: LoadProgress) => void,
  ): Promise<LensEngine> {
    const mod = await wasmModule();
    const open = mod.openGpu();
    const t0 = performance.now();
    while (!open.poll()) {
      if (performance.now() - t0 > OPEN_WAIT_MS) throw new Error('WebGPU did not open a device within 30 s');
      await tick();
    }
    const gpu = open.take();
    open.free();
    const bytes = new mod.GgufBytes(size);
    let got = 0;
    await fill((chunk) => {
      bytes.push(chunk);
      got += chunk.length;
      if (size > 0) onProgress?.({ phase: 'download', frac: got / size });
    });
    onProgress?.({ phase: 'upload', frac: 1 });
    await tick(); // let the label paint before the synchronous upload
    return new LensEngine(mod.Engine.load(gpu, bytes, maxCtx));
  }

  /** Streams generated tokens. Ids only (no text) for a raw id prompt: see generateIds. */
  async *generate(prompt: string, opts: GenerateOptions = {}): AsyncGenerator<GeneratedToken> {
    const text = opts.raw ? prompt : this.chatPrompt(prompt, opts.system);
    yield* this.generateIds(this.encode(text, true), opts);
  }

  async *generateIds(ids: number[], opts: GenerateOptions = {}): AsyncGenerator<GeneratedToken> {
    if (this.busy) throw new Error('a generation is already running');
    this.busy = true;
    const core = this.core;
    let ended = false;
    try {
      core.begin(
        Uint32Array.from(ids),
        opts.maxNewTokens ?? 200,
        opts.temperature ?? 0,
        opts.topK ?? 64,
        opts.topP ?? 1,
        opts.seed ?? 0,
      );
      let waitedFrom = performance.now();
      for (;;) {
        if (opts.signal?.aborted) core.cancel();
        const k = core.step();
        if (k === STEP_PENDING) {
          if (performance.now() - waitedFrom > GPU_WAIT_MS) {
            core.cancel();
            throw new Error('no token from the GPU within 60 s');
          }
          await tick();
          continue;
        }
        waitedFrom = performance.now();
        if (k !== STEP_TOKEN) break;
        yield {
          id: core.tokenId,
          text: core.tokenText,
          reasoning: core.reasoning,
          tail: core.tail,
          timeMs: performance.now(),
        };
      }
      ended = true;
      this.lastFinish = core.finishReason;
    } finally {
      if (!ended) {
        // The consumer stopped early (break, throw): cancel and drain so the next call can begin.
        core.cancel();
        const t0 = performance.now();
        try {
          while (core.step() !== 2 && performance.now() - t0 < GPU_WAIT_MS) await tick();
        } catch {
          // the generation already failed; nothing left to drain
        }
      }
      this.busy = false;
    }
  }
}

/** Whether this browser exposes WebGPU at all (the core needs a real adapter). */
export async function hasWebGPU(): Promise<boolean> {
  if (typeof navigator === 'undefined' || !('gpu' in navigator)) return false;
  try {
    return (await navigator.gpu.requestAdapter()) !== null;
  } catch {
    return false;
  }
}
