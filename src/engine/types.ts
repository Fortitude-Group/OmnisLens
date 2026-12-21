// Public engine types. This is the versioned contract surface (see
// specs/001-webgpu-inference-engine/contracts/engine-api.md). A breaking change
// here requires a MAJOR bump + migration note (Constitution II).

/** Architecture parameters, pinned by convert.py from the source config.json. */
export interface ModelConfig {
  hiddenSize: number; // 896
  numLayers: number; // 24
  numHeads: number; // 14
  numKVHeads: number; // 2 (GQA)
  headDim: number; // 64
  intermediateSize: number; // 4864
  vocabSize: number; // 151936
  maxContext: number; // <= 32768
  ropeTheta: number; // 1e6
  rmsNormEps: number; // 1e-6
  qkvBias: boolean; // true (Q/K/V only)
  tiedEmbeddings: boolean; // true
  eosTokenId: number; // 151645 (<|im_end|>)
}

/** What the visitor's hardware supports; drives kernel-variant selection. */
export interface CapabilityReport {
  hasWebGPU: boolean;
  adapterInfo?: {
    vendor: string;
    architecture: string;
    device: string;
    description: string;
  };
  limits?: {
    maxComputeWorkgroupStorageSize: number;
    maxComputeInvocationsPerWorkgroup: number;
    maxComputeWorkgroupSizeX: number;
    maxStorageBufferBindingSize: number;
    maxBufferSize: number;
    maxComputeWorkgroupsPerDimension: number;
  };
  features?: {
    subgroups: boolean;
    shaderF16: boolean;
  };
  selectedVariants?: {
    matmul: 'baseline16' | 'regblock32';
    reduction: 'workgroup' | 'subgroup';
  };
}

/** One generated token, with timing for the live readout. */
export interface Token {
  id: number;
  text: string;
  index: number;
  timeMs: number;
  /** Optional: attention weights over the whole context so far (one per prior token),
   *  head-averaged for the captured layer. Present when attention capture is enabled. */
  attention?: number[];
}

/** Generation options. temperature===0 ⇒ deterministic greedy (the oracle path). */
export interface GenOptions {
  maxNewTokens?: number;
  temperature?: number;
  topK?: number;
  topP?: number;
  seed?: number;
  raw?: boolean;
  signal?: AbortSignal;
  /** Capture head-averaged attention from this layer; attaches to each Token.attention. */
  captureAttentionLayer?: number;
  /** Greedy repetition penalty over already-generated tokens; 1 (or omitted) = off.
   *  Deterministic; stops small-model repetition loops on open-ended prompts. */
  repetitionPenalty?: number;
  /** Called once after the prompt is read, with the full prefill attention matrix at
   *  captureAttentionLayer: rows[q][k] is how much prompt token q attends to token k. */
  onPrefillAttention?: (rows: number[][], n: number) => void;
  /** System prompt: undefined = Qwen default, a string = custom, null = none at all. */
  system?: string | null;
}

/** One context token, for the attention visualiser to label. */
export interface DisplayToken {
  id: number;
  text: string;
  special: boolean;
}

/** Timing measurements for one run. */
export interface RunTiming {
  loadMs: number;
  ttftMs: number;
  decodeMs: number;
  tokensPerSec: number;
  nTokens: number;
}

export type EngineErrorCode =
  | 'NO_WEBGPU'
  | 'DOWNLOAD_FAILED'
  | 'FORMAT_VERSION'
  | 'LIMIT_EXCEEDED'
  | 'DEVICE_LOST';

/** Typed, specific error — a limit failure names the limit and the numbers. */
export class EngineError extends Error {
  readonly code: EngineErrorCode;
  readonly detail?: unknown;
  constructor(code: EngineErrorCode, message: string, detail?: unknown) {
    super(message);
    this.name = 'EngineError';
    this.code = code;
    this.detail = detail;
  }
}

/** The engine instance returned by load(). */
export interface Engine {
  readonly config: ModelConfig;
  readonly capabilities: CapabilityReport;
  /** The end-of-sequence token id (Qwen im_end); the answer's natural stop token. */
  readonly eosTokenId: number;
  generate(prompt: string, opts?: GenOptions): AsyncIterable<Token>;
  /** The ChatML context tokens a prompt expands to, with display text (for the visualiser).
   *  `system` follows the same convention as GenOptions.system. */
  contextTokens(prompt: string, opts?: { system?: string | null }): DisplayToken[];
  /** Teacher-forced total log-probability of `answerIds` given `contextIds` (one prefill).
   *  Ablating a context token and re-scoring gives that token's causal influence. */
  scoreAnswer(contextIds: number[], answerIds: number[]): Promise<number>;
  dispose(): void;
}

export interface LoadOptions {
  onProgress?: (p: { phase: 'download' | 'upload' | 'warmup'; frac: number }) => void;
  maxContext?: number;
  signal?: AbortSignal;
}
