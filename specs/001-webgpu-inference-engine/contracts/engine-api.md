# Contract: Engine Public API

**Version:** 1.0.0 (SemVer — breaking change to any signature below ⇒ MAJOR bump +
migration note, per Constitution II). The demo app and the benchmark harness are the
only first-party consumers; both depend on this surface, nothing deeper.

```ts
// ---- construction / loading ----

/** Acquire adapter+device and report what this machine supports.
 *  Never throws for "no WebGPU" — returns a report with hasWebGPU:false. */
export function probeCapabilities(): Promise<CapabilityReport>;

/** Load a model from a weights URL (commit-pinned HF resolve URL for prod).
 *  Throws EngineError with a specific `code` on: no WebGPU, download failure,
 *  format-version mismatch, or a limit the device cannot meet. */
export function load(
  weightsUrl: string,
  opts?: {
    onProgress?: (p: { phase: 'download' | 'upload' | 'warmup'; frac: number }) => void;
    maxContext?: number;        // default 8192, ≤ config.maxContext
    signal?: AbortSignal;
  },
): Promise<Engine>;

export interface Engine {
  readonly config: ModelConfig;
  readonly capabilities: CapabilityReport;

  /** Stream tokens for a prompt. Greedy when temperature===0 (deterministic).
   *  The prompt is ChatML-wrapped internally unless opts.raw is set. */
  generate(prompt: string, opts?: GenOptions): AsyncIterable<Token>;

  /** Free GPU buffers. Engine is unusable afterwards. */
  dispose(): void;
}

export interface GenOptions {
  maxNewTokens?: number;   // default 256
  temperature?: number;    // default 0 (greedy). >0 enables sampling
  topK?: number;           // default 0 (disabled)
  topP?: number;           // default 1
  seed?: number;           // required-recorded when temperature>0 (determinism)
  raw?: boolean;           // skip ChatML wrapping (for the oracle vs a raw reference)
  signal?: AbortSignal;
}

export interface Token {
  id: number;
  text: string;            // decoded piece (byte-BPE, may be a partial UTF-8 unit)
  index: number;           // 0-based position in the generated sequence
  timeMs: number;          // wall-clock since generate() start
}

// ---- reported types (see data-model.md) ----
export interface ModelConfig { /* §1 of data-model */ }
export interface CapabilityReport { hasWebGPU: boolean; /* §5 */ }
export interface RunTiming { loadMs: number; ttftMs: number; decodeMs: number; tokensPerSec: number; }

export class EngineError extends Error {
  code: 'NO_WEBGPU' | 'DOWNLOAD_FAILED' | 'FORMAT_VERSION' | 'LIMIT_EXCEEDED' | 'DEVICE_LOST';
  detail?: unknown;        // e.g. { limit: 'maxComputeWorkgroupStorageSize', needed, have }
}
```

**Guarantees (tested):**
- `generate` with `temperature:0` is deterministic for a given model+prompt (Principle IV).
- Errors are typed and specific — a limit failure names the limit and the numbers
  (Constitution XI/XII), never a bare crash.
- `probeCapabilities()` and a `NO_WEBGPU` load both let the UI reach the recorded-demo
  fallback without an unhandled exception (FR-012).
- No network calls after `load()` completes (FR-001) — verifiable in tests by asserting
  zero fetches during `generate`.
