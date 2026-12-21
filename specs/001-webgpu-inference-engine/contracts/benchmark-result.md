# Contract: Benchmark Result

**Version:** 1.0.0. Produced by `src/bench/harness.ts`, rendered by the demo's
benchmark panel. The contract exists so the panel's honesty rules (Constitution XII,
FR-009) are testable, not just asserted in UI code.

```ts
export interface RunTiming {
  loadMs: number;        // model ready (excl. one-off shader compile; warm-up separate)
  ttftMs: number;        // time to first token, AFTER a warm-up pass
  decodeMs: number;      // steady-state decode wall-clock (excl. TTFT)
  tokensPerSec: number;  // (nTokens-1) / (decodeMs/1000)
  nTokens: number;
}

export interface BenchmarkResult {
  prompt: string;                 // byte-identical to both engines
  machine: string;                // "Dell Latitude …, Intel UHD 620" — numbers are machine-scoped
  ours: RunTiming;                // int4 hand-written engine
  rival: RunTiming;               // transformers.js v4.2.0, webgpu, q4f16
  rivalMeta: { pkg: '@huggingface/transformers'; version: '4.2.0'; dtype: 'q4f16'; repo: 'onnx-community/Qwen2.5-0.5B-Instruct' };
  tokenAgreementPct: number;      // greedy soft cross-check, 0..100 (REPORTED, not gated)
  perMetric: {                    // who won each — losses included, never hidden
    loadMs:  'ours' | 'rival' | 'tie';
    ttftMs:  'ours' | 'rival' | 'tie';
    tokensPerSec: 'ours' | 'rival' | 'tie';
  };
  warmedUp: true;                 // both engines warmed before timing (invariant)
}
```

## Rules (tested)

- **Fairness invariants:** same `prompt`, same `machine`, `warmedUp === true`, same
  `maxNewTokens`, greedy decoding for the agreement figure. The harness refuses to emit
  a result if a warm-up pass was skipped.
- **Honesty (FR-009 / Constitution XII):** the panel MUST render every `perMetric`
  outcome including those where `rival` wins; a UI test asserts a "rival wins" fixture
  renders the loss visibly (not omitted, not restyled away).
- **Explain every number:** each figure in the panel carries a one-line what/why
  (e.g. "tok/s — how fast text appears; higher is better"). `tokenAgreementPct` states
  it is a *soft* cross-check and that quant differences explain <100% (research R3), so
  it is not read as a correctness failure.
- `tokensPerSec` is derived as stated (n−1 over decode window) — the derivation is
  shown so the number is reproducible (Constitution IV).
