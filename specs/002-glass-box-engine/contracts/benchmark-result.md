# Contract: benchmark result

**Version**: 2.0.0. This is a MAJOR bump from spec 001's 1.0.0: one comparison against one rival
becomes N engines over N measures, and the file now carries the machine record. **Producer**:
`oil bench`. **Consumers**: the benchmark page, the README table, the launch post.

```jsonc
{
  "schema": "omnis-lens/benchmark-result@2.0.0",
  "run_id": "2026-12-20T14-03-11Z-3080ti",
  "machine": {
    "gpu": "NVIDIA GeForce RTX 3080 Ti", "vram_mb": 12288, "driver": "610.47",
    "backend_api": "Vulkan 1.4.341", "os": "Windows 10 Pro 10.0.19045", "cpu": "…",
    "ram_gb": 64, "power": "AC, High performance", "clocks": "default (not locked)"
  },
  "model": { "file": "Qwen3.5-4B-Q4_K_M.gguf", "sha256": "…", "bytes": 2740937888, "arch": "qwen35" },
  "protocol": { "warmup": 3, "runs": 10, "prompt_tokens": 512, "gen_tokens": 128,
                "depths": [0, 512, 2048], "sampling": "greedy", "interleaved": true,
                "speculative": "off (all engines)", "tokenisation": "excluded (all engines)" },
  "engines": [
    { "name": "omnis-lens", "version": "0.1.0+abc1234", "backend": "vulkan", "trace": "off" },
    { "name": "omnis-lens", "version": "0.1.0+abc1234", "backend": "vulkan", "trace": "on" },
    { "name": "llama.cpp", "version": "b13435", "backend": "cuda-12.4", "flags": "-ngl 99 -fa on" },
    { "name": "llama.cpp", "version": "b13435", "backend": "vulkan", "flags": "-ngl 99 -fa on" },
    { "name": "transformers.js", "version": "4.3.2", "backend": "webgpu (Chrome …)",
      "model": "onnx-community/Qwen3.5-4B-ONNX-OPT q4f16", "note": "different quantisation" }
  ],
  "results": [
    { "engine": 0, "measure": "decode_tok_s", "depth": 0, "mean": 0, "sd": 0, "min": 0, "max": 0,
      "samples": [] }
    // measures: load_ms, ttft_ms, prefill_tok_s, decode_tok_s (per depth)
  ],
  "not_measured": [ { "engine": "llama.cpp sycl", "reason": "binary failed to start: …" } ],
  "parity": { "against": "llama.cpp b13435 llama-server temp 0", "prompts": 20,
              "token_agreement_pct": 0, "first_divergence_median": 0 },
  "baseline_ref": "results/2026-12-18-baseline.json"
}
```

## Rules (each has a fixture test)

1. **Same everything**: the same GGUF file (by sha256) for every GGUF engine, the same prompt tokens,
   the same generation length, depth and sampling. The harness refuses to emit a result otherwise.
   transformers.js is the stated exception (ONNX), flagged in `note`.
2. **Warm-up and repetitions are invariants**: no result if `warmup < 1` or `runs < 5`. Published
   results use 3 and 10.
3. **Losses shown**: every renderer (page, README table) shows every engine × measure cell,
   including those where OmnisLens loses. A fixture where a rival wins must render that loss visibly.
4. **No blanks that read as zeros**: an engine that failed or wasn't installed goes in
   `not_measured` with a reason, and renders as "not measured: reason".
5. **Explain every number** (Constitution XII): each measure renders with a one-line what and why,
   e.g. "decode tok/s: how fast text appears once it starts; higher is better".
6. **Claims**: the word "fastest" or "faster" may only be generated from a result where the
   comparison is in the same file, naming GPU, model and rival (FR-029a). The renderer creates the
   sentence, so nobody types it by hand.
7. **Reproducible**: the file records the exact `oil bench …` command line, and the page links to
   the raw JSON (FR-024).
8. **Interleaving and timeouts**: engines alternate run by run, and each run has a timeout (CLI
   contract). A timed-out run is recorded as a timeout, never dropped silently.

## Version notes

- **2.0.0** (current). A MAJOR change from spec 001's 1.0.0: one comparison against one rival
  became N engines over N measures, and the file carries the machine record. The schema string is
  `omnis-lens/benchmark-result@2.0.0`.
- Clarification, no version change: in `parity`, `token_agreement_pct` is teacher-forced agreement
  (each engine is given llama.cpp's own history at every position), which is the SC-002 gate.
  `first_divergence_median` is measured on the free-running output and is informative only. The
  runner is `omnis_lens_bench::llamacpp::parity`.
- A result with `parity` absent means parity was not measured, not that it failed.
