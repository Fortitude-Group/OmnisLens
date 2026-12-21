# Phase 0 Research: WebGPU Inference Engine

**Date:** 2026-08-27
**Method:** Four parallel research agents against primary sources (HF model files,
transformers.js docs/repo, W3C WebGPU spec + web3dsurvey real-device data, HF Hub
live header capture). Every load-bearing fact below is sourced; assumptions are
flagged. This resolves all NEEDS CLARIFICATION for the plan.

---

## R1. Model architecture — Qwen2.5-0.5B-Instruct (VERIFIED from config.json)

**Decision:** Target Qwen2.5-0.5B-Instruct exactly as published; `convert.py` pins
every figure from the repo's own `config.json`/`tokenizer_config.json`.

| Field | Value | Field | Value |
|---|---|---|---|
| hidden_size | 896 | num_hidden_layers | 24 |
| num_attention_heads | 14 | num_key_value_heads | 2 (GQA 7:1) |
| head_dim | 64 (derived: 896/14) | intermediate_size | 4864 |
| vocab_size | 151,936 | max_position_embeddings | 32,768 |
| rope_theta | 1,000,000 | rms_norm_eps | 1e-6 |
| hidden_act | silu (SwiGLU) | tie_word_embeddings | **true** |

- **QKV projections carry a bias; o_proj and MLP do not.** This is intrinsic to the
  Qwen2 `Qwen2ForCausalLM` implementation (the card lists "Attention QKV bias"); it is
  *not* a `config.json` field, so the convert step reads the bias tensors' presence
  from the safetensors, not from config.
- **Tied embeddings:** lm_head shares the input embedding matrix (151,936×896 =
  ~136M params, 28% of the model). Store it **once**; use for both row-gather and final
  logits.
- **Tokeniser:** `Qwen2Tokenizer`, byte-level BPE (GPT-2 lineage). Files: `vocab.json`
  + `merges.txt` (+ `tokenizer.json`). ChatML special tokens: `<|im_start|>` 151644,
  `<|im_end|>` 151645 (**EOS for instruct**), `<|endoftext|>` 151643 (pad/bos_id).
  Chat template: `<|im_start|>system\n…<|im_end|>\n<|im_start|>user\n…<|im_end|>\n<|im_start|>assistant\n`.
- **Sizes:** bf16 safetensors = **988 MB**. Full int4 group-32 (4-bit + fp16 scale per
  32 = 4.5 bits/weight = 0.5625 B/weight) ≈ **280 MB** including the quantised
  embedding. Leaving the embedding in bf16 would balloon it back to ~475 MB — so
  **quantising the embedding/lm_head to int4 is what makes the download worthwhile.**

**Correction to the design doc:** the "~350MB" estimate becomes **~280MB** for full
int4-g32. Non-material to any decision; recorded for honesty (Constitution XII).

---

## R2. Rival runtime — transformers.js (VERIFIED)

**Decision:** Benchmark against **`@huggingface/transformers` v4 (pin 4.2.0)**,
`device: 'webgpu'`, `dtype: 'q4f16'`, running the published ONNX build
**`onnx-community/Qwen2.5-0.5B-Instruct`** (variants: q4, q4f16, int8, fp16 all exist).

- **Rationale:** v4 is current and ships a **rewritten C++ WebGPU runtime** — the
  honest, contemporary opponent. Pin the exact version so the benchmark is
  reproducible; a floating "latest" would silently change what we compare against
  (Constitution II/IV).
- **Timing:** no built-in TPS/TTFT; compute from `TextStreamer` callbacks
  (`token_callback_function` for TTFT/count). **Warm-up pass required before timing** —
  first run includes 1–5 s of one-off shader compilation.
- **Self-hosting:** fully offline-capable via `env.allowRemoteModels=false`,
  `env.localModelPath`, and self-hosted ORT wasm via `env.backends.onnx.wasm.wasmPaths`
  — so the demo makes **no runtime CDN calls** for the rival either.
- **Quant scheme:** their `q4` is ONNX `MatMulNBits` block quant; **exact block_size /
  symmetry is undocumented for this repo** (onnx-community commonly uses block_size=32,
  unverified). *Action for build:* read the `MatMulNBits` node attributes out of the
  `.onnx` to report the true scheme in the article — but see R3 for why we do **not**
  need to match it for correctness.
- **Alternatives considered:** v3 (ORT-Web JSEP path) — rejected as no longer current;
  WebLLM/MLC — rejected as headline (hand-tuned kernels, unwinnable) but retained as an
  optional "tuned ceiling" reference only if time permits (out of scope for v1).

---

## R3. Correctness oracle — CORRECTED from the spec's original framing

**Decision:** The correctness oracle is a **full-precision reference (fp32/fp16
PyTorch or the fp32 ONNX build), not the quantised rival.** transformers.js becomes a
**speed** comparison plus a *soft* token-agreement cross-check.

- **Rationale (Constitution XI — establish the mechanism):** the spec's FR-008/SC-002
  demanded token-for-token agreement with transformers.js under greedy decoding. But
  the rival runs 4-bit block quant of *unknown, possibly asymmetric* scheme; our engine
  runs symmetric int4 group-32. **Quantisation noise alone can flip a greedy token**,
  so identical output is neither guaranteed nor a sound test of *our* correctness. Two
  differently-quantised engines disagreeing proves nothing.
- **Three-level validation instead:**
  1. **Per-kernel:** each WGSL kernel vs a numpy/CPU reference on fixed inputs,
     tight fp32 tolerance (proves kernel math).
  2. **Assembled model, unquantised:** the engine's **fp16 weight path** vs
     HF/PyTorch fp32 logits → **exact greedy token agreement** on the prompt set
     (proves the assembled graph is correct, with only float-rounding error).
  3. **int4 path:** logits max-abs / cosine error vs the fp16 path within tolerance,
     and a **reported greedy-agreement rate** (expected high, not required 100%)
     (proves the quantisation is acceptable, honestly quantified).
  4. **Speed:** int4 engine vs transformers.js q4f16 (the competitive number).
- **Consequence:** the weight format must support an **fp16 (unquantised) variant** of
  every weight, and the matmul must have an fp16-weight path — this doubles as the
  design's "int8/oracle fallback" idea without a second quant scheme. `convert.py`
  emits both an int4 shipping file and an fp16 reference file.
- **Spec impact:** FR-008 and SC-002 should be reworded (oracle = full-precision
  reference; rival = speed + soft agreement %). **Flag for `/speckit-analyze`** to
  reconcile — recorded here so the plan proceeds on the correct design.

---

## R4. WebGPU limits & feature availability (VERIFIED — spec floor + real Intel data)

**Decision:** Design every kernel to the **guaranteed spec floor**; feature-detect and
opt *up* on capable hardware. Never make an optional feature a hard dependency.

**Guaranteed minimums (design target):**

| Limit | Floor | Consequence |
|---|---|---|
| maxComputeInvocationsPerWorkgroup | **256** | **The binding constraint** — a 32×32=1024-thread workgroup is illegal; use register-blocking, not more threads |
| maxComputeWorkgroupStorageSize | 16,384 B (16 KiB) | Tile sizes fit here; Intel actually reports 32 KiB but 16 is the only guarantee |
| maxStorageBufferBindingSize | 128 MiB (per binding) | Our largest tensor (int4 embed/lm_head ≈ 76 MB) fits in one binding; loader still checks + splits if ever exceeded |
| maxBufferSize | 256 MiB | fine |
| maxComputeWorkgroupsPerDimension | 65,535 | dispatch tiling stays under this |

**Subgroups — the real cliff:** stable since Chrome 134, but on Intel it is
**generation-dependent**: Gen-11+ (Iris Plus/Xe) ~99–100%, **Gen-9 (UHD 620) ≈ 0.05%
— effectively none.** A ~5-year-old Dell may be Gen-9. **Therefore the baseline
reduction path uses `var<workgroup>` shared memory + `workgroupBarrier()`; a subgroup
fast-path is gated on `device.features.has('subgroups')`.** (Confirms the design's
"no subgroups on the baseline" choice — now with data.)

**shader-f16:** stable since Chrome 120; Gen-11+ ~100%, Gen-9 86%. **Feature-detect;
use f16 for storage/bandwidth when present; always accumulate in f32** (f16 K-reduction
loses too much precision).

**Availability/fallback:** WebGPU is on by default in stable Chrome/Windows for these
iGPUs. Blocklisting is **driver-based** — first remedy is a driver update. The demo
**cannot** rely on a software adapter existing; on `requestAdapter()` → null it must
present the recorded-demo fallback (FR-012). (A WASM/WebGL *compute* fallback is
explicitly out of scope for v1 — the graceful path is the recording, not a second
engine.)

**Tile arithmetic (f32 accumulation, within 16 KiB / 256 threads):**

| Tile | Shared mem | Threads | Verdict |
|---|---|---|---|
| **16×16, BK=16** | 2,048 B | 256 | ✅ **Portable baseline** |
| 8×32, BK=32 | 5,120 B | 256 | ✅ fewer global loads |
| 32×32, BK=32, **4×4 register-blocked** | 8,192 B | 64 | ✅ Intel-tuned variant |
| 32×32, one-thread-per-output | 8,192 B | 1024 | ❌ exceeds 256-invocation floor |

Baseline **16×16/BK=16**; a register-blocked 32×32 variant behind a runtime limit
check as the Intel optimisation. Double-buffering doubles shared use — fine at 16×16,
avoid at 32×32 (hits the 16 KiB floor with zero slack). **This is exactly where the
"PS bug = workgroup size" war story lives.**

---

## R5. Weight hosting (VERIFIED live, 2026-08-27)

**Decision:** Host the int4 `weights.bin` (~280 MB) and the tokenizer/config JSON on a
public **Hugging Face Hub** repo, fetched from a **commit-pinned `resolve/<sha>/…`
URL**.

- **Verified live:** arbitrary binary files serve via `resolve/`; CORS is permissive
  (browser Origin reflected on the redirect, `*` on the CDN body); **range requests
  work (206)**; 350 MB is trivially within limits (200 GB rec / 500 GB hard per file);
  commit-SHA pinning gives an immutable URL and `X-Repo-Commit` is exposed to JS.
- **Caveat (flagged):** the Xet CDN has a **CORS-preflight gap for non-simple
  Range/HEAD/custom-header patterns** (datasets#7931). v1 does a **single full-file
  GET** (a CORS-safelisted request, no preflight) with a progress bar — clear of the
  gap. Range streaming stays a *possible* future enhancement, not v1.
- **Alternative on file:** Cloudflare R2 behind a custom domain (zero egress fees, we
  own CORS/range, branded URL) — the choice if range-streaming becomes first-class or
  if free-tier "best-effort" egress is a concern. jsDelivr/GitHub ruled out (100 MB
  GitHub / ~20–50 MB jsDelivr per-file caps). **Recorded as the fallback host; HF Hub
  for v1.**

---

## Consolidated decisions feeding the plan

1. Model = Qwen2.5-0.5B-Instruct; convert pins config from source files.
2. Quant = int4 symmetric group-32 (fp16 scales), embedding included; convert also
   emits an **fp16 reference weight file** for the oracle.
3. Rival = transformers.js v4.2.0, webgpu, q4f16, `onnx-community/Qwen2.5-0.5B-Instruct`,
   warm-up before timing, self-hosted assets.
4. Correctness oracle = full-precision reference (three-level validation); rival is
   speed + soft agreement %. **Spec FR-008/SC-002 to be reconciled via analyze.**
5. Kernels target the spec floor: shared-memory reductions (no subgroup dependency),
   f32 accumulation, 16×16/BK=16 baseline tile + register-blocked 32×32 Intel variant;
   feature-detect subgroups/f16 to opt up.
6. Graceful degradation = capability report + recorded-demo fallback on null adapter;
   no second compute engine in v1.
7. Weights on HF Hub, commit-pinned `resolve/` URL, single full-file GET.
8. Stack = TypeScript + WGSL engine (no ML-framework runtime dep), Python `convert.py`,
   Vite demo app; benchmark numbers + fallback recording captured on the target Dell.
