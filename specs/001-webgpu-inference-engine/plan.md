# Implementation Plan: WebGPU Inference Engine

**Branch**: `001-webgpu-inference-engine` | **Date**: 2026-08-27 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `specs/001-webgpu-inference-engine/spec.md`
**Design source**: [docs/superpowers/specs/2026-08-27-webgpu-inference-engine-design.md](../../docs/superpowers/specs/2026-08-27-webgpu-inference-engine-design.md)
**Research**: [research.md](./research.md)

## Summary

Build a hand-written WebGPU inference engine that runs **Qwen2.5-0.5B-Instruct**
entirely in the browser on WGSL compute kernels (matmul with fused int4 dequant,
GQA attention with online softmax, RoPE, RMSNorm, SwiGLU, sampling), from int4
group-32 quantised weights. Ship an interactive demo (streaming tokens, live
tok/s + TTFT, a "Race transformers.js" panel, an annotated "view kernel source"
viewer, a capability panel, graceful degradation), an offline `convert.py` weight
pipeline, and talk materials (a ~30-minute script + a printable ELI5 cheat sheet).
Correctness is proven against a **full-precision reference** (three-level validation);
transformers.js v4 (webgpu, q4f16) is the **speed** opponent, benchmarked honestly on
the target ~5-year-old Dell. Every technical unknown is resolved in research.md.

## Technical Context

**Language/Version**: TypeScript 5.x (engine + demo, `strict`), WGSL (kernels),
Python 3.11 (`convert.py` only). Node 20 LTS for build/test tooling.

**Primary Dependencies**:
- Engine core: **none at runtime** (raw WebGPU API + WGSL — the "hand-written" claim).
- Demo app: Vite 5 (dev/build), a minimal syntax highlighter for the source viewer.
- Benchmark rival: `@huggingface/transformers` **pinned 4.2.0** (webgpu, q4f16).
- convert.py: `safetensors`, `numpy`, `torch` (CPU) for load + reference logits;
  `huggingface_hub` for upload. Pinned in `requirements.txt`.
- Test: Vitest (TS unit/integration), `@webgpu/types`; headless WebGPU via Chrome/Dawn
  (`--enable-unsafe-webgpu --headless=new`) for kernel/e2e tests; pytest for convert.

**Storage**: Static assets. Quantised `weights.bin` (~280 MB int4) + `tokenizer.json`
+ `config.json` hosted on **Hugging Face Hub**, fetched from a **commit-pinned
`resolve/<sha>/…` URL** (single full-file GET). An fp16 reference weight file is a
build/test fixture, not shipped. KV cache and activations live in GPU buffers only.

**Testing**: Vitest + headless Chrome WebGPU. Three-level correctness (research R3):
(1) per-kernel vs numpy golden tensors; (2) assembled fp16 engine vs PyTorch fp32
logits → exact greedy token agreement; (3) int4 vs fp16 logit-error tolerance +
reported agreement %. Speed harness vs transformers.js. pytest for `convert.py`
round-trip.

**Target Platform**: Desktop/laptop Chromium with WebGPU (Chrome 134+ ideal for
subgroup opt-in; works to the spec floor below that). Primary demo machine: a
**~5-year-old Dell, Intel integrated GPU** — design to the guaranteed floor, opt up on
capability. Mobile out of scope for v1.

**Project Type**: Browser library (engine) + web application (demo) + offline CLI
(convert) + documents (talk materials). Single repo, multiple packages.

**Performance Goals** (measured on the Dell, reported honestly — Constitution XII):
- Steady-state decode tok/s within **1.5×** of transformers.js q4f16 on ≥1 standard
  prompt, or ahead (SC-003).
- TTFT excludes one-off shader compile (warm-up pass); warm-up state shown to the user.
- Page-open → first token < 30 s on warm cache (SC-001).

**Constraints** (from research R4, all hard):
- maxComputeInvocationsPerWorkgroup = **256** (binding constraint → register-blocking,
  not >256 threads).
- maxComputeWorkgroupStorageSize = **16,384 B** floor (baseline tile 16×16/BK=16 =
  2,048 B; register-blocked 32×32 = 8,192 B behind a runtime limit check).
- maxStorageBufferBindingSize = **128 MiB** floor (largest tensor ≈ 76 MB; loader
  verifies + splits if ever exceeded).
- **No subgroup dependency** (Intel Gen-9 ≈ 0.05%): shared-memory reductions baseline,
  subgroup fast-path feature-gated.
- **f32 accumulation always**; f16 storage only when `shader-f16` present.
- Null adapter / blocklisted GPU → recorded-demo fallback (no second compute engine).

**Scale/Scope**: One model, 24 layers, 7 kernel families, ~6 engine modules, 1 demo
app, 1 convert CLI, 2 documents. Context target 8,192 tokens (model supports 32,768).

## Constitution Check

*GATE: evaluated before Phase 0 and re-evaluated after Phase 1 design.*

| Principle | Status | How this plan complies |
|---|---|---|
| **Prime Directive (Boil the Ocean)** | ✅ | Full working engine + demo + convert + tests + talk materials + honest benchmark; no "table for later". |
| **I. Modular & Composable** | ✅ | Five isolated units (convert, loader, tokeniser, engine/kernels, demo+bench) behind narrow interfaces; kernels each single-purpose; shared logic (WGSL dispatch, weight format) in one place. |
| **II. Contract Stability & SemVer** | ✅ | Engine public API, weight-file format, and kernel-annotation format are versioned contracts (see contracts/); weight file carries a format version; deps pinned, none float to latest. |
| **III. Comprehensive Tests** | ✅ | Three-level correctness + edge cases (no-WebGPU, download fail, buffer-limit exceeded, tokeniser round-trip) at merge. Test-first optional per III. |
| **IV. Deterministic & Observable** | ✅ | Greedy decode deterministic and golden-tested; capability report + structured timing/logging surface every run; nondeterministic sampling opt-in and isolated. |
| **V. Simplicity & Justified Complexity** | ✅ | One model, one quant scheme, no runtime framework, no v1 WASM fallback engine. Register-blocked tile variant is the only added complexity and is justified by the 256-invocation floor (recorded). |
| **VI. Complete the Scope** | ✅ | Known items (capability panel, warm-up UX, honest loss reporting, Dell-captured numbers) are in-scope and in the tasks, not deferred. |
| **VII. Tracker in Sync** | ⚠️ n/a-for-now | No external tracker configured for this personal repo; `tasks.md` is the record of truth. Commit messages reference task IDs. If a board is added, sync per VII. |
| **VIII. Fresh Base** | ✅ | New repo; work proceeds on `001-webgpu-inference-engine` from current HEAD. |
| **IX. Ask, Then Wait** | ✅ | All gating decisions (model, rival, quant, hosting, demo shape, talk format) were owner-approved in brainstorming; the one new finding (oracle correction, R3) is flagged for `/speckit-analyze`, not silently actioned against the spec. |
| **X. Production Changes Wait for a Human** | ✅ | No production infra. Publishing a public demo asset + a static site is dev/preview-class (spec Assumptions); HF upload + deploy use scripts, no auto-approve against anything irreversible. |
| **XI. Establish the Mechanism** | ✅ | Every technical claim in Technical Context is sourced in research.md (model config from config.json, limits from the spec + real-device data, hosting from live headers). The oracle design was corrected *because* the mechanism was checked. |
| **XII. Explain Every Number** | ✅ | Benchmark panel states what each figure is, why it matters, and shows losses; the ~280 MB correction is recorded; filtered/derived figures say what they include. |

**Gate result: PASS.** One item flagged (VII n/a — no tracker) and one cross-artifact
reconciliation queued (R3 oracle wording vs spec FR-008/SC-002) for `/speckit-analyze`;
neither blocks planning. No entries required in Complexity Tracking.

## Project Structure

### Documentation (this feature)

```text
specs/001-webgpu-inference-engine/
├── plan.md              # This file
├── research.md          # Phase 0 — all unknowns resolved
├── data-model.md        # Phase 1 — entities & weight-file layout
├── quickstart.md        # Phase 1 — runnable validation guide
├── contracts/           # Phase 1 — engine API, weight format, kernel annotation, bench schema
│   ├── engine-api.md
│   ├── weight-format.md
│   ├── kernel-annotation.md
│   └── benchmark-result.md
└── tasks.md             # Phase 2 — /speckit-tasks (NOT created here)
```

### Source Code (repository root)

```text
src/
├── engine/
│   ├── device.ts          # adapter/device acquisition, limits, capability report
│   ├── loader.ts          # fetch + parse weights.bin, upload GPU buffers, tensor map
│   ├── buffers.ts         # GPU buffer helpers, binding-size checks/splitting
│   ├── kvcache.ts         # GQA KV cache (2 heads) allocation & append
│   ├── engine.ts          # Engine class: load(), capabilities(), generate() (AsyncIterable)
│   ├── genloop.ts         # prefill/decode loop, sampling, EOS handling
│   └── types.ts           # public types (contracts/engine-api.md)
├── kernels/               # one WGSL file per kernel + annotated header (view-source renders these)
│   ├── matmul_q4.wgsl     # tiled GEMM + fused int4 dequant (+ fp16-weight path)
│   ├── matmul_gemv.wgsl   # decode M=1 bandwidth-bound variant
│   ├── attention.wgsl     # GQA scaled-dot-product, causal, online (flash) softmax
│   ├── softmax.wgsl       # standalone annotated kernel (fused into attention in hot path)
│   ├── rope.wgsl          # rotary embedding, theta 1e6
│   ├── rmsnorm.wgsl       # workgroup-reduction RMSNorm
│   ├── swiglu.wgsl        # fused silu(gate)*up
│   ├── sampling.wgsl      # argmax / temperature / top-k / top-p reduction
│   └── annotations.ts     # parses each .wgsl header block for the viewer
├── tokeniser/
│   ├── bpe.ts             # byte-level BPE encode/decode (Qwen vocab+merges)
│   └── chatml.ts          # ChatML prompt formatting + EOS (<|im_end|>)
└── bench/
    ├── harness.ts         # same-prompt runner, metrics (load/TTFT/tok-s), warm-up
    └── rival-transformersjs.ts  # transformers.js v4 webgpu q4f16 wiring (self-hosted assets)

app/                       # Vite demo page
├── index.html
├── main.ts                # UI wiring: prompt box, stream, race, view-source, capability panel
├── ui/                    # components (readout, benchmark table, source viewer, warm-up state)
└── recorded-demo/         # fallback capture (Dell) for no-WebGPU path

scripts/
├── convert.py             # safetensors → int4 weights.bin (+ fp16 reference file) + manifest
├── upload_weights.py      # push weights.bin to HF Hub, print commit-pinned resolve URL
└── capture-bench.md       # procedure to capture Dell numbers + screen recording

tests/
├── unit/                  # per-kernel golden-tensor tests vs numpy references
├── integration/           # assembled fp16 engine vs PyTorch fp32 logits; int4 error/agreement
├── e2e/                    # greedy token agreement; streaming; capability + degradation paths
├── fixtures/              # golden tensors, reference logits, sample prompts
└── convert/               # pytest: quant round-trip, manifest correctness

docs/
├── talk-script.md         # ~30 min, owner voice (writing-no-slop), [DEMO]/[SLIDE] cues
├── cheat-sheet.md         # printable ELI5 acronym glossary
└── superpowers/specs/2026-08-27-webgpu-inference-engine-design.md  # source design

examples/
└── prompts.json           # curated suggested prompts (shown at model's best)
```

**Structure Decision**: single repo, four cooperating surfaces — `src/` (engine
library, framework-free), `app/` (Vite demo consuming the engine), `scripts/` (Python
convert/upload), `docs/` (talk materials). This mirrors the five-unit architecture in
the design doc and keeps the engine independently testable and publishable (Principle
I/II). The kernels live as standalone `.wgsl` files precisely so "view kernel source"
renders the shipped artifact, not a copy.

## Complexity Tracking

> No Constitution violations require justification. Table intentionally empty.

The single non-trivial added abstraction — a register-blocked 32×32 matmul variant
alongside the 16×16 baseline — is justified by the hard 256-invocation floor (research
R4) and gated on a runtime limit check; the simpler single-tile approach is retained as
the portable default, so this is optimisation-behind-detection, not gratuitous
complexity (Principle V satisfied without an exception entry).
