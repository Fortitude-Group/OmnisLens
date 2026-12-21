---
description: "Task list for WebGPU Inference Engine implementation"
---

# Tasks: WebGPU Inference Engine

**Input**: Design documents from `specs/001-webgpu-inference-engine/`
**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/, quickstart.md

**Tests**: INCLUDED. Constitution Principle III mandates comprehensive coverage of
public contracts + edge cases at merge, and spec FR-017 explicitly requires per-kernel
correctness tests and the token-agreement check in the suite. Test-first ordering is
optional (Principle III) — tests are listed alongside implementation, not gated red-first.

**Organization**: Tasks grouped by user story. The engine library is the shared
foundation (Phase 2); each user story (Phase 3+) is a thin, independently-testable
surface on top of it.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: parallelizable — different files, no dependency on an incomplete task
- **[Story]**: US1–US4 (user-story phases only)
- Exact file paths included

## Parallelism note (per repo CLAUDE.md — fan out by default)

Four largely independent tracks can run concurrently once the foundation is up: the
**kernels** (T016–T023, one file + test each), the **tokeniser** (T013–T015), the
**convert pipeline** (T006–T009, Python, no WebGPU), and the **talk materials**
(T044–T045, prose). At `/speckit-implement` these fan out as concurrent agents; the
serial spine is device → loader → (kernels ∥) → KV cache → generation loop → oracle.

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Project scaffolding and toolchains.

- [X] T001 Create the repo structure per plan.md (`src/engine`, `src/kernels`, `src/tokeniser`, `src/bench`, `app`, `scripts`, `tests/{unit,integration,e2e,fixtures,convert}`, `docs`, `examples`)
- [X] T002 Initialize the TS project: `package.json`, `tsconfig.json` (`strict`), Vite 6, Vitest, `@webgpu/types`; versions pinned via `pnpm-lock.yaml` + `packageManager` (Constitution II). NOTE: machine npm is broken (nvm/Node mismatch) — project uses **pnpm via Corepack** (`corepack pnpm@9.15.4 …`)
- [X] T003 [P] Configure ESLint (flat) + Prettier and `lint`/`format`/`build`/`test`/`typecheck` scripts — typecheck + lint verified green
- [X] T004 [P] Create `scripts/requirements.txt` (`numpy`, `safetensors`, `huggingface_hub`, `onnxruntime`, `pytest`) — NOTE: dropped `torch` (no wheels for Python 3.14); quantiser uses numpy, reference logits use onnxruntime
- [X] T005 [P] WebGPU test runner via `@vitest/browser` + Playwright (`vitest.gpu.config.ts`, `pnpm test:gpu`), plus `tests/gpu/harness.ts`. NOTE: **headed** Chrome — headless refused a WebGPU adapter on this box (3 configs tried); CI would need a headless-WebGPU fix. Smoke test green.

---

## Phase 2: Foundational (the Engine — BLOCKING)

**Purpose**: The complete, correctness-proven inference engine library. No user-story
UI can function until this is done. Ends on the three-level correctness gate.

**⚠️ CRITICAL**: All user stories depend on this phase.

### Weight conversion pipeline (Python — parallel track, no WebGPU)

- [X] T006 [P] `scripts/convert.py`: hand-rolled safetensors reader (bf16/fp16→fp32), pin config from source `config.json`, emit `manifest.json` per contracts/weight-format.md. Keeps **verbatim HF tensor names** (`model.layers.{i}.self_attn.q_proj.weight`, `model.embed_tokens.weight`) — the loader (T012) MUST expect these exact names
- [X] T007 `scripts/convert.py`: int4 group-32 symmetric quantiser + nibble packer → `weights.int4.bin`; also emits the fp16 reference build `weights.fp16.bin` (research R3)
- [X] T008 [P] `tests/convert/test_roundtrip.py` (pytest, 7/7 green in-repo): dequant error ≤ group scale, manifest invariants, byte-level nibble-order (low=even), tied embedding once, fp16 round-trip
- [X] T009 [P] `scripts/upload_weights.py`: HF Hub upload + commit-pinned `resolve/<sha>/…` URL. NOTE: implemented + `--help` verified; NOT exercised against live HF (needs auth + the real weights)

### Engine substrate (TypeScript)

- [X] T010 `src/engine/device.ts`: `probeCapabilities()` (adapter, six limits, subgroups/f16, variant selection) + `acquireDevice()` (opts into shader-f16). Typechecks; exercised via the GPU harness. Direct capability-panel test lands with T043.
- [X] T011 [P] `src/engine/buffers.ts`: storage/uniform helpers, binding-size checks (typed EngineError), f32 readback
- [ ] T012 `src/engine/loader.ts`: fetch weights (progress + `AbortSignal`), parse MAGIC/header/manifest, upload buffers, build tensor map, assert format version + device limits, throw typed `EngineError` codes — depends on T010, T011
- [X] T013 [P] `src/tokeniser/bpe.ts`: byte-level BPE encode/decode (GPT-2 byte map, Qwen pre-token regex) loading Qwen `vocab.json` + `merges.txt`
- [X] T014 [P] `src/tokeniser/chatml.ts`: ChatML prompt formatting (splices special-token ids around BPE segments) + EOS `<|im_end|>` (151645)
- [X] T015 [P] `tests/unit/tokeniser.test.ts` (6/6 green): synthetic round-trip + **oracle vs the real Qwen tokeniser via transformers.js** (BPE ids AND ChatML template both match exactly)

### Kernels (parallel fan-out — one `.wgsl` + annotation header + unit test each)

> Each kernel file MUST carry the annotation header in contracts/kernel-annotation.md;
> each test compares against a numpy/CPU golden tensor in `tests/fixtures/` (Level-1
> correctness, FR-017). All eight are mutually independent → all [P].

- [X] T016 [P] `src/kernels/rmsnorm.wgsl` (256-thread shared-memory tree reduction, eps 1e-6, annotation header) + `tests/gpu/rmsnorm.gpu.test.ts` — golden vs CPU ref, green (incl. hidden not ÷256)
- [X] T017 [P] `src/kernels/rope.wgsl` (rotate-half, θ=1e6, head_dim 64) + `tests/gpu/rope_swiglu.gpu.test.ts` — golden vs CPU ref, green
- [X] T018 [P] `src/kernels/softmax.wgsl` (stable row-wise, standalone annotated) + `tests/gpu/softmax_gemv_sampling.gpu.test.ts` — golden vs CPU ref, green
- [X] T019 [P] `src/kernels/swiglu.wgsl` (fused silu(gate)*up) + `tests/gpu/rope_swiglu.gpu.test.ts` — golden vs CPU ref, green
- [X] T020 [P] `src/kernels/sampling.wgsl` (greedy argmax via IEEE→ordered-u32 + atomicMax/Min; temp/top-k/top-p live in genloop) + golden test, green
- [X] T021 [P] `src/kernels/matmul_q4.wgsl` (tiled 16×16, **BK=32=one quant group**, fused int4 dequant, optional bias) + `tests/gpu/matmul_q4.gpu.test.ts` — golden vs dequantised-weight matmul, 3/3 green incl. real K=896. Shared int4 quantiser in `tests/gpu/int4.ts` matches the contract. NOTE: fp16-weight path deferred to the oracle/engine work (T029); scales are f32 in the GPU buffer (loader converts fp16→f32 on upload)
- [X] T022 [P] `src/kernels/matmul_gemv.wgsl` (decode M=1, one output/thread, int4 dequant) + golden vs CPU GEMV, green
- [X] T023 [P] `src/kernels/attention.wgsl` (GQA 14:2, causal, single-pass online/flash softmax) + `tests/gpu/attention.gpu.test.ts` — golden vs CPU ref (prefill, decode, real 14:2 @ headDim 64), green
- [X] T024 `src/kernels/annotations.ts`: header parser + `tests/unit/annotations.test.ts` — every shipped kernel has a complete header within the WebGPU floor (256 invocations / 16 KiB), 9/9 green

### Assembly + optimisation variants

- [X] T025 [P] Per-layer GQA KV cache (in `src/engine/forward.ts`): one K/V buffer per layer, append at position, `createKVCache`/`destroyKVCache`
- [X] T026 `src/engine/forward.ts` + `engine.ts` + `kernels.ts` + `weights.ts`: full 24-layer forward pass + `generateGreedy` + public `Engine` (load URLs → tokenise → stream decoded `Token`s). **VERIFIED on the REAL Qwen2.5-0.5B int4 weights**: "capital of France, one word" → "Paris", deterministic. Also matches a CPU reference transformer to ~1e-6 on a tiny model. (Sampled temp>0 path: greedy only for now)
- [ ] T027 `src/kernels/matmul_q4.wgsl` register-blocked 32×32 variant behind a runtime limit check + subgroup-reduction fast-path gated on `device.features` (research R4) — depends on T021, T023, T026

### Correctness gate (three-level oracle — research R3, FR-008/SC-002)

- [ ] T028 `scripts/gen_reference_logits.py`: emit PyTorch/HF fp32 reference logits + greedy tokens for the prompt set into `tests/fixtures/reference/` — depends on T006
- [ ] T029 `tests/integration/oracle_fp16.test.ts` (Level 2): assembled **fp16** engine vs reference fp32 logits → **exact greedy token agreement** — depends on T026, T028
- [ ] T030 `tests/integration/oracle_int4.test.ts` (Level 3): int4 vs fp16 logit max-abs/cosine within tolerance + greedy agreement-rate report — depends on T026, T028

**Checkpoint**: the engine loads, generates, and is proven correct. User stories can begin.

---

## Phase 3: User Story 1 - Watch a language model think, in a browser tab (P1) 🎯 MVP

**Goal**: A visitor submits a prompt and coherent tokens stream in with a live tok/s +
TTFT readout, entirely client-side.

**Independent Test**: On a WebGPU machine, submit a curated prompt → coherent stream,
tok/s updates live, TTFT shown, and DevTools shows no inference network calls during
generation.

- [X] T031 [P] [US1] `examples/prompts.json`: curated prompts
- [X] T032 [US1] `app/index.html` + `app/main.ts` + `style.css`: Vite shell, engine load with download-progress bar + warm-up pass. **Live-verified in real Chrome.**
- [X] T033 [US1] Prompt box + curated-prompt chips + free-form input (in `app/main.ts`) (FR-004)
- [X] T034 [US1] Streaming token render + live tok/s + per-run TTFT. **Verified live: 15.7 tok/s, 430ms TTFT on Ampere** (FR-002/003)
- [X] T035 [US1] no-WebGPU detection → clear message (recorded-demo wired in Polish) so the page never hangs
- [~] T036 [US1] End-to-end **live-verified in Chrome** ("Paris" + streamed matmul answer, no server calls during generate). Automated DOM e2e still to add.

**Checkpoint**: MVP demo is fully functional and demonstrable.

---

## Phase 4: User Story 2 - An honest head-to-head against an off-the-shelf runtime (P2)

**Goal**: "Race transformers.js" runs the same prompt on both engines, same machine,
and reports load/TTFT/tok-s with wins and losses labelled.

**Independent Test**: Run the race with greedy decoding → panel shows both engines'
metrics with the difference explicit and losses shown; a soft token-agreement % is
reported.

- [ ] T037 [P] [US2] `src/bench/rival-transformersjs.ts`: `@huggingface/transformers` 4.2.0, `device:'webgpu'`, `dtype:'q4f16'`, `onnx-community/Qwen2.5-0.5B-Instruct`, self-hosted assets, streaming timings (research R2)
- [ ] T038 [US2] `src/bench/harness.ts`: same-prompt runner, warm-up invariant, metrics, `BenchmarkResult` (contracts/benchmark-result.md) — depends on T026, T037
- [ ] T039 [US2] Soft greedy token-agreement % (ours vs rival) in the harness (non-gating, research R3) — depends on T038
- [ ] T040 [US2] `app/ui/benchmark.ts`: "Race transformers.js" panel — side-by-side live counters + final table, per-metric win/loss with **losses shown**, what/why per figure (Constitution XII) — depends on T038
- [ ] T041 [US2] `tests/e2e/benchmark.test.ts`: fairness invariants enforced; a "rival-wins" fixture renders the loss visibly (FR-009) — depends on T040

**Checkpoint**: honest, reproducible benchmark works.

---

## Phase 5: User Story 3 - See the kernels and what the machine can do (P3)

**Goal**: "View kernel source" shows the annotated WGSL; a capability panel reports the
hardware.

**Independent Test**: Open the source viewer → every kernel shown with its explanation;
open the capability panel → adapter + feature availability shown.

- [ ] T042 [US3] `app/ui/source-viewer.ts`: render each shipped `.wgsl` verbatim + its parsed annotation, syntax-highlighted, `matmul_q4` featured (FR-010) — depends on T024
- [ ] T043 [US3] `app/ui/capability.ts`: adapter, the six compute limits, subgroups/f16 presence, selected kernel variants (FR-011) — depends on T010
- [ ] T044 [US3] `tests/e2e/inspect.test.ts`: viewer lists all kernels with complete headers; capability panel matches `probeCapabilities()` — depends on T042, T043

**Checkpoint**: the "hand-written & readable" proof is visible in the demo.

---

## Phase 6: User Story 4 - Deliver a talk on how inference works (P2)

**Goal**: A ~30-minute talk script + a printable ELI5 cheat sheet, driven off the real
engine's real numbers, standing alone if the demo can't run.

**Independent Test**: The script delivers in ~25–35 min without the live demo; a
programmer new to inference can explain token/attention/quantisation from the cheat
sheet.

> T045–T046 are prose and can start early (in parallel with Phases 2–5) using
> placeholder figures; T047 finalises them once real numbers exist. Authored via the
> **writing-no-slop** skill (owner voice, British English).

- [X] T045 [P] [US4] `docs/talk-script.md`: ~30 min, Rob's voice (writing-no-slop), full arc + the **attention-steering** theme woven through, `[DEMO:]`/`[SLIDE:]` cues, the two real WebGPU war stories as PS/PPS (FR-014, SC-006)
- [X] T046 [P] [US4] `docs/cheat-sheet.md`: one page, ~25 terms, each with plain-English + a programmer analogy (FR-015, SC-005)
- [ ] T047 [US4] `scripts/capture-bench.md` procedure; capture the real tok/s/TTFT numbers **and a screen recording on the target Dell**; embed real figures into the script/slides and `app/recorded-demo/` (FR-016) — depends on T036, T041

**Checkpoint**: talk deliverable complete and truthful.

---

## Phase 6b: US5 (bonus) - Attention steering visualisation

**Goal**: Show live which earlier tokens each generated word attends to, so the
prompt visibly steers the output. Design: `docs/attention-viz-design.md`.

- [X] T054 [US5] `src/kernels/attention_weights.wgsl`: head-averaged causal softmax weights `[nQ, nKV]`, off the hot path + golden test (rows sum to 1, causal zeros)
- [X] T055 [US5] Engine hook: `captureAttentionLayer` on generate exports one layer per step; `Token.attention` carries the weights; `contextTokens()` gives display text
- [X] T056 [US5] `app/attention.html/.ts`: immersive 3D view (Three.js + bloom), tokens as glowing nodes, attention arcs per generated word, layer slider. **Verified live in Chrome, looks stunning.**
- [~] T057 [US5] Steering exploration works by re-running with a changed prompt/layer; a dedicated side-by-side split view is still to add.

---

## Phase 7: Polish & Cross-Cutting Concerns

**Purpose**: Edge cases, degradation, docs, deploy.

- [ ] T048 [P] Full graceful degradation: no-WebGPU / null-adapter → explanation + the recorded demo from `app/recorded-demo/`; `tests/e2e/degradation.test.ts` (FR-012, SC-007) — depends on T035, T047
- [ ] T049 [P] Error-path tests `tests/e2e/errors.test.ts`: interrupted/failed download and oversized-binding → specific `EngineError` codes (edge cases) — depends on T012
- [ ] T050 [P] `README.md` + engine API/reference docs derived from `contracts/`
- [ ] T051 Run the full `quickstart.md` validation end to end and record results
- [ ] T052 [P] Accessibility + perf pass on the demo UI (audit skill)
- [ ] T053 Deploy the demo page to a `fortitude-omnis.group` subdomain per the Fortitude web playbook (dev/preview-class; weights fetched from HF Hub) — depends on T036, T040, T044

---

## Dependencies & Execution Order

### Phase dependencies

- **Setup (P1)** → no deps.
- **Foundational (P2)** → after Setup. **Blocks all user stories.** Internal spine:
  T010 → T012 → T026 → T027/T029/T030; kernels T016–T023 ∥ after Setup; convert
  T006→T007→T008/T009 ∥ independent; tokeniser T013/T014→T015 ∥.
- **US1 (P3)** → after Foundational (needs T026).
- **US2 (P4)** → after Foundational; independent of US1.
- **US3 (P5)** → after Foundational (T024/T010); independent of US1/US2.
- **US4 (P6)** → prose (T045/T046) can start after **plan** (now), parallel to everything;
  T047 needs US1+US2 demos.
- **Polish (P7)** → after the stories it references.

### Independent test criteria (per story)

- **US1**: coherent stream + live tok/s + TTFT, no network during generate.
- **US2**: same-machine race, metrics with losses shown, soft agreement %.
- **US3**: all kernels shown+annotated; capability panel matches probe.
- **US4**: ~30-min standalone script; cheat-sheet comprehension.

### Parallel opportunities

- Setup: T003, T004, T005 in parallel.
- Foundational: the **kernel fan-out T016–T023** (8 concurrent), the **convert track**
  (T006–T009), and the **tokeniser track** (T013–T015) all run concurrently; T011, T025
  are [P] against the loader/engine work.
- After Foundational: US1, US2, US3 can be built in parallel; US4 prose runs alongside from the start.

---

## Parallel Example: the kernel fan-out (Foundational)

```text
# Eight independent kernel tasks, each its own .wgsl + test — launch together:
Task T016: rmsnorm.wgsl + test
Task T017: rope.wgsl + test
Task T018: softmax.wgsl + test
Task T019: swiglu.wgsl + test
Task T020: sampling.wgsl + test
Task T021: matmul_q4.wgsl + test
Task T022: matmul_gemv.wgsl + test
Task T023: attention.wgsl + test
# Meanwhile, in parallel tracks:
Task T006–T009: convert pipeline (Python)
Task T013–T015: tokeniser
```

---

## Implementation Strategy

### MVP first (US1)

1. Phase 1 Setup → 2. Phase 2 Foundational (the engine + oracle) → 3. Phase 3 US1 →
4. **STOP & VALIDATE** US1 independently → 5. demo the token stream.

The bulk of the effort is Foundational: matching a tuned runtime with hand-written
kernels is the whole point, so the engine + its correctness gate is the real MVP work;
US1 is the thin surface that makes it visible.

### Incremental delivery

Foundation → US1 (MVP demo) → US2 (honest benchmark) → US3 (view source) → US4 (talk)
→ Polish (degradation, deploy). Each adds value without breaking the last.

---

## Notes

- [P] = different files, no incomplete-task dependency.
- Commit after each task or logical group; reference the task ID in the message
  (Constitution VII traceability — no external tracker configured, so `tasks.md` +
  commit hashes are the record).
- The "workgroup-size" war story (the article/talk PS) is expected to surface at
  T021/T027 — keep a real log of it.
- Numbers are captured on the target Dell (T047) and reported honestly (Constitution XII).
