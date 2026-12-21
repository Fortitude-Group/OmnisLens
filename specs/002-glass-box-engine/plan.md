# Implementation Plan: OmnisLens, the glass-box local inference engine (phase one)

**Branch**: `002-glass-box-engine` (work lands on `master`, per the owner's no-PR rule) | **Date**: 2026-12-17 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/002-glass-box-engine/spec.md`

## Summary

OmnisLens (`omnis-lens` crate, `oil` command) is a native Rust inference engine on **wgpu 31.0.1**
whose WGSL kernels run on Vulkan, Metal and DX12, and in the browser. It loads users' existing
**GGUF** files, using the quant blocks directly on the GPU. It runs the **Qwen3.5 hybrid** family
(0.8B–9B, plus Qwen3.8-27B where memory allows) and Qwen2.5 as the reference. It serves an
**OpenAI-style API**, and publishes a **live internals stream** (attention, the running-memory
signals of the linear-attention layers, a cheap logit lens, steering) to the existing three.js
visualiser, embedded in the binary.

The speed approach comes from research D2: overhead per dispatch, not kernel arithmetic, is what
loses to llama.cpp at batch 1. So decode is built as a **pre-built, fused, GPU-resident plan**:

- ≤ 6 dispatches per layer
- bind groups made once
- sampling on the GPU
- one submit per token
- the CPU records the next token while the GPU runs the current one

A reproducible `oil bench` measures everything against pinned llama.cpp builds (CUDA, Vulkan, SYCL,
Metal) and transformers.js. **It runs first, as the baseline.** The win is targeted in order of how
achievable it is: Intel iGPU, then 3080 Ti on Vulkan, then Apple, then CUDA (D5).

## Technical Context

**Language/Version**: Rust 1.96.1 (workspace MSRV 1.87, set by wgpu 31). WGSL for every kernel.
TypeScript 5.7 for the visualiser (existing Vite app), the LM Studio plugin (Node 22) and the
transformers.js benchmark runner.

**Primary Dependencies** (all pinned exactly):
- wgpu 31.0.1
- axum 0.8.9, tokio 1.54.2, tower-http 0.7.1
- rust-embed 8.14.0, clap 4.6.10, rustyline 19.0.0
- minijinja, fancy-regex, unicode-normalization
- memmap2, safetensors, half, bytemuck
- serde/serde_json, tracing
- hf-hub 1.0.0
- Visualiser: three ^0.185 (existing)
- Plugin: @lmstudio/sdk
- Benchmark: @huggingface/transformers 4.3.2 + Playwright

Rejected dependencies and why: [research.md](research.md) D1, D4, D9.

**Storage**: none. Read-only memory-mapped GGUF files. Steering vectors are `.safetensors` plus JSON
shipped in the repo. Benchmark results are JSON files. The visualiser keeps its trace ring in GPU and
host memory, and nothing persists.

**Testing**:
- `cargo test`: unit tests, plus GPU tests on a real wgpu adapter, skipped with a printed reason when
  no adapter is present.
- **Kernel tests against CPU references**, one per kernel and quant type, including edge shapes.
- **Golden parity tests**:
  - greedy token ids against llama.cpp (`llama-server`, temperature 0)
  - tokeniser ids against `llama-tokenize`
- **API contract tests** with the official `openai` Python and JS SDKs.
- Visualiser: vitest unit tests on the websocket client, plus a Playwright smoke test against
  `oil serve`.
- Plugin: vitest against a mock server.
- Benchmark: fixture tests of the honesty rules.

**Target Platform**:
- Windows 10/11 x64, macOS 13+ arm64, Linux x86_64/arm64 (glibc).
- Any GPU with Vulkan 1.2+, Metal 3 or DX12 FL 12_0.
- Browser build: WebGPU-capable Chrome, Edge or Safari (Story 7).

**Project Type**: a CLI plus a local server (Rust workspace), an embedded web visualiser, a
JS plugin, and a benchmark harness.

**Performance Goals**:
- **Primary (FR-029/SC-003a)**: decode tok/s for a Qwen3.5 launch model, beating llama.cpp on at
  least one GPU vendor.
- Engineering targets, 4B Q4_K_M, batch 1 at depth 0:
  - **≥ 75 %** of the bandwidth ceiling on the 3080 Ti, which is ≥ 250 tok/s against a ceiling of
    about 333. That beats llama.cpp's estimated 150–220 (**A**, measured in M2).
  - **≥ 85 %** on the UHD 750, about 15 tok/s or more.
- 0.8B: ≥ 500 tok/s on the 3080 Ti. llama.cpp reaches about 35 % of ceiling on small models.
- Trace off: within 2 % of untraced (SC-005). Visualiser attached: ≥ 70 %.
- Internals reach the visualiser within 1 s (SC-006). The design delivers within 1 frame, about 16 ms.

**Constraints**:
- Nothing leaves the machine (FR-005).
- The server binds to localhost by default (FR-012).
- Must fit the 12 GB 3080 Ti for models up to 9B Q4.
- Bindings ≤ 1 GiB per slice.
- Command buffers are single-use: recording must cost ≤ 1 ms per token.
- The Intel iGPU subgroup width varies (8/16/32), so kernels are written width-agnostic.

**Scale/Scope**:
- One local user, a single request queue (no batching).
- Context up to the model's limit (262 144), with KV memory only for the 1-in-4 full-attention
  layers.
- About 25–35 WGSL kernels, about 12–15 k lines of Rust, 4 GGUF quant types plus the float types.

## Constitution Check

*GATE: checked before Phase 0 and again after Phase 1. Constitution v1.6.0.*

| Principle | How the plan complies | Status |
|---|---|---|
| Prime Directive / VI Complete the scope | Every spec story has an owner in the structure below. The things deferred out of scope (chunked prefill, `/v1/responses`, the tuned lens, signing) are speed or later-phase items the spec doesn't require. Each is recorded with its reason in research.md. | PASS |
| I Modular & composable | 4 Rust crates with one purpose each (core engine, server, bench, CLI). Kernels are one file per op. The visualiser, plugin and benchmark runners are separate packages talking through versioned contracts. | PASS |
| II Contracts & SemVer | Versioned public surfaces in `contracts/`: CLI 1.0.0, OpenAI-compat HTTP 1.0.0, internals stream protocol 1.0.0 (a `protocol` field in every hello), benchmark result 2.0.0 (MAJOR bump from spec 001's 1.0.0), steering-vector file 1.0.0. Every dependency is pinned exactly. | PASS |
| III Comprehensive tests | Kernel-versus-CPU tests per kernel and quant type with edge shapes. Golden parity against llama.cpp. SDK contract tests. Honesty-rule fixtures for the benchmark. Regression tests for named hazards (tiled V-head indexing, the zero-centred norm, partial RoPE). | PASS |
| IV Deterministic & observable | Greedy decode is bit-stable per device and build (tested: two runs give identical ids). Seeded sampling is reproducible. `tracing` structured logs with a request id per chat call. Every benchmark result carries the machine record. | PASS |
| V Simplicity | We write our own GGUF reader and BPE (small and WASM-friendly) instead of heavy crates. One axum stack for HTTP, SSE and websockets. Two items go in Complexity Tracking. | PASS (justified) |
| VII Tracker is the record | /speckit-tasks mirrors the task list to a private Azure DevOps board. Commits reference work items. | PASS (enforced at tasks) |
| VIII Fresh base | Fetched and fast-forwarded before planning (`master...origin/master` up to date). | PASS |
| IX Ask, then wait | Owner decisions are listed below as **gated**, not assumed: making the GitHub repo public, rented GPU spend, signing spend, launch posting. | PASS |
| X Production waits for a human | Publishing a release, making the repo public and posting launch material are treated as production changes. Each is shown in full and waits for a per-change yes. Releases use the generated `dist` pipeline, never hand-rolled. | PASS |
| XI Mechanism before code | Measurements come before designs that depend on them: M1 dispatch cost before fusion depth, M2 llama.cpp numbers before claims, M4 27B config before support. Findings are marked V/A throughout research.md. | PASS |
| XII Explain every number | Every benchmark figure and visualiser readout carries a what, a why and a what-follows. The benchmark page shows losses (contract rule). The logit-lens view says it's approximate. | PASS |
| XIII Bound every wait | Every benchmark run, download and GPU test has a timeout from its expected length (contract). Delegated agents get deadlines. | PASS |

**Owner decisions gated by IX/X (not taken by this plan):**
1. (Removed 2026-12-17: the owner made beating llama.cpp a hard launch gate with no fallback.)
2. Creating and publishing the public GitHub repo `Fortitude-Group/OmnisLens`.
3. Spending on a rented Linux/AMD GPU for the four-vendor claim.
4. Apple notarisation ($99 a year) and Windows signing.
5. Posting launch material.

**Post-design re-check (after Phase 1)**: the contracts, data model and quickstart introduce no new
violations. The internals stream has its own versioned protocol (II). The trace-off path is a
measured, tested requirement (III/IV). **PASS.**

## Project Structure

### Documentation (this feature)

```text
specs/002-glass-box-engine/
├── spec.md
├── plan.md              # this file
├── research.md          # Phase 0
├── data-model.md        # Phase 1
├── quickstart.md        # Phase 1
├── contracts/
│   ├── cli.md                   # oil commands, flags, exit codes
│   ├── openai-api.md            # HTTP surface and deviations
│   ├── internals-stream.md      # websocket protocol to the visualiser
│   ├── benchmark-result.md      # results file schema + honesty rules (v2.0.0)
│   └── steering-vector.md       # steering file format
├── checklists/requirements.md
└── tasks.md             # /speckit-tasks (not created here)
```

### Source code (repository root)

```text
Cargo.toml                         # workspace (members below), pinned deps, MSRV 1.87
NOTICE                             # attributions (llama.cpp MIT ideas, Qwen Apache-2.0)
crates/
├── omnis-lens-core/               # engine library: native + wasm32
│   ├── src/
│   │   ├── device.rs              # adapter selection, features/limits, capability report
│   │   ├── gguf/                  # reader.rs (header/metadata/tensors), quant.rs (block types)
│   │   ├── tokenizer/             # bpe.rs (byte-level BPE from GGUF), pretok.rs, chat.rs (minijinja)
│   │   ├── model/                 # config.rs, qwen35.rs, qwen2.rs (graph builders)
│   │   ├── plan/                  # decode_plan.rs, prefill_plan.rs, buffers.rs (persistent alloc)
│   │   ├── kernels/               # *.wgsl + mod.rs (pipeline cache, specialisation constants)
│   │   ├── sampler.rs             # GPU sampling params, seeded RNG
│   │   ├── trace.rs               # internals capture, rings, logit lens
│   │   ├── steer.rs               # steering vectors, injection
│   │   ├── session.rs             # generate() streaming API, stop handling, KV/state lifetime
│   │   └── models_dir.rs          # LM Studio / Ollama discovery
│   └── tests/                     # kernel_*.rs, parity_*.rs, gguf_*.rs, tokenizer_*.rs
├── omnis-lens-server/             # axum: OpenAI API, internals websocket, embedded visualiser
│   ├── src/{openai.rs, sse.rs, internals_ws.rs, queue.rs, assets.rs}
│   └── tests/                     # HTTP contract tests
├── omnis-lens-bench/              # oil bench: runners, pinned competitor fetch, report
│   ├── src/{harness.rs, ours.rs, llamacpp.rs, transformersjs.rs, machine.rs, report.rs}
│   └── tests/                     # honesty-rule fixtures
└── omnis-lens/                    # the published crate; bin "oil"
    └── src/{main.rs, cmd/{run.rs, serve.rs, bench.rs, models.rs, steer.rs}}
web/visualiser/                    # moved from app/attention.* (Vite); builds into server assets
integrations/lmstudio-plugin/      # LM Studio generator plugin (TS)
bench/transformersjs/              # Playwright + Chrome runner for transformers.js
bench/prompts/                     # fixed prompt sets (benchmark + parity)
steering/<model>/                  # contrastive pair files + computed vectors (.safetensors + .json)
scripts/                           # dispatch microbenchmark, release helpers
docs/launch/                       # README assets, benchmark page source, demo video scripts
app/, src/, tests/ (existing TS)   # browser demo, kept working until Story 7 replaces src/engine with the wasm core
```

**Structure decision**: a Cargo workspace under `crates/` (the Rust convention, and how `dist` and
crates.io expect it). The existing TypeScript browser demo stays where it is, unchanged, so the
published demo keeps working (Story 7). The visualiser moves to `web/visualiser` and talks to
`oil serve` over the [internals stream](contracts/internals-stream.md).

## Delivery order (feeds /speckit-tasks; parallel streams marked)

1. **Measure first (blocking):**
   - M1 dispatch microbenchmark
   - M2 llama.cpp baseline on the dev box (CUDA/Vulkan/SYCL, launch models from the local Ollama
     blobs plus unsloth Q4_K_M)
   - baseline (a): re-measure the current browser engine
   - M4 the 27B config
2. **The engine** (core crate). These run in parallel once the device/buffer skeleton exists:
   - GGUF reader + quant kernels
   - tokeniser + chat template
   - Gated DeltaNet + conv kernels
   - attention / RoPE / norm kernels
   - sampler

   Then the qwen35 graph and the decode plan. **The first correct build = baseline (c).**
3. **Speed loop**: fusion, GEMV tuning per vendor, against `oil bench`, until the target or the
   launch gate is met (beating llama.cpp is a hard gate, with no fallback).
4. **In parallel with 3**:
   - the server (OpenAI API, internals websocket)
   - the visualiser port (websocket client, linear-memory view, logit lens view, steering panel)
   - steering vectors
   - the LM Studio plugin
   - the installer and release pipeline
   - launch kit drafts
5. **Story 7**: WASM build of the core replaces `src/engine` in the browser demo.

## Complexity Tracking

| Item | Why needed | Simpler alternative rejected because |
|---|---|---|
| Four Rust crates, not one | The core must compile to wasm32 without tokio/axum. The benchmark pulls in process and download code that the engine must not ship in WASM. The published crate needs a stable name for `oil`. | One crate with feature flags: features leak into the WASM build and blur ownership. Splitting is cheaper than policing `cfg`s. |
| Optional SPIR-V/MSL passthrough for 2–3 hot kernels | Only if measurement shows naga output is the gap (research D1: naga's Metal binding cost 26 % in one matmul). | WGSL-only is the default and stays the source of truth. Passthrough is added per kernel, behind a measured gain, with the WGSL version kept as the WASM path and the test reference. |
