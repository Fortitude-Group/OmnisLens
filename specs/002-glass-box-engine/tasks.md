---
description: "Task list for OmnisLens phase one (spec 002)"
---

# Tasks: OmnisLens, the glass-box local inference engine (phase one)

**Input**: `specs/002-glass-box-engine/` (spec.md, plan.md, research.md, data-model.md, contracts/, quickstart.md)

**Tests**: REQUIRED. Constitution III needs comprehensive tests on every public contract, and the
spec's honesty and parity requirements (FR-004, FR-024, SC-001/002/005) can only be shown by tests.
A task's tests ship in the same task, or in the [P] test task next to it.

**Launch gate**: beating llama.cpp's decode speed on at least one GPU vendor (FR-029, SC-003a) is a
**hard gate with no fallback**. Phase 7 loops until it's met, and Phase 8 (launch) can't start
before then.

## Format: `- [ ] T### [P?] [US#?] Description with file path`

- **[P]**: can run in parallel. It touches different files and depends on nothing unfinished.
- **[US#]**: the user story from spec.md. Setup, Foundational, Launch-gate and Polish tasks carry no
  story label.
- Every GPU test calls `tests/common::gpu_or_skip()`. Without an adapter it prints why and skips.
  It never passes silently.
- Every long-running step carries the timeout from `contracts/cli.md` (Constitution XIII).
- Commits reference the task's Azure DevOps work item (`AB#<id>`, Constitution VII). The board is private: Epic AB#2760, with one User Story per phase and one Task per task. Each task's id is at the end of its first line.

---

## Phase 1: Setup (shared infrastructure)

- [X] T001 Create the Cargo workspace in `Cargo.toml`: (AB#2762)
  - members: `crates/omnis-lens-core`, `crates/omnis-lens-server`, `crates/omnis-lens-bench`, `crates/omnis-lens`
  - `[workspace.package]`: edition 2024, rust-version 1.87, license MIT, authors "Fortitude Omnis Group Ltd"
  - `[workspace.dependencies]` pinned with `=`: wgpu 31.0.1, axum 0.8.9, tokio 1.54.2, tower-http 0.7.1, rust-embed 8.14.0, clap 4.6.10, rustyline 19.0.0, hf-hub 1.0.0, plus current exact versions of minijinja, fancy-regex, unicode-normalization, memmap2, safetensors, half, bytemuck, serde, serde_json, tracing, tracing-subscriber, thiserror, pollster
  - add `rust-toolchain.toml` pinning 1.96.1
- [X] T002 [P] Scaffold `crates/omnis-lens-core/` (`Cargo.toml`, `src/lib.rs` with the module stubs from the plan.md tree), compiling for native and `wasm32-unknown-unknown`. Gate the memmap2 and thread code behind `cfg(not(target_arch = "wasm32"))`. (AB#2763)
- [X] T003 [P] Scaffold `crates/omnis-lens-server/` (`Cargo.toml`, `src/lib.rs` with stubs for `openai`, `sse`, `internals_ws`, `queue`, `assets`). (AB#2764)
- [X] T004 [P] Scaffold `crates/omnis-lens-bench/` (`Cargo.toml`, `src/lib.rs` with stubs for `harness`, `ours`, `llamacpp`, `transformersjs`, `machine`, `report`). (AB#2765)
- [X] T005 [P] Scaffold `crates/omnis-lens/`: (AB#2766)
  - published crate name `omnis-lens`, `[[bin]] name = "oil"`
  - `src/main.rs` with a clap derive tree for every command and flag in `contracts/cli.md`
  - handlers that aren't built yet exit 1 with "not built yet: <command>"
- [X] T006 [P] Add lint and format config: `rustfmt.toml`, `clippy.toml`, and a workspace `[lints]` table with warnings denied in CI. Add `target/`, `results/raw/` and `.cache/` to `.gitignore`. (AB#2767)
- [X] T007 [P] Add `LICENSE` (MIT, © 2026 Fortitude Omnis Group Ltd) and `NOTICE`: (AB#2768)
  - llama.cpp/ggml (MIT): kernel ideas and quant layouts
  - Qwen3.5 weights (Apache-2.0)
  - three.js (MIT)
- [X] T008 [P] Add the CI pipeline `azure-pipelines.yml`: `cargo fmt --check`, `cargo clippy --workspace -- -D warnings`, `cargo test --workspace` (GPU tests skip on hosted agents), `cargo build --target wasm32-unknown-unknown -p omnis-lens-core`. (AB#2769)
- [X] T009 [P] Write the GPU test helper `crates/omnis-lens-core/tests/common/mod.rs`: (AB#2770)
  - `gpu_or_skip()` picks the adapter from `OIL_TEST_GPU` (index or name substring)
  - CPU-reference comparison helpers `max_abs_diff`, `max_rel_diff`, `argmax_eq`

---

## Phase 2: Foundational (blocks every story)

### 2a. Measure first (Constitution XI, research M1–M4). These run in parallel with 2b.

- [X] T010 [P] **M1, dispatch microbenchmark** in `crates/omnis-lens-bench/examples/dispatch_bench.rs`: (AB#2772)
  - wgpu 31.0.1 with N ∈ {100, 250, 500, 1000} trivial compute dispatches per submit
  - variants:
    - one pass vs a pass per dispatch
    - every dispatch writing one shared buffer vs separate buffers
    - per-dispatch params in immediates vs a uniform ring
    - bind groups pre-created vs created per token
  - measure CPU record+submit time and GPU time (timestamp queries)
  - run on the RTX 3080 Ti and the UHD 750
  - write `specs/002-glass-box-engine/measurements/m1-dispatch.md` with a µs-per-dispatch table and the fusion depth it implies
- [X] T011 [P] **M2, llama.cpp baseline**: write `scripts/baseline/llamacpp-baseline.ps1`. (AB#2773)
  - download llama.cpp **b13435** `win-cuda-12.4-x64` + `cudart-…-12.4`, `win-vulkan-x64` and `win-sycl-x64` zips into `%LOCALAPPDATA%\omnis-lens\cache\llamacpp\b13435\<backend>\`
  - also download b12966 Vulkan, to check the regression in issue #34640
  - run `llama-bench -ngl 99 -fa on -p 512 -n 128 -d 0,512,2048 -r 10 -o json` with `-dev` set for each GPU, on:
    - the Ollama blobs for `qwen3.5:0.8b` and `qwen3.5:4b`
    - `unsloth/Qwen3.5-4B-GGUF` Q4_K_M
  - each run has a 20-minute timeout
  - save the raw JSON to `results/baseline/llamacpp-<gpu>-<backend>-<build>.json` and a summary to `specs/002-glass-box-engine/measurements/m2-llamacpp.md`
- [X] T012 [P] **M2 on the Mac mini**: (AB#2774)
  - write `scripts/baseline/llamacpp-baseline.sh` (macOS arm64 Metal zip of b13435, same models and flags)
  - run it on the Mac mini over SSH (`ssh <mac-mini>`)
  - record the chip, memory and macOS in `measurements/m2-llamacpp.md`

  Needs the Mac mini's SSH host. If it isn't in project memory, ask the owner. Don't guess.
- [X] T013 [P] **Baseline (a), the current browser engine**: write `scripts/baseline/browser-baseline.ts` (Playwright + Chrome with WebGPU). (AB#2775)
  - run the existing `app/main.ts` race (our engine against transformers.js 4.2.0, Qwen2.5-0.5B) 10 times on the 3080 Ti and the UHD 750
  - write `results/baseline/browser-engine.json`, matching the published 11.6 tok/s against 20.3 tok/s figures
- [X] T014 [P] **M4, Qwen3.8-27B**: fetch `Qwen/Qwen3.8-27B/config.json` and the GGUF header of `unsloth/Qwen3.8-27B-GGUF` Q4_K_M with an HTTP Range request, without downloading the file. (AB#2776)
  - record layers, heads, linear-head counts, tensor naming and file bytes in `measurements/m4-qwen38-27b.md`
  - update research.md D3
- [X] T015 [P] **M3, cooperative matrix**: record the cooperative-matrix properties `vulkaninfo` reports for both GPUs in `measurements/m3-coopmat.md` (prefill only). (AB#2777)

### 2b. Engine core (crates/omnis-lens-core)

- [X] T016 Write device selection and the capability report in `crates/omnis-lens-core/src/device.rs`. (AB#2778)
  - enumerate adapters, and select by index, name or backend
  - request every feature in research D1 the adapter has, with `required_limits = adapter.limits()`
  - `CapabilityReport` (serde) lists granted features and limits, driver, and vendor
  - errors map to exit code 4, with the update route
  - tests: `tests/device.rs`
- [X] T017 [P] Write the GGUF reader in `crates/omnis-lens-core/src/gguf/reader.rs`. (AB#2779)
  - v2/v3 magic and version
  - every metadata value type, including nested arrays
  - tensor infos and `general.alignment` (default 32)
  - native files are memory-mapped through memmap2; WASM takes a `&[u8]`
  - errors name the file and the problem: bad magic, truncated file, unknown type
  - tests in `tests/gguf_reader.rs`:
    - a synthetic GGUF writer fixture
    - truncated and corrupt files
    - the local Ollama `qwen3.5` blobs, an ignored test that runs when they're present
- [X] T018 [P] Write the quant types and CPU reference dequant in `crates/omnis-lens-core/src/gguf/quant.rs`. (AB#2780)
  - F32, F16, BF16, Q8_0, Q4_K, Q5_K and Q6_K, with block sizes and layouts from `ggml-common.h`/`ggml-quants.c` (research D4)
  - fixture script `scripts/fixtures/make-quant-fixtures.py` uses `gguf-py` to make random blocks plus expected f32 output in `tests/fixtures/quant/`
  - tests: `tests/quant_reference.rs`
- [X] T019 Write ModelConfig from GGUF metadata in `crates/omnis-lens-core/src/model/config.rs`. (AB#2781)
  - covers `qwen35` and `qwen2`
  - `layer_kind[]` from `full_attention_interval` or `attention.recurrent_layers`
  - detects Split vs Merged tensor naming
  - tied output when `output.weight` is absent
  - invariant `n_v_heads % n_k_heads == 0`
  - unsupported architecture or qtype gives exit code 3, naming it
  - tests in `tests/model_config.rs` use header-only fixtures cut from the 0.8B and 4B GGUFs by `scripts/fixtures/cut-gguf-header.py`
- [X] T020 [P] Write the byte-level BPE tokeniser in `crates/omnis-lens-core/src/tokenizer/bpe.rs` and `pretok.rs`. (AB#2782)
  - built from `tokenizer.ggml.tokens`/`merges`/`token_type`
  - the pre-tokeniser regex is chosen by `tokenizer.ggml.pre` (`qwen35`, `qwen2`), using fancy-regex for the `\s+(?!\S)` lookahead
  - NFC normalisation and special tokens
  - a streaming decoder that holds back incomplete UTF-8
  - port the logic of `src/tokeniser/bpe.ts`
- [X] T021 [P] Build the tokeniser parity fixtures and test. (AB#2783)
  - corpus `tests/fixtures/tokenizer/corpus.txt`: English, code, emoji, CJK, Arabic, combining marks, digit runs, whitespace runs
  - `scripts/fixtures/make-tokenizer-fixtures.ps1` runs `llama-tokenize` from the T011 cache for qwen3.5 and qwen2.5, writing `tests/fixtures/tokenizer/*.json`
  - test `crates/omnis-lens-core/tests/tokenizer_parity.rs` requires exact id equality
- [X] T022 [P] Write the chat template renderer in `crates/omnis-lens-core/src/tokenizer/chat.rs`. (AB#2784)
  - minijinja renders `tokenizer.chat_template` with `messages`, `add_generation_prompt` and `enable_thinking`
  - thinking defaults to off for 0.8B/2B and on for 4B/9B
  - sampling defaults come from the research D9 / R2 tables
  - `scripts/fixtures/make-chat-fixtures.py` renders the HF templates with jinja2 into `tests/fixtures/chat/*.txt`
  - test: `tests/chat_template.rs`
- [X] T023 Write persistent GPU buffers in `crates/omnis-lens-core/src/plan/buffers.rs`. (AB#2785)
  - tensor upload sliced at ≤ 1 GiB per binding
  - one buffer per logical activation, never a shared arena (research D2)
  - a ring for the per-token params
  - a mapped staging ring that reads the token id one token behind
  - tests: `tests/buffers.rs`
- [X] T024 Write the kernel registry in `crates/omnis-lens-core/src/kernels/mod.rs`. (AB#2786)
  - WGSL is included with `include_str!`
  - specialisation constants for workgroup size and subgroup on/off
  - pipeline cache on disk under the user cache dir
  - port `src/kernels/annotations.ts` and its test to Rust: every `.wgsl` file needs a complete `@kernel/@summary/@computes/@workgroup/@shared/@features` header (`tests/kernel_annotations.rs`)

### 2c. Kernels

Every kernel goes in `crates/omnis-lens-core/src/kernels/` and has a CPU-reference test at
`crates/omnis-lens-core/tests/kernel_<name>.rs`, including edge shapes:
- K that isn't a multiple of the block size
- N = 1
- the largest tensor shapes of the 9B model
- devices with and without subgroups

- [X] T025 [P] `gemv_q4k.wgsl`: (AB#2787)
  - M = 1 dequant-GEMV over raw Q4_K blocks, with coalesced loads
  - subgroup reduction, with a shared-memory reduction when subgroups are missing; width-agnostic for Intel's 8/16/32
  - optional fused input RMSNorm
  - several outputs from concatenated weight views, so QKV/z/α/β run in one dispatch
- [X] T026 [P] `gemv_q5k.wgsl`, the same design for Q5_K. (AB#2788)
- [X] T027 [P] `gemv_q6k.wgsl`, the same design for Q6_K. (AB#2789)
- [X] T028 [P] `gemv_q8_0.wgsl` plus `gemv_float.wgsl` (F32/F16/BF16, for the small tensors). (AB#2790)
- [X] T029 [P] `matmul_quant.wgsl` for prefill (M > 1): (AB#2791)
  - register-blocked tiles, with f16 accumulation inputs where `SHADER_F16` exists
  - quant types Q4_K/Q5_K/Q6_K/Q8_0
- [X] T030 [P] `rmsnorm.wgsl` variants: plain, fused residual-add+norm, per-head (q/k norm), and gated (`·w·silu(z)`, the per-head linear-attention output norm). (AB#2792)
- [X] T031 [P] `rope.wgsl`: (AB#2793)
  - NeoX rotate-half with a precomputed cos/sin table
  - partial rotary (first `n_rot` dims, θ from config)
  - full rotary for qwen2
  - test: text-only MRoPE equivalence on a CPU reference
- [X] T032 [P] Attention kernels: (AB#2794)
  - `attention_decode.wgsl`: split-KV flash-decoding, GQA, head_dim up to 256, f16 KV cache, fused `·σ(gate)` output gate, optional trace output of softmax weights
  - `attention_prefill.wgsl`: causal and tiled
  - tests include 14:2 and 16:4 GQA and context lengths 1, 255, 4096
- [X] T033 [P] `conv1d_silu.wgsl`: depthwise causal conv (kernel 4) with conv-state update, for decode (one token) and prefill (T tokens). (AB#2795)
  - test: prefill over T tokens equals T decode steps
- [X] T034 [P] `gated_delta_net.wgsl`, the recurrent Gated DeltaNet: (AB#2796)
  - fused q/k L2 norm and the 1/√dk scale
  - β = σ(b), g = `ssm_a`·softplus(α + `ssm_dt`)
  - tiled value-head → key-head mapping (`k = v mod Hk`)
  - f32 state update, `o = Sᵀq`
  - the trace outputs from research D7: decay, β, surprise, ‖u‖, ‖S‖_F
  - port the structure of llama.cpp's `gated_delta_net.wgsl` (MIT; attribution in NOTICE)
  - tests:
    - CPU reference
    - **a tiled-vs-interleaved regression test** with Hv = 32, Hk = 16
    - prefill N tokens = N decode steps
- [X] T035 [P] Smaller kernels: (AB#2797)
  - `swiglu.wgsl`, fused with the concatenated gate/up output
  - `residual_add.wgsl`
  - `embed_gather.wgsl` per quant type (Q6_K/Q4_K/Q8_0 rows), reading the token id from a GPU buffer
- [X] T036 [P] `sampler.wgsl`: (AB#2798)
  - greedy argmax
  - temperature, top-k ≤ 64, top-p
  - presence and frequency penalties, using a GPU token-count buffer
  - a seeded Philox RNG
  - writes the chosen id to the buffer that `embed_gather` reads
  - tests: seeded determinism, and the distribution against a CPU sampler over 10⁵ draws

### 2d. Graph, plan, session, correctness

- [X] T037 Write the CPU reference forward in `crates/omnis-lens-core/src/reference/` (feature `reference`, used by tests only). (AB#2799)
  - f32 forward for qwen35 and qwen2 from dequantised GGUF weights
  - ports the `refForward` logic in `tests/gpu/engine_forward.gpu.test.ts`
- [X] T038 Write the qwen35 graph builder in `crates/omnis-lens-core/src/model/qwen35.rs`. (AB#2800)
  - the per-layer kernel sequence for Linear and Full layers, Split and Merged tensor forms, tied and untied LM head
  - outputs decode and prefill dispatch lists
  - test: layer outputs match the T037 reference on the 0.8B model, layer by layer
- [X] T039 [P] Write the qwen2 graph builder in `crates/omnis-lens-core/src/model/qwen2.rs` (qkv bias, full RoPE, tied). Test against the T037 reference on Qwen2.5-0.5B GGUF. (AB#2801)
- [X] T040 Write the decode and prefill plans in `crates/omnis-lens-core/src/plan/decode_plan.rs` and `prefill_plan.rs`. (AB#2802)
  - pipelines and bind groups are built once
  - per-token scalars travel in immediates
  - one submit per token
  - the CPU records token N+1 on the engine thread while the GPU runs token N
  - the token-id readback runs one behind
  - test: the dispatch count per token is logged and asserted against the plan's budget
- [X] T041 Write the session in `crates/omnis-lens-core/src/session.rs`. (AB#2803)
  - load, with a GPU memory check that fails with exit code 5 (needed vs free)
  - states Loading → Ready → Generating → Ready (data-model)
  - `generate()` streams `Token`s with stop strings, EOS ids, max_tokens, cancellation within one token, and the context-length check (409 data)
  - resets the KV cache and recurrent state per request
  - tests: `tests/session.rs`
- [X] T042 Write the **golden parity** test. (AB#2804)
  - `bench/prompts/parity.jsonl` holds 20 prompts
  - `scripts/fixtures/make-parity-fixtures.ps1` runs `llama-server` b13435 at temperature 0 and records 64 greedy token ids per prompt for qwen3.5 0.8B and 4B and qwen2.5 0.5B
  - `crates/omnis-lens-core/tests/parity_llamacpp.rs` requires ≥ 95 % teacher-forced token agreement (FR-004/SC-002, free-running reported) and an identical first token unless it is a near-tie under 0.25 logits
- [X] T043 [P] Write the determinism tests in `crates/omnis-lens-core/tests/determinism.rs`: two greedy runs give identical ids, and seeded sampling reproduces. (AB#2805)
- [X] T044 [P] Write model discovery and resolution in `crates/omnis-lens-core/src/models_dir.rs`. (AB#2806)
  - LM Studio: `~/.lmstudio/models` and `~/.cache/lm-studio/models`
  - Ollama: `OLLAMA_MODELS` or `~/.ollama/models`; manifest → the layer with `application/vnd.ollama.image.model` → `blobs/sha256-<hex>`; follow symlinks
  - check the GGUF magic
  - the resolution order and the ambiguity exit code 2 from `contracts/cli.md`
  - canonicalise paths and refuse traversal outside the model roots
  - tests in `tests/models_dir.rs` use temp-dir fixtures
- [X] T045 [P] Set up structured logging in `crates/omnis-lens-core/src/log.rs` (`tracing` spans per request id), re-exported for the server. (AB#2807)
- [X] T046 Write the in-process benchmark runner in `crates/omnis-lens-bench/src/ours.rs` (pp512/tg128 at depths, warm-up and runs). Record **baseline (c), the first correct native build**, in `results/baseline/omnislens-first-<gpu>.json` for both GPUs. (AB#2808) Done: 3080 Ti in `omnislens-first-3080ti.json`. The UHD 750 has no file, because the first native build lost the device on its first prefill and no run there ever finished (see `results/baseline/README.md`).
- [X] T047 Write the server skeleton. (AB#2809)
  - `crates/omnis-lens-server/src/queue.rs`: single-generation FIFO with cancellation
  - `src/assets.rs`: rust-embed of `crates/omnis-lens-server/assets/`
  - `src/lib.rs`: axum router with `/health`
  - binds to 127.0.0.1 by default
  - tests: `tests/queue.rs`

**Checkpoint**: the engine is correct (parity green) on both GPUs, and the baselines (a), (b) and (c) are recorded. The stories can now run in parallel.

---

## Phase 3: User Story 1, terminal chat with a model I already have (P1) 🎯 MVP

**Goal**: one install, then `oil run` on an LM Studio or Ollama model, streaming on the GPU.

**Independent test**: quickstart §1 on Windows, macOS (Mac mini) and Linux.

- [X] T048 [US1] Write `oil run` in `crates/omnis-lens/src/cmd/run.rs`. (AB#2811)
  - rustyline input
  - streamed output, with thinking text shown dimmed
  - the stats line `TTFT … · … tok/s · … tokens` after each reply
  - the flags from `contracts/cli.md`
- [X] T049 [P] [US1] Write `oil models` and `oil models --json` in `crates/omnis-lens/src/cmd/models.rs`: architecture, quant, size and support status per model. (AB#2812)
- [X] T050 [P] [US1] Write `oil info` and `--json` in `crates/omnis-lens/src/cmd/info.rs` (the CapabilityReport). (AB#2813)
- [X] T051 [US1] Write aliases and the default-model download in `crates/omnis-lens/src/cmd/model_arg.rs`. (AB#2814)
  - alias table: `qwen3.5-0.8b|2b|4b|9b` map to the unsloth Q4_K_M files; `qwen2.5-0.5b`
  - hf-hub download states its size and asks first; `--yes` skips the question
  - 15-minute timeout
- [X] T052 [US1] Map errors to the exit codes 1–7 from `contracts/cli.md`, each with a human message, in `crates/omnis-lens/src/errors.rs`. Tests in `crates/omnis-lens/tests/cli_errors.rs` cover unsupported architecture, ambiguous model, port in use and no GPU. (AB#2815)
- [X] T053 [P] [US1] Write the end-to-end CLI test `crates/omnis-lens/tests/cli_run.rs`: piped stdin to `oil run qwen3.5:0.8b --temp 0` gives streamed text plus a stats line. GPU test. (AB#2816)

**Checkpoint**: US1 is usable on its own (MVP).

---

## Phase 4: User Story 2, watch the model think (P1)

**Goal**: a live glass box over every request, with linear-memory signals, the logit lens and steering.

**Independent test**: quickstart §2.

- [X] T054 [US2] Write trace capture in `crates/omnis-lens-core/src/trace.rs`. (AB#2818)
  - `TraceConfig`: no subscribers means no trace dispatches; a branch per token only
  - host ring of 4096 tokens
  - per-layer residual capture
  - eviction marker
  - test: the plan's dispatch list is identical with trace off and with no trace code
- [X] T055 [P] [US2] Write the live lens `lens_topk.wgsl` and its wiring in `trace.rs`. (AB#2819)
  - takes the final top-16 ids
  - projects each layer's final-normed residual onto those 16 LM-head rows
  - test against the CPU reference
- [X] T056 [P] [US2] Write the on-demand full lens `lens_full.wgsl`: final norm, full LM-head GEMV and top-k for a stored residual. Test against the CPU reference. (AB#2820)
- [X] T057 [P] [US2] Write the attention trace `attention_topk.wgsl`: top-32 `(pos, f16 w)` per head from the T032 trace output, plus the mean gate per head. Test against the CPU reference. (AB#2821)
- [X] T058 [P] [US2] Pack the linear-memory trace (6 × f16 per v-head) from the T034 outputs in `crates/omnis-lens-core/src/trace/memory.rs`. (AB#2822)
- [X] T059 [US2] Write steering in `crates/omnis-lens-core/src/steer.rs` and `kernels/steer_add.wgsl`. (AB#2823)
  - load files per `contracts/steering-vector.md`
  - fingerprint check
  - add `strength·v` at the layer for generated positions; strength 0 skips the add
  - test: greedy output at strength 0 matches unsteered output exactly
- [X] T060 [US2] Write `oil steer compute` and `oil steer list` in `crates/omnis-lens/src/cmd/steer.rs`: capture residuals over the pair prompts, take the mean difference, and write `.safetensors` plus `.json`. (AB#2824)
- [X] T061 [P] [US2] Write the contrastive pair files: `steering/pairs/formal-casual.jsonl`, `concise-wordy.jsonl` and `cheerful-gloomy.jsonl`, each with ≥ 200 pairs of matched prompts that differ only in the trait. (AB#2825)
- [X] T062 [US2] Sweep layers and strengths for qwen3.5 0.8B/2B/4B/9B and ship the vectors. (AB#2826)
  - output: `steering/qwen3.5-<size>/{formal-casual,concise-wordy,cheerful-gloomy}.{safetensors,json}`
  - record the sweep (layer chosen, usable range, sample outputs) in `measurements/steering-sweep.md`
- [X] T063 [US2] Write the internals websocket in `crates/omnis-lens-server/src/internals_ws.rs`, per `contracts/internals-stream.md`. (AB#2827)
  - messages: hello, request_start, prefill_attention, the binary `OILT` TokenTrace frames, request_end, lens_request/lens_full, steer/steering_state, ablate (port the `scoreAnswer` semantics), frames_dropped
  - rejects a protocol major version mismatch
  - tests in `tests/internals_ws.rs` use a tokio-tungstenite client and golden binary frames written to `web/visualiser/test/fixtures/`
- [X] T064 [US2] Write `oil serve` in `crates/omnis-lens/src/cmd/serve.rs`. (AB#2828)
  - flags `--host`, `--port`, `--allow-remote`, `--no-visualiser`, `--cors`
  - start-up banner with the URLs, model and GPU
  - wires the queue, the websocket and the embedded assets
- [X] T065 [US2] Move the visualiser to `web/visualiser/`. (AB#2829)
  - from `app/attention.html`, `app/attention.ts`, `app/attention.css`, `app/effects.ts` and `app/ui/`
  - the Vite build outputs to `crates/omnis-lens-server/assets/`
  - replace the in-page engine import (`attention.ts:7`, `:979-1075`) with `web/visualiser/src/client.ts`, a websocket client decoding the contract's JSON and binary frames
- [X] T066 [P] [US2] Write the linear-memory view `web/visualiser/src/views/memory.ts`: per-layer, per-head heatmaps over tokens for decay, write and surprise, with hover explanations. (AB#2830)
- [X] T067 [P] [US2] Write the lens view `web/visualiser/src/views/lens.ts`. (AB#2831)
  - layer-by-layer belief in the final top tokens
  - scrubbing sends `lens_request`, and evicted tokens show "trace evicted"
  - labelled "approximate (logit lens)"
- [X] T068 [P] [US2] Write the steering panel `web/visualiser/src/views/steering.ts`: a slider per control, clamped to its range, a "reset all" that sends strength 0, and broadcast state. (AB#2832)
- [X] T069 [P] [US2] Write the explanations and attribution `web/visualiser/src/views/explain.ts` and `footer.ts`. (AB#2833)
  - every figure gets a what/why/what-follows tooltip (Constitution XII)
  - "by Fortitude Omnis Group" with links to the company site and ≥ 2 Fortitude products (FR-026), using tagged URLs for SC-010
- [X] T070 [US2] Write the visualiser tests. (AB#2834)
  - `web/visualiser/test/client.test.ts` (vitest): decodes the T063 golden frames
  - `web/visualiser/test/smoke.spec.ts` (Playwright): starts `oil serve qwen3.5:0.8b`, sends an API request, and checks the beams, the memory view and the lens render within 1 s (SC-006)

**Checkpoint**: US2 works with US1's engine. The overhead check SC-005 runs in Phase 7.

---

## Phase 5: User Story 3, use it from the tools I already have (P1)

**Goal**: existing OpenAI-style clients work unchanged.

**Independent test**: quickstart §3.

- [X] T071 [US3] Write request handling in `crates/omnis-lens-server/src/openai.rs`. (AB#2836)
  - `/v1/models` and request validation, per the honoured/rejected/ignored table in `contracts/openai-api.md`
  - the `oil.steering` extension
  - error JSON shape and status codes
  - tests in `tests/openai_validation.rs`: one test per table row
- [X] T072 [US3] Write streaming in `crates/omnis-lens-server/src/sse.rs`. (AB#2837)
  - chunk sequence: role chunk, content/reasoning_content deltas, finish chunk, usage chunk when `include_usage` is set, then `[DONE]`
  - UTF-8 holdback
  - `<think>` split into `reasoning_content`
  - errors mid-stream
  - `/v1/completions`
  - tests: `tests/sse.rs`
- [X] T073 [US3] Test FIFO order and cancellation in `crates/omnis-lens-server/tests/concurrency.rs`. (AB#2838)
  - two simultaneous streams finish in order with nothing mixed up
  - a client disconnect frees the GPU within one token
- [X] T074 [US3] Write the network security rules in `crates/omnis-lens-server/src/net.rs`. (AB#2839)
  - loopback-only bind unless `--allow-remote`
  - CORS: the visualiser's own origin plus `--cors`
  - tests in `tests/net.rs` confirm a non-loopback bind is refused without the flag
- [X] T075 [P] [US3] Write the SDK contract suite: (AB#2840)
  - `crates/omnis-lens-server/tests/sdk_contract.rs` drives `tests/sdk/python_contract.py` (openai, pinned) and `tests/sdk/js_contract.mjs` (openai, pinned)
  - covers models, stream and non-stream, usage, stop and error parsing
- [X] T076 [US3] Check Open WebUI and Continue against `oil serve` by hand (SC-007), with screenshots, in `specs/002-glass-box-engine/measurements/sc007-clients.md`. (AB#2841) Done: Open WebUI and Continue both pass, each after one server fix.

---

## Phase 6: User Story 4, check every speed claim myself (P1)

**Goal**: `oil bench`, reproducible by anyone, honest by construction.

**Independent test**: quickstart §4 on a machine not used in development.

- [X] T077 [US4] Write the harness in `crates/omnis-lens-bench/src/harness.rs`. (AB#2843)
  - protocol: warm-up ≥ 1 (3 for published runs), runs ≥ 5 (10 for published runs)
  - engines interleaved, with cool-down between them
  - a timeout per run
  - serde types for `contracts/benchmark-result.md` 2.0.0, with rule-1/2 validation: refuse to emit on a mismatch
- [X] T078 [P] [US4] Write the llama.cpp runner in `crates/omnis-lens-bench/src/llamacpp.rs`. (AB#2844)
  - pinned build asset table (win cuda-12.4 + cudart, vulkan, sycl; macOS arm64 Metal; linux vulkan)
  - download, cache and checksum
  - `llama-bench` invocation with `-dev` selection, and JSON parsing
  - parity through `llama-server` at temperature 0
  - failures go into `not_measured` with the reason
- [X] T079 [P] [US4] Write the transformers.js runner. (AB#2845)
  - `bench/transformersjs/` (`package.json` pinning `@huggingface/transformers` 4.3.2 and Playwright; `run.mjs`) on Chrome with WebGPU, using the `onnx-community/Qwen3.5-*-ONNX-OPT` or `-Text-ONNX` exports
  - `crates/omnis-lens-bench/src/transformersjs.rs` drives it and adds the quantisation-difference note
- [X] T080 [P] [US4] Write the machine record in `crates/omnis-lens-bench/src/machine.rs`: GPU, VRAM, driver, backend API version, OS, CPU, RAM, power plan/AC and clocks, on Windows, macOS and Linux. (AB#2846)
- [X] T081 [US4] Write the report renderer in `crates/omnis-lens-bench/src/report.rs`. (AB#2847)
  - Markdown and HTML that show every engine × measure cell, losses included
  - `not_measured` rendered with its reason
  - a what/why line for every measure
  - the generated claim sentence (rule 6)
  - fixture tests in `crates/omnis-lens-bench/tests/honesty.rs`, including a fixture where a rival wins and must render visibly
- [X] T082 [US4] Write `oil bench` in `crates/omnis-lens/src/cmd/bench.rs`: every flag in `contracts/cli.md`, including `--trace on|off|both` and `--profile` (per-kernel timestamps), and the exact command line recorded in the result. (AB#2848)
- [X] T083 [US4] Run the **official baseline** with `oil bench` on the 3080 Ti (against CUDA, Vulkan and transformers.js), the UHD 750 (Vulkan, SYCL) and the Mac mini (Metal). (AB#2849)
  - output: `results/baseline/2026-12-<dd>-<gpu>.json` plus the rendered `results/baseline/README.md`
  - it supersedes T011/T012/T046 as the reference for FR-023

---

## Phase 7: Launch gate, beat llama.cpp (FR-029, SC-003a, SC-005). HARD GATE, NO FALLBACK

**Purpose**: iterate until OmnisLens decodes a Qwen3.5 launch model faster than llama.cpp on at
least one GPU vendor, with trace available. Every change is measured with `oil bench` against the
T083 baseline. Order of attack (research D5): UHD 750, 3080 Ti Vulkan, Mac mini Metal, 3080 Ti CUDA.

- [X] T084 Profile the decode plan: `oil bench --profile` per-kernel timestamps on all three machines, written to `measurements/profile-<gpu>.md`. List the top 5 kernels by time and the dispatch count per token. (AB#2851)
- [X] T085 Fuse to ≤ 6 decode dispatches per layer (research D2) in `crates/omnis-lens-core/src/model/qwen35.rs` and the kernels concerned. The depth is set by the T010 results, and each fusion is measured separately. (AB#2852)
- [X] T086 [P] Per-vendor GEMV tuning: specialisation constants (rows per workgroup, vector width, subgroup use) per vendor and architecture, plus a first-load autotune cached in the pipeline cache dir (`crates/omnis-lens-core/src/kernels/tune.rs`). (AB#2853)
- [X] T087 [P] Q4_K load-time repack experiment (interleaved layout for coalesced loads) in `crates/omnis-lens-core/src/gguf/repack.rs`. Keep it only if it's measured faster. (AB#2854)
- [X] T088 [P] Native unchecked shader modules (no bounds checks), behind a validated path. Measured. `crates/omnis-lens-core/src/kernels/mod.rs`. (AB#2855)
- [X] T089 [P] SPIR-V/MSL passthrough for the single hottest kernel, **only if** T084 shows naga output is the gap (plan Complexity Tracking). The WGSL stays the reference and the WASM path. (AB#2856)
- [X] T090 [P] Chunked WY/UT prefill for Gated DeltaNet, `gated_delta_net_chunked.wgsl` (chunk 64), for TTFT and prefill tok/s. Test: equal to the recurrent form within tolerance. (AB#2857)
- [X] T091 Check trace overhead with `oil bench --trace both`: trace off within 2 % of a no-trace build, trace on at ≥ 70 % (SC-005). Record it in `measurements/sc005-trace-overhead.md`. (AB#2858)
- [X] T092 **Gate check**: (AB#2859) Met on NVIDIA 2026-12-20, see `measurements/launch-gate.md`; after round 4 the 4B is 17.3/13.9/13.7% clear of b13533 at d0/d512/d2048.
  - run `oil bench` on all three machines against llama.cpp b13435 **and** the newest build on that day
  - record `measurements/launch-gate.md` with the result per vendor and the generated claim sentences
  - report to the owner
  - if the gate isn't met, go back to T084 with the new profile. Repeat until it's met.

**Checkpoint**: the gate is met on ≥ 1 vendor with published, reproducible results. Only then does Phase 8 start.

---

## Phase 8: User Story 5, find it, trust it and find Fortitude's other products (P2). Needs T092 met.

**Independent test**: quickstart §5 (SC-008).

- [X] T093 [US5] Write the `README.md` (invoke the `writing-no-slop` skill): (AB#2861)
  - one-line description
  - the glass-box animation
  - install one-liners
  - the benchmark table generated from the gate results
  - "by Fortitude Omnis Group" and links to the company and ≥ 2 products, using tagged URLs
- [X] T094 [P] [US5] Make the benchmark page in `docs/launch/benchmark/` from the `report.rs` HTML output. Every figure links to its JSON and its command (FR-024). (AB#2862)
- [X] T095 [P] [US5] Make the demo videos: a full-length and a vertical short of the glass-box view (attention beams, the memory view, the lens, a steering slider in action), scripted in `docs/launch/video/`. Reuse the capture approach in `app/recorded-demo/`. (AB#2863) Done 2026-12-21: `scripts/record_demo.mjs` drives `oil serve` in Playwright and keeps every painted frame with its time, `scripts/build_demo_videos.mjs` encodes the 1920x1080 cut and a 1080x1920 short from the same capture. Recording it found three bugs, all fixed: the visualiser's Generate sent no `model`, the 4B spent its 48 tokens thinking, and the trace readback ring jammed after a reply that ended early.
- [X] T096 [P] [US5] Set up the release pipeline with `dist` 0.34.0: (AB#2864)
  - `dist-workspace.toml` with shell, PowerShell, Homebrew and MSI installers
  - targets x86_64/aarch64 for Windows, macOS and Linux
  - `.github/workflows/release.yml`
  - verify locally with `dist build`
- [ ] T097 [US5] **Owner-gated (Constitution IX/X)**: prepare the public repo content for `Fortitude-Group/OmnisLens`. Show the owner the full file list and README, then wait for a yes before creating the repo, pushing, or making it public. (AB#2865)
- [X] T098 [P] [US5] Write the SC-008 first-look test sheet `docs/launch/sc008-first-look.md` (5 people, 60 s, the 4 questions) and the SC-009/010 tracking plan (GitHub traffic, tagged links). (AB#2866)

---

## Phase 9: User Story 6, chat through it from inside LM Studio (P3)

**Independent test**: quickstart §6.

- [X] T099 [US6] Prototype the plugin (research M6) in `integrations/lmstudio-plugin/`: (AB#2868)
  - `manifest.json` (owner `fortitude-omnis`, name `omnis-lens`), `package.json` pinning `@lmstudio/sdk`
  - `src/index.ts` registering the generator
  - `src/generator.ts`: translate `Chat` to messages, POST streaming to `{baseUrl}/v1/chat/completions`, `ctl.fragmentGenerated` per delta, `abortSignal` wired to fetch
  - `baseUrl` config, default `http://127.0.0.1:8080`
  - follows the official `lmstudio/openai-compat-endpoint` pattern
  - verify with `lms dev`
- [X] T100 [US6] Write the plugin tests in `integrations/lmstudio-plugin/test/generator.test.ts` (vitest against a mock SSE server), including the "server not running" message telling the user to run `oil serve`. (AB#2869)
- [ ] T101 [US6] **Owner-gated**: publish with `lms push` once the owner says yes. (AB#2870)

---

## Phase 10: User Story 7, the browser demo keeps working (P3)

**Independent test**: quickstart §7.

- [X] T102 [US7] Write the WASM bindings in `crates/omnis-lens-core/src/wasm.rs` (wasm-bindgen, feature `wasm`): load GGUF from bytes, `generate` as an async iterator, trace subscription. Build with `wasm-pack`. (AB#2872)
- [X] T103 [US7] Replace the TS engine in the browser demo with the WASM core: (AB#2873)
  - `app/main.ts` and `app/attention.ts` call the WASM core; GGUF fetch with Cache Storage (port `src/engine/engine.ts:393-471`)
  - delete `src/engine/`
  - keep the `FOWGPU01` reader only if a published URL still serves the old weights; otherwise remove it and `scripts/convert.py`
- [X] T104 [US7] Write the browser parity test `tests/e2e/browser_parity.spec.ts` (Playwright): greedy output in the browser equals `oil run --temp 0` for 5 prompts. (AB#2874)

---

## Phase 11: Polish and cross-cutting

- [X] T105 Run `/security-review` over the server and model resolution (bind rules, CORS, path traversal in `models_dir.rs`, websocket input size limits), and fix the findings. (AB#2876)
- [X] T106 [P] Write the docs: crate-level rustdoc for the public API, `CHANGELOG.md` starting at 0.1.0, and contract version notes. (AB#2877)
- [ ] T107 [P] **Owner-gated (spend)**: Linux plus AMD validation on a rented GPU. Run quickstart §1–4 and `oil bench`, and record `measurements/linux-amd.md`. (AB#2878)
- [X] T108 Run all of quickstart.md on all three machines and record the outcomes in `measurements/quickstart-run.md`. (AB#2879) Done on the 3080 Ti, UHD 750 and M2. The Linux plus AMD run is T107, skipped for now.
- [X] T109 Board sync audit: every task in tasks.md matches its Azure DevOps work item state, and every completed item links its commit hash (Constitution VII). (AB#2880)

---

## Dependencies & execution order

- **Phase 1** → **Phase 2**. In Phase 2, 2a (measurements) runs alongside 2b–2d. T046 (baseline c) needs T042 (parity green).
- **Phases 3–6 (US1–US4)** all start after Phase 2 and run in parallel. US2 and US3 share the T047 server skeleton. US4's T083 needs T078–T082.
- **Phase 7 (gate)** needs US4 (T083) and US2's trace (T054–T058, for T091). It loops until T092 is met.
- **Phase 8 (US5 launch)** needs T092 met, plus US1–US4 complete.
- **Phase 9 (US6)** needs US3. **Phase 10 (US7)** needs Phase 2. Both are independent of the gate.
- **Phase 11** comes last. T107 waits on the owner's spend approval.

### Within a phase

- Kernel tasks T025–T036 are independent of each other. T038/T039 need the kernels they use. T040 needs T023/T024 and T038. T042 needs T040, T041 and T021.
- T063 needs T054–T058 and T047. T065–T070 need the T063 golden frames.

---

## Fan-out lanes (parallel agents, one git worktree each, files owned exclusively)

The lead owns `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `azure-pipelines.yml` and every
merge (CLAUDE.md swarm rules). Each lane runs in its own worktree and touches only the paths listed.

| Lane | Tasks | Owns |
|---|---|---|
| L1 measure | T010–T015, T083 | `crates/omnis-lens-bench/examples/`, `scripts/baseline/`, `results/`, `specs/002-glass-box-engine/measurements/` |
| L2 gguf+quant | T017–T019, T044 | `crates/omnis-lens-core/src/gguf/`, `src/model/config.rs`, `src/models_dir.rs`, matching `tests/` |
| L3 tokeniser | T020–T022 | `crates/omnis-lens-core/src/tokenizer/`, `tests/tokenizer_*`, `tests/chat_template.rs`, `tests/fixtures/{tokenizer,chat}/` |
| L4 matmul kernels | T025–T029 | `kernels/gemv_*.wgsl`, `kernels/matmul_quant.wgsl`, `tests/kernel_gemv_*`, `tests/kernel_matmul_*` |
| L5 linear attention | T033, T034 | `kernels/conv1d_silu.wgsl`, `kernels/gated_delta_net*.wgsl`, matching tests |
| L6 attention+misc kernels | T030–T032, T035, T036 | `kernels/{rmsnorm,rope,attention_*,swiglu,residual_add,embed_gather,sampler}.wgsl`, matching tests |
| L7 server+API | T047, T063, T071–T075 | `crates/omnis-lens-server/`, `tests/sdk/` |
| L8 visualiser | T065–T070 | `web/visualiser/` |
| L9 bench | T077–T082 | `crates/omnis-lens-bench/src/`, `bench/` |
| L10 integrations | T099–T100 | `integrations/lmstudio-plugin/` |

**Serial on purpose (a genuine dependency chain)**: T016 → T023 → T024 → T037 → T038 → T040 →
T041 → T042 → T046. This is the engine spine. Each step needs the one before it, and it shares one
crate's plan/session code, so it stays with one agent (the lead's lane) and is reviewed per task.
The launch gate loop T084–T092 is also serial: each change is measured before the next one.

## Parallel example (once T016 and T024 have landed)

```text
Agent L2: T017 GGUF reader + T018 quant reference
Agent L3: T020 BPE + T021 parity fixtures + T022 chat template
Agent L4: T025 gemv_q4k, T026 gemv_q5k, T027 gemv_q6k, T028 gemv_q8_0/float
Agent L5: T033 conv1d_silu, T034 gated_delta_net
Agent L6: T030 rmsnorm, T031 rope, T032 attention, T035 small kernels, T036 sampler
Agent L1: T010–T015 measurements (no code dependencies)
```

## Implementation strategy

1. **Measure first**: T010–T015 run straight away, because they don't depend on any code.
2. **MVP = Phase 2 + US1**: a correct, parity-tested `oil run` on Qwen3.5. Record baseline (c).
3. **Then US2, US3 and US4 in parallel**: glass box, API, benchmark.
4. **Launch gate loop** (Phase 7) until llama.cpp is beaten on ≥ 1 vendor, with results anyone can reproduce.
5. **Launch (US5)**, with every public step owner-approved. Then US6 (second announcement) and US7.
