# Changelog

All notable changes to OmnisLens are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - unreleased

The first release of OmnisLens, an open-source (MIT) LLM inference engine written in Rust on wgpu,
by Fortitude Omnis Group Ltd. It grew out of the earlier browser-only WebGPU demo in this
repository, which is not part of this release.

### Added

- **Engine.** A wgpu forward pass for Qwen3.5 (full attention plus Gated DeltaNet linear-attention
  layers) and Qwen2, with prefill and decode plans, streaming generation, stop sequences, EOS
  handling, cancellation, context and memory checks, and seeded and greedy sampling that
  reproduce run to run.
- **Models and tokenising.** A GGUF reader with Q4_K, Q5_K, Q6_K and Q8_0 dequantisation, model
  config derived from the file, discovery of models already on disk (Ollama and LM Studio), model
  aliases with checksummed download, a tokeniser and chat template renderer.
- **Kernels.** Quantised GEMV and prefill matmul, embedding gather, norm, rope, attention, swiglu,
  residual, sampler, causal conv1d and the recurrent Gated DeltaNet kernel.
- **Reference forward pass.** A CPU f32 reference for qwen35 and qwen2, used to check the GPU graph
  layer by layer.
- **Parity.** Golden llama.cpp b13435 fixtures (20 prompts, 64 greedy ids each, for Qwen3.5 0.8B
  and 4B and Qwen2.5 0.5B) and a test that scores teacher-forced agreement, the SC-002 measure.
- **Glass box.** Attention traces (top 32 positions per head and gate means), the live and full
  logit lens, the linear-attention memory trace, and activation steering from vector files with a
  fingerprint check.
- **Server.** `oil serve`: an OpenAI-style HTTP API (models, chat and text completions, server-sent
  events), a first-in first-out request queue, loopback-only by default with `--allow-remote` to
  open it up, Host header checks, and request logging. Checked against the official OpenAI Python
  and JavaScript SDKs.
- **Internals stream.** A websocket at `/v1/internals` carrying JSON control messages and binary
  token traces, with a versioned protocol.
- **Visualiser.** A browser view served by `oil serve` and fed from the internals stream: attention
  beams, the memory view, the lens chart, steering controls, tooltips and a Fortitude footer.
- **CLI.** `oil run`, `oil serve`, `oil models`, `oil info`, `oil steer` and `oil bench`, with documented exit
  codes and a clear error when a prompt does not fit the context.
- **Benchmark harness.** `oil bench` and the `omnis-lens-bench` crate: warm-up and repeat rules,
  per-run timeouts, a machine record, results as JSON, and Markdown and HTML reports that show
  every cell, losses included. Runners for OmnisLens itself, llama.cpp (pinned build b13435,
  downloaded and checked by sha256, with Vulkan, CUDA, SYCL, Metal and CPU builds) and
  transformers.js in Chrome. A llama-server parity runner produces the result's parity block.
- **Baselines.** Recorded before any performance work: dispatch cost, llama.cpp on the RTX 3080 Ti
  and on Apple Silicon (Metal), the browser engine, and a cooperative-matrix probe.
- **Release pipeline.** Installers and binaries built with `dist` for Windows, macOS and Linux
  (see `dist-workspace.toml`).
- **Docs.** Crate-level rustdoc for the public API, the contract documents under
  `specs/002-glass-box-engine/contracts/` with their versions, and the launch test sheet and
  tracking plan under `docs/launch/`.

### Changed

- GPU waits are bounded to 60 seconds everywhere, so a stuck device fails with an error instead of
  hanging.
- Parity is defined as teacher-forced agreement (at least 95 percent of tokens, first token must
  match unless the top two logits are within 0.25), not free-running agreement.

[0.1.0]: https://github.com/Fortitude-Group/OmnisLens/releases/tag/v0.1.0
