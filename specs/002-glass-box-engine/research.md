# Research: OmnisLens phase one

**Date**: 2026-12-17 · **Spec**: [spec.md](spec.md) · **Plan**: [plan.md](plan.md)

Five parallel research tasks (R1–R5) plus direct checks by the lead. Each finding is marked
**V** (verified: read in the source, file or API response named) or **A** (assumed or estimated).
That follows Constitution XI. Where a decision rests on an A, the plan has a task that measures it
before anything is built on it.

---

## D1. GPU layer: wgpu 31.0.1, WGSL as the single kernel source

- **Decision**: Rust on **wgpu 31.0.1** (latest stable, released 2026-12-04; MSRV 1.87; **V**,
  crates.io and GitHub releases). Vulkan is the main backend on Windows/Linux, Metal on macOS, and
  DX12 is the fallback. All kernels are written in WGSL, so the same source compiles for native and
  for the browser (WASM, Story 7).
- **Features to request when the adapter has them** (**V**, docs.rs wgpu-types 31.0.1):
  - `SUBGROUP`
  - `SHADER_F16`
  - `IMMEDIATES` (formerly push constants; 128–256 B on Vulkan)
  - `TIMESTAMP_QUERY` with `…_INSIDE_ENCODERS`/`…_INSIDE_PASSES` (native only, for profiling each
    kernel)
  - `PIPELINE_CACHE`
  - `PASSTHROUGH_SHADERS` (stable since v29; SPIR-V/MSL escape hatch)
  - `MAPPABLE_PRIMARY_BUFFERS` (iGPU)
  - `required_limits = adapter.limits()`
  - `dot4I8Packed` is core WGSL on every backend.
- **Not available**:
  - Usable tensor cores on NVIDIA. Released v31 cooperative matrix is 8×8 f32 only. The 16×16 f16
    version is on trunk (PR #10414, merged 2026-12-09) and unreleased (**V**).
  - Decode at batch 1 is bandwidth-bound and barely uses tensor cores, so this only hurts prefill.
    Revisit at wgpu 32.
- **Limits**:
  - The default storage binding is 128 MiB. Per binding, wgpu caps it at `u32::MAX-4` (**V**).
  - Large tensors (for example the 248 320-row embedding, or the 9B/27B weights) are bound in
    slices of ≤ 1 GiB, which also keeps them under conservative driver limits.
- **Alternatives rejected**:
  - **Dawn native**: no measured speed advantage, and its Rust bindings are immature (dawn-rs
    0.1.5-dev, 475 downloads) (**V**).
  - **CubeCL/Burn**: emits its own SPIR-V and skips naga, but it's a whole tensor framework. We
    need hand control of fusion and trace hooks. Also no published LLM tok/s against llama.cpp (**V**).
  - **candle**: no wgpu backend (**A**).
  - **Raw Vulkan/Metal**: we'd lose WASM and triple the code.

## D2. The real enemy is per-dispatch overhead, so the design is built around fusion

- **Evidence**:
  - 24–36 µs per dispatch on Vulkan and 32–71 µs on Metal under Dawn. Fusing a Qwen2.5 decode graph
    from 876 to 564 dispatches gave **+53 %** with the same shaders (arXiv 2608.08730) (**V**).
  - Native wgpu costs about 7 µs CPU per dispatch on NVIDIA and about 10 µs on Intel, including
    bind-group creation (**V**, lightcraft#4957).
  - wgpu puts a barrier between dispatches that touch the same buffer (gfx-rs/wgpu#2659, open) (**V**).
  - Command buffers are single-use, and render bundles are render-only (**A**, per the spec).
- **The current engine's position** (R5, **V**, source read):
  - 15 dispatches per layer, each in its own compute pass, with a fresh uniform and bind group on
    every forward pass.
  - 2 submits plus 1 readback per token. The usual path reads back the full 151 936-float logits row
    (about 600 KB) to apply the repetition penalty on the CPU.
  - Decode uses the 16×16 tiled `matmul_q4` with M = 1, so 15 of 16 tile rows do no useful work.
    The GEMV kernel exists but isn't wired in.
- **Decision: the "decode plan" architecture**:
  1. Every buffer and bind group is created **once** at model load. Per-token scalars (position,
     sequence length) travel in immediates, or in a small uniform written by `queue.write_buffer`.
  2. **Fusion target: ≤ 6 dispatches per layer** at decode, against 15 today. For example: norm
     fused into the next GEMV; QKV, z, α and β as one fused GEMV over a concatenated weight view;
     conv + SiLU + L2-norm + gated-delta update + gated output norm as one kernel; out-projection +
     residual; gate/up + SwiGLU; down + residual.
  3. Each logical activation gets its own buffer (**not** one arena), to avoid false-dependency
     barriers.
  4. **The whole token stays on the GPU.** Embedding gather reads the sampled id from a GPU buffer,
     and sampling runs on the GPU. The CPU reads back only the token id (4 B), through a ring of
     mapped staging buffers, one token behind.
  5. **One submit per token.** Recording for token N+1 doesn't depend on token N's values, because
     everything lives on the GPU. So the CPU records N+1 while the GPU runs N.
- **Measure first (XI)**: task "dispatch microbenchmark" measures our real per-dispatch cost on the
  3080 Ti and the UHD 750 (N dispatches per submit, shared vs separate buffers). The result sets how
  far fusion has to go before any kernel work.

## D3. Model support: Qwen3.5 hybrid (headline), Qwen3.8-27B, Qwen2.5 (reference)

All **V** (R2; HF config.json, `modeling_qwen3_5.py`, llama.cpp `qwen35.cpp`/`delta-net-base.cpp`,
GGUF headers parsed by the lead and R2):

- **Block**: pre-norm residual. `h = x + Mixer(RMSNorm(x))`, then `out = h + SwiGLU(RMSNorm(h))`,
  with no biases.
- **RMSNorm is zero-centred** (`·(1+w)`). The llama.cpp converter has already added the +1 into
  every GGUF norm except `ssm_norm`, so a GGUF engine uses a plain `x·w`.
- **Linear-attention layer (Gated DeltaNet)**, 3 of every 4 layers:
  - Fused projections: `attn_qkv`, `attn_gate` (z), `ssm_alpha`, `ssm_beta`.
  - Causal depthwise conv1d (kernel 4) followed by SiLU.
  - q and k are L2-normalised, and q is scaled by 1/√dk.
  - β = σ(b); `g = ssm_a · softplus(α + ssm_dt)` (≤ 0); decay = e^g.
  - The state S per value head is 128×128 f32:
    - `S' = e^g·S`
    - `u = β(v − S'ᵀk)`
    - `S = S' + k uᵀ`
    - `o = Sᵀq`
  - Then a gated RMSNorm per head (`·w·silu(z)`) and `ssm_out`.
  - **GGUF stores the value heads tiled: key head = v_head mod Hk.** Hugging Face orders them with
    repeat_interleave instead. Using HF's indexing on a GGUF gives subtly wrong output, so this is a
    named regression test.
- **Full-attention layer**, every 4th layer:
  - `attn_q` outputs a [q | gate] pair per head (head_dim 256).
  - q/k RMSNorm per head.
  - **Partial NeoX RoPE**: the first 64 of 256 dims, θ = 1e7. MRoPE reduces to this exactly for
    text-only input.
  - GQA softmax attention, then `out·σ(gate)`.
- **Sizes**:

  | Model | Layers | Hidden | FFN | Attn heads / KV | Linear V heads | Tied |
  |---|---|---|---|---|---|---|
  | 0.8B | 24 | 1024 | 3584 | 8 / 2 | 16 | yes |
  | 2B | 24 | 2048 | 6144 | 8 / 2 | 16 | yes |
  | 4B | 32 | 2560 | 9216 | 16 / 4 | 32 | yes |
  | 9B | 32 | 4096 | 12288 | 16 / 4 | 32 | no |
  | 27B | 64 | 5120 | 17408 | 24 / 4 | 48 | no |

  - vocab 248 320
  - Recurrent state: 18 MiB (0.8B/2B) or 48 MiB (4B/9B)
  - KV cache only on the 6–8 full-attention layers. This is a big memory win at long context.
- **Qwen3.8-27B** (**V**, M4: `Qwen/Qwen3.8-27B` config.json and the `unsloth/Qwen3.8-27B-GGUF`
  header, fetched with Range requests; `measurements/m4-qwen38-27b.md`):
  - Same `qwen35` architecture (`Qwen3_5ForConditionalGeneration`, text part `qwen3_5_text`): 64
    layers, 48 linear plus 16 full-attention (every 4th), hidden 5120, FFN 17408, 24 attention heads
    with 4 KV heads (head_dim 256), 16 linear key heads and 48 linear value heads (dim 128), vocab
    248 320, **untied** embeddings.
  - The GGUF has `block_count = 65`: block 64 is the MTP (`nextn`) head, which decode skips.
  - Tensor naming is the **split** variant (`attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`).
  - The file is `Qwen3.8-27B-UD-Q4_K_M.gguf`, 16 564 259 744 B. It's an Unsloth dynamic quant, not a
    plain Q4_K_M: by bytes it is about 5.7 GB IQ4_XS, 5.2 GB Q5_K, 3.1 GB Q4_K, 1.8 GB Q6_K, 0.4 GB
    IQ4_NL and small amounts of Q3_K, IQ3_S and Q8_0. D4's IQ4 types therefore stop being a stretch
    goal for this model.
  - At 16.6 GB it does **not fit in the 3080 Ti's 12 GB**. Decode reads about 15.5 GB per token, so
    even on a card that holds it, 912 GB/s caps it near 59 tok/s.
- **Out**: Qwen4-35B-A3B and DeepSeek V4/V4.1 (mixture-of-experts). Image input: the GGUF is
  text-only, and vision lives in a separate `mmproj` file (**V**).
- **Prefill algorithm**:
  - v1 uses the **recurrent** delta-rule kernel for both prefill and decode, as llama.cpp's own
    WebGPU backend does (`gated_delta_net.wgsl`: one workgroup per head, one dv-column of S per
    thread) (**V**).
  - The chunked WY/UT form (chunk 64; HF `torch_chunk_gated_delta_rule`, llama.cpp CUDA
    `gated-delta-net-mma.cu`) is a later prefill optimisation, because decode speed is the headline.
- **GGUF tensor-name variants**: llama.cpp's converter can emit either split tensors (`attn_qkv`,
  `attn_gate`, `ssm_alpha`, `ssm_beta`) or merged ones (`attn_qkv_gate`, `ssm_beta_alpha_cat`). We
  support both (**V**).
- **Qwen2.5**: the classic dense transformer the current kernels already implement (qkv bias, full
  attention, tied embeddings). It loads from GGUF, like everything else.

## D4. Weights: GGUF quant blocks used directly on the GPU

- **Formats** (**V**, ggml-common.h; unsloth Q4_K_M tensor-type dump):
  - The minimum set is F32, F16, BF16, Q8_0, Q4_K, Q5_K and Q6_K.
  - A Q4_K_M file mixes them: mostly Q4_K, Q5_K for `attn_qkv`/`ssm_out`, Q6_K for
    `token_embd`/half of `ffn_down`/`attn_v`, Q8_0 for `ssm_alpha`/`ssm_beta`, F32 for the norms and
    `ssm_a`/`ssm_dt`/`ssm_conv1d`.
  - Q4_0 and the IQ4 types are stretch goals.
- **Block layouts**:
  - Q4_K: 256 weights in 144 B (d, dmin, 12 B of 6-bit packed scales/mins, 128 B of nibbles)
  - Q5_K: 176 B
  - Q6_K: 210 B
  - Q8_0: 32 weights in 34 B
- **Decision**: upload the raw block bytes as `array<u32>`. Each quant type gets its own fused
  dequant-GEMV kernel.
  - A load-time repack into a GPU-friendlier interleave stays an option, chosen by measurement.
  - The existing int4-g32 format (`FOWGPU01`) is retired natively, and only the browser demo keeps it
    until Story 7.
- **Alternatives rejected**:
  - Dequantise to f16 at load: doubles to quadruples bandwidth per token, which defeats the target.
  - Requantise to our own format: users' existing files are the point of FR-002, and a different
    quant breaks the like-for-like comparison with llama.cpp.
- **Parsing**: our own GGUF reader in the core crate (memory-mapped natively via `memmap2`, from a
  byte slice in WASM). The format is simple, and the crate options are dead (`gguf` 0.1.2, 2023) or
  heavy (candle-core) (**V**).

## D5. The numbers to beat (speed target, FR-029)

- **Theoretical ceiling for decode at batch 1** = file bytes ÷ memory bandwidth:
  - Qwen3.5-4B Q4_K_M is 2 740 937 888 B (**V**). On the 3080 Ti (≈ 912 GB/s, **A**: spec sheet)
    that's about **333 tok/s**.
  - The local Ollama 4B blob is 2 648 593 216 B (**V**, a different quant mix), so the ceiling is
    about 344 tok/s.
- **llama.cpp efficiency** (**V**, discussions #15013, #10879):
  - About 70 % of the bandwidth ceiling on dense 7B. The RTX 3080, Llama-2-7B Q4_0, tg128 runs at
    139.7 (CUDA) and 139.2 (Vulkan).
  - Only about **35 %** on small models: Qwen3.5-0.8B on an RTX 5060 is 302 tok/s against a
    ceiling of about 860, because launch overhead dominates.
  - Estimate for 4B Q4_K_M on the 3080 Ti: **150–220 tok/s** (**A**, to be measured).
- **Intel UHD 750** (DDR4 dual channel ≈ 51 GB/s, **A**):
  - Ceiling about 18 tok/s for 4B.
  - llama.cpp Vulkan on a Core-11000-series iGPU, Llama-2-7B Q4_0: 10.39 tok/s (**V**, probable
    match).
  - llama.cpp's Intel paths are regressing: #33251, #33632 and the Vulkan Windows regression #34640
    (open, 2026-12-14) (**V**).
- **llama.cpp's own WebGPU backend** (LlamaWeb, arXiv 2605.20706, **V**):
  - It trails CUDA/Vulkan by 2.5× in decode on NVIDIA.
  - It beats SYCL by 10 % on Intel and MoltenVK by 45 % on Apple.
  - So a WebGPU-class engine *can* beat native backends on Intel and AMD.
- **Decision on the target order (most winnable first)**:
  1. **Intel UHD 750 against llama.cpp Vulkan and SYCL** (bandwidth-bound, llama.cpp weakest).
  2. **3080 Ti against llama.cpp Vulkan**.
  3. Apple M-series against Metal (on the owner's new Mac mini).
  4. **3080 Ti against llama.cpp CUDA**: the marquee stretch goal. This needs more than about 70 %
     of bandwidth, which is only plausible with D2 fully realised.
- Any one of 1–3 meets FR-029 / SC-003a. Every claim names the GPU, the model and what it was
  compared with (FR-029a).
- **Hazards** (**V**):
  - llama.cpp ships new builds about hourly. Pin a `bNNNN` build (latest **b13435**, 2026-12-17)
    and re-test against at least two builds, so a "win" isn't against a regressed build.
  - Turn off llama.cpp's MTP and speculative decoding for the baseline, and say so.
  - `llama-bench` leaves out tokenisation and sampling. Our harness leaves out tokenisation and
    includes the GPU argmax (about 1 % of a token, **A**), and states that.

## D6. Benchmark harness

- **llama.cpp**:
  - `oil bench` downloads the pinned release zips (`llama-b13435-bin-win-cuda-12.4-x64.zip` plus
    cudart, `…-win-vulkan-x64.zip`, `…-win-sycl-x64.zip`; Metal on macOS) into a cache.
  - It runs `llama-bench -m <same gguf> -ngl 99 -fa on -p 512 -n 128 -r 10 -o json`, choosing the
    device with `-dev`.
  - It reads `avg_ts`/`stddev_ts`/`samples_ts` and the build and GPU info (**V**, README).
- **transformers.js 4.3.2** (**V**):
  - Supports `qwen3_5`. The exports are `onnx-community/Qwen3.5-{0.8B,2B,4B}-ONNX(-OPT)` and
    `Qwen3.5-0.8B-Text-ONNX`.
  - It runs in **Playwright-driven Chrome with WebGPU**, the real browser path people use.
  - Known penalties: full-vocab prefill logits (#1881), a duplicated vocab table (#1883), and
    embedding readback (#1859). We use the OPT/Text exports where they exist and disclose the rest.
  - Its quantisation (ONNX q4/q4f16) isn't GGUF Q4_K, and the results page says so.
- **Measures**: load time, TTFT, prefill tok/s at 512, and decode tok/s at 128 at depths 0, 512 and
  2048 (hybrid models change the curve).
- **Protocol**: 3 warm-ups, ≥ 10 measured runs, mean ± sd, min/max.
- **Thermal drift**: engines run interleaved, with a cool-down between them. Clocks, driver, OS,
  power plan and the AC state are recorded.
- **Correctness check**: greedy token agreement against llama.cpp (`llama-server`, temperature 0)
  over the prompt set. Our existing benchmark contract (spec 001 `benchmark-result.md`) is the
  starting point.
- The **baseline** (FR-023) is three recordings taken before any optimisation:
  - (a) the current browser engine on its Qwen2.5-0.5B (the published 11.6 tok/s figure, re-measured)
  - (b) llama.cpp on the launch models on the dev box
  - (c) the first correct native OmnisLens build
- **MLPerf-style honesty** (**V**, inference_policies): the reference equivalence check and
  published configs carry over. The 600 s minimum doesn't.

## D7. Glass-box internals at an affordable cost (FR-013, FR-018, SC-005)

The constraint, as arithmetic:

- Qwen3.5's tied embedding/LM head is 248 320 × hidden, about 30 % of a 0.8B model's bytes (**A**,
  from shapes: 254M of 0.8B params).
- So a **full-vocabulary** logit lens on every layer would read the LM head 24 times per token, and
  drop speed by more than 5×.

**Decision**:

- **No subscriber, so zero trace dispatches.** The traced variant of each kernel only runs when a
  visualiser is connected. That gives SC-005's ≤ 2 % (a branch per token, not per kernel).
- **Logit lens, live**:
  - After the final layer, take the final top-k (k = 16) token ids.
  - Project each layer's residual onto only those 16 rows of the LM head: 16 × hidden × layers MACs,
    which is negligible.
  - This gives the classic "how each layer's belief in the eventual answer evolves" chart.
- **Logit lens, on demand**: per-layer residuals are kept per token (24 × 1024 f32 = 96 KB/token on
  0.8B) in a ring. A **full-vocabulary** top-k for any layer is computed when the user scrubs to a
  token (FR-019).
- **Classic attention**:
  - The attention kernel writes its softmax row into a trace buffer as a side effect, without
    recomputing (`attention_weights.wgsl` today recomputes three times).
  - Live: top-32 positions per head in f16. Full rows on demand.
  - Data rate at 100 tok/s, 8 heads × 6 layers × 32 × (2+4) B ≈ 9 KB per token, about 0.9 MB/s. Fine
    for a websocket.
- **Linear-attention memory** (R2; no published interpretability work on Gated DeltaNet, so these
  are our own derivation, **A** as to usefulness). Per head per token:
  - decay α = e^g (forgetting)
  - write strength β
  - **surprise** ‖v − S'ᵀk‖ (already computed inside the kernel)
  - write size ‖u‖
  - state norm ‖S‖_F
  - output-gate mean
  - For 0.8B that's 6 floats × 16 heads × 18 layers = 7 KB per token.
- **Full-attention output gate** σ(gate) mean per head: shows heads being switched off.
- **Cost check against SC-005 (≥ 70 % speed with the visualiser connected)**: traced kernels add
  small writes and one extra small GEMV per token. That budget gets measured in the benchmark, with
  the visualiser attached and detached, as its own published row.

## D8. Steering (FR-016, FR-017): net-new work

- **Finding** (R5, **V**): today's `app/steering.ts` isn't activation steering. It's a word-category
  classifier plus a prompt-ablation score (`scoreAnswer`, N+1 prefills). There's no
  residual-stream injection anywhere.
- **Decision**: contrastive activation addition (CAA, Panickssery et al., arXiv 2312.06681, **V**):
  - Compute the vector as the mean of residual-stream differences over contrastive prompt pairs, at
    one mid-network layer.
  - At inference, add `strength · v` to the residual at that layer for the generated positions.
  - **Zero strength skips the add**, so turning steering off is exact (FR-016).
- **Shipping**:
  - Three ready-made controls per launch model: *formal ↔ casual*, *concise ↔ wordy* and
    *cheerful ↔ gloomy*.
  - They're computed by our own `oil steer compute` from pair files kept in the repo, and stored as
    `.safetensors` with a JSON sidecar (layer, recommended range, description).
  - Strength is clamped to a recommended range shown in the UI, and nonsense is allowed inside it
    (Edge Cases).
- The layer choice and typical strengths in the paper were **not re-verified** (**A**). The steering
  task does a layer/strength sweep per model and records the result.
- The ablation analysis stays as an extra "which prompt words mattered" view.

## D9. Tokeniser and chat template

- **Qwen3.5** (**V**, GGUF metadata):
  - `tokenizer.ggml.model = gpt2` (byte-level BPE), `pre = qwen35`.
  - Its own pre-tokeniser regex, which adds `\p{M}`, splits digits one by one, and contains the
    lookahead `\s+(?!\S)`.
  - NFC normalisation and no BOS.
  - Special tokens: `<|im_start|>` 248045, `<|im_end|>` 248046 (EOS), `<|endoftext|>` 248044,
    `<think>`/`</think>` 248068/9.
- **Decision**: port the existing hand-written byte-level BPE (`src/tokeniser/bpe.ts`, 179 lines,
  already parity-tested) to Rust, built from GGUF metadata, with `fancy-regex` for the lookahead and
  `unicode-normalization` for NFC.
- **Rejected**: HF `tokenizers` 1.0.0, released 2026-12-15 with a rewritten API (**V**). It's
  churning, heavy, and awkward in WASM. Every launch model is `gpt2`-type, so SentencePiece isn't
  needed in phase one.
- **Chat template**: the Jinja template is in the GGUF metadata, rendered with `minijinja`.
- **Thinking mode**:
  - Default off for 0.8B/2B and on for 4B/9B, matching the model cards (**V**).
  - Can be overridden per request with `chat_template_kwargs.enable_thinking`, the de facto
    llama.cpp/vLLM extension.
  - Sampling defaults come from the model card tables (R2 §5).
- **Parity**: token ids are checked against llama.cpp `llama-tokenize` on a corpus that includes
  emoji, CJK, combining marks and numbers.

## D10. Server, CLI and packaging

- **Crates** (**V**, crates.io 2026-12-17; all pinned exactly):

  | Crate | Version | Use |
  |---|---|---|
  | axum | 0.8.9 | HTTP, SSE and websockets in one |
  | tokio | 1.54.2 | async runtime |
  | tower-http | 0.7.1 | CORS |
  | rust-embed | 8.14.0 | visualiser assets in the binary; read from disk in debug builds |
  | clap | 4.6.10 | CLI parsing |
  | rustyline | 19.0.0 | terminal chat input |
  | serde / serde_json | — | |
  | memmap2 | — | memory-mapped model files |
  | minijinja | — | chat templates |
  | fancy-regex | — | pre-tokeniser lookahead |
  | safetensors | — | steering vectors |
  | half | — | f16 |
  | bytemuck | — | buffer casts |
  | tracing | — | structured logs (Constitution IV) |

  - `hf-hub` 1.0.0 handles the default-model download (FR/Story 1, scenario 4).
- **OpenAI-style API**:
  - `/v1/models`, `/v1/chat/completions` (streamed and non-streamed, `stream_options.include_usage`),
    `/v1/completions`, `/health`.
  - The **unknown-field policy is lenient**. Clients send extra fields, and strict rejection breaks
    them.
  - FR-010 says unsupported settings are rejected, so the server keeps an explicit list: **rejected**
    settings (`n>1`, `logit_bias`, `tools` in phase one, unsupported `response_format`) and
    **ignored** ones (`user`, metadata).
  - `/v1/responses` is a later translation layer. llama.cpp and Ollama do it that way, and Codex CLI
    needs it (**V**).
  - Tested with the official `openai` Python and JS SDKs, Open WebUI and Continue (SC-007).
- **Model discovery**:
  - LM Studio: `~/.lmstudio/models/<publisher>/<model>/*.gguf` (**V**, docs), plus the older
    `~/.cache/lm-studio/models`.
  - Ollama: `~/.ollama/models` (or `OLLAMA_MODELS`). Manifest → the layer with
    `mediaType application/vnd.ollama.image.model` → `blobs/sha256-<hex>`. **V** on this machine: the
    `qwen3.5:0.8b` and `qwen3.5:4b` manifests resolve to GGUF blobs with
    `general.architecture = qwen35`. Those manifests also carry `…image.projector` and
    `…image.draft` layers, which we ignore.
  - Files are opened read-only and never copied.
- **LM Studio plugin**:
  - A generator plugin (Node 22 inside LM Studio) modelled on the official
    `lmstudio/openai-compat-endpoint` plugin (**V**).
  - It streams our SSE into `ctl.fragmentGenerated` and wires `abortSignal` to the HTTP request.
  - Published with `lms push`.
  - The registration call (`withGenerator`) and fetching from localhost are **A**. The prototype
    task checks both first.
- **Install**:
  - `dist` 0.34.0 (formerly cargo-dist) makes shell, PowerShell, Homebrew and MSI installers on
    **GitHub Releases** (**V**).
  - Generating its CI needs GitHub, so the public repo lives on GitHub. Azure DevOps stays the
    tracker (Constitution VII).
  - `curl|sh` and `irm|iex` installs skip Gatekeeper and SmartScreen (**A**), so signing and
    notarisation are deferred, as an owner decision with a cost (Apple $99 a year, a Windows
    certificate).
- **Licence check**:
  - Porting WGSL ideas from llama.cpp (MIT) is allowed with attribution in `NOTICE`.
  - transformers.js (Apache-2.0) is only run by the benchmark, not shipped.
  - The Qwen3.5 weights are Apache-2.0.

## D11. What gets reused from the current repo (R5)

- **Reuse**:
  - the logic in `rmsnorm`, `swiglu`, `residual_add`, `softmax`, `embed_gather` and `rope`
  - the kernel annotation header convention (`@kernel/@summary/…`)
  - the three.js visualiser rendering (`app/attention.ts` Ribbon/beam code, `app/effects.ts`, html/css)
  - the benchmark fairness contract
  - the CPU reference forward and quant reference, as models for the Rust tests
  - the tokeniser test corpus idea
- **Port with changes**:
  - `matmul_q4`/`matmul_gemv` become quant-type GEMVs with subgroup reductions and coalescing.
  - `attention` gets split-KV decode, head_dim 256, q/k-norm and the output gate.
  - `rope` gets a cos/sin table and partial rotary.
  - `rmsnorm` gets fused variants.
  - `forward.ts` becomes the decode plan (D2).
  - Engine `generate`/`scoreAnswer` become the streaming API and the websocket protocol.
  - The visualiser's engine glue (`attention.ts:979-1075`) becomes a websocket client using the same
    data shapes.
- **Replace**:
  - the browser device/`?raw` plumbing
  - Cache Storage download
  - the CPU repetition-penalty path
  - the O(n²) per-token detokenise
  - the browser-mode GPU test harness (becomes `cargo test` against a real wgpu device)
- **New**: Gated DeltaNet + conv kernels, GGUF and the quant kernels, the logit lens, steering, the
  server, the benchmark harness and the LM Studio plugin.

## Open items that need measurement, not more research

| # | Question | Settled by |
|---|---|---|
| M1 | Our real per-dispatch cost on the 3080 Ti and UHD 750 | dispatch microbenchmark (first task) |
| M2 | llama.cpp tok/s for the launch models on the dev box (CUDA, Vulkan, SYCL) | baseline benchmark run |
| M3 | Does NVIDIA's Vulkan driver expose cooperative-matrix 8×8 f32? | `vulkaninfo` check, only relevant to prefill |
| M4 | Qwen3.8-27B config and the 4-bit file size | download the config and header from HF |
| M5 | Visualiser-attached speed cost (SC-005) | benchmark row with trace on |
| M6 | LM Studio generator registration and localhost fetch | plugin prototype |
