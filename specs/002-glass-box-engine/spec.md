# Feature Specification: OmnisLens, the Glass-Box Local Inference Engine (Phase One Launch)

**Feature Branch**: `002-glass-box-engine`

**Created**: 2026-12-17

**Status**: Draft

**Input**: User description: "Native local inference engine and server (phase one of turning this WebGPU engine into Fortitude Omnis Group's flagship open-source inference engine). Goal: fastest route to public visibility and credibility for Fortitude Omnis, so people discover the company's other products. Scope: (1) Rust core on wgpu reusing the existing WGSL kernels, running natively on Vulkan/Metal/DX12 across NVIDIA, AMD, Intel and Apple GPUs, still compilable to WebAssembly so the browser demo survives; (2) CLI with `run` (terminal chat) and `serve` (local server); (3) OpenAI-compatible HTTP API (chat completions, streaming) so existing tools work unchanged; (4) GGUF model loading so users can use models already downloaded for LM Studio/Ollama, starting with Qwen2.5 small models; (5) a live internals stream (per-token attention, per-layer logit lens, steering controls) feeding the existing three.js visualiser served at localhost — the 'glass-box' differentiator no other engine has; (6) an LM Studio Generator plugin that routes LM Studio chats through the local server; (7) a reproducible public benchmark harness run first as a baseline against llama.cpp (Vulkan/Metal) and transformers.js on the same machine, with every published number measured and reproducible by anyone, no unverified speed claims. Credibility/visibility requirements: open-source MIT repo under Fortitude Omnis with clear 'by Fortitude Omnis Group' attribution and links to other Fortitude products in README and visualiser UI; one-command install; a launch-ready demo (GIF/video of the glass-box view) and benchmark page. Out of scope for phase one: hosted paid inference, multi-user batching, models beyond small Qwen/Llama-family dense models."

**Builds on**: [specs/001-webgpu-inference-engine](../001-webgpu-inference-engine/spec.md), the in-browser engine, its 12 GPU kernels and the AttentionSpan visualiser.

## Clarifications

### Session 2026-12-17

- Q: What is the public engine called? → A: **OmnisLens** (long form "Omnis Inference Lens"). The package/crate name is `omnis-lens` and the command-line tool is `oil` (`oil run`, `oil serve`, `oil bench`). Checked 2026-12-17: `omnis-lens` is unclaimed on crates.io. `oil` is taken there by an abandoned 2015 UI library, which doesn't matter because the crate is `omnis-lens` and `oil` is only the command name.
- Q: Which models does it launch with? → A: The newest generation, to be on the bleeding edge and not behind it. Checked on Hugging Face on 2026-12-17:
  - **DeepSeek has no small model that fits.** Everything it has released since the R1 distills (Jan and May 2025) is a very large mixture-of-experts model (V4 Flash has 284B parameters with 13B active per token, plus V4.1 Flash), out of reach of a consumer GPU. DeepSeek is out of phase one.
  - **Qwen's newest small dense models are Qwen3.5** (0.8B, 2B, 4B, 9B, released February 2026). They use the same architecture as **Qwen3.8-27B** (August 2026), the most-downloaded GGUF model in the family (about 9.4M downloads). Qwen4-35B-A3B (3 December 2026) is mixture-of-experts and stays out of scope.
  - **The architecture has changed.** Qwen3.5, 3.8 and 4 are all *hybrid*: only 1 layer in 4 uses classic attention, and the other 3 use linear attention, which keeps a fixed-size running memory instead of looking back at every earlier token. llama.cpp supports it, and popular GGUF builds exist (unsloth Qwen3.5-4B GGUF: about 1.9M downloads).
  - Launch set: **Qwen3.5 0.8B/2B/4B/9B as the headline, Qwen3.8-27B on machines with enough memory, and Qwen2.5 kept as the classic-attention reference** that the existing kernels, article and demo already use.
- Q: Does launch have to reach a speed target? → A: **Go all out for beating llama.cpp's decode speed on at least one GPU vendor with the launch model (option C).** The aim is to be the fastest engine you can see inside. Option A was dropped in a follow-up on 2026-12-17: **there is no fallback. Beating llama.cpp is a hard launch gate.** The launch waits until a published, reproducible benchmark shows the win. The owner also has a new Mac mini, which becomes the Apple Metal test and benchmark machine.

## Strategy: the fastest route to visibility and credibility

This phase has one business goal: make Fortitude Omnis Group known for this engine, so people go on to look at its other products. Everything below is ordered by how much visibility or credibility it buys for the effort.

- **Visibility comes from the glass box.** No other engine lets you watch the model work while it answers you. That's the thing people share, so it's the launch headline, and it's what the demo video shows.
- **Being current comes from the newest models.** Launching on the latest Qwen hybrid architecture, and showing its new linear-attention memory working live, is a world first in its own right. Nobody has a live view of that yet.
- **The speed headline is "the fastest engine you can see inside".** The aim is to beat llama.cpp on at least one GPU vendor with the glass box available.
- **Credibility comes from honest, reproducible numbers.** Every published figure has to be reproducible by a stranger with one command. Losing a measure and saying so plainly costs less credibility than one claim someone else disproves.
- **Reach comes from fitting tools people already use.** An OpenAI-compatible server and the model files people already have mean nobody has to change how they work to try it.
- **Launch milestone = Stories 1–4.** Stories 5 and 6 follow the launch and don't block it.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Install and chat in the terminal with a model I already have (Priority: P1)

A developer reads the launch post, installs the engine with one command, and points it at a model file already on their machine from LM Studio or Ollama. Within seconds they're chatting with the model in the terminal, on their own GPU, whoever made it.

**Why this priority**: Nothing else works without it. If the engine doesn't install in one step and run a model people already have, the launch dies at the first try.

**Independent Test**: On a clean Windows, macOS and Linux machine, run the published install command, point the engine at a supported model file, ask a question, and confirm a coherent answer streams in the terminal on the GPU.

**Acceptance Scenarios**:

1. **Given** a machine with a supported GPU and no prior install, **When** the user runs the single published install command, **Then** the engine is installed and ready, with no other dependency to fetch by hand.
2. **Given** a supported model file in the user's LM Studio or Ollama model folder, **When** the user starts a terminal chat with it, **Then** the reply streams token by token, with tokens per second and time to first token shown at the end.
3. **Given** the user names a model the engine can't run (unsupported architecture or quantisation), **When** they try to load it, **Then** the engine says which part isn't supported and lists the supported options, and doesn't crash.
4. **Given** the user doesn't name a model, **When** they start a chat, **Then** the engine offers to download the default launch model, says its size, and asks before downloading.

---

### User Story 2 - Watch the model think, live, while it answers (Priority: P1)

The user starts the engine as a local server and opens the visualiser in their browser. As the model answers, whether the prompt came from the visualiser, the terminal or another tool, they watch it work token by token: which earlier words each layer is looking at, what the model would predict at each layer on the way to its final answer, and how sure it is. They can drag a steering control and see the model's answers change.

**Why this priority**: This is the headline and the only feature no competing engine has. It's what the demo video shows and what gets shared, so the launch needs it.

**Independent Test**: Start the server, open the visualiser, send a prompt from a separate tool, and confirm the visualiser shows that request's attention, per-layer predictions and confidence as each token is produced, and that moving a steering control changes the next answer the way the control says it will.

**Acceptance Scenarios**:

1. **Given** the server is running, **When** the user opens the visualiser address printed at start-up, **Then** the 3D attention view loads from the local machine with no internet connection needed.
2. **Given** the visualiser is open, **When** any client sends a chat request, **Then** each token appears in the visualiser with its attention pattern and per-layer predictions within one second of being generated.
3. **Given** the visualiser is open, **When** the user applies a steering control (for example, "more formal") at a chosen strength, **Then** later replies change in that direction, the control's on/off state and strength are shown on screen, and turning it off restores normal output.
4. **Given** no visualiser is connected, **When** clients use the server, **Then** generation runs at full speed with no cost from the internals stream.
5. **Given** a reply has finished, **When** the user scrubs back through its tokens, **Then** the visualiser shows each earlier token's internals as they were recorded.
6. **Given** a hybrid model (Qwen3.5 or 3.8), **When** a token is generated, **Then** the classic-attention layers show which earlier tokens they looked at, and the linear-attention layers show their running memory: how much each token wrote to it and how much older content it let fade. Both appear in one view, so the user can see where the model looks back and where it relies on memory.

---

### User Story 3 - Use it from the tools I already have (Priority: P1)

A developer already uses a chat front end, a coding assistant or their own scripts that talk to an OpenAI-style API. They change the address those tools point at to the local engine, and everything keeps working, with streamed replies, and with nothing sent off their machine.

**Why this priority**: This is how the engine gets real daily use rather than one look. It's also what makes Fortitude's own use of it ("dogfooding") real and checkable.

**Independent Test**: Point at least three popular OpenAI-compatible clients at the local server without changing their code. Confirm streamed and non-streamed chat both work and that client errors are reported in the format those clients expect.

**Acceptance Scenarios**:

1. **Given** the server is running, **When** a client lists the available models, **Then** it gets the loaded model(s) in the standard format.
2. **Given** a client sends a chat request with streaming on, **When** the model generates, **Then** the tokens arrive incrementally in the standard streaming format and the stream ends cleanly.
3. **Given** a client sends temperature, top-p, max tokens or stop sequences, **When** the request is served, **Then** each setting is honoured, or the server rejects the request with a clear error naming the setting.
4. **Given** a second request arrives while one is generating, **When** the server is busy, **Then** the second request waits its turn and is served in order. It isn't dropped or garbled.
5. **Given** default settings, **When** the server starts, **Then** it accepts connections only from the local machine, and it says how to change that.

---

### User Story 4 - Check every speed claim myself (Priority: P1)

A sceptical engineer sees the published benchmark figures. They run one command on their own machine. It runs the engine, llama.cpp and transformers.js against the same model, with the same prompts and settings, and produces the same kind of table, along with a record of the machine, driver and versions used.

**Why this priority**: This is where the credibility comes from. The baseline run comes first, before any optimisation work, so every later gain is measured against it and no figure is published that a stranger can't reproduce.

**Independent Test**: On a machine not used during development, run the published benchmark command and confirm it completes on its own and produces a results file that matches the published figures' format, with the machine details recorded.

**Acceptance Scenarios**:

1. **Given** a supported machine, **When** the user runs the benchmark command, **Then** it measures load time, time to first token, decode speed (tokens per second) and prompt-processing speed for each engine with identical model, prompts, output length and settings.
2. **Given** the benchmark has finished, **When** the user reads the results, **Then** each figure states what it measures, how many runs it averages, the spread across runs, and the GPU, driver, OS and engine versions it was taken on.
3. **Given** the engine loses a measure, **When** results are published, **Then** the loss is shown as plainly as the wins.
4. **Given** greedy (deterministic) decoding, **When** the engine and llama.cpp generate from the same prompt, **Then** the benchmark reports how closely their outputs match, so correctness is shown and not assumed.
5. **Given** a competing engine is missing or fails, **When** the benchmark runs, **Then** it reports that engine as not measured with the reason. It never leaves a blank that reads like a zero.

---

### User Story 5 - Find it, trust it, and find Fortitude's other products (Priority: P2)

A visitor lands on the public repository or the launch page. Within a minute they understand what the engine is, see the glass-box view moving, see honest benchmark figures, can install it, and can see it's made by Fortitude Omnis Group, with links to the company's other products.

**Why this priority**: This turns attention into reach for the company. It's needed for the launch itself, but it's packaging around Stories 1–4, so it ranks just below them.

**Independent Test**: Give the public repo page to someone who has never seen it. Within 60 seconds they can say what it does, what makes it different, how to install it and who makes it, and they can find links to at least two other Fortitude products.

**Acceptance Scenarios**:

1. **Given** the public repository, **When** a visitor opens it, **Then** the first screen shows a one-line description, the glass-box demo animation, the install command, and "by Fortitude Omnis Group" attribution.
2. **Given** the visualiser is open, **When** the user looks at it, **Then** it shows Fortitude Omnis attribution and links to other Fortitude products without getting in the way of the view.
3. **Given** the benchmark page, **When** a visitor reads it, **Then** every figure links to the exact command and machine record that produced it.
4. **Given** the launch, **When** it goes out, **Then** a demo video of the glass-box view (a full-length and a short vertical cut) and the benchmark page are ready to post.

---

### User Story 6 - Chat through it from inside LM Studio (Priority: P3)

An LM Studio user installs the engine's LM Studio plugin. Their LM Studio chats are now answered by the local engine, so they get the glass-box view alongside the app they already use.

**Why this priority**: It reaches a large existing audience, but it depends on Stories 1–3 and LM Studio's plugin system. It follows the launch, as the second announcement.

**Independent Test**: Install the plugin in a current LM Studio release, chat from LM Studio, and confirm the reply comes from the local engine (it shows in the visualiser) and streams in LM Studio as normal.

**Acceptance Scenarios**:

1. **Given** LM Studio and the engine's server are running, **When** the user picks the engine plugin as the model source and sends a message, **Then** the reply streams into LM Studio and the request shows up in the visualiser.
2. **Given** the engine's server isn't running, **When** the user sends a message through the plugin, **Then** LM Studio shows a clear message saying how to start the engine.

---

### User Story 7 - The browser demo keeps working (Priority: P3)

The existing in-browser demo and AttentionSpan page keep working, built from the same engine core as the native version, so there's one engine and not two.

**Why this priority**: The browser demo is already published and linked from the Dev.to article. Breaking it would cost credibility, but rebuilding it on the new core isn't on the launch path.

**Independent Test**: Load the published browser demo after the change and confirm it generates the same greedy output as the native engine for the same prompt and model.

**Acceptance Scenarios**:

1. **Given** a WebGPU-capable browser, **When** the user opens the demo, **Then** it runs the model on the shared core and streams a reply.
2. **Given** the same prompt, model and greedy decoding, **When** run natively and in the browser, **Then** the outputs match.

---

### Edge Cases

- **No supported GPU or outdated driver**: the engine says what it found, what it needs and how to update. It doesn't fall back silently to something that only looks broken.
- **GPU memory too small for the model**: the engine refuses to load before using up the memory, says how much it needs and how much is free, and suggests a smaller model.
- **Model file damaged, half-downloaded or a format the engine doesn't support**: it's detected at load, with a message naming the file and the problem.
- **Prompt longer than the model's context window**: the request is rejected with a clear error giving both lengths. It isn't silently truncated.
- **Client disconnects mid-stream**: generation stops and the GPU is free for the next request.
- **Visualiser connects or disconnects mid-generation**: generation carries on unaffected. A visualiser that joins late starts showing from the next token.
- **Several visualiser tabs open**: all of them show the same live stream, and steering changes from one tab show in all of them.
- **Port already in use**: the server says which port is taken and how to pick another.
- **A steering control so strong that output turns to nonsense**: that's allowed (it's instructive), but the strength range is shown, and turning steering off always returns normal output.
- **Benchmark on a machine where a competitor isn't installed**: reported as not measured, with the reason (see Story 4).
- **A GGUF file of the right family that includes image-input parts**: the text model loads and the image parts are ignored, with a note that image input isn't supported yet.
- **Very long conversations on hybrid models**: linear-attention layers keep a fixed-size memory, so their cost doesn't grow with length. The visualiser's classic-attention view keeps working as context grows by summarising distant tokens rather than drawing every one.

## Requirements *(mandatory)*

### Functional Requirements

**Engine and models**

- **FR-001**: The engine MUST run on NVIDIA, AMD, Intel and Apple GPUs on Windows, macOS and Linux from one codebase, with no vendor-specific toolkit for the user to install.
- **FR-002**: The engine MUST load the industry-standard single-file model format used by LM Studio and Ollama (GGUF) directly, including from those apps' model folders, without converting it first.
- **FR-003**: At launch, the engine MUST support, in at least the most common 4-bit and 8-bit GGUF quantisations:
  - the **Qwen3.5** hybrid family at 0.8B, 2B, 4B and 9B (the headline models);
  - **Qwen3.8-27B**, which shares the Qwen3.5 architecture, on machines with enough GPU memory;
  - **Qwen2.5** 0.5B–3B, the classic-attention reference.

  Image input to the Qwen3.5/3.8 models is out of scope for phase one. They run as text-only chat models.
- **FR-003a**: Support for a model family MUST mean both its attention types run correctly: classic attention layers and linear-attention (running-memory) layers.
- **FR-004**: For a supported model with greedy decoding, the engine MUST produce output matching the reference implementation (llama.cpp) for the same file and prompt, within the tolerance recorded in the benchmark (Story 4, scenario 4).
- **FR-005**: The engine MUST NOT send any data off the machine during normal use: no telemetry, no analytics, no call-home. The only network access is a model download the user has approved.

**Command line**

- **FR-006**: Users MUST be able to install the engine with one published command per OS, with no further manual dependency setup.
- **FR-007**: Users MUST be able to chat with a model in the terminal (`run`) and start a local server (`serve`), each with readable help text.
- **FR-008**: At the end of each reply, the terminal chat MUST show time to first token and tokens per second.

**Local server**

- **FR-009**: The server MUST provide the de facto standard OpenAI-style endpoints for listing models and for chat completions, streamed and non-streamed, so existing clients work unchanged.
- **FR-010**: The server MUST honour temperature, top-p, max tokens and stop sequences, and reject unsupported settings with an error naming them.
- **FR-011**: The server MUST queue requests that arrive at the same time and serve them in order, with no dropped or mixed-up output.
- **FR-012**: The server MUST accept connections only from the local machine by default, and MUST require an explicit setting to accept connections from other machines.

**Glass box (internals stream and visualiser)**

- **FR-013**: While serving, the engine MUST be able to publish per-token internals for every request: the attention pattern of every classic-attention layer and head, a summary of every linear-attention layer's running memory (how much the token wrote and how much older content faded), the model's top predicted next tokens at every layer (logit lens), and its confidence in the chosen token.
- **FR-014**: The server MUST host the visualiser locally, and it MUST work with no internet connection.
- **FR-015**: The visualiser MUST show the internals of requests from any client (visualiser, terminal, another tool, LM Studio) live, as each token is produced.
- **FR-016**: Users MUST be able to turn steering controls on and off from the visualiser, with adjustable strength. Each control MUST show its current state, and turning all of them off MUST restore normal output exactly.
- **FR-017**: The engine MUST ship at least three ready-made steering controls, each with a plain description of what it does.
- **FR-018**: When no visualiser is connected, the internals stream MUST NOT slow generation (see SC-005).
- **FR-019**: The visualiser MUST let users scrub back through a finished reply's tokens and see each token's recorded internals.

**Benchmark**

- **FR-020**: The project MUST include a benchmark command that runs this engine, llama.cpp and transformers.js on the same model, prompts, output length and settings, and writes a results file.
- **FR-021**: The benchmark MUST measure load time, time to first token, prompt-processing speed and decode speed, over several runs, and report the average and spread.
- **FR-022**: Every benchmark result MUST record the GPU, driver, OS, and engine and model versions it was taken on.
- **FR-023**: The benchmark MUST be run on the current engine, as a baseline, before any performance work begins. Every later performance change MUST be measured against that baseline.
- **FR-024**: No speed figure MAY appear in public material (README, launch post, benchmark page, video) unless the benchmark produced it and its results file is published alongside it.

**Visibility and attribution**

- **FR-025**: The project MUST be published as a public open-source repository under the MIT licence, owned by Fortitude Omnis Group.
- **FR-026**: The README and visualiser MUST show "by Fortitude Omnis Group" attribution and link to the company site and at least two other Fortitude products.
- **FR-027**: The launch kit MUST include a demo video of the glass-box view (a full-length cut and a short vertical cut), a benchmark page, and a README whose first screen shows the demo animation and install command.
- **FR-028**: The project MUST be called **OmnisLens** ("Omnis Inference Lens"), with the package name `omnis-lens` and the command `oil`. The name MUST be used consistently across the repo, the command's help text, the visualiser and launch material.
- **FR-029**: The primary launch speed target is: with the glass box available (visualiser not connected), OmnisLens decodes faster than llama.cpp, measured by the benchmark, on at least one GPU vendor, with the same Qwen3.5 launch model and quantisation. The engine MUST also beat its own recorded baseline and transformers.js on the same machine. **This is a hard launch gate with no fallback.** Public launch (Story 5) MUST NOT happen until the gate is met. Until then, speed work carries on, and progress against the gate is reported to the owner from measured results.
- **FR-029a**: "Fastest" MAY appear in public material only in a form the published benchmark backs, naming the GPU, the model and what it was compared with.

**Integration and continuity**

- **FR-030**: The project MUST include an LM Studio plugin that routes LM Studio chats through the local server (Story 6).
- **FR-031**: The existing browser demo MUST keep working, built on the same engine core as the native version (Story 7).

### Key Entities

- **Model**: a language model file on disk. Has an architecture, size, quantisation, context length and source (LM Studio folder, Ollama folder, downloaded).
- **Chat request**: a conversation sent by a client, with generation settings. Produces a stream of tokens.
- **Token trace**: the recorded internals for one generated token: per-layer attention, per-layer top predictions, confidence, and any active steering.
- **Steering control**: a named, described adjustment to the model's internal state, with an on/off state and a strength.
- **Benchmark run**: one measured comparison. Has the engines measured, model, prompts, settings, per-measure results with spread, and the machine record.
- **Machine record**: GPU, driver, OS, engine versions and model version for a benchmark run.

## Success Criteria *(mandatory)*

### Measurable Outcomes

**Credibility**

- **SC-001**: 100% of speed figures in public material can be reproduced with the published command. A second machine not used during development reproduces the headline figures within 10%.
- **SC-002**: For every supported launch model, greedy output matches the reference implementation on at least 95% of tokens across the benchmark prompt set. Agreement is measured teacher-forced: at each position both engines are given the reference's own history, and we count how often our greedy pick equals the reference's. Free-running agreement is reported too but isn't the gate, because one near-tie early on (two logits within a fraction of a unit) makes every later token diverge however correct both engines are. The first token must match unless its top two logits are within 0.25.
- **SC-003**: The baseline benchmark is recorded before the first performance change, and the launch benchmark page shows the change from it.
- **SC-003a**: On at least one GPU vendor, OmnisLens decodes a Qwen3.5 launch model faster than llama.cpp, with the same file, prompts and settings, averaged over the benchmark's runs, with spread reported (primary target, FR-029).

**Experience**

- **SC-004**: A new user goes from install command to a streaming reply in under 5 minutes on a supported machine (not counting the model download), on each of Windows, macOS and Linux.
- **SC-005**: With no visualiser connected, speed is within 2% of a build without the internals stream. With the visualiser connected, it keeps at least 70% of full speed.
- **SC-006**: In the visualiser, each token's internals appear within 1 second of the token being generated.
- **SC-007**: At least three popular OpenAI-compatible clients work against the server without code changes.

**Visibility (measured over the 30 days after launch)**

- **SC-008**: A first-time visitor can say what the engine does, what makes it different, how to install it and who makes it within 60 seconds of opening the repo (checked with at least 5 people who haven't seen it).
- **SC-009**: The launch reaches at least 500 repository stars within 30 days of launch.
- **SC-010**: At least 5% of repository visitors click through to fortitude-omnis.group or another Fortitude product, measured with tagged links.

## Assumptions

- **Public repo on GitHub**: the current remote is a private Azure DevOps repo. The public open-source repository will be on GitHub under the Fortitude-Group organisation, where developers look for engines. Making it public is an outward-facing step that waits for the owner's go-ahead.
- **Launch is Stories 1–5**: Stories 1–4 are the product launch, Story 5 is its packaging, and the LM Studio plugin (Story 6) is the second announcement. Story 7 can come at any time without blocking.
- **Single user, one request at a time**: phase one serves one person's local tools. Requests are queued, not batched, as the input says multi-user batching is out of scope.
- **Supported GPUs**: any GPU from the last 6 or so years with current drivers that supports Vulkan, Metal or DirectX 12. Older GPUs get a clear message (Edge Cases).
- **Test machines**: the owner's Windows machine has an NVIDIA RTX 3080 Ti and an Intel UHD 750 integrated GPU (checked 2026-12-17), so it covers two vendors. The owner's new Mac mini covers Apple Metal for testing and benchmarking. Its exact chip and memory are recorded by `oil info` on first run. Linux and AMD are covered by CI or a rented machine, which is needed for the four-vendor claim.
- **Competitor versions**: the benchmark pins exact versions of llama.cpp and transformers.js and records them. Re-running against newer versions is part of each benchmark refresh.
- **Ready-made steering controls**: built from the model's own internals (contrastive examples), not trained separately. They're shipped as small files with the engine.
- **Visibility measures**: stars and click-through come from GitHub's own traffic figures and tagged links. No tracking is added to the engine itself (FR-005).
- **Out of scope for phase one**: hosted or paid inference, multi-user batching, mixture-of-experts models (including Qwen4-35B-A3B and DeepSeek V4/V4.1), image or audio input, and fine-tuning. Qwen4 shares the hybrid attention design, so phase one's linear-attention work carries over to a later mixture-of-experts phase.
- **Memory for the 27B model**: Qwen3.8-27B at 4-bit needs roughly 16 GB, an estimate to be measured. That's more than the 12 GB on the owner's RTX 3080 Ti, so it's tested on the Mac build host or a rented GPU.
- **Existing assets reused**: the 12 kernels, the AttentionSpan 3D visualiser, the steering prototype (`app/steering.ts`) and the Dev.to article are starting points, not rewritten from scratch without reason.
