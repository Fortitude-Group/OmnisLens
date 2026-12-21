# Quickstart run on all three machines (T108, AB#2879)

Every section of `quickstart.md`, run on 21 December 2026 on the RTX 3080 Ti and the Intel UHD 750
(the same Windows 10 PC) and on the Mac mini M2 (macOS 15.6). Built from master at `96973e1` plus
the fixes this run turned up, which are listed at the end.

| § | Check | RTX 3080 Ti | UHD 750 | M2 |
|---|---|---|---|---|
| 0 | Baseline with `oil bench` | Pass (`results/baseline/2026-12-19-*`) | Pass (`results/baseline/2026-12-21-uhd750.*`) | Pass (`results/launch-gate/2026-12-20-m2-b13435.*`) |
| 1 | Install with the one-line installer | Not run: needs the public repo and a tagged release (T097) | same | same |
| 1 | `oil models` | Pass after a fix: lists the 4 Ollama Qwen3.5 files and the LM Studio files on E: | same PC | Pass: no Ollama or LM Studio there, and it says so and how to get a model |
| 1 | `oil run`, reply ends with TTFT and tok/s | Pass: 0.8B, TTFT 205 ms, 387.2 tok/s | Pass: 0.8B, TTFT 1010 ms, 14.7 tok/s | Pass: 0.8B, TTFT 323 ms, 79.3 tok/s |
| 1 | MoE model exits 3 | Pass: Qwen3.5-35B-A3B, "architecture qwen35moe", exit 3 | same PC | No MoE file there |
| 1 | Too-big model exits 5 | Pass after a fix: a 15.2 GB F16 Qwen2.5 7B, "needs 14936 MB", exit 5 | same PC | Not run |
| 2 | `oil serve`, Python request appears live in the visualiser | Pass (the demo videos were recorded this way on 21 December) | Not run | Pass: `quickstart/m2-visualiser.png`, request labelled "A from API", ribbon and memory view drawn |
| 2 | Steering: strength 0 matches unsteered exactly, +4 is more formal | Pass (`measurements/steering-sweep.md`) | Not run | Pass: identical at 0, "Dear [Colleague's Name], I am writing to inform you" at +4 |
| 2 | `oil bench --trace`: idle within 2%, on at least 70% | Pass: idle within 0.6%, on 86 to 93% (`sc005-trace-overhead.md`) | Not run | Pass: on at 97 to 98% |
| 3 | SDK contract suite | Pass (in the gate) | same PC | Python SDK by hand: pass, stream and non-stream |
| 3 | Open WebUI | Pass after a fix (`sc007-clients.md`) | same PC | Not run |
| 3 | Continue | Installed and configured, needs one chat by hand | same PC | Not run |
| 3 | Two requests at once | Pass: both complete in order (0.76 s, then 1.04 s), nothing mixed | same PC | Not run |
| 3 | Remote access refused without `--allow-remote` | Pass: from the Mac, `curl` to the PC fails (exit 7) | same PC | Pass: from the PC, `curl` to the Mac fails (exit 7) |
| 4 | Reproduce a published number within 10% | Not run here | Not run here | Pass: decode 80.91 / 79.89 / 78.19 tok/s against the published 79.82 / 78.94 / 76.97, within 1.6% |
| 4 | Parity with llama.cpp, at least 95% | Pass (in the gate: `parity_llamacpp` and browser parity 5/5 identical) | Not run | Not run |
| 5 | README first-look test with 5 people | Needs people, see `docs/launch/sc008-first-look.md` | | |
| 6 | LM Studio plugin with `lms dev` | Pass after a fix: loads and registers. The chat from the LM Studio window needs a person (`sc007-clients.md`) | same PC | LM Studio not installed |
| 7 | Browser demo matches `oil run --temp 0` | Pass (browser parity in the gate, 5/5 prompts identical, Chrome on the 3080 Ti) | Not run | Not run |

§4 asks for a machine that wasn't used in development. The Mac mini is the closest we have: it ran
benchmarks and the Metal work but nothing was written on it.

## What this run fixed

1. **Open WebUI couldn't chat.** It sends its built-in tools with every chat, and the server
   refused any `tools`. Tools on offer are now accepted and never called. A forced tool call is
   still refused. (`openai/request.rs`, `contracts/openai-api.md`)
2. **A model too big for the GPU panicked** ("the model loader stopped unexpectedly") instead of
   exiting 5. With no memory budget set, the first refused weight buffer was mapped anyway, and
   wgpu panics on that. Weight uploads now check the mapping and stop with exit 5, the size the
   model needs and the buffer the driver refused. (`plan/buffers.rs`, `session/load.rs`)
3. **`oil models` missed LM Studio models kept on another drive.** LM Studio's `downloadsFolder`
   setting moves them, here to `E:\Models`. Discovery now reads that setting too. (`models_dir.rs`)
4. **The LM Studio plugin wouldn't load** under `lms dev` (an ES module package that LM Studio
   bundles as CommonJS). (`integrations/lmstudio-plugin/package.json`)

## Still by hand

- One chat from the LM Studio window through the plugin, and one from Continue in VS Code.
- The five-person README test (SC-008).
- The one-line installers, once the repo is public and `release.yml` has built a tagged release.
