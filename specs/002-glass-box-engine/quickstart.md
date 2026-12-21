# Quickstart: validating OmnisLens phase one

These are runnable checks that prove each story works end to end. Formats are defined in
[contracts/](contracts/), and this file only says what to run and what you should see.

## Prerequisites

- A GPU with current drivers. Check with `oil info`.
- Qwen3.5 GGUF files. The dev box already has `qwen3.5:0.8b` and `qwen3.5:4b` in Ollama. Also
  download `unsloth/Qwen3.5-4B-GGUF` Q4_K_M into LM Studio.
- For benchmarks: Node 22+ and Chrome (transformers.js runner). llama.cpp builds are fetched by
  `oil bench`.
- For API checks: Python with `pip install openai`.

## 0. Baseline first (FR-023)

```powershell
oil bench qwen3.5:4b qwen3.5:0.8b --against llamacpp:cuda,llamacpp:vulkan,llamacpp:sycl,transformersjs --out results/baseline.json
```

**Expect**: a results file with a row for every engine, or a `not_measured` entry with a reason.
The page renders every cell, losses included. Repeat it on the UHD 750 with `--gpu 1`.

## 1. Install and terminal chat (Story 1, SC-004)

```sh
# Windows
irm https://…/oil-installer.ps1 | iex
# macOS / Linux
curl -LsSf https://…/oil-installer.sh | sh
oil models
oil run qwen3.5:4b
```

**Expect**:
- `oil models` lists the Ollama and LM Studio Qwen3.5 files as supported.
- Chat streams, and ends each reply with the TTFT and tok/s line.
- Total time from install to first reply is under 5 min, not counting download.

**Negative checks**:
- `oil run some-moe-model` exits with code 3, naming the architecture.
- A model too large for the GPU exits with code 5, giving needed vs free memory.

## 2. Glass box (Story 2, SC-005, SC-006)

```sh
oil serve qwen3.5:4b
# open the printed visualiser URL
python -c "from openai import OpenAI; c=OpenAI(base_url='http://127.0.0.1:8080/v1',api_key='x'); print(c.chat.completions.create(model='qwen3.5:4b',messages=[{'role':'user','content':'Name three rivers.'}]).choices[0].message.content)"
```

**Expect**:
- The request from Python shows up live in the visualiser. Attention beams show on the
  full-attention layers, and the memory view (decay, write, surprise) on the linear layers. The
  lens chart shows how belief in each final token grows layer by layer.
- Scrub back to an earlier token and ask for its full lens.
- Move *Formal ↔ casual* to +3 and ask again, and the reply is noticeably more formal. Set it to 0,
  and the greedy output matches the unsteered run exactly.
- `oil bench --trace both` shows trace off within 2 % of untraced, and trace on at ≥ 70 %.

## 3. Existing tools (Story 3, SC-007)

- Run the `openai` SDK contract suite: `cargo test -p omnis-lens-server --test sdk_contract`. This
  needs Python and Node.
- **Open WebUI**: add an OpenAI connection at `http://127.0.0.1:8080/v1` and chat with streaming.
- **Continue**: set the provider to `openai` with apiBase `http://127.0.0.1:8080/v1`.
- **Two requests at once**: both complete in order, with nothing mixed up.
- **Remote access**: `curl http://<lan-ip>:8080/health` from another machine fails unless the
  server was started with `--allow-remote`.

## 4. Reproduce a published number (Story 4, SC-001, SC-002)

On a machine not used in development, run the exact command recorded in a published results file.

**Expect**:
- The headline figures are within 10 %.
- Parity shows ≥ 95 % greedy token agreement with llama.cpp.

## 5. Launch kit (Story 5, SC-008)

- Show the README to 5 people who haven't seen it.
- Each should be able to say what the engine does, what makes it different, how to install it and
  who makes it, within 60 s.

## 6. LM Studio (Story 6)

```sh
cd integrations/lmstudio-plugin
lms dev
```

**Expect**:
- In LM Studio, pick the OmnisLens model source. The chat streams, and the request appears in the
  visualiser.
- Stop `oil serve`, and the plugin shows how to start it.

## 7. Browser demo (Story 7)

- Open the published demo.
- With greedy decoding and the same prompt, its output matches `oil run --temp 0`.
