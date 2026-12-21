# Quickstart & Validation Guide: WebGPU Inference Engine

Runnable scenarios that prove the feature works end to end. Commands are the intended
shape; exact scripts land during implementation. References point at the contracts and
data model rather than repeating them.

## Prerequisites

- Node 20 LTS, Python 3.11, a Chromium with WebGPU (Chrome 134+ recommended).
- For headless kernel/e2e tests: Chrome launched with `--enable-unsafe-webgpu
  --headless=new` (Dawn/D3D12 backend on Windows).
- Python deps pinned in `scripts/requirements.txt` (`torch` CPU, `safetensors`,
  `numpy`, `huggingface_hub`).

## 0. One-time: build the weights

```bash
# Convert Qwen2.5-0.5B-Instruct → int4 shipping build + fp16 reference build + manifest
python scripts/convert.py --model Qwen/Qwen2.5-0.5B-Instruct --out dist/weights/
#   → dist/weights/weights.int4.bin  (~280 MB, ships)
#   → dist/weights/weights.fp16.bin  (~988 MB, test fixture only)
#   → dist/weights/manifest.json     (config + tensor table, see contracts/weight-format.md)

# Publish the shipping build to HF Hub, print the commit-pinned resolve URL
python scripts/upload_weights.py --repo <org>/qwen2.5-0.5b-fowgpu --file dist/weights/weights.int4.bin
#   → https://huggingface.co/<org>/qwen2.5-0.5b-fowgpu/resolve/<sha>/weights.int4.bin
```

**Expected:** manifest validates against contracts/weight-format.md; pytest
`tests/convert/` shows quant round-trip within tolerance.

## 1. Run the demo (User Story 1 — P1)

```bash
npm install
npm run dev            # Vite; open the printed localhost URL in a WebGPU browser
```

**Validate:**
- Pick a suggested prompt → coherent tokens stream in; a **tok/s** figure updates live;
  **TTFT** shows after the run. (SC-001, SC-004; FR-002/003/004)
- Open DevTools Network: after the weight download, **no inference calls** during
  generation. (FR-001)
- Type a free-form prompt → generates the same way. (FR-004)

## 2. Race transformers.js (User Story 2 — P2)

- Press **"Race transformers.js"**. Both engines run the same prompt on the same
  machine; the panel shows load/TTFT/tok-s for each with **wins and losses labelled**.
  (FR-007/009; contracts/benchmark-result.md)

**Validate:** a "rival wins tok/s" case still renders the loss visibly (UI test
fixture). Every figure has a one-line what/why. Both engines were warmed up.

## 3. Correctness oracle (three levels — research R3, FR-008/017)

```bash
npm run test:unit         # per-kernel vs numpy golden tensors (fp32 tolerance)
npm run test:integration  # assembled fp16 engine vs PyTorch fp32 logits → exact greedy agreement
                          # + int4 vs fp16: logit max-abs/cosine within tolerance, agreement% reported
npm run test:e2e          # streaming, capability report, degradation paths
```

**Expected:**
- Level 1: every kernel matches its reference within tolerance.
- Level 2: fp16 engine reproduces the reference's greedy tokens **exactly** on the
  prompt set (proves the assembled graph).
- Level 3: int4 logit error under tolerance; greedy-agreement % printed (high, not
  required 100%).

## 4. View kernel source & capabilities (User Story 3 — P3)

- Press **"view kernel source"** → each kernel shown with its parsed annotation header
  (contracts/kernel-annotation.md) + verbatim WGSL. (FR-010)
- Open the **capability panel** → adapter, the six compute limits, subgroups/f16
  presence, and which kernel variants were selected. (FR-011)

**Validate:** parser test confirms every shipped `.wgsl` has a complete header, and the
stated `@workgroup`/`@shared` match the pipeline's actual values.

## 5. Graceful degradation (edge cases — FR-012, SC-007)

- Load in a browser without WebGPU (or force `requestAdapter()`→null): the page shows a
  clear explanation + the **recorded demo**, no hang. (SC-007)
- Simulate an oversized binding / interrupted download: a **specific** `EngineError`
  code surfaces, not a bare crash. (contracts/engine-api.md)

## 6. Capture the real numbers (FR-016)

- On the **target Dell**, run the race on the curated prompts; record the tok/s/TTFT and
  a screen recording per `scripts/capture-bench.md`. These become the article/talk
  figures and the no-WebGPU fallback video. Numbers are labelled with the machine.

## 7. Talk materials (User Story 4 — P2)

- `docs/talk-script.md` reads in ~25–35 min aloud, covers tokenisation → loop →
  attention → quantisation, has `[DEMO:]`/`[SLIDE:]` cues, and stands alone without the
  live demo. (SC-006)
- `docs/cheat-sheet.md` fits one printable page; each entry has term + plain-English +
  programmer analogy. A reader new to inference can explain token/attention/quant from
  it. (SC-005)

## Definition of done (maps to Success Criteria)

| Check | Criterion |
|---|---|
| Tokens stream with live tok/s on a warm cache < 30 s | SC-001 |
| fp16 engine = reference greedy tokens exactly; int4 agreement% reported | SC-002 (as corrected) |
| int4 tok/s within 1.5× of rival (or ahead) on ≥1 prompt, reported honestly | SC-003 |
| Curated prompts give coherent replies | SC-004 |
| Cheat-sheet reader explains token/attention/quant | SC-005 |
| Script delivers in ~30 min without the demo | SC-006 |
| No-WebGPU → explanation + recording, no hang | SC-007 |
| Every kernel viewable + annotated + tested | SC-008 |
