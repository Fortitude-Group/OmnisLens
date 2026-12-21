# Phase 1 Data Model: WebGPU Inference Engine

Entities are runtime/data structures (this is a compute engine, not a CRUD app).
"Validation rules" are the invariants the code must enforce; "state transitions"
describe lifecycle where relevant.

---

## 1. ModelConfig

The architecture parameters, pinned by `convert.py` from the source `config.json`
(never hard-coded — research R1).

| Field | Type | Value / Rule |
|---|---|---|
| hiddenSize | u32 | 896 |
| numLayers | u32 | 24 |
| numHeads | u32 | 14 |
| numKVHeads | u32 | 2 (numHeads % numKVHeads == 0) |
| headDim | u32 | 64 (== hiddenSize / numHeads) |
| intermediateSize | u32 | 4864 |
| vocabSize | u32 | 151936 |
| maxContext | u32 | ≤ 32768 (demo default 8192) |
| ropeTheta | f32 | 1000000.0 |
| rmsNormEps | f32 | 1e-6 |
| qkvBias | bool | true (Q/K/V only; o_proj & MLP false) |
| tiedEmbeddings | bool | true |
| eosTokenId | u32 | 151645 (`<|im_end|>`) |

**Validation:** `headDim*numHeads == hiddenSize`; `headDim*numKVHeads` = KV projection
width (128); config version matches the engine's supported range.

---

## 2. WeightArtifact / Tensor

The downloadable quantised model. One binary file + a JSON manifest (see
contracts/weight-format.md).

**WeightArtifact**
| Field | Type | Rule |
|---|---|---|
| formatVersion | semver | engine refuses an incompatible MAJOR |
| config | ModelConfig | embedded in manifest |
| tensors | Tensor[] | every weight the graph needs, by canonical name |
| quant | enum {`int4-g32-sym`, `fp16`} | int4 for shipping, fp16 for the reference build |

**Tensor**
| Field | Type | Rule |
|---|---|---|
| name | string | canonical, e.g. `layers.7.attn.q_proj.weight` |
| shape | u32[] | row-major |
| dtype | enum {`int4-g32`, `fp16`, `f32`} | 1-D params (norms, biases) are fp16/f32; matmul weights int4-g32 |
| dataOffset | u64 | byte offset into blob (16-byte aligned) |
| scaleOffset | u64? | int4 only: offset of fp16 group scales |
| groupSize | u32? | int4 only: 32 |

**Invariants:**
- int4 tensor: last (K) dim divisible by `groupSize`; one fp16 scale per group;
  symmetric (no zero-point).
- Tied embedding stored **once** as `embed_tokens.weight`; `lm_head` aliases it.
- No single tensor's largest binding view exceeds `maxStorageBufferBindingSize`
  (loader splits along rows if it ever would — research R4).

---

## 3. Kernel

One WGSL compute program with a single responsibility and a displayable annotation.

| Field | Type | Rule |
|---|---|---|
| id | string | `matmul_q4`, `attention`, `rope`, … |
| source | string | the shipped `.wgsl` file, verbatim |
| annotation | KernelAnnotation | parsed from the file's header block (contracts/kernel-annotation.md) |
| workgroupSize | [u32,u32,u32] | product ≤ 256 (invocation floor) |
| sharedBytes | u32 | ≤ 16384 (storage floor); computed, asserted at pipeline build |
| requiresFeatures | string[] | e.g. `['subgroups']` for the fast-path variant only |

**State:** `declared → compiled (pipeline created) → validated (limits asserted) →
ready`. A `sharedBytes > 16384` or `product(workgroupSize) > 256` fails at *validated*
with a specific error (the "workgroup-size bug" is caught here, not silently).

---

## 4. GenerationSession

One prompt-to-completion run.

| Field | Type | Rule |
|---|---|---|
| prompt | string | user or curated |
| formattedPrompt | string | ChatML-wrapped |
| options | GenOptions | temperature, topK, topP, maxNewTokens, seed |
| tokens | Token[] | streamed out |
| timing | RunTiming | { loadMs, ttftMs, decodeMs, tokensPerSec } |
| stopReason | enum {`eos`, `maxTokens`, `aborted`} | |

**GenOptions validation:** `temperature==0` ⇒ greedy (deterministic, used by the
oracle); `topK≥0`; `0≤topP≤1`; `maxNewTokens≤maxContext-promptLen`.
**Determinism:** greedy is fully deterministic (Principle IV); sampled runs record the
seed.

**Transitions:** `idle → loading → warming (first shader compile) → generating →
done|aborted`. `generate()` yields tokens during `generating`; the UI enables input
only at `warming`-complete.

---

## 5. CapabilityReport

What the visitor's hardware supports — shown in the capability panel, and used to pick
kernel variants.

| Field | Type | Notes |
|---|---|---|
| hasWebGPU | bool | false ⇒ recorded-demo fallback |
| adapterInfo | {vendor, architecture, device, description} | from `requestAdapterInfo()` |
| limits | subset of GPUSupportedLimits | the six compute limits in research R4 |
| features | {subgroups, shaderF16} | drives fast-path selection |
| selectedVariants | {matmul, reduction} | e.g. `{matmul:'regblock32', reduction:'workgroup'}` |

**Rule:** every limit the engine depends on is checked against the floor at load; a
missing capability degrades to the baseline path, never a crash.

---

## 6. BenchmarkResult

Paired measurements for one prompt across the two engines (contracts/benchmark-result.md).

| Field | Type | Rule |
|---|---|---|
| prompt | string | identical to both engines |
| ours | RunTiming | int4 engine |
| rival | RunTiming | transformers.js v4 q4f16 |
| tokenAgreementPct | f32 | soft cross-check (greedy); 0–100, reported not gated |
| winner | per-metric enum | {loadMs, ttftMs, tokensPerSec} → `ours`|`rival`, **losses shown** |
| machine | string | e.g. "Dell …, Intel UHD 620" — numbers are machine-scoped |

**Rule (Constitution XII):** every figure carries what/why/consequence; unfavourable
results are displayed, never omitted.

---

## 7. Document artifacts (talk materials)

Not code — validated by review, listed for completeness.

- **TalkScript**: sections, ~30 min budget, `[DEMO:…]`/`[SLIDE:…]` cue markers,
  stands alone without the live demo.
- **CheatSheet**: entries of {term, plainEnglish, programmerAnalogy}; one printable page.

---

## Relationships

```
ModelConfig ──embedded in── WeightArtifact ──loaded by── Loader ──produces── GPU buffers
                                                   │
CapabilityReport ──selects── Kernel variants ──used by── Engine ──runs── GenerationSession
                                                   │
GenerationSession ×2 (ours, rival) ──compared by── BenchmarkResult
```
