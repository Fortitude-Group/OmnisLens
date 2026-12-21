# Data Model: OmnisLens phase one

Entities from the spec's Key Entities, made concrete. Wire formats live in [contracts/](contracts/).
Field names are the Rust names, and the JSON uses the same names in snake_case.

## ModelFile
A GGUF file on disk, opened read-only and memory-mapped.

| Field | Type | Notes / validation |
|---|---|---|
| path | path | must exist and start with the `GGUF` magic bytes |
| source | enum `LmStudio \| Ollama{name,tag} \| Path \| Downloaded` | from discovery |
| gguf_version | u32 | 2 or 3, others rejected |
| architecture | string | `general.architecture`. Supported: `qwen35`, `qwen2`. Others give "unsupported architecture X; supported: …" |
| file_type | string | e.g. Q4_K_M, from `general.file_type` |
| tensors | map name → TensorInfo | |
| metadata | map key → value | kept raw for the tokeniser and chat template |
| size_bytes | u64 | used for the memory check |

**TensorInfo**: `name, shape [u64], qtype (F32|F16|BF16|Q8_0|Q4_K|Q5_K|Q6_K|…), offset, n_bytes`.
Any tensor whose qtype has no kernel is rejected at load, naming the tensor and the type (Edge Cases).

## ModelConfig
Derived from GGUF metadata, never hard-coded.

| Field | Source (qwen35) |
|---|---|
| n_layers, hidden, ffn | `qwen35.block_count`, `embedding_length`, `feed_forward_length` |
| n_head, n_head_kv, head_dim | `attention.head_count(_kv)`, `attention.key_length` (256) |
| rope_theta, n_rot | `rope.freq_base` (1e7), `rope.dimension_count` (64) |
| rms_eps | `attention.layer_norm_rms_epsilon` |
| full_attn_interval / layer kinds | `full_attention_interval` (4), or `attention.recurrent_layers` if present. Produces `layer_kind[i] ∈ {Linear, Full}` |
| linear: n_k_heads, n_v_heads, d_k, d_v, conv_k | `ssm.group_count`, `ssm.time_step_rank`, `ssm.state_size`, `ssm.inner_size/n_v_heads`, `ssm.conv_kernel` |
| vocab, tied | from `token_embd` shape; tied = `output.weight` is absent |
| context_max | `context_length` |
| tensor_naming | `Split \| Merged` (both llama.cpp converter forms, research D3) |

Invariant: `n_v_heads % n_k_heads == 0`, and the value head maps to key head `h % n_k_heads` (tiled).

## Tokenizer
`vocab: Vec<bytes>`, `merges: ranks`, `pretok_regex` (chosen by `tokenizer.ggml.pre`), `special:
{im_start, im_end, eos[], think_open, think_close}`, `chat_template` (Jinja source),
`default_thinking: bool` (by model size, overridable).

## Session (one loaded model on one device)
| Field | Notes |
|---|---|
| device | the adapter chosen: name, backend, vendor, driver, features and limits that were granted |
| weights | GPU buffers per tensor, sliced to ≤ 1 GiB |
| decode_plan / prefill_plan | prebuilt pipelines and bind groups (plan D2) |
| kv_cache | full-attention layers only: `[layer][pos][kv_head][head_dim]` f16 |
| recurrent_state | per linear layer: S `[v_head][d_k][d_v]` f32 + conv state `[conv_k-1][conv_dim]` f32 |
| position | u32 |
| steering | active `Vec<SteeringControl>` |
| trace | `TraceConfig` (subscribers > 0 turns on the traced kernels) |

State transitions: `Loading → Ready → Generating → Ready`.
- A queued request waits in `Ready` (FR-011).
- A client disconnect cancels `Generating` and returns to `Ready` (Edge Cases).
- `Error` is terminal for that request only.

## ChatRequest
| Field | Validation |
|---|---|
| request_id | generated, appears in logs and in the internals stream |
| source | `Api \| Terminal \| Visualiser \| LmStudio` |
| messages | ≥ 1. Roles are system, developer, user, assistant |
| sampling | `temperature ∈ [0,2]`, `top_p ∈ (0,1]`, `top_k ≥ 0`, `presence_penalty ∈ [-2,2]`, `seed?` |
| max_tokens | ≥ 1. Prompt plus max must fit `context_max`, or the request is rejected with both lengths |
| stop | ≤ 4 strings |
| thinking | `Option<bool>`. Defaults to the model's default |
| stream, include_usage | bool |

## Token (one generated token)
`index, id, text (UTF-8 delta, may be empty mid-codepoint), t_ms since request start, logprob`.

## TokenTrace (one token's internals; emitted only while subscribed)
| Part | Shape | Notes |
|---|---|---|
| token | Token | |
| attention | per full layer, per head: top-32 `(pos u32, weight f16)` | full rows on demand |
| attn_gate | per full layer, per head: mean σ(gate) f16 | heads switched off |
| memory | per linear layer, per v-head: `{decay, write, surprise, write_norm, state_norm, out_gate}` f16 | research D7 |
| lens | per layer: logits of the final top-16 ids (f16), plus those 16 ids | the cheap live lens |
| final_topk | 16 × `(id, prob)` | |
| steering | ids and strengths active for this token | |

The host ring keeps the last N tokens' traces (default 4096) plus per-layer residuals for the
on-demand full lens (FR-019). Older entries are evicted with a "trace evicted" marker, so missing
data never shows as zeros.

## SteeringControl
`id, name, description, layer u32, vector [hidden] f32, strength f32 (default 0),
range [min,max] (recommended), model_fingerprint (architecture + hidden + n_layers + tensor hash)`.
- A vector whose fingerprint doesn't match the loaded model is refused, with a message.
- Strength 0 skips the add (exact off).

## BenchmarkRun / MachineRecord
Defined in [contracts/benchmark-result.md](contracts/benchmark-result.md).
