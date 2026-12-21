# Contract: internals stream (server ↔ visualiser)

**Version**: protocol `1.0.0`. **Transport**: websocket at `/v1/internals`.

- Text frames carry JSON control messages.
- Binary frames carry token traces. They're little-endian, with a fixed header followed by sections
  of f16 data.
- A client that connects with an unsupported major version gets an `error` message, then the socket
  is closed.

Any number of clients may connect, and every client sees every request (FR-015).

**Overhead rule**: the traced kernels run only while at least one client is subscribed. With no
subscriber, generation doesn't change at all (FR-018, SC-005).

## Server → client (JSON)

| type | Payload | When |
|---|---|---|
| `hello` | `protocol, model{id, arch, n_layers, layer_kinds[], n_heads, n_kv_heads, n_v_heads, hidden, vocab}, device{name, backend}, steering_controls[{id, name, description, layer, range, strength}]` | on connect |
| `request_start` | `request_id, source (api\|terminal\|visualiser\|lmstudio), context_tokens[{id, text, special}], prompt_len` | a request starts generating |
| `prefill_attention` | `request_id, layer, head ("mean" or index)`, followed by one binary frame of `prompt_len × prompt_len` f16 | after prefill, for the layer the client selected |
| `request_end` | `request_id, finish_reason, tokens, ttft_ms, tok_per_s` | done or cancelled |
| `lens_full` | `request_id, index, layer, top[{id, text, prob}]` | reply to `lens_request` |
| `steering_state` | `controls[{id, strength}]` | after any change, to all clients |
| `error` | `code, message` | |

## Server → client (binary `TokenTrace` frame)

**Header** (32 B):

| Bytes | Field |
|---|---|
| 0–3 | magic `OILT` |
| 4–5 | u16 protocol major |
| 6–7 | u16 flags |
| 8–15 | u64 request_id hash |
| 16–19 | u32 token index |
| 20–23 | u32 token id |
| 24–27 | f32 t_ms |
| 28–31 | u32 n_sections |

**Sections**: each is `u16 kind, u16 layer, u32 byte_len`, then the data.

| kind | Data |
|---|---|
| 1 `attn_topk` | per head: 32 × (u32 pos, f16 w), plus padding |
| 2 `attn_gate` | per head: f16 |
| 3 `memory` | per v-head: 6 × f16 (decay, write, surprise, write_norm, state_norm, out_gate) |
| 4 `lens` | 16 × u32 ids (the final top-16), then for each layer 16 × f16 logits |
| 5 `final_topk` | 16 × (u32 id, f16 prob) |
| 6 `text` | UTF-8 delta |

Sections a model doesn't have are left out (for example no `memory` for Qwen2.5). Missing never
means zero (Constitution XII).

## Client → server (JSON)

| type | Payload | Effect |
|---|---|---|
| `subscribe` | `attention_layers[]`, `full_rows: bool` | turns tracing on, and picks which full-attention layers send live top-k |
| `chat` | the same body as `/v1/chat/completions` | starts a request from the visualiser (queued like any other) |
| `steer` | `id, strength` | clamped to the control's range. Applies from the next token. Broadcast as `steering_state` |
| `lens_request` | `request_id, index, layer` | full-vocabulary top-k for a stored token (FR-019). If the token has been evicted from the ring, the reply is an `error` with `trace_evicted` |
| `ablate` | `request_id, token_indexes[]` | the existing "which prompt words mattered" analysis (kept from AttentionSpan) |

## Timing guarantee

A token's trace frame is sent within one frame interval (≤ 16 ms, target) of the token being
sampled. That covers SC-006 (≤ 1 s) with a wide margin. Slow clients get frames dropped, oldest
first, and are told so with a `frames_dropped` count. A slow client never slows generation.

## Wire details settled during implementation (T063)

These were open in the first draft. The server (`crates/omnis-lens-server/src/internals_ws/`) and the
client (`web/visualiser/src/frames.ts`) both follow them, and the golden frames in
`web/visualiser/test/fixtures/` pin them.

1. **Entry layout.** Every `(u32, f16)` entry (`attn_topk`, `final_topk`) takes 8 bytes: the u32, the
   f16, then 2 zero bytes. An empty top-k slot has pos `0xFFFFFFFF`. Sections are packed back to
   back with no alignment padding. The header's u64 request hash is FNV-1a 64 of the `request_id`
   string.
2. **Prefill matrices.** The binary frame straight after a `prefill_attention` JSON message has no
   `OILT` header. It is `prompt_len × prompt_len` f16, row-major `[query][key]`, and the client pairs
   it with the JSON message by order.
3. **Ablation reply.** `ablate` is answered with
   `ablation_result { request_id, base_logp, tokens: [{ index, drop }] }`, where
   `drop = max(0, base − ablated)`. One ablation runs at a time per connection, with a 120 s limit per
   pass.
4. **Version negotiation.** The client asks for a protocol version in the URL,
   `/v1/internals?protocol=1.0.0`. A different major version gets an `unsupported_protocol` error and
   the socket closes. A missing value is accepted.
5. **Subscription.** OILT token frames go only to clients that have sent `subscribe`. Prefill
   matrices go only when `full_rows` is true and the layer is in `attention_layers`. Clients that
   haven't subscribed still get the JSON `request_start` and `request_end`. The engine traces only
   while at least one client is subscribed.
6. **Lens words.** The `lens` section carries ids only. The visualiser takes the words from
   `lens_full` replies and shows `#id` until it has them.
7. **Chat from the visualiser.** `chat` is flattened: `{ "type": "chat", ...chat-completions body }`.
8. **Origin.** A websocket upgrade whose `Origin` isn't loopback or a `--cors` origin is refused
   with 403, because browsers don't apply CORS to websockets.

## Version notes

- **1.0.0** (current). The first published version of the protocol: JSON control messages, binary
  `OILT` token-trace frames, the version handshake, and the settled details listed above. A client
  that connects with an unsupported major version gets an `error` message and the socket is closed.
  New optional message fields are MINOR changes. A change to the binary header or to the meaning of
  an existing field is MAJOR.
