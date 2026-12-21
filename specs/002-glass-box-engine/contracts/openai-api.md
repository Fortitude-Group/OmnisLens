# Contract: OpenAI-style HTTP API

**Version**: 1.0.0. **Base**: `http://127.0.0.1:8080` (the default). Loopback only unless
`--allow-remote` is set (FR-012).

**Auth**: any `Authorization: Bearer …` is accepted and ignored. SDKs insist on sending a key, and
it isn't needed on localhost.

**CORS**: the embedded visualiser's own origin is always allowed. Other origins need `--cors`. A
request whose `Origin` header names any other origin is refused with 403 `origin_not_allowed`, and a
`Host` header the server doesn't answer to gets 403 `host_not_allowed`. Requests with no `Origin`
(curl, SDKs) are unaffected.

**Content type**: POST bodies must be sent as `Content-Type: application/json` (a `charset` parameter
is fine). Anything else gets 415 `unsupported_media_type`.

## Endpoints

| Method | Path | Notes |
|---|---|---|
| GET | `/v1/models` | `{"object":"list","data":[{"id","object":"model","created","owned_by":"omnis-lens"}]}` |
| POST | `/v1/chat/completions` | streamed and non-streamed |
| POST | `/v1/completions` | raw prompt, no chat template |
| GET | `/health` | `{"status":"ok","model":…,"device":…}` |
| GET | `/` | the visualiser (unless `--no-visualiser`) |
| GET (ws) | `/v1/internals` | see [internals-stream.md](internals-stream.md) |

## `/v1/chat/completions` request fields

| Field | Handling |
|---|---|
| model | must match a loaded model id or alias, else 404 `model_not_found` |
| messages | roles system, developer, user and assistant. `content` can be a string or an array of `{type:"text"}` parts. Image parts give 400 `unsupported_content` |
| stream, stream_options.include_usage | honoured |
| temperature, top_p, top_k*, presence_penalty, frequency_penalty, seed, max_tokens, max_completion_tokens, stop | honoured. Out-of-range values give 400, naming the field |
| chat_template_kwargs.enable_thinking* | honoured (de facto llama.cpp/vLLM extension) |
| tools, tool_choice `auto` or `none` | **accepted, never called**. With `auto` the model may answer in text, and this engine always does. Open WebUI sends its built-in tools with every chat |
| n > 1, logit_bias, tool_choice `required` or a named function, response_format other than text, logprobs | **rejected**: 400 `unsupported_parameter`, naming the field (FR-010) |
| user, metadata, unknown fields | **ignored**. Lenient on purpose, so existing clients work unchanged |
| oil.steering* | `[{id, strength}]` applies steering controls to this request |

\* extensions to OpenAI's API, also accepted by llama.cpp/vLLM, or namespaced under `oil`.

## Responses

**Non-stream**: `chat.completion` with `choices[0].message.content`, `finish_reason`
(`stop|length`) and `usage`. Reasoning text inside `<think>…</think>` goes in
`message.reasoning_content` (the llama.cpp/DeepSeek convention) and is removed from `content`.

**Stream** (SSE, `text/event-stream`):
1. The first chunk is `delta:{role:"assistant",content:""}`.
2. Then `delta:{content}` or `delta:{reasoning_content}` chunks, all with the same `id`
   (`chatcmpl-<request_id>`).
3. The last choice chunk is `delta:{}` with `finish_reason`.
4. If `include_usage` was set, one more chunk with `choices:[]` and `usage`.
5. Then `data: [DONE]`.

A UTF-8 code point split across tokens is held back until it's complete.

**Errors**: `{"error":{"message","type","param","code"}}`.
- 400 `invalid_request_error`, 404, 409 `context_length_exceeded` (the message gives both lengths),
  500 `server_error`.
- An error after the stream has started is sent as a `data: {"error":…}` event, then `[DONE]`.

**Concurrency**: one generation at a time, and the rest queue in order (FR-011). A queued request's
stream opens straight away. Its first content chunk is held until it starts, so client timeouts see
a live connection.

**Disconnect**: when the client closes the connection, generation stops within one token and the
GPU is freed.

## Contract tests

- The official `openai` Python and JS SDKs: list models, stream and non-stream, usage, stop, error
  parsing.
- Open WebUI and Continue as manual checks in quickstart (SC-007).
- Rejected/ignored field table: one test per row.

## Version notes

- **1.0.0** (current). The first published version of the API: models, chat and text completions,
  streaming, the honoured, rejected and ignored field table, and the error shape. Honouring a field
  that was ignored, or adding an endpoint, is a MINOR change. Rejecting something that was accepted
  is MAJOR.
