# SC-007: existing clients against `oil serve` (T076, AB#2841)

SC-007: at least three popular OpenAI-compatible clients work against the server without code
changes. Checked on 21 December 2026, Windows 10, RTX 3080 Ti, `oil serve qwen3.5:4b`.

| Client | Version | Result |
|---|---|---|
| `openai` Python SDK | pinned in `tests/sdk` | Pass: the contract suite in the gate (models, stream and non-stream, usage, stop, errors). Also run by hand on the Mac mini |
| `openai` JS SDK | pinned in `tests/sdk` | Pass: the same contract suite |
| Open WebUI | `ghcr.io/open-webui/open-webui:main`, pulled 21 December | Pass, after one server fix (below). Screenshot: `sc007/open-webui.png` |
| LM Studio, through our plugin | LM Studio current on 21 December | Pass, after a packaging fix (below). Screenshot: `sc007/lmstudio.png` |
| Continue (VS Code) | Continue.continue 2.0.0 | Pass, after one server fix (below). Screenshot: `sc007/continue.png` |

## Open WebUI

Setup, with no changes to Open WebUI:

```sh
oil serve qwen3.5:4b --allowed-host host.docker.internal
docker run -d -p 3000:8080 -e OPENAI_API_BASE_URL=http://host.docker.internal:8080/v1 \
  -e OPENAI_API_KEY=not-needed -e WEBUI_AUTH=False -e ENABLE_OLLAMA_API=False \
  ghcr.io/open-webui/open-webui:main
```

`--allowed-host` is needed because the container calls the host as `host.docker.internal`, and the
server only answers to loopback names unless told otherwise.

**First try: failed.** Every chat came back with "'tools' is not supported by OmnisLens".
Open WebUI now sends its built-in tools (memory, chat search and so on) with every chat by default,
and the server refused any non-empty `tools`.

**The fix.** With `tool_choice` absent or `"auto"`, OpenAI's contract lets the model answer in
text instead of calling a tool, and this engine always does. So offering tools is now accepted and
the tools are never called. A `tool_choice` that forces a call (`"required"` or a named function)
is still refused with 400 `unsupported_parameter`, because we can't honour it (FR-010). The
contract table in `contracts/openai-api.md` says so, and `openai_rejections.rs` tests both sides.

**Second try: passed.** "Name three rivers and one fact about each. Keep it short." streamed in:
the page text grew in steps over about 25 seconds, the thinking showed as "Thought for 5 seconds",
then the answer. Open WebUI's own follow-up and title requests went through the same server.

## LM Studio plugin

`lms dev` in `integrations/lmstudio-plugin` first failed: LM Studio bundles the plugin as
CommonJS, and our `package.json` said `"type": "module"`, so Node refused the bundle ("require is
not defined in ES module scope"). The vitest suite never runs LM Studio's loader, so it passed
anyway. With the package type removed, the plugin builds, loads and logs
`[Generator] Register with LM Studio`. Typecheck and the 14 vitest tests still pass.

Calling the plugin from a script needs LM Studio to grant that script the `plugins.use`
permission. That's a permission change in the owner's LM Studio, so we left it and the owner
sent the chat by hand instead.

One trap for anyone running `lms dev`: with the LM Studio window closed, it starts LM Studio as a
hidden service (`--run-as-service`). LM Studio is single-instance, so opening the app then hands
off to the hidden copy and no window appears, and closing that copy also drops the dev plugin.
Open the LM Studio window first, then run `lms dev`.

**Result: passed.** With the window open and `lms dev` attached, the owner picked omnis-lens in the
Chat tab and sent a message. The reply streamed in from `oil serve`.

## Continue

Installed from the VS Code Marketplace, with `~/.continue/config.yaml` pointing at the server:

```yaml
models:
  - name: OmnisLens (qwen3.5 4B)
    provider: openai
    model: qwen3.5:4b
    apiBase: http://127.0.0.1:8080/v1
    apiKey: not-needed
```

**First try: failed** with 409 `context_length_exceeded`. Continue sends `max_tokens: 4096`
whatever the model's context is, and the server added that to the prompt and refused anything over
its 4096-token context. "Say hi" with `max_tokens: 4096` failed the same way from curl.

**The fix.** `max_tokens` is now a ceiling, as in llama.cpp and LM Studio: the server cuts it to
the context left after the prompt, and generation stops at the end of the context with
`finish_reason: "length"`. A 409 now means the prompt itself doesn't fit, which is what the test
mock already did. A unit test in `adapters/engine.rs` covers the cut.

**Second try: passed.** The owner sent a chat from VS Code and the reply streamed in. The same
`max_tokens: 4096` request from curl returned 200.

## Verdict

SC-007 is met: the Python SDK, the JS SDK, Open WebUI, Continue and LM Studio (through our plugin)
all work against `oil serve` with no changes to the clients.
