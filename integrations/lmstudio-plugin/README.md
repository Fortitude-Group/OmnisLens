# OmnisLens plugin for LM Studio

A generator plugin. It adds "omnis-lens" to LM Studio's model dropdown. When you chat with it,
LM Studio sends the conversation to a local `oil serve` and streams the reply back, so you get
OmnisLens's inference speed and the glass-box visualiser without leaving LM Studio.

Status: prototype. It is not published yet.

## What it does

- Sends the chat to `{address}/v1/chat/completions` as a streaming request.
- Shows tokens as they arrive. Text in `reasoning_content` is shown as the model's thinking.
- Stops generation when you press stop in LM Studio (the request is cancelled, and `oil serve` stops within a token).
- Adds a link to the visualiser (`{address}/`) after each reply. Turn this off in the settings.
- If `oil serve` is not running, the error says so and tells you how to start it.

Tool calls and images are not supported by `oil serve` and are not sent.

## Install for development

You need LM Studio 0.3.x or later with plugin support, and Node.js.

1. Start the engine: `oil serve <model>`. It listens on `http://127.0.0.1:8080` by default.
2. In this folder run `npm install`.
3. Run `lms dev`. LM Studio loads the plugin from this folder and reloads it when files change.
4. Pick "omnis-lens" in the model dropdown and chat.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| oil serve address | `http://127.0.0.1:8080` | Where `oil serve` is listening. A trailing `/v1` is ignored. |
| Model id | empty | Leave empty to use the first model that `oil serve` lists. |
| Show visualiser link | yes | Adds the visualiser link after each reply. Enter `no` to hide it. |

## Tests

`npm test` runs the vitest suite against a mock SSE server. It needs neither LM Studio nor a GPU.
`npm run typecheck` checks the types.

## Publishing

Not done yet. Publishing with `lms push` needs the owner's say-so.
