// Contract checks: the official `openai` npm package against the OmnisLens server.
//
// Run by crates/omnis-lens-server/tests/sdk_contract.rs against a server backed by the mock
// engine. Takes the server's base URL (no /v1) as the only argument. Never contacts any real
// API: the key is a dummy string and the base URL is local.
import OpenAI from "openai";

const base = process.argv[2].replace(/\/+$/, "") + "/v1";
const MODEL = "mock-model";
const client = new OpenAI({ baseURL: base, apiKey: "not-needed", maxRetries: 0, timeout: 20000 });
let checks = 0;

function check(cond, what) {
  if (!cond) {
    console.log(`FAIL: ${what}`);
    process.exit(1);
  }
  checks += 1;
}

// models
const models = await client.models.list();
const ids = [];
for await (const m of models) ids.push(m.id);
check(JSON.stringify(ids) === JSON.stringify([MODEL]), `models.list ids ${ids}`);

// non-stream, usage, reasoning_content
let resp = await client.chat.completions.create({
  model: MODEL,
  messages: [{ role: "user", content: "hi" }],
});
check(resp.choices[0].message.content === "Hello hi", `content ${resp.choices[0].message.content}`);
check(resp.choices[0].message.reasoning_content === "plan", "reasoning_content");
check(resp.choices[0].finish_reason === "stop", "finish_reason");
check(resp.usage.completion_tokens === 5, `completion_tokens ${resp.usage.completion_tokens}`);
check(resp.usage.total_tokens === resp.usage.prompt_tokens + 5, "total_tokens");
check(resp.id.startsWith("chatcmpl-"), "id prefix");

// max_tokens -> length
resp = await client.chat.completions.create({
  model: MODEL,
  messages: [{ role: "user", content: "hi" }],
  max_tokens: 2,
});
check(resp.choices[0].finish_reason === "length", "finish_reason length");

// stream with usage
let content = "";
let reasoning = "";
let usage = null;
let finish = null;
let firstRole = null;
const idsSeen = new Set();
const stream = await client.chat.completions.create({
  model: MODEL,
  messages: [{ role: "user", content: "caf\u00e9 \u{1F600}" }],
  stream: true,
  stream_options: { include_usage: true },
});
for await (const chunk of stream) {
  idsSeen.add(chunk.id);
  if (chunk.usage) {
    usage = chunk.usage;
    check(chunk.choices.length === 0, "usage chunk has no choices");
    continue;
  }
  const delta = chunk.choices[0].delta;
  if (firstRole === null) firstRole = delta.role;
  content += delta.content ?? "";
  reasoning += delta.reasoning_content ?? "";
  if (chunk.choices[0].finish_reason) finish = chunk.choices[0].finish_reason;
}
check(firstRole === "assistant", "first chunk role");
check(content === "Hello caf\u00e9 \u{1F600}", `stream content ${JSON.stringify(content)}`);
check(reasoning === "plan", `stream reasoning ${JSON.stringify(reasoning)}`);
check(finish === "stop", "stream finish_reason");
check(usage !== null && usage.completion_tokens > 0, "stream usage");
check(idsSeen.size === 1, "one id per stream");

// stream without the usage option: no usage chunk
let sawUsage = false;
for await (const chunk of await client.chat.completions.create({
  model: MODEL,
  messages: [{ role: "user", content: "hi" }],
  stream: true,
})) {
  if (chunk.usage) sawUsage = true;
}
check(!sawUsage, "no usage chunk unless asked");

// stop
resp = await client.chat.completions.create({
  model: MODEL,
  messages: [{ role: "user", content: "one two three" }],
  stop: "two",
});
check(resp.choices[0].message.content === "Hello one ", `stop ${resp.choices[0].message.content}`);

// raw completions
const comp = await client.completions.create({ model: MODEL, prompt: "raw" });
check(comp.choices[0].text === "<think>plan</think>Hello raw", `completion text ${comp.choices[0].text}`);

// errors parse into the SDK's error classes
async function expectError(Class, status, code, param, body) {
  try {
    await client.chat.completions.create(body);
  } catch (e) {
    check(e instanceof Class, `${code}: class ${e?.constructor?.name}`);
    check(e.status === status, `${code}: status ${e.status}`);
    check(e.code === code, `${code}: code ${e.code}`);
    check(e.param === param, `${code}: param ${e.param}`);
    check(typeof e.message === "string" && e.message.length > 0, `${code}: message`);
    return;
  }
  check(false, `${code}: no error thrown`);
}

const msgs = [{ role: "user", content: "x" }];
await expectError(OpenAI.NotFoundError, 404, "model_not_found", "model", { model: "gpt-4o", messages: msgs });
await expectError(OpenAI.BadRequestError, 400, "unsupported_parameter", "n", { model: MODEL, messages: msgs, n: 2 });
await expectError(OpenAI.BadRequestError, 400, "invalid_value", "temperature", {
  model: MODEL,
  messages: msgs,
  temperature: 5,
});
await expectError(OpenAI.BadRequestError, 400, "unsupported_content", "messages[0].content[0].type", {
  model: MODEL,
  messages: [{ role: "user", content: [{ type: "image_url", image_url: { url: "data:image/png;base64,AA==" } }] }],
});
await expectError(OpenAI.ConflictError, 409, "context_length_exceeded", "messages", {
  model: MODEL,
  messages: [{ role: "user", content: "word ".repeat(5000) }],
});

console.log(`OK ${checks} checks`);
