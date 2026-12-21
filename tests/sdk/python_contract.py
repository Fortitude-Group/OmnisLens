"""Contract checks: the official `openai` Python SDK against the OmnisLens server.

Run by crates/omnis-lens-server/tests/sdk_contract.rs against a server backed by the mock
engine. Takes the server's base URL (no /v1) as the only argument. Never contacts any real
API: the key is a dummy string and the base URL is local.
"""

import sys

import openai

BASE = sys.argv[1].rstrip("/") + "/v1"
MODEL = "mock-model"
client = openai.OpenAI(base_url=BASE, api_key="not-needed", max_retries=0, timeout=20.0)
checks = 0


def check(cond, what):
    global checks
    if not cond:
        print(f"FAIL: {what}")
        sys.exit(1)
    checks += 1


def extra(obj, name):
    """A field the SDK's typed models don't know (reasoning_content) lands in model_extra."""
    value = getattr(obj, name, None)
    if value is None and getattr(obj, "model_extra", None):
        value = obj.model_extra.get(name)
    return value


# models
models = client.models.list()
ids = [m.id for m in models.data]
check(ids == [MODEL], f"models.list ids {ids}")
check(models.data[0].owned_by == "omnis-lens", "models owned_by")

# non-stream, usage, reasoning_content
resp = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "hi"}])
check(resp.choices[0].message.content == "Hello hi", f"content {resp.choices[0].message.content!r}")
check(extra(resp.choices[0].message, "reasoning_content") == "plan", "reasoning_content")
check(resp.choices[0].finish_reason == "stop", "finish_reason")
check(resp.usage.completion_tokens == 5, f"completion_tokens {resp.usage.completion_tokens}")
check(resp.usage.total_tokens == resp.usage.prompt_tokens + 5, "total_tokens")
check(resp.id.startswith("chatcmpl-"), "id prefix")

# max_tokens -> length
resp = client.chat.completions.create(
    model=MODEL, messages=[{"role": "user", "content": "hi"}], max_tokens=2
)
check(resp.choices[0].finish_reason == "length", "finish_reason length")

# stream with usage
content, reasoning, usage, finish, first_role, ids_seen = "", "", None, None, None, set()
for chunk in client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "caf\u00e9 \U0001F600"}],
    stream=True,
    stream_options={"include_usage": True},
):
    ids_seen.add(chunk.id)
    if chunk.usage is not None:
        usage = chunk.usage
        check(chunk.choices == [], "usage chunk has no choices")
        continue
    delta = chunk.choices[0].delta
    if first_role is None:
        first_role = delta.role
    content += delta.content or ""
    reasoning += extra(delta, "reasoning_content") or ""
    if chunk.choices[0].finish_reason:
        finish = chunk.choices[0].finish_reason
check(first_role == "assistant", "first chunk role")
check(content == "Hello caf\u00e9 \U0001F600", f"stream content {content!r}")
check(reasoning == "plan", f"stream reasoning {reasoning!r}")
check(finish == "stop", "stream finish_reason")
check(usage is not None and usage.completion_tokens > 0, "stream usage")
check(len(ids_seen) == 1, "one id per stream")

# stream without usage option: no usage chunk
saw_usage = False
for chunk in client.chat.completions.create(
    model=MODEL, messages=[{"role": "user", "content": "hi"}], stream=True
):
    saw_usage = saw_usage or chunk.usage is not None
check(not saw_usage, "no usage chunk unless asked")

# stop
resp = client.chat.completions.create(
    model=MODEL, messages=[{"role": "user", "content": "one two three"}], stop="two"
)
check(resp.choices[0].message.content == "Hello one ", f"stop {resp.choices[0].message.content!r}")

# raw completions
resp = client.completions.create(model=MODEL, prompt="raw")
check(resp.choices[0].text == "<think>plan</think>Hello raw", f"completion text {resp.choices[0].text!r}")
text = "".join(c.choices[0].text for c in client.completions.create(model=MODEL, prompt="raw", stream=True) if c.choices)
check(text == "<think>plan</think>Hello raw", "completion stream text")

# errors parse into the SDK's exception classes
def expect(exc, status, code, param, **kwargs):
    try:
        client.chat.completions.create(**kwargs)
    except exc as e:
        check(e.status_code == status, f"{code}: status {e.status_code}")
        check(e.code == code, f"{code}: code {e.code}")
        check(e.param == param, f"{code}: param {e.param}")
        check(bool(e.message), f"{code}: message")
        return
    check(False, f"{code}: no exception raised")


msgs = [{"role": "user", "content": "x"}]
expect(openai.NotFoundError, 404, "model_not_found", "model", model="gpt-4o", messages=msgs)
expect(openai.BadRequestError, 400, "unsupported_parameter", "n", model=MODEL, messages=msgs, n=2)
expect(openai.BadRequestError, 400, "invalid_value", "temperature", model=MODEL, messages=msgs, temperature=5)
expect(
    openai.BadRequestError, 400, "unsupported_content", "messages[0].content[0].type", model=MODEL,
    messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}],
)
expect(
    openai.ConflictError, 409, "context_length_exceeded", "messages", model=MODEL,
    messages=[{"role": "user", "content": "word " * 5000}],
)

# an error is an exception, not a stream, when the request is refused
try:
    client.chat.completions.create(model="nope", messages=msgs, stream=True)
    check(False, "stream with a bad model should raise")
except openai.NotFoundError:
    checks += 1

print(f"OK {checks} checks")
