"""Renders chat-template fixtures (T022) with Jinja2, set up as Hugging Face transformers does.

Writes, under crates/omnis-lens-core/tests/fixtures/chat/:
  <template>.jinja          the template source
  cases.json                the inputs (messages, add_generation_prompt, enable_thinking, tools)
  <template>__<case>.txt    the expected rendering, byte for byte

Templates:
  qwen35-0.8b  tokenizer.chat_template of the Qwen3.5 0.8B GGUF (read from the tokenizer fixture
               qwen35-vocab.json, which make-tokenizer-fixtures.ps1 extracts)
  qwen25-0.5b  the same for Qwen2.5 0.5B Instruct (qwen25-vocab.json)
  qwen35-4b    the Hugging Face Qwen/Qwen3.5-4B chat_template.jinja, passed with --qwen35-4b

Needs jinja2 (any 3.x). Run with a venv's python:
  python -I scripts/fixtures/make-chat-fixtures.py --qwen35-4b path/to/chat_template.jinja
"""

import argparse
import json
import os
import sys

import jinja2
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIXTURES = os.path.join(ROOT, "crates", "omnis-lens-core", "tests", "fixtures")
OUT = os.path.join(FIXTURES, "chat")

WEATHER_TOOL = {
    "function": {
        "description": "Current weather for a city.",
        "name": "get_weather",
        "parameters": {
            "properties": {"city": {"description": "City name", "type": "string"}},
            "required": ["city"],
            "type": "object",
        },
    },
    "type": "function",
}

SYSTEM = {"role": "system", "content": "You are a helpful assistant."}
USER = {"role": "user", "content": "What is the capital of France?"}

# Keys inside every dict are in sorted order: minijinja's maps are sorted, Python's keep
# insertion order, and tojson/items would otherwise differ for reasons unrelated to the template.
CASES = {
    "system_user": {"messages": [SYSTEM, USER], "add_generation_prompt": True},
    "system_user_thinking_on": {
        "messages": [SYSTEM, USER],
        "add_generation_prompt": True,
        "enable_thinking": True,
    },
    "system_user_thinking_off": {
        "messages": [SYSTEM, USER],
        "add_generation_prompt": True,
        "enable_thinking": False,
    },
    "user_only_no_generation_prompt": {"messages": [USER], "add_generation_prompt": False},
    "multi_turn": {
        "messages": [
            SYSTEM,
            USER,
            {"role": "assistant", "content": "<think>\nEasy one.\n</think>\n\nParis."},
            {"role": "user", "content": "And of Germany?  "},
        ],
        "add_generation_prompt": True,
        "enable_thinking": False,
    },
    "multi_turn_thinking_on": {
        "messages": [
            USER,
            {"role": "assistant", "content": "Paris."},
            {"role": "user", "content": "And of Germany?"},
        ],
        "add_generation_prompt": True,
        "enable_thinking": True,
    },
    "assistant_reasoning_last": {
        "messages": [
            SYSTEM,
            USER,
            {"role": "assistant", "content": "\n\nParis.", "reasoning_content": "\nThe capital is Paris.\n"},
        ],
        "add_generation_prompt": False,
    },
    "unicode_content": {
        "messages": [{"role": "user", "content": "  Héllo 😀 中文 \"quotes\" <tags> & \\ backslash\n"}],
        "add_generation_prompt": True,
        "enable_thinking": False,
    },
    "tools": {
        "messages": [
            SYSTEM,
            {"role": "user", "content": "Weather in London?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"arguments": {"city": "London", "days": 2, "units": ["C"]}, "name": "get_weather"}}
                ],
            },
            {"role": "tool", "content": "{\"temp\": 12}"},
        ],
        "add_generation_prompt": True,
        "enable_thinking": False,
        "tools": [WEATHER_TOOL],
    },
}


def raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    # transformers.utils.chat_template_utils
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def environment():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env


def render(env, source, case):
    ctx = dict(case)
    ctx.setdefault("bos_token", "")
    ctx.setdefault("eos_token", "<|im_end|>")
    return env.from_string(source).render(**ctx)


def vocab_template(name):
    with open(os.path.join(FIXTURES, "tokenizer", name), encoding="utf-8") as f:
        return json.load(f)["chat_template"]


def write(path, text):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen35-4b", required=True, help="Qwen3.5-4B chat_template.jinja")
    args = ap.parse_args()
    with open(args.qwen35_4b, encoding="utf-8", newline="") as f:
        templates = {
            "qwen35-0.8b": vocab_template("qwen35-vocab.json"),
            "qwen35-4b": f.read(),
            "qwen25-0.5b": vocab_template("qwen25-vocab.json"),
        }
    os.makedirs(OUT, exist_ok=True)
    env = environment()
    write(os.path.join(OUT, "cases.json"), json.dumps(CASES, ensure_ascii=False, indent=1) + "\n")
    for tname, source in templates.items():
        write(os.path.join(OUT, f"{tname}.jinja"), source)
        for cname, case in CASES.items():
            write(os.path.join(OUT, f"{tname}__{cname}.txt"), render(env, source, case))
    print(f"jinja2 {jinja2.__version__}: {len(templates)} templates x {len(CASES)} cases -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
