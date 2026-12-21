# Contract: `oil` command line

**Version**: 1.0.0. The command is `oil` ("Omnis Inference Lens"), from the crate `omnis-lens`.

Global flags:
- `--gpu <index|name>`: which adapter to use
- `--backend <vulkan|metal|dx12>`
- `--log <level>`
- `--json`: machine-readable output where a command supports it

## Model argument

`<model>` is resolved in this order:
1. a path to a `.gguf` file
2. an Ollama name (`qwen3.5:4b`)
3. an LM Studio path fragment (`unsloth/Qwen3.5-4B-GGUF`)
4. a known alias (`qwen3.5-4b`), which offers to download if missing

If more than one match exists, the command lists them and exits with code 2.

## Commands

| Command | Purpose | Key flags |
|---|---|---|
| `oil run [model]` | Terminal chat (Story 1) | `--system`, `--think/--no-think`, `--temp`, `--top-p`, `--top-k`, `--seed`, `--max-tokens` |
| `oil serve [model]` | OpenAI-style server, internals stream and visualiser (Stories 2, 3) | `--host 127.0.0.1`, `--port 8080`, `--allow-remote` (required for any non-loopback host), `--no-visualiser`, `--cors <origin>`, `--allowed-host <name>` (another host name the server answers to; loopback names, the `--host` address and, with `--allow-remote`, IP addresses always work) |
| `oil models` | List discovered models with architecture, quant, size and support status | `--json` |
| `oil bench [model…]` | Reproducible benchmark (Story 4) | `--against llamacpp[:cuda\|vulkan\|sycl\|metal],transformersjs`, `--llamacpp-build b13435`, `--runs 10`, `--warmup 3`, `--depths 0,512,2048`, `--trace on\|off\|both\|idle\|all`, `--out results.json` |
| `oil steer compute <model> <pairs.jsonl>` | Build a steering vector (D8) | `--layer`, `--name`, `--out` |
| `oil steer list <model>` | List the ready-made controls that match the model | |
| `oil info` | Device and capability report (GPU, backend, features, limits, driver) | `--json` |

## Behaviour guarantees

- At startup, `serve` prints the API URL, the visualiser URL, the model, the GPU, and how to allow
  remote access.
- Every chat reply in `run` ends with a dim line: `TTFT 312 ms · 187.4 tok/s · 412 tokens`. Each
  figure is labelled (Constitution XII).
- Downloads always state their size and ask first. `--yes` answers yes for scripted use, and never
  applies to anything else.
- Every long operation has a timeout (Constitution XIII):
  - model load: 120 s plus 30 s per GB
  - benchmark run: per run, 10× its warm-up time, at least 60 s
  - competitor download: 15 min

  A timeout reports what ran, how long it was given and how far it got.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | ok |
| 1 | runtime error |
| 2 | usage, or an ambiguous model |
| 3 | unsupported model, architecture or quant (the message names it) |
| 4 | no usable GPU, or the driver is too old (the message gives the update route) |
| 5 | not enough GPU memory (needed vs free, plus a smaller model to try) |
| 6 | port in use |
| 7 | timeout |

## Version notes

- **1.0.0** (current). The first published version of the `oil` command line: the commands, the
  global flags, the model argument rules, the behaviour guarantees and the exit codes above. Adding
  a command or a flag is a MINOR change. Changing the meaning of an exit code, or removing or
  renaming a command or flag, is a MAJOR change.
