# OmnisLens

**Run GGUF models on any GPU and watch them think.**

By [Fortitude Omnis Group](https://fortitude-omnis.group/?utm_source=github&utm_medium=repo&utm_campaign=omnislens-launch&utm_content=readme-header). MIT licensed.

![The glass box: the same prompt steered cheerful, then gloomy, every token's attention drawn live](docs/launch/video/omnislens-glass-box.gif)

Watch the [73-second demo](docs/launch/video/omnislens-glass-box.mp4) (or the [vertical cut](docs/launch/video/omnislens-glass-box-short.mp4)): attention, memory, the logit lens and a steering slider on Qwen3.5 4B, recorded live from `oil serve`.

OmnisLens is a local inference engine and OpenAI-compatible server with a window in the side. While
it generates, it streams what's going on inside the model (which earlier tokens each new token
attends to, what each layer is "thinking" via the logit lens, and steering controls you can drag)
to a 3D visualiser at `localhost`. We don't know of another engine that does that.

And it's fast. On an RTX 3080 Ti it decodes Qwen3.5 4B **13.7% to 17.3% faster than llama.cpp on
CUDA**, using plain Vulkan. Measured, not claimed (the numbers and the files behind them are
below).

## Install

macOS and Linux:

```sh
curl --proto '=https' --tlsv1.2 -LsSf https://github.com/Fortitude-Group/OmnisLens/releases/latest/download/omnis-lens-installer.sh | sh
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://github.com/Fortitude-Group/OmnisLens/releases/latest/download/omnis-lens-installer.ps1 | iex"
```

Homebrew: `brew install Fortitude-Group/tap/omnis-lens`. There's also an MSI on the
[releases page](https://github.com/Fortitude-Group/OmnisLens/releases).

That gives you one command, `oil`.

## Try it

```sh
oil models                 # the GGUF models you already have in LM Studio and Ollama
oil run qwen3.5:4b         # chat in the terminal
oil serve qwen3.5:4b       # API on http://127.0.0.1:8080/v1, visualiser on http://127.0.0.1:8080/
```

`oil run` and `oil serve` take an Ollama name (`qwen3.5:4b`), an LM Studio path, or any `.gguf`
file. If you've downloaded a model for LM Studio or Ollama, OmnisLens uses that copy. No second
download.

The server speaks the OpenAI chat completions API, streaming included, so anything that talks to
OpenAI talks to it:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5:4b","messages":[{"role":"user","content":"Why is the sea salty?"}],"stream":true}'
```

Open `http://127.0.0.1:8080/` while it answers and you get the glass box.

## Speed

Decode, tokens a second, RTX 3080 Ti, same GGUF file and settings for both engines. Each cell is
the mean of 10 runs. llama.cpp is build b13533 (the newest on the day we measured) on CUDA, run
as `llama-bench -ngl 99 -fa 1`. "Depth" is how many tokens are already in the context.

| Model | Engine | depth 0 | depth 512 | depth 2048 |
|---|---|---:|---:|---:|
| Qwen3.5 4B Q4_K_M | **OmnisLens (Vulkan)** | **224.3** | **219.6** | **216.1** |
| | OmnisLens, visualiser streaming | 205.1 | 200.6 | 196.3 |
| | llama.cpp b13533 CUDA | 191.3 | 192.8 | 190.1 |
| Qwen3.5 0.8B Q8_0 | **OmnisLens (Vulkan)** | **604.0** | **596.1** | **586.1** |
| | OmnisLens, visualiser streaming | 521.1 | 514.1 | 497.4 |
| | llama.cpp b13533 CUDA | 488.8 | 499.5 | 489.8 |

That's +17.3%, +13.9% and +13.7% on the 4B, and +23.6%, +19.3% and +19.7% on the 0.8B. Even with
the visualiser connected and every token's internals streaming out, OmnisLens is still ahead.

Where it loses (we publish those too):

- **Prompt processing.** llama.cpp's CUDA prefill is 4 to 8 times faster. No prefill claim here.
- **Apple M2.** About 3 to 5% behind llama.cpp's Metal build on the 0.8B.
- **Intel UHD 750 (integrated).** Behind llama.cpp's Vulkan and SYCL builds.

Every figure, with its spread, every sample, the machine record and the exact command, is on the
[benchmark page](docs/launch/benchmark/index.html). The raw files are in
[`results/launch-gate/`](results/launch-gate/) and the write-up is in
[`launch-gate.md`](specs/002-glass-box-engine/measurements/launch-gate.md). Two days before these
runs OmnisLens was 27% *behind* llama.cpp on the 4B ([baseline](results/baseline/README.md)), so
the round-by-round notes in `specs/002-glass-box-engine/measurements/` include everything that
didn't work as well.

Run it yourself (the harness downloads llama.cpp's release and checks its sha256):

```sh
oil bench qwen3.5:0.8b qwen3.5:4b --against llamacpp:cuda --runs 10
```

## What the glass box shows

- **Attention.** For each new token, which earlier tokens each head looked at, drawn as beams.
- **Logit lens.** What the model would say if it stopped at each layer, so you can watch an answer
  form on the way up.
- **Memory.** The Gated DeltaNet layers in Qwen3.5 keep a running state instead of a cache. You can
  see it.
- **Steering.** Sliders that add a direction to the residual stream while it generates.
  `oil steer list` shows the ready-made ones, and `oil steer compute` builds your own from pairs of
  contrasting prompts.

With the visualiser connected and receiving every token it costs about 9% of decode speed on the
4B and 14% on the 0.8B (the speed table above has both).

## Runs on

- **GPUs:** anything with Vulkan, Metal or DX12. We've measured it on NVIDIA, Intel and Apple. AMD
  should work through Vulkan, but we haven't benchmarked one yet. `oil info` shows what it found.
- **Models:** Qwen3.5 (0.8B and 4B, hybrid Gated DeltaNet and attention) and Qwen2.5, from GGUF
  (Q4_K, Q5_K, Q6_K, Q8_0, F16, BF16, F32).
- **Browsers:** the same Rust core builds to WebAssembly and runs on WebGPU, with output identical to
  the native build.
- **LM Studio:** a generator plugin in [`integrations/lmstudio-plugin`](integrations/lmstudio-plugin)
  routes LM Studio chats through `oil serve`.

## Build from source

```sh
git clone https://github.com/Fortitude-Group/OmnisLens
cd OmnisLens
pnpm install && pnpm build:visualiser
cargo build --release -p omnis-lens
```

## More from Fortitude Omnis Group

- [AttentionSpan](https://attentionspan.fortitude-omnis.group/?utm_source=github&utm_medium=repo&utm_campaign=omnislens-launch&utm_content=readme-footer): the attention visualiser OmnisLens grew out of.
- [AskThe.Earth](https://askthe.earth/?utm_source=github&utm_medium=repo&utm_campaign=omnislens-launch&utm_content=readme-footer): a live globe of what's happening on the planet right now.
- [Forever Yours](https://forever-yours.fortitude-omnis.group/?utm_source=github&utm_medium=repo&utm_campaign=omnislens-launch&utm_content=readme-footer)

OmnisLens is made by [Fortitude Omnis Group](https://fortitude-omnis.group/?utm_source=github&utm_medium=repo&utm_campaign=omnislens-launch&utm_content=readme-footer).
Licensed under [MIT](LICENSE).
