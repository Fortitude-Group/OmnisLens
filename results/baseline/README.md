# Baseline results

Where OmnisLens stood against llama.cpp and transformers.js before the decode work for the launch
gate started. Every number here came out of `oil bench` on an idle machine, and you can rerun all
of it yourself (the commands are below). We publish the losses too, because that's the point.

## RTX 3080 Ti, 19 December 2026

Machine: RTX 3080 Ti 12 GB (NVIDIA driver 610.47, Vulkan 1.4.341), i9-11900K, 64 GB, Windows 10.
OmnisLens 0.1.0 runs on Vulkan. llama.cpp is build b13435 with `-ngl 99 -fa 1`. Every engine reads
the same GGUF file, checked by sha256, except transformers.js (see the notes). Each cell is the mean
of 10 timed runs after 3 warm-ups. The full tables, with the spread and every sample, are in the
`.md`, `.html` and `.json` files next to this one.

### Decode (tokens a second, higher is better)

| Model | Engine | depth 0 | depth 512 | depth 2048 |
|---|---|---:|---:|---:|
| Qwen3.5 0.8B Q8_0 | OmnisLens | 422.2 | 430.9 | 433.2 |
| | OmnisLens, trace on | 392.4 | 396.0 | 395.8 |
| | llama.cpp CUDA | **472.9** | **483.5** | **473.3** |
| | llama.cpp Vulkan | 415.3 | 425.1 | 415.6 |
| | transformers.js (WebGPU, q4f16) | 21.8 | 14.9 | 20.3 |
| Qwen3.5 4B Q4_K_M | OmnisLens | 142.0 | 139.7 | 136.4 |
| | OmnisLens, trace on | 136.5 | 134.9 | 131.1 |
| | llama.cpp CUDA | **194.7** | **195.9** | **192.7** |
| | llama.cpp Vulkan | 176.8 | 177.8 | 174.9 |
| | transformers.js (WebGPU, q4f16) | 4.4 | 5.9 | 6.8 |

### Prefill (tokens a second for a 512-token prompt, higher is better)

| Model | Engine | depth 0 | depth 512 | depth 2048 |
|---|---|---:|---:|---:|
| Qwen3.5 0.8B Q8_0 | OmnisLens | 1720.7 | 4667.0 | 3353.0 |
| | llama.cpp CUDA | **24975.1** | **25115.0** | **23731.0** |
| | llama.cpp Vulkan | 15256.5 | 17697.9 | 19301.1 |
| Qwen3.5 4B Q4_K_M | OmnisLens | 1016.1 | 1634.0 | 1145.0 |
| | llama.cpp CUDA | **7834.5** | **7882.7** | **7610.9** |
| | llama.cpp Vulkan | 6607.9 | 6635.3 | 6567.0 |

So, plainly: llama.cpp on CUDA is faster than OmnisLens at everything on this card. Decode is about
12% faster on the 0.8B and 37% faster on the 4B (OmnisLens is 11% and 27% behind), and prefill is
in another league. OmnisLens edges llama.cpp's own Vulkan build on 0.8B decode, by 2 to 4%, and
that's the only column it wins. The glass-box trace costs 3 to 9% of decode speed.

### Files

- `2026-12-19-3080ti-qwen3.5-0.8b.*`, `2026-12-19-3080ti-qwen3.5-4b.*`: OmnisLens (trace off and
  on) and both llama.cpp builds.
- `2026-12-19-3080ti-transformersjs-qwen3.5-*`: transformers.js, run separately the same night
  (with OmnisLens again as a cross-check: it read 420 and 142 tok/s, the same as the main run).

### Notes

- **transformers.js** runs onnx-community's `Qwen3.5-0.8B-ONNX-OPT` and `Qwen3.5-4B-ONNX-OPT` at
  q4f16 in Chrome, because it can't read GGUF. Different weights, so treat it as a rough comparison.
  Its prefill speed is worked out from two timed generations of different lengths. It was this slow
  in an earlier side-by-side race in the browser too (about 4 tok/s on the 4B).
- **llama.cpp's TTFT** is worked out from its prefill speed, because llama-bench has no
  first-token timer. Its load time isn't reported.
- **The models** are Ollama's `qwen3.5:0.8b` (blob `889ea3b9…`, Q8_0) and `qwen3.5:4b` (blob
  `a9d0a3e1…`, Q4_K_M).

### Earlier numbers you might have seen

Any OmnisLens-against-llama.cpp figure from before 19 December 2026 is wrong, so please don't quote
it. Two things broke them.

1. Until commit `8d6acbe` the harness loaded every engine at once and took turns run by run, so
   both OmnisLens sessions stayed on the GPU while llama.cpp ran. That pushed llama.cpp's Vulkan 4B
   into system memory (2 tok/s, against 177 on its own) and cut its CUDA 0.8B decode from about 480
   to 354. Since then each engine is loaded, measured and unloaded before the next one starts, and
   llama-bench does its repetitions in one process.
2. The machine had 21 hung `cygpath` processes spinning on the CPU for days, so the "provisional"
   runs before this one were all taken with most of the CPU busy.

## How to reproduce

```text
oil bench qwen3.5:0.8b qwen3.5:4b --against llamacpp:cuda,llamacpp:vulkan,transformersjs --trace both --runs 10 --out results/baseline/<date>-<gpu>.json
```

`oil bench` downloads llama.cpp b13435 for your OS and backend (checking the sha256s), finds the
models in your Ollama or LM Studio folders, and writes the JSON, Markdown and HTML reports. The
transformers.js runner needs `npm ci` in `bench/transformersjs` first. Close everything else that
uses the GPU or the CPU before you start.

## Intel UHD 750 and Apple M2, 20 and 21 December 2026

These came after the 3080 Ti, so the decode work had started when they ran. They're still the
reference for these two GPUs, because none of the later rounds moved either number much. Both
use Qwen3.5 0.8B Q8_0 only: the 4B doesn't fit the UHD's 2 GB, and the 8 GB Mac runs one model at
a time. llama.cpp is the pinned build b13435 with `-ngl 99 -fa 1`, and OmnisLens has the trace off.

- UHD 750, 21 December: `2026-12-21-uhd750.{json,md,html}` in this folder (3 warm-ups, 5 timed
  runs, because the iGPU is slow enough that 10 runs take over an hour). An earlier UHD run on 20
  December recorded the card as the 3080 Ti, a machine-probe bug fixed in `ca27ac0`, so it was
  redone here with the fixed probe.
- M2, 20 December: `results/launch-gate/2026-12-20-m2-b13435.{json,md,html}` (3 warm-ups, 10 timed
  runs). The launch-gate folder also has the same run against the newest llama.cpp.

### Decode (tokens a second, higher is better)

| GPU | Engine | depth 0 | depth 512 | depth 2048 |
|---|---|---:|---:|---:|
| UHD 750 | OmnisLens (Vulkan) | 15.02 | 14.79 | 14.70 |
| | llama.cpp (Vulkan) | 19.52 | 19.20 | 18.80 |
| | llama.cpp (SYCL) | **24.94** | **23.89** | **22.92** |
| M2 | OmnisLens (Metal) | 79.82 | 78.94 | 76.97 |
| | llama.cpp (Metal) | **82.39** | **83.04** | **81.42** |

### Prefill (tokens a second, higher is better)

| GPU | Engine | depth 0 | depth 512 | depth 2048 |
|---|---|---:|---:|---:|
| UHD 750 | OmnisLens (Vulkan) | 63.41 | 53.76 | 36.87 |
| | llama.cpp (Vulkan) | 279.2 | 264.1 | 196.3 |
| | llama.cpp (SYCL) | **398.8** | **393.6** | **375.1** |
| M2 | OmnisLens (Metal) | 850.2 | 819.7 | 723.9 |
| | llama.cpp (Metal) | **1925.5** | **1894.3** | **1773.0** |

llama.cpp wins every cell on both. On the M2 the decode gap is 3 to 5.5%. On the UHD 750 we're 36
to 40% behind SYCL and 20 to 23% behind llama.cpp's own Vulkan. Prefill is 2.3 times slower on the
M2 and 6 to 10 times slower on the UHD. We publish that alongside the 3080 Ti win because it's
what we measured.

### Baseline (c), the first correct native build

On the 3080 Ti it's `omnislens-first-3080ti.json`: 97.5 / 99.3 / 90.5 tok/s decode on the 4B,
which the current build more than doubles. The UHD 750 has no such file. That build lost the
device on its first 128-token prefill submit (Windows resets a GPU that runs one submit for over
two seconds), so every run failed. The first numbers the UHD ever gave are the ones above.

To rerun them:

```sh
oil --gpu UHD bench qwen3.5:0.8b --against llamacpp:vulkan,llamacpp:sycl --runs 5 --out uhd750.json
oil bench qwen3.5:0.8b --against llamacpp:metal --runs 10 --out m2.json
```
