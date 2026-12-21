# OmnisLens benchmark: qwen3.5:4b on NVIDIA GeForce RTX 3080 Ti

- On NVIDIA GeForce RTX 3080 Ti, at depth 0, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:4b) decoded 1930.8% faster than transformers.js 4.3.2 (webgpu (Chrome 159.0.8154.60, nvidia ampere)) model onnx-community/Qwen3.5-4B-ONNX-OPT q4f16 (different quantisation: ONNX q4f16 instead of the shared GGUF; depth is prefilled in the same call and prefill speed is taken from the difference of two timed generations; first token to last token gives decode speed) (88.59 ± 24.00 vs 4.36 ± 0.25 tok/s, n=10 and n=10).
- On NVIDIA GeForce RTX 3080 Ti, at depth 512, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:4b) decoded 1402.3% faster than transformers.js 4.3.2 (webgpu (Chrome 159.0.8154.60, nvidia ampere)) model onnx-community/Qwen3.5-4B-ONNX-OPT q4f16 (different quantisation: ONNX q4f16 instead of the shared GGUF; depth is prefilled in the same call and prefill speed is taken from the difference of two timed generations; first token to last token gives decode speed) (88.51 ± 25.20 vs 5.89 ± 1.98 tok/s, n=10 and n=10).
- On NVIDIA GeForce RTX 3080 Ti, at depth 2048, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:4b) decoded 703.4% faster than transformers.js 4.3.2 (webgpu (Chrome 159.0.8154.60, nvidia ampere)) model onnx-community/Qwen3.5-4B-ONNX-OPT q4f16 (different quantisation: ONNX q4f16 instead of the shared GGUF; depth is prefilled in the same call and prefill speed is taken from the difference of two timed generations; first token to last token gives decode speed) (54.99 ± 22.87 vs 6.85 ± 3.28 tok/s, n=10 and n=10).
- On NVIDIA GeForce RTX 3080 Ti, at depth 0, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:4b) prefilled 57.3% faster than transformers.js 4.3.2 (webgpu (Chrome 159.0.8154.60, nvidia ampere)) model onnx-community/Qwen3.5-4B-ONNX-OPT q4f16 (different quantisation: ONNX q4f16 instead of the shared GGUF; depth is prefilled in the same call and prefill speed is taken from the difference of two timed generations; first token to last token gives decode speed) (954.7 ± 89.3 vs 607.1 ± 62.3 tok/s, n=10 and n=10).
- On NVIDIA GeForce RTX 3080 Ti, at depth 512, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:4b) prefilled 92.0% faster than transformers.js 4.3.2 (webgpu (Chrome 159.0.8154.60, nvidia ampere)) model onnx-community/Qwen3.5-4B-ONNX-OPT q4f16 (different quantisation: ONNX q4f16 instead of the shared GGUF; depth is prefilled in the same call and prefill speed is taken from the difference of two timed generations; first token to last token gives decode speed) (1472.3 ± 97.9 vs 766.8 ± 85.2 tok/s, n=10 and n=10).
- On NVIDIA GeForce RTX 3080 Ti, at depth 2048, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:4b) prefilled 49.4% faster than transformers.js 4.3.2 (webgpu (Chrome 159.0.8154.60, nvidia ampere)) model onnx-community/Qwen3.5-4B-ONNX-OPT q4f16 (different quantisation: ONNX q4f16 instead of the shared GGUF; depth is prefilled in the same call and prefill speed is taken from the difference of two timed generations; first token to last token gives decode speed) (1010.9 ± 63.9 vs 676.5 ± 83.8 tok/s, n=10 and n=10).

## Machine, model and protocol

- **Run**: oil-bench-1797722046
- **Command line**: D:\Projects\WebGPU-Inference\target\release\oil.exe bench qwen3.5:0.8b qwen3.5:4b --against transformersjs --runs 10 --out C:\Temp\claude\s\638460947038\scratchpad\tjs.json
- **Raw data**: tjs-qwen3.5-4b.json
- **GPU**: NVIDIA GeForce RTX 3080 Ti (12288 MB VRAM)
- **Driver / API**: 610.47 / Vulkan 1.4.341, CUDA 13.3 (driver)
- **OS**: Microsoft Windows 10 Pro 10.0.19045
- **CPU / RAM**: 11th Gen Intel(R) Core(TM) i9-11900K @ 3.50GHz / 64 GB
- **Power / clocks**: AC (no battery), Balanced / sm 1665 MHz at detection (max 2100 MHz); lock state not queried
- **Model**: qwen3.5:4b (2648593216 bytes, sha256 a9d0a3e1d8c91732a3812becd31f8d4a8ff57414903f226306069f0437e2ac50, arch qwen35)
- **Protocol**: 3 warm-up and 10 measured runs per cell, prompt 512 tokens, generate 128, depths [0, 512, 2048], greedy, interleaved true, speculative off (all engines), tokenisation excluded (all engines), timeout 1200 s
- **Outlier policy**: none removed: every successful run is kept and counted; mean and sd (n-1) are over all of them; timed-out and failed runs are listed under failures

## load_ms

_load time (ms): how long the model takes to load before the first prompt; lower is better_

| Engine | depth 0 | depth 512 | depth 2048 |
|---|---|---|---|
| omnis-lens 0.1.0 (vulkan), trace off | **11347.0 ± 0.0 (n=10)** | **11347.0 ± 0.0 (n=10)** | **11347.0 ± 0.0 (n=10)** |
| transformers.js 4.3.2 (webgpu (Chrome 159.0.8154.60, nvidia ampere)) model onnx-community/Qwen3.5-4B-ONNX-OPT q4f16 (different quantisation: ONNX q4f16 instead of the shared GGUF; depth is prefilled in the same call and prefill speed is taken from the difference of two timed generations; first token to last token gives decode speed) | not reported by this engine | not reported by this engine | not reported by this engine |

## ttft_ms

_time to first token (ms): how long you wait after sending a prompt before text starts; lower is better_

| Engine | depth 0 | depth 512 | depth 2048 |
|---|---|---|---|
| omnis-lens 0.1.0 (vulkan), trace off | **540.3 ± 48.5 (n=10)** | **349.3 ± 25.3 (n=10)** | **508.3 ± 31.5 (n=10)** |
| transformers.js 4.3.2 (webgpu (Chrome 159.0.8154.60, nvidia ampere)) model onnx-community/Qwen3.5-4B-ONNX-OPT q4f16 (different quantisation: ONNX q4f16 instead of the shared GGUF; depth is prefilled in the same call and prefill speed is taken from the difference of two timed generations; first token to last token gives decode speed) | 851.1 ± 84.4 (n=10) | 1224.3 ± 107.6 (n=10) | 2647.0 ± 91.1 (n=10) |

## prefill_tok_s

_prefill (tok/s): how fast the prompt is read in; higher is better_

| Engine | depth 0 | depth 512 | depth 2048 |
|---|---|---|---|
| omnis-lens 0.1.0 (vulkan), trace off | **954.7 ± 89.3 (n=10)** | **1472.3 ± 97.9 (n=10)** | **1010.9 ± 63.9 (n=10)** |
| transformers.js 4.3.2 (webgpu (Chrome 159.0.8154.60, nvidia ampere)) model onnx-community/Qwen3.5-4B-ONNX-OPT q4f16 (different quantisation: ONNX q4f16 instead of the shared GGUF; depth is prefilled in the same call and prefill speed is taken from the difference of two timed generations; first token to last token gives decode speed) | 607.1 ± 62.3 (n=10) | 766.8 ± 85.2 (n=10) | 676.5 ± 83.8 (n=10) |

## decode_tok_s

_decode (tok/s): how fast text appears once it starts; higher is better_

| Engine | depth 0 | depth 512 | depth 2048 |
|---|---|---|---|
| omnis-lens 0.1.0 (vulkan), trace off | **88.59 ± 24.00 (n=10)** | **88.51 ± 25.20 (n=10)** | **54.99 ± 22.87 (n=10)** |
| transformers.js 4.3.2 (webgpu (Chrome 159.0.8154.60, nvidia ampere)) model onnx-community/Qwen3.5-4B-ONNX-OPT q4f16 (different quantisation: ONNX q4f16 instead of the shared GGUF; depth is prefilled in the same call and prefill speed is taken from the difference of two timed generations; first token to last token gives decode speed) | 4.36 ± 0.25 (n=10) | 5.89 ± 1.98 (n=10) | 6.85 ± 3.28 (n=10) |

## Notes

- Each cell is mean ± sd (n = number of runs kept). A bold cell is the best in its column; the other engines' cells are shown whether or not they win.
