# OmnisLens benchmark: qwen3.5:0.8b on NVIDIA GeForce RTX 3080 Ti

- On NVIDIA GeForce RTX 3080 Ti, at depth 0, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:0.8b) decoded 1819.2% faster than transformers.js 4.3.2 (webgpu (Chrome 159.0.8154.60, nvidia ampere)) model onnx-community/Qwen3.5-0.8B-ONNX-OPT q4f16 (different quantisation: ONNX q4f16 instead of the shared GGUF; depth is prefilled in the same call and prefill speed is taken from the difference of two timed generations; first token to last token gives decode speed) (419.0 ± 6.6 vs 21.83 ± 0.76 tok/s, n=10 and n=10).
- On NVIDIA GeForce RTX 3080 Ti, at depth 512, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:0.8b) decoded 2792.6% faster than transformers.js 4.3.2 (webgpu (Chrome 159.0.8154.60, nvidia ampere)) model onnx-community/Qwen3.5-0.8B-ONNX-OPT q4f16 (different quantisation: ONNX q4f16 instead of the shared GGUF; depth is prefilled in the same call and prefill speed is taken from the difference of two timed generations; first token to last token gives decode speed) (431.5 ± 3.1 vs 14.92 ± 4.32 tok/s, n=10 and n=10).
- On NVIDIA GeForce RTX 3080 Ti, at depth 2048, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:0.8b) decoded 2032.2% faster than transformers.js 4.3.2 (webgpu (Chrome 159.0.8154.60, nvidia ampere)) model onnx-community/Qwen3.5-0.8B-ONNX-OPT q4f16 (different quantisation: ONNX q4f16 instead of the shared GGUF; depth is prefilled in the same call and prefill speed is taken from the difference of two timed generations; first token to last token gives decode speed) (432.8 ± 0.5 vs 20.30 ± 1.05 tok/s, n=10 and n=10).
- On NVIDIA GeForce RTX 3080 Ti, at depth 0, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:0.8b) prefilled no clearly different speed from transformers.js 4.3.2 (webgpu (Chrome 159.0.8154.60, nvidia ampere)) model onnx-community/Qwen3.5-0.8B-ONNX-OPT q4f16 (different quantisation: ONNX q4f16 instead of the shared GGUF; depth is prefilled in the same call and prefill speed is taken from the difference of two timed generations; first token to last token gives decode speed): the bands overlap (1737.9 ± 112.5 vs 1495.8 ± 675.2 tok/s, n=10 and n=10).
- On NVIDIA GeForce RTX 3080 Ti, at depth 512, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:0.8b) prefilled 156.0% faster than transformers.js 4.3.2 (webgpu (Chrome 159.0.8154.60, nvidia ampere)) model onnx-community/Qwen3.5-0.8B-ONNX-OPT q4f16 (different quantisation: ONNX q4f16 instead of the shared GGUF; depth is prefilled in the same call and prefill speed is taken from the difference of two timed generations; first token to last token gives decode speed) (4661.4 ± 13.4 vs 1820.7 ± 1068.6 tok/s, n=10 and n=10).
- On NVIDIA GeForce RTX 3080 Ti, at depth 2048, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:0.8b) prefilled 116.3% faster than transformers.js 4.3.2 (webgpu (Chrome 159.0.8154.60, nvidia ampere)) model onnx-community/Qwen3.5-0.8B-ONNX-OPT q4f16 (different quantisation: ONNX q4f16 instead of the shared GGUF; depth is prefilled in the same call and prefill speed is taken from the difference of two timed generations; first token to last token gives decode speed) (3341.0 ± 12.0 vs 1544.5 ± 423.4 tok/s, n=10 and n=10).

## Machine, model and protocol

- **Run**: oil-bench-1797721300
- **Command line**: D:\Projects\WebGPU-Inference\target\release\oil.exe bench qwen3.5:0.8b qwen3.5:4b --against transformersjs --runs 10 --out C:\Temp\claude\s\638460947038\scratchpad\tjs.json
- **Raw data**: tjs-qwen3.5-0.8b.json
- **GPU**: NVIDIA GeForce RTX 3080 Ti (12288 MB VRAM)
- **Driver / API**: 610.47 / Vulkan 1.4.341, CUDA 13.3 (driver)
- **OS**: Microsoft Windows 10 Pro 10.0.19045
- **CPU / RAM**: 11th Gen Intel(R) Core(TM) i9-11900K @ 3.50GHz / 64 GB
- **Power / clocks**: AC (no battery), Balanced / sm 1665 MHz at detection (max 2100 MHz); lock state not queried
- **Model**: qwen3.5:0.8b (811843520 bytes, sha256 889ea3b9143cdc32146c7d530ce5f3d452ec18069086f6f4167ce9ae72a9691f, arch qwen35)
- **Protocol**: 3 warm-up and 10 measured runs per cell, prompt 512 tokens, generate 128, depths [0, 512, 2048], greedy, interleaved true, speculative off (all engines), tokenisation excluded (all engines), timeout 1200 s
- **Outlier policy**: none removed: every successful run is kept and counted; mean and sd (n-1) are over all of them; timed-out and failed runs are listed under failures

## load_ms

_load time (ms): how long the model takes to load before the first prompt; lower is better_

| Engine | depth 0 | depth 512 | depth 2048 |
|---|---|---|---|
| omnis-lens 0.1.0 (vulkan), trace off | **1939.9 ± 0.0 (n=10)** | **1939.9 ± 0.0 (n=10)** | **1939.9 ± 0.0 (n=10)** |
| transformers.js 4.3.2 (webgpu (Chrome 159.0.8154.60, nvidia ampere)) model onnx-community/Qwen3.5-0.8B-ONNX-OPT q4f16 (different quantisation: ONNX q4f16 instead of the shared GGUF; depth is prefilled in the same call and prefill speed is taken from the difference of two timed generations; first token to last token gives decode speed) | not reported by this engine | not reported by this engine | not reported by this engine |

## ttft_ms

_time to first token (ms): how long you wait after sending a prompt before text starts; lower is better_

| Engine | depth 0 | depth 512 | depth 2048 |
|---|---|---|---|
| omnis-lens 0.1.0 (vulkan), trace off | **295.6 ± 16.9 (n=10)** | **109.8 ± 0.3 (n=10)** | **153.2 ± 0.5 (n=10)** |
| transformers.js 4.3.2 (webgpu (Chrome 159.0.8154.60, nvidia ampere)) model onnx-community/Qwen3.5-0.8B-ONNX-OPT q4f16 (different quantisation: ONNX q4f16 instead of the shared GGUF; depth is prefilled in the same call and prefill speed is taken from the difference of two timed generations; first token to last token gives decode speed) | 376.4 ± 86.6 (n=10) | 500.0 ± 110.2 (n=10) | 830.4 ± 55.6 (n=10) |

## prefill_tok_s

_prefill (tok/s): how fast the prompt is read in; higher is better_

| Engine | depth 0 | depth 512 | depth 2048 |
|---|---|---|---|
| omnis-lens 0.1.0 (vulkan), trace off | **1737.9 ± 112.5 (n=10)** | **4661.4 ± 13.4 (n=10)** | **3341.0 ± 12.0 (n=10)** |
| transformers.js 4.3.2 (webgpu (Chrome 159.0.8154.60, nvidia ampere)) model onnx-community/Qwen3.5-0.8B-ONNX-OPT q4f16 (different quantisation: ONNX q4f16 instead of the shared GGUF; depth is prefilled in the same call and prefill speed is taken from the difference of two timed generations; first token to last token gives decode speed) | 1495.8 ± 675.2 (n=10) | 1820.7 ± 1068.6 (n=10) | 1544.5 ± 423.4 (n=10) |

## decode_tok_s

_decode (tok/s): how fast text appears once it starts; higher is better_

| Engine | depth 0 | depth 512 | depth 2048 |
|---|---|---|---|
| omnis-lens 0.1.0 (vulkan), trace off | **419.0 ± 6.6 (n=10)** | **431.5 ± 3.1 (n=10)** | **432.8 ± 0.5 (n=10)** |
| transformers.js 4.3.2 (webgpu (Chrome 159.0.8154.60, nvidia ampere)) model onnx-community/Qwen3.5-0.8B-ONNX-OPT q4f16 (different quantisation: ONNX q4f16 instead of the shared GGUF; depth is prefilled in the same call and prefill speed is taken from the difference of two timed generations; first token to last token gives decode speed) | 21.83 ± 0.76 (n=10) | 14.92 ± 4.32 (n=10) | 20.30 ± 1.05 (n=10) |

## Notes

- Each cell is mean ± sd (n = number of runs kept). A bold cell is the best in its column; the other engines' cells are shown whether or not they win.
