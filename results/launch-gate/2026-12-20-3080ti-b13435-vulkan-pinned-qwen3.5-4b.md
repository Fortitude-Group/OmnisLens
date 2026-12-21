# OmnisLens benchmark: qwen3.5:4b on NVIDIA GeForce RTX 3080 Ti

- On NVIDIA GeForce RTX 3080 Ti, at depth 0, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:4b) decoded 22.4% faster than llama.cpp b13435 (vulkan) [-ngl 99 -fa 1 -dev Vulkan0] (ttft_ms derived from the prefill speed; load_ms not reported by llama-bench) (216.5 ± 0.7 vs 177.0 ± 1.2 tok/s, n=10 and n=10).
- On NVIDIA GeForce RTX 3080 Ti, at depth 512, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:4b) decoded 18.7% faster than llama.cpp b13435 (vulkan) [-ngl 99 -fa 1 -dev Vulkan0] (ttft_ms derived from the prefill speed; load_ms not reported by llama-bench) (211.5 ± 0.5 vs 178.2 ± 0.7 tok/s, n=10 and n=10).
- On NVIDIA GeForce RTX 3080 Ti, at depth 2048, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:4b) decoded 18.6% faster than llama.cpp b13435 (vulkan) [-ngl 99 -fa 1 -dev Vulkan0] (ttft_ms derived from the prefill speed; load_ms not reported by llama-bench) (208.3 ± 0.5 vs 175.6 ± 0.6 tok/s, n=10 and n=10).
- On NVIDIA GeForce RTX 3080 Ti, at depth 0, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:4b) prefilled 72.7% slower than llama.cpp b13435 (vulkan) [-ngl 99 -fa 1 -dev Vulkan0] (ttft_ms derived from the prefill speed; load_ms not reported by llama-bench) (1823.3 ± 3.1 vs 6685.8 ± 119.8 tok/s, n=10 and n=10).
- On NVIDIA GeForce RTX 3080 Ti, at depth 512, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:4b) prefilled 75.9% slower than llama.cpp b13435 (vulkan) [-ngl 99 -fa 1 -dev Vulkan0] (ttft_ms derived from the prefill speed; load_ms not reported by llama-bench) (1615.7 ± 7.9 vs 6690.4 ± 180.4 tok/s, n=10 and n=10).
- On NVIDIA GeForce RTX 3080 Ti, at depth 2048, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:4b) prefilled 82.7% slower than llama.cpp b13435 (vulkan) [-ngl 99 -fa 1 -dev Vulkan0] (ttft_ms derived from the prefill speed; load_ms not reported by llama-bench) (1136.0 ± 3.3 vs 6560.9 ± 162.5 tok/s, n=10 and n=10).

## Machine, model and protocol

- **Run**: oil-bench-1797764775
- **Command line**: D:\Projects\WebGPU-Inference\target\release\oil.exe bench qwen3.5:0.8b qwen3.5:4b --against llamacpp:vulkan --runs 10 --out results/launch-gate/2026-12-20-3080ti-b13435-vulkan-pinned.json
- **Raw data**: 2026-12-20-3080ti-b13435-vulkan-pinned-qwen3.5-4b.json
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
| omnis-lens 0.1.0 (vulkan), trace off | **5583.5 ± 0.0 (n=10)** | **5583.5 ± 0.0 (n=10)** | **5583.5 ± 0.0 (n=10)** |
| llama.cpp b13435 (vulkan) [-ngl 99 -fa 1 -dev Vulkan0] (ttft_ms derived from the prefill speed; load_ms not reported by llama-bench) | not reported by this engine | not reported by this engine | not reported by this engine |

## ttft_ms

_time to first token (ms): how long you wait after sending a prompt before text starts; lower is better_

| Engine | depth 0 | depth 512 | depth 2048 |
|---|---|---|---|
| omnis-lens 0.1.0 (vulkan), trace off | 280.8 ± 0.5 (n=10) | 316.9 ± 1.6 (n=10) | 450.7 ± 1.3 (n=10) |
| llama.cpp b13435 (vulkan) [-ngl 99 -fa 1 -dev Vulkan0] (ttft_ms derived from the prefill speed; load_ms not reported by llama-bench) | **76.6 ± 1.4 (n=10)** | **76.6 ± 2.2 (n=10)** | **78.1 ± 2.1 (n=10)** |

## prefill_tok_s

_prefill (tok/s): how fast the prompt is read in; higher is better_

| Engine | depth 0 | depth 512 | depth 2048 |
|---|---|---|---|
| omnis-lens 0.1.0 (vulkan), trace off | 1823.3 ± 3.1 (n=10) | 1615.7 ± 7.9 (n=10) | 1136.0 ± 3.3 (n=10) |
| llama.cpp b13435 (vulkan) [-ngl 99 -fa 1 -dev Vulkan0] (ttft_ms derived from the prefill speed; load_ms not reported by llama-bench) | **6685.8 ± 119.8 (n=10)** | **6690.4 ± 180.4 (n=10)** | **6560.9 ± 162.5 (n=10)** |

## decode_tok_s

_decode (tok/s): how fast text appears once it starts; higher is better_

| Engine | depth 0 | depth 512 | depth 2048 |
|---|---|---|---|
| omnis-lens 0.1.0 (vulkan), trace off | **216.5 ± 0.7 (n=10)** | **211.5 ± 0.5 (n=10)** | **208.3 ± 0.5 (n=10)** |
| llama.cpp b13435 (vulkan) [-ngl 99 -fa 1 -dev Vulkan0] (ttft_ms derived from the prefill speed; load_ms not reported by llama-bench) | 177.0 ± 1.2 (n=10) | 178.2 ± 0.7 (n=10) | 175.6 ± 0.6 (n=10) |

## Notes

- Each cell is mean ± sd (n = number of runs kept). A bold cell is the best in its column; the other engines' cells are shown whether or not they win.
