# OmnisLens benchmark: qwen3.5:0.8b on NVIDIA GeForce RTX 3080 Ti

- On NVIDIA GeForce RTX 3080 Ti, at depth 0, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:0.8b) decoded 45.5% faster than llama.cpp b13435 (vulkan) [-ngl 99 -fa 1 -dev Vulkan0] (ttft_ms derived from the prefill speed; load_ms not reported by llama-bench) (599.7 ± 2.1 vs 412.2 ± 4.8 tok/s, n=10 and n=10).
- On NVIDIA GeForce RTX 3080 Ti, at depth 512, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:0.8b) decoded 40.5% faster than llama.cpp b13435 (vulkan) [-ngl 99 -fa 1 -dev Vulkan0] (ttft_ms derived from the prefill speed; load_ms not reported by llama-bench) (597.7 ± 0.3 vs 425.3 ± 10.0 tok/s, n=10 and n=10).
- On NVIDIA GeForce RTX 3080 Ti, at depth 2048, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:0.8b) decoded 56.1% faster than llama.cpp b13435 (vulkan) [-ngl 99 -fa 1 -dev Vulkan0] (ttft_ms derived from the prefill speed; load_ms not reported by llama-bench) (587.2 ± 1.5 vs 376.2 ± 16.5 tok/s, n=10 and n=10).
- On NVIDIA GeForce RTX 3080 Ti, at depth 0, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:0.8b) prefilled 57.8% slower than llama.cpp b13435 (vulkan) [-ngl 99 -fa 1 -dev Vulkan0] (ttft_ms derived from the prefill speed; load_ms not reported by llama-bench) (6309.9 ± 29.3 vs 14952.8 ± 4583.2 tok/s, n=10 and n=10).
- On NVIDIA GeForce RTX 3080 Ti, at depth 512, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:0.8b) prefilled 64.2% slower than llama.cpp b13435 (vulkan) [-ngl 99 -fa 1 -dev Vulkan0] (ttft_ms derived from the prefill speed; load_ms not reported by llama-bench) (5297.7 ± 9.9 vs 14807.6 ± 4012.1 tok/s, n=10 and n=10).
- On NVIDIA GeForce RTX 3080 Ti, at depth 2048, omnis-lens 0.1.0 (vulkan), trace off (qwen3.5:0.8b) prefilled 82.2% slower than llama.cpp b13435 (vulkan) [-ngl 99 -fa 1 -dev Vulkan0] (ttft_ms derived from the prefill speed; load_ms not reported by llama-bench) (3310.0 ± 12.2 vs 18556.5 ± 1540.4 tok/s, n=10 and n=10).

## Machine, model and protocol

- **Run**: oil-bench-1797764641
- **Command line**: D:\Projects\WebGPU-Inference\target\release\oil.exe bench qwen3.5:0.8b qwen3.5:4b --against llamacpp:vulkan --runs 10 --out results/launch-gate/2026-12-20-3080ti-b13435-vulkan-pinned.json
- **Raw data**: 2026-12-20-3080ti-b13435-vulkan-pinned-qwen3.5-0.8b.json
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
| omnis-lens 0.1.0 (vulkan), trace off | **1989.9 ± 0.0 (n=10)** | **1989.9 ± 0.0 (n=10)** | **1989.9 ± 0.0 (n=10)** |
| llama.cpp b13435 (vulkan) [-ngl 99 -fa 1 -dev Vulkan0] (ttft_ms derived from the prefill speed; load_ms not reported by llama-bench) | not reported by this engine | not reported by this engine | not reported by this engine |

## ttft_ms

_time to first token (ms): how long you wait after sending a prompt before text starts; lower is better_

| Engine | depth 0 | depth 512 | depth 2048 |
|---|---|---|---|
| omnis-lens 0.1.0 (vulkan), trace off | 81.1 ± 0.4 (n=10) | 96.6 ± 0.2 (n=10) | 154.7 ± 0.6 (n=10) |
| llama.cpp b13435 (vulkan) [-ngl 99 -fa 1 -dev Vulkan0] (ttft_ms derived from the prefill speed; load_ms not reported by llama-bench) | **37.7 ± 12.6 (n=10)** | **37.1 ± 10.8 (n=10)** | **27.8 ± 2.8 (n=10)** |

## prefill_tok_s

_prefill (tok/s): how fast the prompt is read in; higher is better_

| Engine | depth 0 | depth 512 | depth 2048 |
|---|---|---|---|
| omnis-lens 0.1.0 (vulkan), trace off | 6309.9 ± 29.3 (n=10) | 5297.7 ± 9.9 (n=10) | 3310.0 ± 12.2 (n=10) |
| llama.cpp b13435 (vulkan) [-ngl 99 -fa 1 -dev Vulkan0] (ttft_ms derived from the prefill speed; load_ms not reported by llama-bench) | **14952.8 ± 4583.2 (n=10)** | **14807.6 ± 4012.1 (n=10)** | **18556.5 ± 1540.4 (n=10)** |

## decode_tok_s

_decode (tok/s): how fast text appears once it starts; higher is better_

| Engine | depth 0 | depth 512 | depth 2048 |
|---|---|---|---|
| omnis-lens 0.1.0 (vulkan), trace off | **599.7 ± 2.1 (n=10)** | **597.7 ± 0.3 (n=10)** | **587.2 ± 1.5 (n=10)** |
| llama.cpp b13435 (vulkan) [-ngl 99 -fa 1 -dev Vulkan0] (ttft_ms derived from the prefill speed; load_ms not reported by llama-bench) | 412.2 ± 4.8 (n=10) | 425.3 ± 10.0 (n=10) | 376.2 ± 16.5 (n=10) |

## Notes

- Each cell is mean ± sd (n = number of runs kept). A bold cell is the best in its column; the other engines' cells are shown whether or not they win.
