# M2: llama.cpp baseline on this machine (T011)

> **PROVISIONAL, measured under load (other GPU tests and 100% CPU).** The machine was shared with other wave-A agents
> running GPU tests (`kernel_rmsnorm`, `kernel_gated_delta_net`) and CPU load read 100% while these ran, and a Chrome race
> (T013) overlapped part of the 3080 Ti runs and the UHD runs. Run-to-run standard deviations in the table below are 3 to 25 percent
> of the mean (printed, not hidden) and the per-repetition samples of the 3080 Ti runs climb through a run (for example CUDA
> 0.8B tg128: 291, 296, 250, 260, 291, 265, 277, 313, 318, 302), which looks like clock ramp-up and contention. **Do not publish or gate on these.**
> The lead will re-run on an idle machine: `pwsh scripts/baseline/llamacpp-baseline.ps1` (skips downloads already in the cache).

## Setup

- llama.cpp **b13435** (commit `0c93da0d7`), Windows x64 release zips: `win-cuda-12.4-x64` plus `cudart-llama-bin-win-cuda-12.4-x64`, `win-vulkan-x64`, `win-sycl-x64`;
  also **b12966** `win-vulkan-x64` (regression check, llama.cpp issue #34640). Cache: `D:\omnis-lens-cache\llamacpp\<build>\<backend>\` (C: is nearly full; override with `OIL_CACHE_DIR`).
- Command (per run): `llama-bench -m <model> -dev <dev> -ngl 99 -fa 1 -p 512 -n 128 -d 0,512,2048 -r 10 -o json`, 20-minute timeout.
  `<dev>` is `CUDA0`, `Vulkan0` (3080 Ti), `Vulkan1` (UHD 750) or `SYCL0` (UHD 750), from `llama-bench --list-devices`. 8 threads (llama-bench default), i9-11900K.
  **Deviations:** UHD 750 runs of the two 4B models use `-r 3` (the first attempt with `-r 10` hit the 20-minute timeout), and they then died with a device loss, see below.
- GPUs: RTX 3080 Ti 12 GB, NVIDIA 610.47, Vulkan 1.4.341, CUDA compute capability 8.6 (`matrix cores: NV_coopmat2` in llama.cpp's Vulkan backend); Intel UHD 750, driver 101.7040, Vulkan 1.4.323.
- Models (all verified present):
  - `qwen3.5:0.8b` from the local Ollama blob `sha256-889ea3b9...`, 811,843,520 B on disk, quant **Q8_0** (llama-bench: `qwen35 0.8B Q8_0`). Note the Ollama manifest says it was built from `qwen35-validation-20260930:0.8b-stock-q8_0-q8draft2`, so it is not the stock library 0.8b; it ships a draft layer and a projector that llama-bench ignores.
  - `qwen3.5:4b`, blob `sha256-a9d0a3e1...`, 2,648,593,216 B, quant **Q4_K - Medium** (llama-bench model size 2,637,625,344 B).
  - `unsloth/Qwen3.5-4B-GGUF` `Qwen3.5-4B-Q4_K_M.gguf`, **2,740,937,888 B (matches the expected size)**, llama-bench model size 2,729,969,664 B.
- Memory-bandwidth column: `tg128 x llama-bench model bytes / 912 GB/s`, 3080 Ti only (assumes every weight byte is read once per token and ignores the KV/state traffic and the embedding table, which isn't read in full).

## Results (mean +- standard deviation of tokens/s, depth d in tokens)

| run (gpu-backend-build-model) | quant | model bytes | pp512 d0 | pp512 d512 | pp512 d2048 | tg128 d0 | tg128 d512 | tg128 d2048 | tg128 d0 as % of 912 GB/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3080ti-cuda-b13435-ollama-0.8b | qwen35 0.8B Q8_0 | 800,881,920 | 2324.3 +- 600.9 | 1599.9 +- 394.3 | 1634.6 +- 221.2 | 286.4 +- 22.7 | 306.0 +- 69.0 | 314.6 +- 20.2 | 25% |
| 3080ti-cuda-b13435-ollama-4b | qwen35 4B Q4_K - Medium | 2,637,625,344 | 1926.9 +- 386.2 | 1767.5 +- 305.5 | 1899.6 +- 449.7 | 129.6 +- 25.9 | 152.2 +- 17.7 | 151.4 +- 10.4 | 37% |
| 3080ti-cuda-b13435-unsloth-4b-q4km | qwen35 4B Q4_K - Medium | 2,729,969,664 | 1695.1 +- 279.9 | 1993.2 +- 186.4 | 1818.4 +- 451.7 | 125.4 +- 10.5 | 154.5 +- 6.4 | 149.6 +- 9.1 | 38% |
| 3080ti-vulkan-b12966-ollama-0.8b | qwen35 0.8B Q8_0 | 800,881,920 | 973.2 +- 192.0 | 982.3 +- 257.9 | 993.4 +- 387.2 | 85.9 +- 5.5 | 89.3 +- 8.1 | 83.0 +- 7.7 | 8% |
| 3080ti-vulkan-b12966-ollama-4b | qwen35 4B Q4_K - Medium | 2,637,625,344 | 623.4 +- 134.5 | 620.0 +- 173.1 | 2731.6 +- 1505.3 | 49.3 +- 9.2 | 55.7 +- 5.3 | 39.6 +- 7.6 | 14% |
| 3080ti-vulkan-b12966-unsloth-4b-q4km | qwen35 4B Q4_K - Medium | 2,729,969,664 | 586.9 +- 108.7 | 779.7 +- 369.6 | 710.5 +- 133.3 | 47.3 +- 13.8 | 56.7 +- 5.8 | 52.8 +- 3.7 | 14% |
| 3080ti-vulkan-b13435-ollama-0.8b | qwen35 0.8B Q8_0 | 800,881,920 | 511.7 +- 122.6 | 496.2 +- 36.5 | 575.3 +- 96.6 | 71.7 +- 9.8 | 73.1 +- 11.9 | 69.2 +- 18.3 | 6% |
| 3080ti-vulkan-b13435-ollama-4b | qwen35 4B Q4_K - Medium | 2,637,625,344 | 5351.0 +- 1016.3 | 5214.2 +- 1133.8 | 5735.2 +- 532.8 | 78.7 +- 6.2 | 82.5 +- 5.3 | 83.6 +- 6.5 | 23% |
| 3080ti-vulkan-b13435-unsloth-4b-q4km | qwen35 4B Q4_K - Medium | 2,729,969,664 | 5188.1 +- 1384.8 | 4867.6 +- 1100.1 | 812.1 +- 114.7 | 81.9 +- 8.9 | 70.6 +- 10.4 | 63.0 +- 5.5 | 25% |
| uhd750-vulkan-b13435-ollama-0.8b | qwen35 0.8B Q8_0 | 800,881,920 | 128.9 +- 4.4 | 127.4 +- 3.2 | 90.4 +- 1.6 | 7.3 +- 0.2 | 7.4 +- 0.3 | 4.2 +- 0.3 |  |
| uhd750-vulkan-b13435-ollama-4b-tgonly | qwen35 4B Q4_K - Medium | 2,637,625,344 | n/a | n/a | n/a | 2.3 +- 0.0 | n/a | n/a |  |

Failed or empty runs:

- `uhd750-sycl-b13435-ollama-0.8b`: no JSON (JSONDecodeError); stderr tail:   in function ggml_sycl_op_mul_mat at D:\a\llama.cpp\llama.cpp\ggml\src\ggml-sycl\ggml-sycl.cpp:4014 | D:\a\llama.cpp\llama.cpp\ggml\src\ggml-sycl\..\ggml-sycl\common.hpp:245: SYCL error
- `uhd750-sycl-b13435-ollama-4b`: no JSON (JSONDecodeError); stderr tail:   in function ggml_sycl_op_mul_mat at D:\a\llama.cpp\llama.cpp\ggml\src\ggml-sycl\ggml-sycl.cpp:4014 | D:\a\llama.cpp\llama.cpp\ggml\src\ggml-sycl\..\ggml-sycl\common.hpp:245: SYCL error
- `uhd750-sycl-b13435-unsloth-4b-q4km`: no JSON (JSONDecodeError); stderr tail:   in function ggml_sycl_op_mul_mat at D:\a\llama.cpp\llama.cpp\ggml\src\ggml-sycl\ggml-sycl.cpp:4014 | D:\a\llama.cpp\llama.cpp\ggml\src\ggml-sycl\..\ggml-sycl\common.hpp:245: SYCL error
- `uhd750-vulkan-b13435-ollama-4b`: no JSON (JSONDecodeError); stderr tail: ggml_vulkan: device lost on Vulkan1 | ggml_vulkan: getFenceStatus at D:\a\llama.cpp\llama.cpp\ggml\src\ggml-vulkan\ggml-vulkan.cpp:394
- `uhd750-vulkan-b13435-unsloth-4b-q4km`: no JSON (JSONDecodeError); stderr tail: ggml_vulkan: device lost on Vulkan1 | ggml_vulkan: getFenceStatus at D:\a\llama.cpp\llama.cpp\ggml\src\ggml-vulkan\ggml-vulkan.cpp:394

Extra UHD 750 records (the only parts of the 4B runs that complete):
`results/baseline/llamacpp-uhd750-vulkan-b13435-ollama-4b-tgonly.json`: `-p 0 -n 32 -d 0 -r 3`, tg32 = **2.25 +- 0.02 tok/s**. A single `-p 64 -n 0 -r 1` run on the same model gave pp64 = 29.3 tok/s.
The full `-p 512` runs on the 4B models end with `ggml_vulkan: device lost on Vulkan1` (a prompt-processing dispatch on the iGPU, probably a Windows GPU timeout; cause not investigated).

## Reading it (all provisional)

- **The decode target is the CUDA tg128 on the 3080 Ti**: about **286 tok/s on the 0.8B Q8_0 model** and about **126 to 130 tok/s on the 4B Q4_K_M models** (stddev 11 to 26). The same builds' **Vulkan** numbers
  (the backend a WebGPU engine on this card is closest to) are far lower: **72 tok/s (0.8B) and 79 to 82 tok/s (4B)** on b13435, i.e. roughly a quarter to two thirds of CUDA. With the 0.8B Vulkan result below the 4B
  one the Vulkan decode is per-token-overhead-bound, not bandwidth-bound (6 to 25 percent of the 912 GB/s ceiling), which is where a fused-dispatch engine has room. CUDA reaches only 25 to 38 percent of the ceiling.
- **Regression check (b12966 vs b13435 Vulkan, 3080 Ti):** 0.8B tg128 85.9 +- 5.5 (old) vs 71.7 +- 9.8 (new); 4B tg128 49.3 +- 9.2 / 47.3 +- 13.8 (old) vs 78.7 +- 6.2 / 81.9 +- 8.9 (new); 4B pp512 623 and 587 (old) vs 5351 and 5188 (new). The two builds disagree in
  both directions and the errors are large, so **no regression conclusion can be drawn from a loaded machine**. Rerun idle.
- **UHD 750:** only the 0.8B model runs end to end on Vulkan (pp512 about 129, tg128 about 7.3 tok/s). The 4B models give 2.25 tok/s decode in the reduced test and device-lose on pp512.
  **SYCL (b13435 `win-sycl-x64`) fails on all three models** with `SYCL error ... ggml_sycl_op_mul_mat` at `ggml-sycl.cpp:4014` after listing `SYCL0: Intel(R) UHD Graphics 750`; no JSON was produced (`results/baseline/*sycl*.json.err` hold the log). Not investigated further.
- Pre-existing `qwen2.5-0.5b-instruct-q8_0.gguf` in the cache folder is not mine and not used here.

Not measured: Mac (T012), llama.cpp's own CPU path, longer contexts than depth 2048, power/clock-locked runs, anything on an idle machine.
