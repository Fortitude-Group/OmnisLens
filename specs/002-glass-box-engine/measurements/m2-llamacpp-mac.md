# M2 on Apple silicon: llama.cpp Metal baseline (T012)

Measured 2026-12-18 on the Mac mini, with nothing else running on it. These are clean numbers, unlike the
provisional Windows ones taken while other build and test jobs shared that machine.

## Machine

| | |
|---|---|
| Chip | Apple M2 (8 GPU cores in this Mac mini; 100 GB/s unified memory, Apple's figure) |
| Memory | 8 GB unified (`recommendedMaxWorkingSetSize` 5726.63 MB as reported by ggml-metal) |
| OS | macOS 15.6 |
| llama.cpp | release **b13435**, `llama-b13435-bin-macos-arm64.tar.gz`, backends `MTL,BLAS` |
| Command | `llama-bench -m <gguf> -ngl 99 -fa on -p 512 -n 128 -d 0,512,2048 -r 10 -o json` |
| Script | `scripts/baseline/llamacpp-baseline.sh`, run as `ssh mac 'bash -s' < scripts/baseline/llamacpp-baseline.sh` |
| Raw output | `results/raw/llamacpp-macmini-metal-b13435.txt` (git-ignored; re-run the script to regenerate) |

Models are the unsloth Q4_K_M files, size-checked after download: `Qwen3.5-0.8B-Q4_K_M.gguf`
(532,517,120 B) and `Qwen3.5-4B-Q4_K_M.gguf` (2,740,937,888 B), the same files the Windows baseline uses.

## Results (mean ± sd over 10 runs, tokens/s)

| Model | Depth | pp512 | tg128 |
|---|---|---|---|
| Qwen3.5 0.8B Q4_K_M | 0 | 1732.29 ± 1.52 | 111.27 ± 0.14 |
| Qwen3.5 0.8B Q4_K_M | 512 | 1704.55 ± 2.92 | 110.58 ± 0.13 |
| Qwen3.5 0.8B Q4_K_M | 2048 | 1607.60 ± 2.23 | 107.46 ± 1.24 |
| Qwen3.5 4B Q4_K_M | 0 | 306.44 ± 0.41 | 27.21 ± 0.08 |
| Qwen3.5 4B Q4_K_M | 512 | 304.52 ± 0.08 | 27.31 ± 0.03 |
| Qwen3.5 4B Q4_K_M | 2048 | 296.10 ± 0.12 | 26.76 ± 0.12 |

## Against the bandwidth ceiling

Decode reads every weight once per token, so the ceiling is memory bandwidth ÷ file size. With Apple's
100 GB/s figure for the M2 (assumed, not measured here):

| Model | File | Ceiling | llama.cpp tg128 (depth 0) | Share of ceiling |
|---|---|---|---|---|
| 4B Q4_K_M | 2.741 GB | 36.5 tok/s | 27.21 | **74.5 %** |
| 0.8B Q4_K_M | 0.533 GB | 187.8 tok/s | 111.27 | 59.3 % |

So on Metal, llama.cpp already gets about three quarters of the way to the ceiling on the 4B model. The
gap is 9.3 tok/s at most, which makes the Mac the hardest place to beat it. The 0.8B model has more room
(about 40 %), because fixed per-token costs (dispatches, the 248,320-row LM head, sampling) weigh more on a
small model. That is the shape we should expect everywhere, and it's why per-dispatch overhead matters.

## Notes

- The Mac's disk was 98 % full, so the script downloads, benchmarks and deletes one model at a time.
  44 MB of llama.cpp binaries stay in `~/omnis-lens-cache` for re-runs.
- `has tensor = false` in the Metal init log: the M2 has no Metal tensor cores path in this build, so
  prefill uses the plain simdgroup matmul kernels.
