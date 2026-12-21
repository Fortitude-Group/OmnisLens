# M1: wgpu dispatch cost (T010)

> **PROVISIONAL, measured under load (other GPU tests and 100% CPU).** Other wave-A agents were running GPU tests
> (`kernel_rmsnorm`, `kernel_gated_delta_net`) and CPU load read 100% during these runs. The 3080 Ti also sat at P8 / 210 MHz between
> runs. Wall-time medians on the 3080 Ti were 3 to 20 times the best run (see point 5 below); record-time medians were stable to
> roughly 10 percent between two full runs of the same variant list (an earlier 30-run pass and this 50-run pass). To re-run on an idle machine:
> `pwsh scripts/baseline/dispatch-bench.ps1` (builds release, runs 3080 Ti Vulkan, 3080 Ti DX12, UHD 750 Vulkan). Only idle-machine numbers are to be published.

Measured 2026-12-17 with `crates/omnis-lens-bench/examples/dispatch_bench.rs`, release build, wgpu 31.0.1.
Command: `dispatch_bench --gpu RTX|UHD --backend vulkan|dx12 --out results/raw/m1-<gpu>-<backend>.json`
(raw JSON and the printed tables are in the git-ignored `results/raw/`). Machine: Windows 10, 16 threads,
RTX 3080 Ti (driver 610.47; DX12 driver 32.0.16.1047), Intel UHD 750 (101.7040).

## What is measured

N trivial compute dispatches (one 32-thread workgroup, `buf[i] += param`) recorded into **one command
buffer**, submitted once, waited for with `device.poll(wait_indefinitely)`. Each cell is 5 warm-up runs then 50
timed runs; the table shows the **median**, in **microseconds per dispatch** (total divided by N).

- **record**: CPU time from the start of recording (including creating bind groups, in the per-token variants) to `encoder.finish()`.
- **submit**: CPU time inside `queue.submit`.
- **GPU**: first to last timestamp (`ComputePassTimestampWrites` on the first and last pass; `TIMESTAMP_QUERY` granted on all three).
- **wall median / best**: start of recording to completion of the queue, median and best single run.

Variants (all 16 combinations were run, for N = 100, 250, 500, 1000; the tables below show N = 1000, the other N are in the raw JSON):
one pass vs a pass per dispatch; every dispatch writing one shared buffer vs its own buffer; params via `set_immediates` (16 B) vs a
uniform ring with dynamic offsets (256 B stride); bind groups pre-created vs created while recording (one per dispatch, as a per-token build would).
### RTX 3080 Ti, Vulkan (NVIDIA 610.47), N = 1000

| passes | buffers | params | bind groups | record | submit | GPU | wall median | wall best |
|---|---|---|---|---:|---:|---:|---:|---:|
| one-pass | shared-buf | uniform-ring | precreated | 9.06 | 0.47 | 5.83 | 40.5 | 16.6 |
| pass-per-dispatch | shared-buf | uniform-ring | precreated | 84.89 | 2.55 | 16.44 | 143.7 | 73.5 |
| one-pass | separate-bufs | uniform-ring | precreated | 4.62 | 1.00 | 0.60 | 51.2 | 18.7 |
| pass-per-dispatch | separate-bufs | uniform-ring | precreated | 85.73 | 3.05 | 9.25 | 154.6 | 58.1 |
| one-pass | shared-buf | immediates | precreated | 9.40 | 0.46 | 3.20 | 55.0 | 11.9 |
| pass-per-dispatch | shared-buf | immediates | precreated | 88.34 | 2.48 | 25.18 | 163.7 | 98.4 |
| one-pass | separate-bufs | immediates | precreated | 4.85 | 0.98 | 0.54 | 47.3 | 7.0 |
| pass-per-dispatch | separate-bufs | immediates | precreated | 104.18 | 3.00 | 14.71 | 198.9 | 104.0 |
| one-pass | shared-buf | uniform-ring | per-token | 14.95 | 0.49 | 2.58 | 90.8 | 22.1 |
| pass-per-dispatch | shared-buf | uniform-ring | per-token | 123.67 | 2.61 | 18.52 | 201.4 | 101.1 |
| one-pass | separate-bufs | uniform-ring | per-token | 15.29 | 1.00 | 0.70 | 82.4 | 13.6 |
| pass-per-dispatch | separate-bufs | uniform-ring | per-token | 87.88 | 3.05 | 16.05 | 147.4 | 70.6 |
| one-pass | shared-buf | immediates | per-token | 18.68 | 0.46 | 5.80 | 71.3 | 27.5 |
| pass-per-dispatch | shared-buf | immediates | per-token | 126.64 | 2.80 | 29.61 | 221.7 | 141.0 |
| one-pass | separate-bufs | immediates | per-token | 12.40 | 0.99 | 0.70 | 95.7 | 16.8 |
| pass-per-dispatch | separate-bufs | immediates | per-token | 89.83 | 3.31 | 9.66 | 150.4 | 73.0 |

Record cost per dispatch versus N (one pass, separate buffers, immediates, pre-created bind groups): N=100: 6.31, N=250: 5.61, N=500: 4.95, N=1000: 4.85 us.

### RTX 3080 Ti, DX12 (driver 32.0.16.1047), N = 1000

| passes | buffers | params | bind groups | record | submit | GPU | wall median | wall best |
|---|---|---|---|---:|---:|---:|---:|---:|
| one-pass | shared-buf | uniform-ring | precreated | 7.52 | 0.50 | 7.34 | 40.9 | 19.4 |
| pass-per-dispatch | shared-buf | uniform-ring | precreated | 230.58 | 7.44 | 12.65 | 329.6 | 128.4 |
| one-pass | separate-bufs | uniform-ring | precreated | 4.72 | 1.64 | 0.19 | 83.9 | 23.2 |
| pass-per-dispatch | separate-bufs | uniform-ring | precreated | 107.29 | 4.87 | 1.82 | 203.4 | 92.3 |
| one-pass | shared-buf | immediates | precreated | 8.89 | 0.51 | 1.52 | 106.6 | 31.2 |
| pass-per-dispatch | shared-buf | immediates | precreated | 88.43 | 6.50 | 13.49 | 169.2 | 123.8 |
| one-pass | separate-bufs | immediates | precreated | 4.52 | 1.59 | 0.19 | 47.2 | 12.8 |
| pass-per-dispatch | separate-bufs | immediates | precreated | 101.49 | 4.87 | 1.78 | 114.0 | 91.7 |
| one-pass | shared-buf | uniform-ring | per-token | 14.46 | 0.49 | 5.81 | 22.4 | 17.0 |
| pass-per-dispatch | shared-buf | uniform-ring | per-token | 137.12 | 7.27 | 6.08 | 164.8 | 109.9 |
| one-pass | separate-bufs | uniform-ring | per-token | 17.93 | 2.07 | 0.06 | 30.7 | 16.0 |
| pass-per-dispatch | separate-bufs | uniform-ring | per-token | 130.07 | 5.59 | 1.96 | 139.2 | 102.3 |
| one-pass | shared-buf | immediates | per-token | 22.18 | 0.53 | 1.48 | 26.6 | 16.2 |
| pass-per-dispatch | shared-buf | immediates | per-token | 121.87 | 7.06 | 6.62 | 150.6 | 103.8 |
| one-pass | separate-bufs | immediates | per-token | 14.29 | 1.68 | 0.07 | 28.2 | 12.2 |
| pass-per-dispatch | separate-bufs | immediates | per-token | 103.33 | 4.92 | 1.87 | 116.0 | 90.7 |

Record cost per dispatch versus N (one pass, separate buffers, immediates, pre-created bind groups): N=100: 8.38, N=250: 5.67, N=500: 5.20, N=1000: 4.52 us.

### UHD 750, Vulkan (Intel 101.7040), N = 1000

| passes | buffers | params | bind groups | record | submit | GPU | wall median | wall best |
|---|---|---|---|---:|---:|---:|---:|---:|
| one-pass | shared-buf | uniform-ring | precreated | 3.68 | 0.21 | 2.26 | 7.0 | 4.7 |
| pass-per-dispatch | shared-buf | uniform-ring | precreated | 37.19 | 2.13 | 14.30 | 66.3 | 47.1 |
| one-pass | separate-bufs | uniform-ring | precreated | 3.75 | 0.67 | 1.21 | 14.6 | 5.0 |
| pass-per-dispatch | separate-bufs | uniform-ring | precreated | 41.90 | 2.48 | 29.14 | 86.1 | 54.7 |
| one-pass | shared-buf | immediates | precreated | 4.02 | 0.24 | 2.34 | 8.6 | 5.9 |
| pass-per-dispatch | shared-buf | immediates | precreated | 34.35 | 2.27 | 21.31 | 70.4 | 48.5 |
| one-pass | separate-bufs | immediates | precreated | 3.98 | 0.72 | 1.36 | 13.4 | 6.5 |
| pass-per-dispatch | separate-bufs | immediates | precreated | 35.02 | 2.51 | 13.82 | 72.8 | 50.1 |
| one-pass | shared-buf | uniform-ring | per-token | 10.01 | 0.25 | 2.88 | 14.6 | 11.6 |
| pass-per-dispatch | shared-buf | uniform-ring | per-token | 41.71 | 2.25 | 27.48 | 82.7 | 63.9 |
| one-pass | separate-bufs | uniform-ring | per-token | 10.54 | 0.64 | 1.18 | 15.0 | 13.0 |
| pass-per-dispatch | separate-bufs | uniform-ring | per-token | 59.88 | 2.59 | 11.69 | 105.3 | 66.2 |
| one-pass | shared-buf | immediates | per-token | 11.97 | 0.27 | 1.88 | 24.2 | 12.5 |
| pass-per-dispatch | shared-buf | immediates | per-token | 42.85 | 2.38 | 10.50 | 70.1 | 49.9 |
| one-pass | separate-bufs | immediates | per-token | 10.58 | 0.65 | 1.08 | 18.4 | 11.7 |
| pass-per-dispatch | separate-bufs | immediates | per-token | 101.02 | 2.69 | 11.04 | 193.3 | 111.1 |

Record cost per dispatch versus N (one pass, separate buffers, immediates, pre-created bind groups): N=100: 4.21, N=250: 3.53, N=500: 3.51, N=1000: 3.98 us.
## Reading it

1. **Never one pass per dispatch.** 35 to 125 us of CPU per dispatch (3080 Ti Vulkan: 85-104; DX12: 88-230; UHD: 34-42) against 4 to 9 us in one pass,
   and 5 to 30 us of GPU time per dispatch instead of 0.2 to 6. Everything below assumes one compute pass per token.
2. **CPU record is the cost that matters**, not submit (0.5 to 3 us). In one pass with pre-created bind groups it is about **4.6 to 4.9 us per dispatch
   when each dispatch writes its own buffer and 8.4 to 9.4 us when they all write one shared buffer** (3080 Ti Vulkan; DX12 7.5 to 8.9 shared, 4.5 to 4.7
   separate; UHD 3.7 to 4.0 for both). The shared-buffer penalty is wgpu's hazard tracking inserting a barrier between dependent dispatches, and the GPU
   column shows the same thing: 3 to 6 us per dependent dispatch on the 3080 Ti against about 0.2 to 0.7 when independent. A real decode chain is
   dependent, so the shared-buffer rows are the honest model; the separate-buffer rows are the floor.
3. **Immediates vs uniform ring: no measurable difference** (record 9.40 vs 9.06 and 4.85 vs 4.62 us on the 3080 Ti Vulkan, within run noise).
   Pick immediates for simplicity (no ring to manage), as long as the device grants them (all three adapters did).
4. **Creating bind groups per token costs about +6 to +10 us per dispatch** (record 9.1 to 15.0 shared, 4.6 to 15.3 separate on the 3080 Ti Vulkan; about +6 to +7 on
   UHD). Pre-create every bind group once at load and only vary immediates.
5. **Wall time on the 3080 Ti is dominated by noise**, not by the dispatches: the median wall (40 to 200 us per dispatch) is far above record + submit + GPU,
   while the best run (7 to 20 us per dispatch for one pass) is close to it. `nvidia-smi` shows the card idling at P8 / 210 MHz between runs
   and the benchmark never holds it busy long enough to ramp up; the UHD 750, which has no such state change, shows wall within a few us of record + GPU. **Treat the
   3080 Ti wall medians as unreliable; I did not establish the exact cause (clock ramp-up is the hypothesis, not a measurement).** The record and submit columns
   are CPU-side and don't depend on this. The GPU column for the 3080 Ti is also a median of runs that start at idle clocks, so it is pessimistic.
6. Numbers don't depend on N between 100 and 1000 beyond the fixed per-submit cost (see the N-scaling line under each table).

## Fusion depth this implies

300 tok/s is a budget of **3333 us per token**. Decode has to record every dispatch on the CPU each token (wgpu has no reusable compute command buffers),
so the ceiling set by recording is `3333 / record_cost`, unless recording token t+1 is overlapped with the GPU running token t (needs on-GPU sampling; not yet built):

| Case (3080 Ti, Vulkan, one pass, immediates, pre-created bind groups, dependent dispatches) | us per dispatch | max dispatches per token at 300 tok/s | per layer, 24 layers (0.8B) | per layer, 32 layers (4B) |
|---|---:|---:|---:|---:|
| record only, shared buffer (honest chain) | about 9.4 | about 355 | about 14 | about 11 |
| record only, separate buffers (floor) | about 4.9 | about 680 | about 28 | about 21 |
| record with bind groups built per token | about 15 to 19 | about 175 to 220 | about 7 to 9 | about 5 to 7 |

The D2 target of at most 6 dispatches per layer is about 150 to 190 dispatches per token, i.e. about 1.4 to 1.8 ms of record time with pre-created bind groups:
**affordable (about 45 to 55 percent of the 300 tok/s budget) but not free, and it is serial CPU time unless overlapped.** Rebuilding bind groups each token at
6 per layer on the 4B model would take about 2.9 to 3.6 ms, which alone misses 300 tok/s. So: one pass, pre-created bind groups, immediates, and fuse to about
6 dispatches per layer or fewer; the T085 fusion work should track record time per token as a metric. On the UHD 750 recording is cheaper (about 3.7 to 4.0 us), but its GPU time per
dependent dispatch is 1.9 to 2.3 us and the kernels themselves will dominate there.

Not measured: kernels with real work (GPU time here is only the dispatch and barrier overhead), pipelined record-while-executing, the browser (Chrome/Dawn) path, N above 1000.
