# Decode round 4: what a dispatch boundary costs, and a persistent kernel instead (lane J2)

RTX 3080 Ti, Vulkan (NVIDIA 610.47), wgpu 31.0.1 / naga 31.0.1, 2026-12-20. Every number comes
from `crates/omnis-lens-core/examples/dispatch_cost.rs` (kernels in `examples/dispatch_cost/`),
run under the shared GPU lock after a 1-1.5 s warm-up so the clocks are up. GPU figures are pass
timestamps, wall figures are the time to run ten recorded passes submitted together; each is the
least of several runs, because another process on the card only ever adds time. Per-boundary
costs are differences, (T(2N) - T(N)) / N, so fixed submit costs cancel.

## Verdict

**A software grid barrier is not materially cheaper than a dispatch boundary, so Part 2 (the
fused persistent FFN kernel) was not built.** For GEMV-like streaming the best grid barrier I
could make costs 1.8-2.3 µs against 2.4-2.8 µs for a dispatch boundary (about 0.75 of it, not the
< 0.5 the brief asked for), and it needs `@coherent` storage, a co-residency probe and a bounded
spin to be safe. Both costs are mostly the same thing: every workgroup has to finish before any
can go on, and the pipeline refills afterwards.

What the numbers do show:

1. The wgpu barrier itself is most of a boundary: a streaming dispatch with no barrier before it
   costs 0.6 µs, with one 2.4-2.8 µs. Pipeline switches and bind-group switches cost nothing
   measurable.
2. wgpu 31 puts a full `vkCmdPipelineBarrier` before every dispatch that binds any buffer
   read-write which the same pass has used before (source read, below). The decode plan records
   all 301 dispatches in one pass over reused scratch and state buffers, so by construction that
   is every dispatch after the first few, and the chain is a true dependency almost everywhere,
   so I see no over-emission to claw back cheaply. (Reasoned from the plan's structure; I did not
   instrument the plan's barrier count.)
4. A tiny dependent dispatch (a `quantize_x`-sized producer) costs 1.6 µs. Deleting those is the
   lever, and a persistent FFN would have come out at -0.6 to +0.3 µs a layer, i.e. nothing.
3. **Cross-workgroup visibility needs `@coherent` on NVIDIA.** With only `storageBarrier()` and
   atomics, a workgroup that re-reads lines it cached in L1 earlier in the same dispatch sees
   stale data, millions of times per run. That matters for any fusion that hands data between
   workgroups inside one dispatch (see "Memory model").

## (a, b) Tiny dispatches: the bare boundary

One-line kernel (`tiny[i] += 1`), 64 threads a group, N = 200 vs 400 dispatches in one pass.
µs a dispatch:

| groups | case | GPU | wall |
|---:|---|---:|---:|
| 1 | dependent (one RW buffer: barrier before each) | 1.21 | 1.20 |
| 1 | dependent, pipeline + bind group set once | 1.21 | 1.17 |
| 1 | dependent, alternating two pipelines | 1.12 | 1.14 |
| 1 | dependent, a bind group each (same buffer) | 1.14 | 1.16 |
| 1 | independent (a buffer each: no barrier) | 0.15 | 0.27 |
| 80 | dependent | 1.26 | 1.29 |
| 80 | independent | 0.23 | 0.33 |
| 640 | dependent | 1.53 | 1.52 |
| 640 | dependent, alternating two pipelines | 1.53 | 1.55 |
| 640 | independent | 0.65 | 0.73 |

So a dependent dispatch costs 1.2-1.5 µs even when it does nothing, and an independent one
0.15-0.65 µs: the difference is the barrier (wait for idle, then flush). `set_pipeline` and
`set_bind_group` add nothing: the "alternating pipelines" and "a bind group each" rows match the
plain chain. Push constants (immediates) against our packed static uniforms aren't worth trying
for the same reason: nothing per dispatch on the CPU or in binding shows up.

### When wgpu emits a barrier (wgpu 31 source)

- Compute passes keep a fresh `intermediate_trackers` per pass (wgpu-core
  `src/command/compute.rs` 673-676). Every `dispatch_workgroups` calls `flush_bindings`
  (944-949), which merges the bound groups into a usage scope and calls
  `CommandEncoder::drain_barriers` (354-406, the call at 399).
- `BufferTracker::insert_or_barrier_update` (`src/track/buffer.rs` 525-562): a buffer the pass
  hasn't touched yet is inserted with **no** barrier (534-546); otherwise `barrier()` (777-798)
  queues a transition unless `skip_barrier` (`src/track/mod.rs` 343-347) holds, which needs the
  same state **and** that state in the ordered-uses mask.
- The Vulkan ordered mask is `INCLUSIVE | MAP_WRITE` (wgpu-hal `src/vulkan/adapter.rs`
  3593-3595); `STORAGE_READ_WRITE` is `EXCLUSIVE` (wgpu-types `src/buffer.rs` 162-166). So
  read-write to read-write always gets a barrier, read-only to read-only never does.
- The barriers of one dispatch go out as one `vkCmdPipelineBarrier` with buffer memory barriers,
  source stages TOP_OF_PIPE | COMPUTE, destination BOTTOM_OF_PIPE | COMPUTE (wgpu-hal
  `src/vulkan/command.rs` 316-361). NVIDIA turns any compute-to-compute barrier into a wait for
  idle, whichever buffers it names.

Consequence for the decode plan: all 301 dispatches sit in one pass and every one writes a
scratch or state buffer used earlier in the pass, so every one gets a barrier. Splitting buffers
can't avoid it (only a buffer's first use in a pass is free), and the chain x -> quantize_x ->
GEMV -> ... is a true dependency almost everywhere, so the barriers are needed. The only ways
round them are fewer dispatches or raw Vulkan (split barriers / events, which wgpu doesn't
expose).

## (c) GEMV-like streaming: the real boundary

16 layers of a 6 MB then a 26 MB matrix (4 KB rows, one row a 64-thread group, 512 MB, more than
L2 by far):

| case | dispatches | GPU µs | GB/s |
|---|---:|---:|---:|
| chained (one out buffer: barrier each) | 32 | 696.9 | 770 |
| unchained (an out buffer each: no barrier) | 32 | 627.4 | 856 |
| fused per layer (32 MB a dispatch) | 16 | 648.3 | 828 |
| one dispatch, all 512 MB | 1 | 609.2 | 881 |

Per boundary: chained (696.9 - 609.2) / 31 = **2.83 µs**, fused per layer 2.61 µs (three later
clean runs: 2.44-2.68). Without the barrier a dispatch costs (627.4 - 609.2) / 31 = **0.59 µs**. So
about 2.2 µs of a real boundary is the barrier with its drain and refill; the remaining 0.6 is
launch. That's about half the ~4.5 µs a dispatch the decode profile implies. Part of the rest is
the 129 tiny `quantize_x` dispatches a token, each adding ~1.6 µs of mostly idle GPU (see "Other
savings"); the rest is kernels that don't stream at the GEMVs' 88 % (gated_delta_net,
attention), which a boundary model doesn't capture.

## (d) A software grid barrier inside one persistent dispatch

`grid_sync` (kernels.wgsl): `storageBarrier()`, then thread 0 of each group does an
`atomicAdd` and spins on an `atomicLoad`, then `storageBarrier()` again. Counters only grow within
a dispatch and the last group out zeroes them, so no reset dispatch is needed. Every spin is
bounded (2^18 loads); a timeout sets a flag, and once the flag is set every later wait is skipped,
so a grid that isn't co-resident ends with an error in bounded time, never a hang. Four variants:

1. every group polls the arrival counter;
2. the last arriver (known from `atomicAdd`'s return) writes a release word the others poll;
3. 2, with arrivals counted on 16 sub-counters first (each in its own 128-byte line);
4. 3, with the release written to 16 words, each polled only by its sub-counter's groups.

**Co-residency.** A probe dispatch of G groups with one grid barrier finds the largest G whose
groups all arrive: 1280 for 64-thread groups (80 SMs x 16 resident blocks), and 1320 times out.
That's a runtime query, not a guess, and it has to be run per kernel (registers and shared memory
set the occupancy).

**Dependent chain, tiny work** (each phase: every thread reads one word another group wrote and
writes one), N = 200 vs 400; µs a boundary, GPU / wall:

| groups | N dispatches | barrier 1, no `@coherent` | barrier 1 | barrier 2 | barrier 3 | barrier 4 |
|---:|---:|---:|---:|---:|---:|---:|
| 80 | 2.33 / 2.39 | 1.05 (wrong) | 1.14 | 1.28 | 1.45 | 1.89 |
| 160 | 2.43 / 2.47 | 1.22 (wrong) | 1.36 | 1.40 | 1.58 | 2.43 |
| 320 | 2.54 / 2.59 | 2.00 (wrong) | 2.02 | 1.92 | 2.01 | 2.62 |
| 640 | 2.84 / 2.88 | 4.11 (wrong) | 3.59 | 3.51 | 3.12 | 2.55 |
| 1280 | 3.85 / 4.08 | 7.92 (wrong) | 6.74 | 6.46 | 5.35 | 3.92 |

(GPU figures; the barrier 4 column is from a later run whose barrier 1-3 figures matched these to
0.05 µs. The N-dispatch column includes the same per-phase work and exit atomics, so it is the like-for-
like comparison; the bare tiny boundary above is 1.2-1.5 µs.) A single counter costs about 5 ns
a group, from the polling traffic on one line; spreading the release (variant 4) halves that at
1280 groups but costs more at 80.

**Streaming, persistent** (the same 512 MB, 32 phases with 31 grid barriers vs one phase, grid
1280, `@coherent`); µs a grid barrier:

| variant | 32 phases | 16 phases |
|---|---:|---:|
| barrier 1 | 5.87 | 5.67 |
| barrier 2 | 6.65 | 6.34 |
| barrier 4 | 3.15 | 2.75 |
| barrier 2 + prefetch | 5.55 | 5.28 |
| barrier 4 + prefetch | **2.23** | **1.93** |

With grid 320 and 640 (same kernel, fewer groups): barrier 4 + prefetch 1.84-2.26 µs, plain
barriers 2.5-3.8 µs. The persistent kernel streams at 853-875 GB/s against 881 for one plain
dispatch, so grid-striding costs 1-3 % of bandwidth on top.

"Prefetch" is the one thing only a persistent kernel can do: a group issues the loads of its
next row before reducing the current one, and at the end of a phase that next row is its first
row of the next phase, loaded **before** the grid barrier (the weights don't depend on the
previous phase). It hides the refill and takes the barrier from 2.75-3.15 to 1.93-2.23 µs.

**So the best grid barrier (1.8-2.3 µs) is about 0.75 of a dispatch boundary (2.4-2.8 µs)**,
not under half; at small grids with tiny work it is 1.1 µs against 1.2-1.5 µs.

### Memory model

naga 31 emits `storageBarrier()` as `OpControlBarrier(Workgroup, Device, AcquireRelease |
UniformMemory)` (`src/back/spv/writer.rs` 2882-2922), WGSL atomics as relaxed (`MemorySemantics`
none, scope Device: `src/back/spv/helpers.rs` 102-111), and declares the GLSL450 memory model
unless cooperative matrices pull in the Vulkan one (writer.rs 4022-4031). So the round-3 caveat
holds: the barrier is device-scope AcquireRelease, but nothing in that model forces a non-atomic
load to miss in L1.

Measured: the ping-pong check (phase k reads what other groups wrote in phase k - 1, in the half
that the same groups read two phases earlier) gives **2.0 million stale reads out of 16 million
at 80 groups, 31.6 million out of 512 million at 1280** without `@coherent`, every run, and wrong
final values everywhere. With the buffer declared `@coherent` (naga 31 accepts the attribute,
emits the SPIR-V `Coherent` decoration, writer.rs 3571-3576, and needs the device feature
`MEMORY_DECORATION_COHERENT`, which wgpu's Vulkan backend offers, adapter.rs 795): zero stale
reads in every configuration.

The failure needs a re-read. When no line is read twice within the dispatch (`FRESH`: phase k
reads region k and writes region k + 1), plain loads with barrier 4 and no `@coherent` saw no
stale value in 9 runs of 400 phases at 80, 320 and 1280 groups. So an L1 line is only stale if
that SM loaded it earlier in the same dispatch; L1 is clean at dispatch start.

Implications for code that is already in: `SWIGLU_XQ` hands values through `atomicStore` /
`atomicLoad`, which go to L2, so it is fine. `gdn_xq`'s last arriver reads the other groups'
plain f32 stores; that is safe only while no group of that dispatch has read those lines before,
which holds today but would break silently if someone added an earlier read. `@coherent` (or
`atomicLoad`) on that buffer would make it robust.

### Reliability

`dispatch_cost soak`: 1000 dispatches of 1000 phases (999,000 grid barriers) per row, grid 1280
(the most groups that fit, so the most contention), every cross-group read checked in the kernel
and every final value checked on the CPU, `@coherent`:

| barrier | words a thread a phase | time | µs a phase incl. work | timeouts | stale reads | wrong finals |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 6.9 s | 6.86 | 0 | 0 | 0 of 81,920 |
| 1 | 16 | 108.1 s | 108.1 | 0 | 0 | 0 of 1,310,720 |
| 4 | 1 | 4.1 s | 4.15 | 0 | 0 | 0 of 81,920 |
| 4 | 16 | 105.0 s | 105.0 | 0 | 0 | 0 of 1,310,720 |

About 4 million grid barriers, none timed out, no wrong value; the longest spin was 114 loads
against a limit of 262,144. (The e = 16 rows are slow because each phase is 1.3 M random 4-byte
`@coherent` reads, not because of the barrier.) Over-subscribing by one step (1320 groups) times
out every time, cleanly, in well under a second.

### Risk and how it would be gated

- WGSL and Vulkan promise no forward progress between workgroups; a grid barrier deadlocks if any
  group isn't resident. The probe finds the resident count at session start for the exact
  pipeline; the kernel then launches at most that many groups (and would want a safety margin
  for a second context on the GPU, which time-slices with ours rather than sharing SMs).
- Every spin is bounded and short-circuits on a shared timeout flag, so the worst case is a
  wrong token plus an error flag, which the host reads (one word in the readback) and answers by
  disabling the path and re-running the step on the multi-dispatch plan. No TDR: 2^18 loads is
  about 0.1-0.3 s.
- `@coherent` on every buffer that carries data between phases; the feature is native-only, so
  the browser never gets the path.
- Gate: discrete NVIDIA on Vulkan only (where it was measured), an `OIL_PERSIST=0` off-switch,
  and the probe must pass.

## Other savings the measurements point to

The barrier can't be dropped, pipelines and bind groups are free, so the only lever is the
number of dependent dispatches, and the tiny ones first: a `quantize_x` (3-9 groups) between two
GEMVs costs its boundary plus its own latency with the GPU otherwise idle.

Prototype (`stream` section, "a 3-group producer before each" vs "producer folded in"):
a 3-group, 256-thread kernel touching 640 vec4 (quantize_x's size at K = 2560) before each of the
32 streaming dispatches, against each streaming group reading those 10 KB itself first. Clean run,
GPU µs:

| case | dispatches | GPU µs |
|---|---:|---:|
| chained | 32 | 685.6 |
| chained, a 3-group producer before each | 64 | 737.8 |
| chained, producer folded into every group | 32 | 806.3 |

A tiny dependent dispatch adds (737.8 - 685.6) / 32 = **1.63 µs** (its boundary plus its run, with
the GPU otherwise idle). Folding its work into every group instead adds 3.77 µs a dispatch here,
because each of 8192 groups a layer re-reads 10 KB from L2 for one 4 KB row: a redundant prologue
only pays when a group amortises it over many rows (a grid-strided GEMV with a few hundred
groups) or stages far fewer bytes than it streams.

That is the case for lane J1's work (the GEMV quantising its own input) and for any fusion that
deletes a small dependent dispatch: per removed tiny dispatch the saving is up to 1.6 µs, as
long as the redundant per-group work that replaces it costs less, which at one row a group and 10 KB
staged it didn't (3.8 µs).

## What a persistent FFN would have bought

The 4B's FFN half-layer is four dispatches: `quantize_x` (x, 3 groups), `ffn_gate_up` (9216
groups), `quantize_x` (SwiGLU output, 9 groups), `ffn_down` (2560 groups). A persistent version
needs one grid barrier between gate/up and the down quantisation and one more before `ffn_down`
(each down row needs all 9216 SwiGLU outputs, so it is all-to-all); the first `quantize_x` can be
folded in redundantly per group. Best case per layer, from the numbers above:

- removed: 3 boundaries x ~2.6 µs plus two tiny dispatches' own run time, about 2.5 + 2 x 1.6 = 5.8 µs;
- added: 2 grid barriers x ~2.0 µs, the redundant x quantisation per group, and 1-3 % of
  streaming bandwidth on 40 MB a layer (0.5-1.4 µs);

2 x 2.15 + ~0.7 (the x prologue amortised over ~7 rows a group) + 0.5-1.4 = 5.5-6.4 µs. Net
-0.6 to +0.3 µs a layer, -20 to +10 µs a token over 32 layers: nothing, within noise, for a
kernel with a deadlock mode. Folding the second quantisation in as well to save a barrier would
mean every resident group re-reading the 36 KB SwiGLU vector (46 MB of L2 traffic a layer at
1280 groups), far worse. Lane J1's
in-GEMV quantisation goes after the same tiny dispatches without a grid barrier, without
`@coherent` and without the deadlock risk, so I'd do that first and revisit a persistent kernel
only if what remains is the boundaries between big GEMVs.

## If the lead wants it anyway: integration plan

- Kernel: a new `persist_ffn.wgsl` with its own copies of the XQ8 Q4_K task arithmetic (the
  `quant_gemv` skeleton can't be included twice with different defines), 96-thread groups so the
  per-row reduction order matches `gemv_q4k` bit for bit, the gate/up and down rows grid-strided
  over the probed resident count, `@coherent` on `act` and the down `xq`, and barrier 4 +
  prefetch.
- Device: request `MEMORY_DECORATION_COHERENT` in `device::wanted_features`, add `Caps::coherent`.
- Probe: at plan build, one dispatch of the real pipeline with a probe flag in its uniform,
  binary search on G, cached per pipeline in `Tune`.
- Plan: in `qwen35::decode_ffn_fused`, ahead of the `gemv_fused(..., Fuse::SwiGlu)` call, a new
  `Emit::persist_ffn(x, act, gate, up, down, norm)` that emits one dispatch with bindings x, nw,
  act, xq, the three weights and the barrier buffer (544 words, zeroed once in `Graph::reset`);
  return false to fall back when the types aren't Q4_K / Q4_K / Q4_K, the GPU isn't discrete
  NVIDIA Vulkan, `OIL_PERSIST=0`, or the probe failed. The host checks the timeout word with the
  token readback and drops to the multi-dispatch plan if it is ever set.

## Reproduce

```text
cargo build --release -p omnis-lens-core --example dispatch_cost
target/release/examples/dispatch_cost tiny grid stream soak [--grid 320] [--soak-dispatches 1000]
```
