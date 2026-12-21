# Decode round 4: quantising x inside the GEMV with a handshake (lane J5)

RTX 3080 Ti, Vulkan, 2026-12-21. Qwen3.5 4B Q4_K_M, depth 2048. Goal: drop the `quantize_x`
dispatch in front of the Q4_K GEMVs (`ffn_gate_up` 32 a token, `qkv_z_beta_alpha` 24, `ssm_out`
24, the Q4_K half of `ffn_down` 16: 96 of the 301) by building lane J1's "next design"
(decode-round4-xstage.md): a few workgroups of the GEMV dispatch quantise x and publish it, the
rest load their weights first and pick x up.

**Result: it lost on every op, so it ships off by default** (`OIL_XHS=<ops>|all` turns it on).
The kernel is bit-exact against quantize_x + the XQ8 GEMV, has no unbounded wait, and stays in as
a measured A/B path. Even a deliberately wrong version with no check at all (`XHS_RAW`) only
reaches about 1 % a token, and every correct version measured gives that back and more.

## What was built (`XHS`)

gemv_q4k.wgsl + new include gemv_q4k_xhs.wgsl; host in plan/ops_gemv.rs and the new
plan/ops_gemv_xq.rs (quantize_x moved there too, to keep files under 500 lines); knobs and the
ring schedule in kernels/tune.rs.

- **Producers.** The dispatch gets `np = ceil(K / 4 / WG)` extra workgroups at the lowest ids.
  Producer p runs quantize_x QX_VEC's code over vec4s `[p WG, (p + 1) WG)` (one vec4 a thread,
  block max and sums by shuffles, GNORM_IN's head sum through workgroup memory in vec4 order) and
  `atomicStore`s each int8 word `^ 0x80808080` and each scale word `^ 0xFFFFFFFF`, so no valid
  word is 0. Then it bumps the region's counter and zeroes the previous handshake's region.
- **Consumers** are the plain XQ8 kernel's workgroups, shifted up by `np`. Each thread issues its
  first pass of weight loads (`wt_load`, moved out of J1's include), waits for the counter
  (thread 0, bounded, `XHS_WAIT`), then reads x with plain vec4 loads and checks no word is 0.
- **Fallback.** A thread that saw a 0 sets a flag and keeps going; after the main loop it redoes
  all its tasks with x quantised in that thread (`xload_local`: two streaming passes over the
  block, QX_VEC's sums in its xor-tree order), so the answer is bit for bit the same whatever
  happened. No workgroup waits on another except the bounded counter poll, so there is no
  deadlock even if producers were never scheduled.
- **Ring and clearing.** One ring buffer per graph (`xhs ring`, 4 regions of 6400 words + 4 stat
  words, cleared at every request start through `Graph::reset`). The i-th XHS dispatch of the
  graph uses region `xhs_slot(i)`: the first uses region 3 and clears 0-2, the second uses 0 and
  clears 3, then dispatch i uses `(i - 1) mod 3` and clears dispatch i - 1's. Every region is
  cleared by a later dispatch than its last user (so a dispatch boundary has ended its readers)
  and before its next user, whatever the number of handshakes a token
  (`tune::tests::xhs_regions_are_cleared_between_uses` replays 2-11 a token for three tokens).
  Position parity is never used, so the benchmark re-running one position is safe.
- Host gate: a lone Q4_K group over int8 x, subgroups, K <= 16384, GNORM_IN with a head size a
  multiple of 32 (threads rounded up to whole heads). Default list empty; the default-on path
  would also need an NVIDIA discrete adapter (`Tune::nvidia`, new).

## Bit-exactness and soak

`tests/kernel_gemv_q4k.rs::gemv_q4k_xstage_matches_quantize_x_bit_for_bit` now also runs every
J1 case (all four 4B shapes, ragged rows, NR 1/2/4/8, 64-256 threads, an all-zero block, an
outlier) as six chained handshakes with the engine's region schedule, alternating two inputs so
a stale word would show, and once with no producers at all (every block from the fallback). All
bit for bit.

`tests/kernel_gemv_q4k_xhs.rs` (ignored by default): a soak of chained handshakes, 64 a submit,
each into its own y, alternating inputs, every y compared bit for bit:

| op | handshakes | wrong | waits timed out | blocks quantised locally |
|---|---:|---:|---:|---:|
| `ffn_gate_up` | 1,024,000 | 0 | 0 | 0 |
| `qkv_z_beta_alpha` | 256,000 | 0 | 0 | 0 |
| `ssm_out` | 1,024,000 (+256,000) | 0 | 0 | 0 |
| `ffn_down` | 1,024,000 (+256,000) | 0 | 0 | 0 (8,448 in the first 256,000) |

3.6 million handshakes, none wrong and no wait timed out. The 8,448 local blocks in one
`ffn_down` run are the counter racing the data (it is bumped without a barrier, as a hint): a few
threads saw a word still in flight and redid their tasks locally, bit for bit. They cost time
only. The soak asserts no wrong result and no timed-out wait, and prints the local count.

## Chain timing (µs a dispatch, 64 chained dispatches into one y, best of 5)

`gemv_q4k_xhs_chain_timing`: "qx+gemv" is today's pair, "gemv only" the XQ8 GEMV with x already
quantised (the floor a perfect handshake would approach).

Clean run at 01:25 (bind groups made outside the timed loop, so it is GPU-bound; an earlier run
that built them inside was CPU-bound while other lanes compiled, and swung 2-3x):

| op | qx+gemv | XHS | gemv only | XHS - qx+gemv | `XHS_RAW`, no wait (wrong) |
|---|---:|---:|---:|---:|---:|
| `ffn_gate_up` | 36.9-38.3 | 44.7-45.4 | 36.5-37.2 | +6.4 to +8.3 | 37.8 |
| `qkv_z_beta_alpha` | 23.8-25.0 | 26.9-28.0 | 22.5-22.9 | +2.9 to +3.3 | 24.2 |
| `ssm_out` | 12.4-12.7 | 14.2-14.4 | 8.3 | +1.5 to +2.0 | 9.8 |
| `ffn_down` | 20.1 | 21.5-22.0 | 18.4 | +1.3 to +1.9 | 19.0 |

Without the counter wait (`OIL_XHS_WAIT=0`) the L1 poisoning below takes over: 54.8, 91.4, 136.1
and 65.7 µs. Zero waits timed out and zero blocks fell back in every timed XHS run with the wait.

The dispatch boundary the handshake removes is worth qx+gemv minus gemv only: about 1 µs on
`ffn_gate_up`, 1.3-2.1 on `qkv_z_beta_alpha`, 4.1-4.4 on `ssm_out` and 1.7 on `ffn_down`. The
producers alone (`XHS_RAW`: no wait, no check, wrong whenever x is late) already eat most of it
on the K = 2560 ops, so the ceiling for this design on the 4B is about 0 x 56 + 2.7 µs x 24 +
1.1 µs x 16 ≈ 80 µs a token (1.7 %), before paying for any check.

## Per-op profile and end to end

`profile_decode qwen3.5:4b --depth 2048 --peak 912 --bench`, 01:11-01:15, one sitting. The
timed columns carry the ~4 µs a dispatch the timestamps add, so removing a dispatch flatters
them; untimed tok/s (the single back-to-back figure, then the three bench runs) is what counts,
and the machine was loaded (other lanes compiling), so single runs swing.

| config | dispatches | op's GEMV µs (timed) | base GEMV + its quantize_x | untimed tok/s | bench runs |
|---|---:|---:|---:|---:|---|
| off (base) | 301 | | | 211.0 | 214.4, 215.7, 215.4 |
| `ffn_gate_up` | 269 | 1566.6 | 1370.4 + 228.9 | 204.2 | 208.5, 147.3, 196.5 |
| `qkv_z_beta_alpha` | 277 | 1007.7 | 775.9 + 171.5 | 202.6 | 207.5, 208.2, 209.2 |
| `ssm_out` | 277 | 509.2 | 367.1 + 221.2 | 185.3 | 177.7, 198.3, 211.6 |
| `ffn_down` (Q4_K) | 285 | 418.3 | 367.3 + 118.5 | 186.7 | 215.7, 214.4, 215.3 |
| all four | 205 | 3550.9 | 2880.7 + 740.1 | 192.9 | 197.7, 196.2, 196.5 |
| off again | 301 | | | 212.6 | 217.1, 216.5, 216.5 |

In timed terms `ssm_out` and `ffn_down` gain 64-79 µs, but that is the timestamps they no
longer pay (24 and 16 x ~4 µs); untimed, `qkv_z_beta_alpha` and all four lose clearly and the
others are at best level with the base.

`oil bench qwen3.5:4b --runs 5`, decode tok/s, same binary, alternated 01:51-02:02 (CPU load
logged before each run; the two runs marked * started with other lanes compiling):

| config | round | d0 | d512 | d2048 |
|---|---|---|---|---|
| off (default) | 1 | 222.4 ± 0.9 | 217.3 ± 0.8 | 211.7 ± 0.5 |
| `OIL_XHS=ffn_down` | 1 | 218.2 ± 0.4 | 212.8 ± 0.4 | 186.4 ± 30.5 * |
| `OIL_XHS=ssm_out` | 1 | 187.7 ± 12.0 * | 209.6 ± 9.7 * | 210.2 ± 0.5 |
| `OIL_XHS=all` | 1 | 199.2 ± 0.4 | 194.8 ± 0.5 | 191.9 ± 0.9 |
| off (default) | 2 | 218.9 ± 0.3 | 215.1 ± 0.5 | 212.4 ± 0.6 |
| `OIL_XHS=ffn_down` | 2 | 217.3 ± 0.5 | 211.7 ± 0.6 | 209.4 ± 0.3 |
| `OIL_XHS=ssm_out` | 2 | 217.4 ± 0.1 | 212.9 ± 0.8 | 209.9 ± 0.9 |
| `OIL_XHS=all` | 2 | 198.2 ± 0.5 | 194.4 ± 0.5 | 191.2 ± 0.9 |

The two closest ops each lose 1.5-4 tok/s at every depth, and all four lose about 20 (9 %).
`graph_qwen35`'s 4B and 0.8B int8 decode-graph tests pass with `OIL_XHS=all` (the whole engine
path: ring, region schedule, request reset), as does every default test.

## What it cost, and why (in the order I hit it)

1. **atomicLoad for every x word: ~700 µs a dispatch.** The first version read every word with
   `atomicLoad`, as J1's note proposed. Atomics bypass L1, and all 9216 workgroups of
   `ffn_gate_up` read the same 960 words, so they queue at the L2 slices: `ffn_gate_up` went from
   43 to 700 µs a dispatch (21.5 tok/s with all four ops). Plain loads of the same ring (a second
   binding, `read_write`, aliasing it) are safe for a self-validating word: within the dispatch a
   location only holds 0 or the published value, and L1 starts the dispatch clean, so a non-zero
   plain read is the right value. That got `ffn_gate_up` to 2200 µs a token in the engine.
2. **A fallback inlined where the weights are in flight: ~15 µs a dispatch, never run.** With
   the local quantise (or an atomic re-read spin) in the same function as the prefetched weights,
   `ffn_gate_up` took 52-65 µs against 39 for qx+gemv, with zero fallbacks counted: the compiler
   sizes the kernel's registers for its fattest point, and occupancy drops. Moving the fallback
   after the main loop (a flag, then a per-thread redo, which is still bit for bit since each
   thread's partial sums depend only on its own x) and stopping the compiler unrolling it got
   that to ~45.
3. **No wait: early readers poison L1.** Without the counter, a consumer that reads x before the
   producers' stores land caches the zeros in its SM's L1, and every later workgroup on that SM
   hits them and falls back: `ssm_out` 141 µs, `ffn_down` 63 µs a dispatch, billions of local
   blocks in the timing run. `ffn_gate_up` itself never fell back (its producers win the race).
4. **The wait: 2-5 µs of producer-to-consumer latency.** Store, counter bump, the consumer's
   poll round trip and its barrier cost about what the dispatch boundary did. Dropping the
   producer's `storageBarrier` before the counter bump (the counter is only a hint; the words
   check themselves) saved 0.6-1.8 µs; polling the counter with atomics only (never plainly)
   made no difference.

So the handshake's latency through L2 is about the same as a dispatch boundary plus a tiny
quantize_x, the producers take slots from the GEMV, and a correct check costs registers. What
is left of the 96 removable dispatches is worth ~1 % at most, and nothing here reached it.

## Knobs

- `OIL_XHS=<ops>|all|none` (default none), `OIL_XHS_WAIT=0` (drop the counter wait; worse),
  `OIL_XHS_SPIN` (counter polls, default 4096), `OIL_XHS_STATS=1` (count timed-out waits and
  locally quantised blocks in the ring's last words).
- Test-only: `OIL_XHS_SOAK`, `OIL_XHS_SHAPES`, `OIL_XHS_DEFS` (e.g. `XHS_RAW`).
