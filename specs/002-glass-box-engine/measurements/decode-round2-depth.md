# Decode round 2: depth scaling and the mixers (lane G)

RTX 3080 Ti, Vulkan, 2026-12-20. Qwen3.5 0.8B (Hq 8, Hkv 2, HD 256, GDN hv 16) and 4B (Hq 16,
Hkv 4, HD 256, GDN hv 32). Target: 0.8B ≥ 545 and 4B ≥ 222 decode tok/s at d0, d512 and d2048.

`oil bench` sizes the cache at max_ctx = 2704, prefills `depth`, times pp512, then tg128, so decode
sits at positions depth+512 to depth+640. Profiles use `--ctx 2704 --depth 576` (bench d0) and
`--depth 2560` (bench d2048, as near as the profile's warm-up allows).

## Why the 0.8B is slower at d0 than at d512

It's the clocks, not the kernels. nvidia-smi during a bench shows the SM clock at 210 MHz during
the harness's 5 s cooldown before every OmnisLens run, ramping 1665, 1815, 1950 MHz over about half
a second of load. A d0 run (512-token prefill plus 128 tokens) lasts about 0.3 s, so most of its
decode runs on a ramping clock; d512 and d2048 runs prefill longer first. With warm clocks
(`profile_decode --bench`, `Session::bench` back to back) the same build decodes 546 tok/s at the
d0 positions, 542 at d512's and 531 at 2560. In one oil bench the d0 cell read 511.0 ± 36.2
against 537.7 ± 1.9 at d512: the spread is the tell.

llama.cpp's runner calls llama-bench once with all reps back to back after its own warm-up, no
sleeps. Our case also attends over 512 more positions than llama-bench's tg128 @ d, because pp512
and tg128 run in one case. Both are harness changes, so they're a request to the lead.

## What changed

1. **16-byte KV loads in the attention partial (`V16`, HD 256 with subgroups).** Keys: four
   16-byte blocks loaded before any is used. Values: the cache is read as `vec4<u32>` (8 halves),
   one thread per 8 dims of a group of 8 positions, eight constant-indexed accumulators, four
   positions loaded per step with clamped indices instead of branches, then a subgroup shuffle
   reduction over the 8 position groups. No shared-memory V pass. hd64 (Qwen2) keeps the old path.
   `OIL_NO_FUSE=attn_v16` brings it back for HD 256.
2. **Chunk target 32 workgroups under V16** (was 128). With 16-byte loads a long chunk costs little
   more than a short one, and fewer chunks means less for the combine to read.
3. **`gated_delta_net decode_lb`**: each subgroup sums the q and k squares itself and each thread
   reads its own q/k rows from global memory, so the kernel needs two barriers instead of five.
   `OIL_NO_FUSE=gdn_lb` brings back `decode`.

## Kernel timings

Attention alone, ctx 4096, GPU timestamps, partial µs for chunks 64 / 128 / 256:

| shape | before | after |
|---|---|---|
| 0.8B 8:2 hd256 | 23.5 / 36.0 / 64.7 | 17.0 / 16.4 / 19.1 |
| 4B 16:4 hd256 | 31.3 / 40.8 / 66.1 | 30.4 / 26.0 / 25.5 |
| Qwen2.5 14:2 hd64 | 8.9 (64) | 10.6 / 10.1 / 13.4 |

Chunk target sweep with V16, untimed µs a token at depth 2560: 4B 4911 (16), 4867 (32), 4913 (64),
4924 (128). 0.8B 1911 (chunk 256), 1892 (128), 1898 (64), 1940 (32). At depth 576 all tie.

GDN alone (`gdn_decode_timing`, 24 distinct states, wall time, µs a layer): `decode` 7.8 (hv 16)
and 9.9 (hv 32) against a read-and-write copy floor of 5.3 and 7.4. Standalone, `decode_lb`
measured slower (14.5 / 25.0 against 10.2 / 12.1 in the same run), but in the real decode graph it
wins (below). I trust the graph: the standalone loop binds the same qkv for every layer.

## Per op in the decode graph

`profile_decode`, same binary, `OIL_NO_FUSE=attn_v16,gdn_lb` (old paths, chunk target 128) against
the new defaults. Timed µs a token; untimed is the back-to-back total.

| | 4B d576 old | new | 4B d2560 old | new | 0.8B d576 old | new | 0.8B d2560 old | new |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| attention partial | 146.7 | 122.6 | 243.0 | 199.4 | 106.7 | 80.1 | 124.9 | 108.3 |
| attention combine | 76.3 | 74.0 | 84.0 | 75.1 | 55.0 | 54.4 | 69.7 | 56.0 |
| gated_delta_net | 311.1 | 294.2 | 311.5 | 293.9 | 188.8 | 177.3 | 190.0 | 177.9 |
| **untimed total** | 4792.0 | **4754.8** | 4897.6 | **4858.5** | 1869.2 | **1837.2** | 1906.8 | **1872.4** |

The 4B's depth cost (d576 to d2560) went from 106 µs to 104 µs a token; the partial now streams the
extra 2000 positions at about 690 GB/s, close to the card's bandwidth, so what remains of the fade
is the KV bytes themselves. The 4B is ~4.76 ms a token at d0; 222 tok/s needs 4.50 ms, and the
remaining 0.26 ms isn't in the mixers: the GEMVs are 85% of the token.

## What lost

- **Merging the chunks in the last workgroup (no combine dispatch).** A device-scope fence,
  an arrival counter and the merge in the last workgroup to arrive. In the graph: 4B d576 4827.9
  against 4774.6 µs, d2560 5064.9 against 4975.1; 0.8B 1899.4 against 1882.8 and 2036.1 against
  1935.3. The combine's cost is the dependency, not the work. Removed.
- **Dynamic-lane stores into a storage `vec4` (`buf[i/4][i%4] = x`)** were catastrophically slow
  through naga on NVIDIA (the partial went to 786 µs a token). Scalar stores fixed it.
- **Private arrays indexed by a loop variable** for the V accumulators (KU/VU 4): the partial went
  to 502 µs at 4B d2560. Constant indices and explicit unrolling fixed it.
- **Eight loads a step instead of four** in K and V: no better (4B 4797.9 / 4886.4 µs at d576 /
  d2560, 0.8B 1874.5 at d2560, within noise of four loads in a separate run). Dropped.
- **Unconditional 8-way key unroll** regressed hd64 from 8.9 to 31.7 µs, hence the `V16` gate.

## Bench

`oil bench qwen3.5:0.8b qwen3.5:4b --runs 5 --against llamacpp:cuda`, one session, decode tok/s:

| | d0 | d512 | d2048 |
|---|---:|---:|---:|
| 0.8B OmnisLens | 469.7 ± 83.4 | 545.1 ± 0.4 | 548.2 ± 0.6 |
| 0.8B llama.cpp CUDA | 470.8 ± 7.4 | 480.7 ± 13.7 | 473.1 ± 10.9 |
| 4B OmnisLens | 213.8 ± 0.6 | 210.7 ± 0.8 | 206.1 ± 0.2 |
| 4B llama.cpp CUDA | 190.6 ± 1.2 | 193.1 ± 0.9 | 190.3 ± 0.9 |

Round-2 baseline was 0.8B 518.5 / 533.2 / 533.0 and 4B 211.5 / 209.2 / 203.0. The 0.8B d0 samples
were 530, 526, 528, 348, 417: the last two are the cold-clock effect above, not the kernels. A
second bench of the 0.8B alone gave d0 530.2 ± 0.7 and d2048 547.0 ± 1.3 with trace off, and
468.1 / 475.5 with trace on (88% and 87%).
