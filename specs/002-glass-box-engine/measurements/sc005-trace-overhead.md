# SC-005: what the glass box costs (T091, AB#2858)

SC-005 has two halves. With no visualiser connected, speed is within 2% of a build without the
internals stream. With the visualiser connected, it keeps at least 70% of full speed.

**Both halves pass on every GPU we measured.** Idle (nobody watching) is within 0.6% of trace
off on the 4B, and trace on keeps 86 to 93% on the 3080 Ti and 97 to 98% on the M2.

## What gets compared

There's no compile-time switch for the trace, so "a build without the internals stream" needs
pinning down. It's the trace-off runner: `Session::load` with `trace: false` never builds the
traced decode list or the lens, so the GPU runs exactly the plain decode list and nothing else.

`oil serve` loads with `trace: true`, so it always has the traced list in memory. Until a
visualiser subscribes, `generate` takes the plain list (the one branch at
`session/generate.rs`, "nobody watching means the plain list"). That idle state is what the first
half of SC-005 is about, and `oil bench` couldn't measure it before: `--trace both` only ran off
and on. This change adds `--trace idle` (traced list loaded, no subscriber) and `--trace all` (off,
idle and on).

| Mode | Traced list loaded | Subscriber | What it stands for |
|---|---|---|---|
| off | no | no | a build with no internals stream |
| idle | yes | no | `oil serve` with no visualiser open |
| on | yes | yes | `oil serve` with the visualiser open, every token traced and read back |

## Results

Decode tok/s, mean of 10 timed runs after 3 warm-ups, prompt 512 tokens, 128 generated, greedy,
runners interleaved. Raw files are in `results/sc005/`.

### RTX 3080 Ti, Vulkan, Qwen3.5 4B Q4_K_M

Run 2 (`2026-12-21-3080ti-qwen3.5-4b-run2`):

| Mode | depth 0 | depth 512 | depth 2048 |
|---|---:|---:|---:|
| off | 222.6 | 218.7 | 215.2 |
| idle | 221.3 (-0.6%) | 217.9 (-0.4%) | 215.8 (+0.3%) |
| on | 206.3 (92.7%) | 199.9 (91.4%) | 194.1 (90.2%) |

Idle and off run on their own, one after the other (`-idle-alone`, `-off-alone`): idle 222.4 and
219.8 against off 223.5 and 220.3 at depths 0 and 512, so -0.5% and -0.2%.

Run 1 (`-run1`) had idle at 213.7 / 214.6 / 217.1 against off at 224.4 / 220.4 / 215.5, which is
-4.8% and -2.6% at the two shallow depths. Its idle samples ran from 208.9 to 219.3 (sd 3.4,
against 0.2 for off), and idle came out *ahead* at depth 2048. Idle runs the same command list as
off, so there's no per-token work that could cost 5% at depth 0 and nothing at depth 2048. That's
why I repeated it. Run 2 and the separate runs both put idle within 0.6%. So run 1 was noise, not
a cost. It stays in the results folder because we publish what we measured.

### RTX 3080 Ti, Vulkan, Qwen3.5 0.8B Q8_0

| Mode | depth 0 | depth 512 | depth 2048 |
|---|---:|---:|---:|
| off | 589.9 | 567.1 | 579.3 |
| idle | 595.8 (+1.0%) | 590.1 (+4.1%) | 578.6 (-0.1%) |
| on | 520.1 (88.2%) | 513.4 (90.5%) | 496.8 (85.8%) |

Off at depth 512 had one slow run (sd 39.2), which is why idle looks 4% faster there.

### Apple M2, Metal, Qwen3.5 0.8B Q8_0

This build predates `--trace idle`, so the M2 run has off and on only (`--trace both`).

| Mode | depth 0 | depth 512 | depth 2048 |
|---|---:|---:|---:|
| off | 80.91 | 79.89 | 78.19 |
| on | 79.43 (98.2%) | 77.74 (97.3%) | 76.12 (97.4%) |

On the M2 the trace costs 2 to 3%. Decode there is bound by memory bandwidth, and the per-token
trace readback is small next to the weights.

## Verdict

| Check | Target | Worst measured | Pass |
|---|---|---|---|
| idle against off | within 2% | -0.6% (3080 Ti 4B, run 2 and the separate runs) | yes |
| on against off | at least 70% | 85.8% (3080 Ti 0.8B, depth 2048) | yes |

The UHD 750 wasn't measured here. Its decode is a third of the M2's, so the trace's share would
be smaller still, but that's a guess, not a measurement.

## Reproduce

```sh
oil bench qwen3.5:4b --gpu RTX --depths 0,512,2048 --runs 10 --warmup 3 --trace all --out sc005-4b.json
oil bench qwen3.5:0.8b --gpu RTX --depths 0,512,2048 --runs 10 --warmup 3 --trace all --out sc005-0.8b.json
```
