# Attention steering visualisation (design note)

The idea: show, live, which earlier tokens the model leans on to produce each word
it generates. Change a word in the prompt, watch the attention move and the output
change with it. This makes "the prompt steers the output" a thing you can see rather
than a thing I assert on a slide. It's the attnscope / prompt-linter idea (R&D #3)
fused into the running engine, and the engine already computes the numbers.

## Why it's cheap to add

The attention kernel already computes, for every generated token and every head, a
softmax weight over all earlier tokens. Today it uses those weights to blend the
values and then discards them. To visualise, we keep them.

The hot path (online/flash softmax) never materialises the full weight row, so we
don't touch it. Instead we add a small, separate, on-demand kernel that computes the
full `[query, key]` softmax weights for one chosen layer (or an average) and writes
them out. It runs only when the view is on, and only for the tokens we're showing,
so it never slows normal generation.

## Pieces to build

1. **`attention_weights.wgsl`** (new kernel). Same maths as `attention.wgsl` up to
   the softmax, but instead of blending values it writes the normalised weights:
   output shape `[nQ, nKV]` for a chosen head or head-average, chosen layer. Non-fused
   (two passes: max then normalise), because clarity beats speed here and it's off
   the hot path.

2. **Engine hook.** An opt-in flag on `generate` (e.g. `captureAttention: { layer }`).
   When set, after each decode step the engine runs `attention_weights` for the newest
   query position over the whole context so far, reads back one row of `nKV` floats,
   and attaches it to the yielded `Token` as `attention: number[]` (weight per prior
   token). One small readback per generated token, only when the view is on.

3. **UI: the animation.** Render the prompt (and generated text) as token chips. As
   each new word streams in, colour the earlier chips by the attention weight that
   produced it: brightest = most attended. A short fade between tokens gives the
   animation. A layer slider (0 to 23) lets you watch attention sharpen through depth.

4. **The steering demo.** Two runs side by side, same prompt with one word changed
   (for example "simply" versus "rigorously"). Show the attention landing on the
   changed word and the two answers diverging. This is the money shot for the talk.

## Honest caveats to keep on screen

- This model has 2 KV heads and 24 layers. It's a small window. Big models attend in
  richer ways across many heads. Say so.
- Attention weight is not the same as causal importance. A token can be attended to
  and still not change the output. The prompt-linter work pairs attention with
  ablation for exactly this reason. The live view shows attention, which is the
  honest, mechanistic thing, and we label it as that.

## Rough effort

The kernel and engine hook are a day. The UI animation is where the polish goes, and
where "best visualisation tool in the universe" is earned or lost. Worth doing
properly, because it's the bit nobody else has: attention, live, on a model running
on kernels you can read, with the prompt right there to poke at.
