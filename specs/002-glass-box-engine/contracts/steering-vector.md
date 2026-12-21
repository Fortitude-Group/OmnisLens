# Contract: steering-vector file

**Version**: 1.0.0. Each vector is a pair of files in `steering/<model-slug>/`, sharing one name:
`<name>.safetensors` and `<name>.json`.

## `<name>.safetensors`

One tensor, `vector`, f32, shape `[hidden]`.

## `<name>.json`

```json
{
  "schema": "omnis-lens/steering@1.0.0",
  "id": "formal-casual",
  "name": "Formal ↔ casual",
  "description": "Positive makes replies more formal; negative makes them chattier.",
  "layer": 12,
  "range": [-6.0, 6.0],
  "recommended": 3.0,
  "model": { "arch": "qwen35", "hidden": 2560, "n_layers": 32, "fingerprint": "sha256:…" },
  "method": "CAA mean difference",
  "pairs_file": "pairs/formal-casual.jsonl",
  "pairs": 200,
  "created_by": "oil steer compute 0.1.0"
}
```

## Rules

- The fingerprint is the hash of the model's architecture, its shapes and its `token_embd` bytes.
  A mismatch refuses the vector with a message (data-model SteeringControl).
- Strength 0 applies nothing, so output is exactly the same as with no steering (FR-016). Tested
  with greedy token equality.
- `range` is enforced by the server, and the visualiser shows the range and the current value.
- Pair files (`{"positive": "...", "negative": "..."}` per line) stay in the repo, so anyone can
  rebuild any shipped vector.

## Version notes

- **1.0.0** (current). The first published version of the steering-vector file pair
  (`<name>.safetensors` and `<name>.json`) and its fingerprint check against the model. A change to
  the tensor layout or to the fingerprint rule is MAJOR. Extra optional JSON fields are MINOR.
