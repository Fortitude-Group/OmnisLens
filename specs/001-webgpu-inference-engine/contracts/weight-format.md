# Contract: Weight File Format (`weights.bin` + manifest)

**Version:** 1.0.0. The `formatVersion` in the manifest is the contract; the engine
refuses an incompatible MAJOR (Constitution II). Produced by `scripts/convert.py`,
consumed by `src/engine/loader.ts`.

## Layout

```
weights.bin  (little-endian throughout)
┌───────────────────────────────────────────────────────────┐
│ MAGIC      8 bytes   ASCII "FOWGPU01"                       │
│ HEADER_LEN u32       byte length of the JSON manifest       │
│ MANIFEST   JSON      UTF-8, HEADER_LEN bytes (see below)    │
│ PAD        to align data section to 16 bytes                │
│ DATA       raw tensor bytes, concatenated at manifest offsets│
└───────────────────────────────────────────────────────────┘
```

The manifest may alternatively ship as a sidecar `manifest.json` (identical bytes) so
the loader can read config/tensor table cheaply before the big download; the demo uses
the sidecar to show total size and validate before fetching `weights.bin`.

## Manifest schema

```jsonc
{
  "formatVersion": "1.0.0",
  "quant": "int4-g32-sym",            // or "fp16" for the reference build
  "config": { /* ModelConfig, verbatim from source config.json */ },
  "tensors": [
    {
      "name": "model.embed_tokens.weight",   // also serves as lm_head (tied)
      "shape": [151936, 896],
      "dtype": "int4-g32",                    // "fp16" | "f32" for 1-D params
      "dataOffset": 0,                        // 16-byte aligned
      "dataBytes": 68091904,                  // 151936*896*0.5
      "scaleOffset": 68091904,                // int4 only
      "scaleBytes": 8511488,                  // (151936*896/32)*2  (fp16 scales)
      "groupSize": 32
    }
    // … every weight the graph needs, canonical names
  ]
}
```

## int4-g32-sym encoding

- Quantise along the **K (input) dimension**, groups of **32** contiguous weights.
- Per group: symmetric, no zero-point. `scale = max(|w|)/7` (fp16, `0` scale → store `0`).
  Quantised level `q = clamp(round(w/scale), -8, 7)`.
- **Storage (pinned so the packer and the WGSL unpacker cannot disagree):** store the
  **unsigned** nibble `u4 = q + 8` (range 0..15). Within each byte, the **low nibble
  (bits 0–3) holds the even-index weight**, the **high nibble (bits 4–7) the odd-index
  weight**; i.e. `byte = u4[2i] | (u4[2i+1] << 4)`. A group of 32 weights = **16 payload
  bytes**, immediately preceded/indexed by **one fp16 scale**.
- **Dequant** (in-kernel, inside the matmul accumulation loop — weights never
  materialised as fp16): `w ≈ (u4 - 8) * scale`.
- 1-D tensors (RMSNorm weights, QKV biases) are **not** quantised — stored `fp16`.

## Invariants (loader asserts; tests cover)

- MAGIC matches; `formatVersion` MAJOR supported.
- Every int4 tensor's K dim % 32 == 0; `scaleBytes == (numel/32)*2`.
- `dataOffset` 16-byte aligned; regions non-overlapping and within file length.
- Tied embedding present exactly once; no separate `lm_head.weight`.
- No tensor requires a binding view > `maxStorageBufferBindingSize`; else the loader
  splits along rows (research R4) — the split is internal, not a format change.

## Two builds

| Build | quant | Size | Purpose |
|---|---|---|---|
| shipping | `int4-g32-sym` | ~280 MB | the demo download (HF Hub, commit-pinned) |
| reference | `fp16` | ~988 MB | test fixture only — the correctness oracle's engine-side input (research R3) |
