#!/usr/bin/env python3
"""Make the quant reference fixtures for crates/omnis-lens-core/tests/quant_reference.rs (T018).

For each type the engine runs (F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K) this writes
`<TYPE>.blocks.bin` (raw GGUF block bytes) and `<TYPE>.f32.bin` (the expected dequantised values,
little-endian f32) into crates/omnis-lens-core/tests/fixtures/quant/.

The expected values come from gguf-py (`pip install gguf`), an independent implementation of
the ggml block layouts. F32/F16/BF16/Q8_0 blocks are made by quantising random data with gguf-py.
gguf-py cannot quantise the K types, so their blocks are random bytes (every packed scale bit
pattern gets exercised) with finite, modest f16 super-block scales, then dequantised by gguf-py.

Install gguf-py into a local venv, never globally:
    python -m venv .cache/venv && .cache/venv/Scripts/python -m pip install gguf numpy
    .cache/venv/Scripts/python -I scripts/fixtures/make-quant-fixtures.py
"""

import argparse
import pathlib

import numpy as np
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType as T
from gguf.quants import dequantize, quantize

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "crates" / "omnis-lens-core" / "tests" / "fixtures" / "quant"
SEED = 20261217


def f16_bytes(rng, n, lo, hi):
    return rng.uniform(lo, hi, n).astype(np.float16).view(np.uint8)


def k_blocks(rng, qtype, n_blocks):
    block, size = GGML_QUANT_SIZES[qtype]
    raw = rng.integers(0, 256, (n_blocks, size), dtype=np.uint8)
    if qtype in (T.Q4_K, T.Q5_K):
        # d and dmin are the first two f16s.
        raw[:, 0:2] = f16_bytes(rng, n_blocks, -0.02, 0.02).reshape(n_blocks, 2)
        raw[:, 2:4] = f16_bytes(rng, n_blocks, -0.02, 0.02).reshape(n_blocks, 2)
    elif qtype == T.Q6_K:
        # d is the last f16.
        raw[:, size - 2 : size] = f16_bytes(rng, n_blocks, -0.01, 0.01).reshape(n_blocks, 2)
    return raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    cases = {}
    n = 2 * 256  # weights for the float and Q8_0 cases
    x = (rng.standard_normal(n) * 2.0).astype(np.float32)
    x[:4] = [0.0, -0.0, 1e-8, -65504.0]
    cases[T.F32] = x.view(np.uint8)
    cases[T.F16] = x.astype(np.float16).view(np.uint8)
    cases[T.BF16] = quantize(x, T.BF16).reshape(-1)
    y = (rng.standard_normal(n) * 3.0).astype(np.float32)
    y[:32] = 0.0  # one all-zero block (d = 0)
    cases[T.Q8_0] = quantize(y, T.Q8_0).reshape(-1)
    for q in (T.Q4_K, T.Q5_K, T.Q6_K):
        cases[q] = k_blocks(rng, q, 6).reshape(-1)

    total = 0
    for q, blocks in cases.items():
        blocks = np.ascontiguousarray(blocks, dtype=np.uint8)
        expected = dequantize(blocks, q).astype(np.float32).reshape(-1)
        assert np.all(np.isfinite(expected)), q.name
        (a.out / f"{q.name}.blocks.bin").write_bytes(blocks.tobytes())
        (a.out / f"{q.name}.f32.bin").write_bytes(expected.astype("<f4").tobytes())
        total += blocks.nbytes + expected.nbytes
        print(f"{q.name}: {blocks.nbytes} block bytes, {expected.size} weights")
    print(f"total {total} bytes in {a.out}")


if __name__ == "__main__":
    main()
