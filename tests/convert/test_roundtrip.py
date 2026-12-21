"""Round-trip tests for scripts/convert.py (task T008).

Generates a small SYNTHETIC checkpoint (tiny config.json + hand-written
safetensors shard, no network, no real model), runs the converter, and
checks the manifest invariants + int4/fp16 numeric round-trip contracts
from specs/001-webgpu-inference-engine/contracts/weight-format.md.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import convert  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic checkpoint generation (hand-rolled safetensors writer -- mirrors
# the container format convert.py's SafetensorsFile reads)
# ---------------------------------------------------------------------------


def _fp32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    bf16 = (u32 >> 16).astype("<u2")
    return bf16.tobytes()


def _bf16_roundtrip_fp32(arr: np.ndarray) -> np.ndarray:
    """What convert.py will read back for a tensor stored as BF16."""
    raw = _fp32_to_bf16_bytes(arr)
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(arr.shape).copy()


def _fp16_roundtrip_fp32(arr: np.ndarray) -> np.ndarray:
    """What convert.py will read back for a tensor stored as F16."""
    return arr.astype(np.float16).astype(np.float32)


SYNTHETIC_CONFIG = {
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "intermediate_size": 128,
    "vocab_size": 64,
    "max_position_embeddings": 512,
    "rope_theta": 1000000.0,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": True,
    "eos_token_id": 63,
}


def _write_synthetic_model(model_dir: Path, seed: int = 0) -> dict[str, np.ndarray]:
    """Writes config.json + a synthetic .safetensors shard into model_dir.

    Matmul weights are stored as BF16 (matching real Qwen2.5 checkpoints);
    norm/bias 1-D tensors are stored as F16 -- exercising both source dtypes
    convert.py must handle. Returns {tensor_name: expected_fp32_after_read}
    i.e. the value convert.py's reader will actually produce for each tensor,
    which is what round-trip assertions must be checked against.
    """
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(SYNTHETIC_CONFIG), encoding="utf-8")

    rng = np.random.default_rng(seed)
    cfg = SYNTHETIC_CONFIG
    hidden = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    kv_heads = cfg["num_key_value_heads"]
    head_dim = hidden // heads
    kv_width = kv_heads * head_dim
    intermediate = cfg["intermediate_size"]
    vocab = cfg["vocab_size"]

    raw_fp32: dict[str, np.ndarray] = {}
    dtype_of: dict[str, str] = {}

    def add(name, shape, dtype_str):
        arr = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)
        raw_fp32[name] = arr
        dtype_of[name] = dtype_str

    add("model.embed_tokens.weight", (vocab, hidden), "BF16")
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        add(p + "input_layernorm.weight", (hidden,), "F16")
        add(p + "self_attn.q_proj.weight", (hidden, hidden), "BF16")
        add(p + "self_attn.q_proj.bias", (hidden,), "F16")
        add(p + "self_attn.k_proj.weight", (kv_width, hidden), "BF16")
        add(p + "self_attn.k_proj.bias", (kv_width,), "F16")
        add(p + "self_attn.v_proj.weight", (kv_width, hidden), "BF16")
        add(p + "self_attn.v_proj.bias", (kv_width,), "F16")
        add(p + "self_attn.o_proj.weight", (hidden, hidden), "BF16")
        add(p + "post_attention_layernorm.weight", (hidden,), "F16")
        add(p + "mlp.gate_proj.weight", (intermediate, hidden), "BF16")
        add(p + "mlp.up_proj.weight", (intermediate, hidden), "BF16")
        add(p + "mlp.down_proj.weight", (hidden, intermediate), "BF16")
    add("model.norm.weight", (hidden,), "F16")

    # Serialize as one safetensors shard.
    header = {}
    data_chunks = []
    cursor = 0
    for name, arr in raw_fp32.items():
        dtype_str = dtype_of[name]
        if dtype_str == "BF16":
            chunk = _fp32_to_bf16_bytes(arr)
        elif dtype_str == "F16":
            chunk = arr.astype("<f2").tobytes()
        else:
            raise AssertionError(dtype_str)
        start = cursor
        end = cursor + len(chunk)
        header[name] = {"dtype": dtype_str, "shape": list(arr.shape), "data_offsets": [start, end]}
        data_chunks.append(chunk)
        cursor = end

    header_bytes = json.dumps(header).encode("utf-8")
    with open(model_dir / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in data_chunks:
            f.write(chunk)

    expected_fp32 = {}
    for name, arr in raw_fp32.items():
        if dtype_of[name] == "BF16":
            expected_fp32[name] = _bf16_roundtrip_fp32(arr)
        else:
            expected_fp32[name] = _fp16_roundtrip_fp32(arr)
    return expected_fp32


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    model_dir = tmp_path_factory.mktemp("model")
    out_dir = tmp_path_factory.mktemp("out")
    expected_fp32 = _write_synthetic_model(model_dir)
    result = convert.convert(str(model_dir), str(out_dir))
    return {
        "out_dir": out_dir,
        "expected_fp32": expected_fp32,
        "result": result,
    }


# ---------------------------------------------------------------------------
# Manifest invariants
# ---------------------------------------------------------------------------


def test_int4_manifest_invariants(converted):
    manifest, data = convert.read_weights_file(converted["out_dir"] / "weights.int4.bin")

    assert manifest["formatVersion"] == "1.0.0"
    assert manifest["quant"] == "int4-g32-sym"

    tensors = manifest["tensors"]
    int4_tensors = [t for t in tensors if t["dtype"] == "int4-g32"]
    assert int4_tensors, "expected at least one int4-g32 tensor"

    for t in int4_tensors:
        k = t["shape"][-1]
        numel = 1
        for d in t["shape"]:
            numel *= d
        assert k % 32 == 0, f"{t['name']}: K dim {k} not a multiple of 32"
        assert t["scaleBytes"] == (numel // 32) * 2, f"{t['name']}: scaleBytes mismatch"
        assert t["dataBytes"] == numel // 2, f"{t['name']}: dataBytes mismatch"
        assert t["groupSize"] == 32

    # dataOffset 16-byte aligned for every tensor.
    for t in tensors:
        assert t["dataOffset"] % 16 == 0, f"{t['name']}: dataOffset not 16-byte aligned"
        if "scaleOffset" in t:
            assert t["scaleOffset"] % 16 == 0, f"{t['name']}: scaleOffset not 16-byte aligned"

    # Regions non-overlapping and within file length.
    regions = []
    for t in tensors:
        regions.append((t["dataOffset"], t["dataBytes"]))
        if "scaleOffset" in t:
            regions.append((t["scaleOffset"], t["scaleBytes"]))
    regions.sort()
    prev_end = 0
    for offset, length in regions:
        assert offset >= prev_end, f"overlapping region at offset {offset}"
        prev_end = offset + length
    assert prev_end <= len(data)

    # Tied embedding present exactly once; no separate lm_head.
    embed_names = [t["name"] for t in tensors if "embed_tokens" in t["name"]]
    assert embed_names == ["model.embed_tokens.weight"]
    lm_head_names = [t["name"] for t in tensors if "lm_head" in t["name"]]
    assert lm_head_names == []


def test_manifest_json_sidecar_matches_embedded(converted):
    sidecar_bytes = (converted["out_dir"] / "manifest.json").read_bytes()
    with open(converted["out_dir"] / "weights.int4.bin", "rb") as f:
        magic = f.read(8)
        assert magic == convert.MAGIC
        (header_len,) = struct.unpack("<I", f.read(4))
        embedded_bytes = f.read(header_len)
    assert sidecar_bytes == embedded_bytes


def test_model_config_pinned_from_source(converted):
    manifest, _ = convert.read_weights_file(converted["out_dir"] / "weights.int4.bin")
    cfg = manifest["config"]
    assert cfg["hiddenSize"] == SYNTHETIC_CONFIG["hidden_size"]
    assert cfg["numLayers"] == SYNTHETIC_CONFIG["num_hidden_layers"]
    assert cfg["numHeads"] == SYNTHETIC_CONFIG["num_attention_heads"]
    assert cfg["numKVHeads"] == SYNTHETIC_CONFIG["num_key_value_heads"]
    assert cfg["headDim"] == SYNTHETIC_CONFIG["hidden_size"] // SYNTHETIC_CONFIG["num_attention_heads"]
    assert cfg["intermediateSize"] == SYNTHETIC_CONFIG["intermediate_size"]
    assert cfg["vocabSize"] == SYNTHETIC_CONFIG["vocab_size"]
    assert cfg["maxContext"] == SYNTHETIC_CONFIG["max_position_embeddings"]
    assert cfg["ropeTheta"] == SYNTHETIC_CONFIG["rope_theta"]
    assert cfg["rmsNormEps"] == SYNTHETIC_CONFIG["rms_norm_eps"]
    assert cfg["tiedEmbeddings"] is True
    assert cfg["eosTokenId"] == SYNTHETIC_CONFIG["eos_token_id"]
    assert cfg["qkvBias"] is True  # synthetic model has q/k/v biases


# ---------------------------------------------------------------------------
# int4 dequant round-trip error bound
# ---------------------------------------------------------------------------


def test_int4_dequant_error_within_group_scale(converted):
    manifest, data = convert.read_weights_file(converted["out_dir"] / "weights.int4.bin")
    expected_fp32 = converted["expected_fp32"]

    int4_tensors = [t for t in manifest["tensors"] if t["dtype"] == "int4-g32"]
    assert int4_tensors

    for t in int4_tensors:
        shape = t["shape"]
        numel = 1
        for d in shape:
            numel *= d
        num_groups = numel // 32

        packed = np.frombuffer(data, dtype=np.uint8, count=t["dataBytes"], offset=t["dataOffset"])
        packed = packed.reshape(num_groups, 16)
        scales = np.frombuffer(data, dtype="<f2", count=num_groups, offset=t["scaleOffset"]).astype(np.float32)

        low = (packed & 0x0F).astype(np.int16)
        high = ((packed >> 4) & 0x0F).astype(np.int16)
        u4 = np.empty((num_groups, 32), dtype=np.int16)
        u4[:, 0::2] = low
        u4[:, 1::2] = high

        # Exactly the WGSL kernel's dequant: w ~= (u4 - 8) * scale.
        dequant = (u4.astype(np.float32) - 8.0) * scales[:, None]
        dequant_flat = dequant.reshape(-1)

        original = expected_fp32[t["name"]].reshape(-1)
        assert original.shape == dequant_flat.shape

        original_groups = original.reshape(num_groups, 32)
        err_groups = np.abs(dequant.reshape(num_groups, 32) - original_groups)

        # Per-group bound: max-abs error <= that group's scale (== max(|w|)/7,
        # fp16-rounded). Small epsilon absorbs float32/float16 composition noise.
        bound = scales + 1e-4 * np.maximum(scales, 1e-8)
        max_err_per_group = err_groups.max(axis=1)
        assert np.all(max_err_per_group <= bound), (
            f"{t['name']}: max group error {max_err_per_group.max()} exceeds scale bound"
        )


def test_int4_pack_nibble_order_low_is_even_index(converted):
    """Byte-level check: low nibble = even-index weight, high nibble = odd-index.

    Construct one group of 32 weights whose max-abs element is exactly 7, so
    scale == 1.0 exactly (fp16-exact) and every quantised level is an exact
    integer with no rounding ambiguity -- makes the packed byte value fully
    predictable, then manually unpack it.
    """
    levels = np.zeros(32, dtype=np.float32)
    levels[0] = 3.0   # even index -> low nibble
    levels[1] = -5.0  # odd index -> high nibble
    levels[31] = 7.0  # sets max(|w|) == 7 -> scale == 7/7 == 1.0 exactly

    weight_2d = levels.reshape(1, 32)
    packed, scale_bytes = convert.pack_int4_group32(weight_2d)

    scale = np.frombuffer(scale_bytes, dtype="<f2")[0]
    assert float(scale) == 1.0

    byte0 = packed[0]
    low_nibble = byte0 & 0x0F
    high_nibble = (byte0 >> 4) & 0x0F

    expected_u4_index0 = int(3.0 / 1.0) + 8  # = 11
    expected_u4_index1 = int(-5.0 / 1.0) + 8  # = 3

    assert low_nibble == expected_u4_index0, "low nibble must hold the even-index (index 0) weight"
    assert high_nibble == expected_u4_index1, "high nibble must hold the odd-index (index 1) weight"


# ---------------------------------------------------------------------------
# fp16 reference build
# ---------------------------------------------------------------------------


def test_fp16_build_roundtrips_within_fp16_precision(converted):
    manifest, data = convert.read_weights_file(converted["out_dir"] / "weights.fp16.bin")
    expected_fp32 = converted["expected_fp32"]

    assert manifest["quant"] == "fp16"
    assert all(t["dtype"] == "fp16" for t in manifest["tensors"])

    for t in manifest["tensors"]:
        numel = 1
        for d in t["shape"]:
            numel *= d
        raw = np.frombuffer(data, dtype="<f2", count=numel, offset=t["dataOffset"]).astype(np.float32)
        raw = raw.reshape(t["shape"])

        original = expected_fp32[t["name"]]
        # Storage is a plain fp16 cast of the already-fp32 source value, so
        # this must be an exact (bit-for-bit) round-trip through fp16.
        expected_stored = original.astype(np.float16).astype(np.float32)
        np.testing.assert_array_equal(raw, expected_stored)


def test_fp16_build_has_no_separate_lm_head_and_tied_embedding_once(converted):
    manifest, _ = convert.read_weights_file(converted["out_dir"] / "weights.fp16.bin")
    names = [t["name"] for t in manifest["tensors"]]
    assert names.count("model.embed_tokens.weight") == 1
    assert not any("lm_head" in n for n in names)
