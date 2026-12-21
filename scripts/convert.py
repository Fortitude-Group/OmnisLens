"""Offline weight-conversion pipeline (tasks T006-T007).

Reads a Qwen2.5-0.5B-style HF checkpoint (safetensors + config.json), pins a
ModelConfig from the source config.json (data-model.md ss1), and emits two
weight builds per contracts/weight-format.md:

    weights.int4.bin   int4 group-32 symmetric quantised matmul weights
                        (the ~280MB shipping build)
    weights.fp16.bin   every weight stored plain fp16, unquantised
                        (the correctness-oracle reference build, research R3)

plus a `manifest.json` sidecar holding the exact bytes of the int4 build's
embedded manifest, so the demo can read config/tensor-table cheaply before
fetching the big binary.

Pure numpy + stdlib only (struct, json, argparse) -- no torch, no the
`safetensors` package. See the safetensors container format handled by
`SafetensorsFile` below.

Usage:
    python scripts/convert.py --model <local-dir-or-hf-id> --out <out-dir>

When --model is a local directory it must contain *.safetensors + config.json.
When --model is not a local directory it is treated as a HF Hub id and
downloaded via huggingface_hub (optional dependency, network required) --
this path is guarded behind a lazy import so tests never trigger it.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

MAGIC = b"FOWGPU01"
FORMAT_VERSION = "1.0.0"
GROUP_SIZE = 32

# ---------------------------------------------------------------------------
# safetensors container reader (hand-rolled -- no `safetensors` package dep)
# ---------------------------------------------------------------------------

_DTYPE_MAP = {
    "F64": "<f8",
    "F32": "<f4",
    "F16": "<f2",
    "I64": "<i8",
    "I32": "<i4",
    "I16": "<i2",
    "I8": "<i1",
    "U8": "<u1",
    "BOOL": "<?",
}


class SafetensorsFile:
    """Hand-parsed reader for a single .safetensors shard.

    Container layout: 8 bytes little-endian uint64 header length N, then N
    bytes of UTF-8 JSON header (tensor name -> {dtype, shape, data_offsets}),
    then the raw tensor byte buffer that data_offsets indexes into.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header_bytes = f.read(header_len)
        self.data_start = 8 + header_len
        self.header: dict = json.loads(header_bytes.decode("utf-8"))
        self.header.pop("__metadata__", None)
        self._mmap: np.memmap | None = None

    def _buf(self) -> np.memmap:
        if self._mmap is None:
            self._mmap = np.memmap(self.path, dtype=np.uint8, mode="r")
        return self._mmap

    def keys(self):
        return self.header.keys()

    def get_fp32(self, name: str) -> np.ndarray:
        """Return the named tensor as a fresh fp32 numpy array, given shape."""
        info = self.header[name]
        dtype_str = info["dtype"]
        shape = info["shape"]
        start, end = info["data_offsets"]
        raw = bytes(self._buf()[self.data_start + start : self.data_start + end])

        if dtype_str == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            fp32 = (u16.astype(np.uint32) << 16).view(np.float32).copy()
        elif dtype_str in _DTYPE_MAP:
            arr = np.frombuffer(raw, dtype=_DTYPE_MAP[dtype_str])
            fp32 = arr.astype(np.float32)
        else:
            raise ValueError(f"unsupported safetensors dtype {dtype_str!r} for tensor {name!r}")

        return fp32.reshape(shape)


class ModelReader:
    """Merges every *.safetensors shard in a directory into one name -> tensor map."""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        shard_paths = sorted(self.model_dir.glob("*.safetensors"))
        if not shard_paths:
            raise FileNotFoundError(f"no *.safetensors files found in {self.model_dir}")
        self._name_to_shard: dict[str, SafetensorsFile] = {}
        self._shards = [SafetensorsFile(p) for p in shard_paths]
        for shard in self._shards:
            for name in shard.keys():
                if name in self._name_to_shard:
                    raise ValueError(f"duplicate tensor name {name!r} across shards")
                self._name_to_shard[name] = shard

    def has(self, name: str) -> bool:
        return name in self._name_to_shard

    def get_fp32(self, name: str) -> np.ndarray:
        shard = self._name_to_shard.get(name)
        if shard is None:
            raise KeyError(f"tensor {name!r} not found in {self.model_dir}")
        return shard.get_fp32(name)


# ---------------------------------------------------------------------------
# ModelConfig (data-model.md s1) -- pinned from the source config.json
# ---------------------------------------------------------------------------


def build_model_config(config_raw: dict, qkv_bias: bool) -> dict:
    if "hidden_size" not in config_raw:
        raise ValueError("config.json missing hidden_size")
    hidden = int(config_raw["hidden_size"])
    num_layers = int(config_raw["num_hidden_layers"])
    num_heads = int(config_raw["num_attention_heads"])
    num_kv_heads = int(config_raw.get("num_key_value_heads", num_heads))
    intermediate = int(config_raw["intermediate_size"])
    vocab = int(config_raw["vocab_size"])
    max_context = config_raw.get("max_position_embeddings")
    rope_theta = float(config_raw.get("rope_theta", 10000.0))
    rms_norm_eps = float(config_raw.get("rms_norm_eps", 1e-6))
    tied_embeddings = bool(config_raw.get("tie_word_embeddings", True))
    eos_token_id = config_raw.get("eos_token_id")
    if isinstance(eos_token_id, list):
        eos_token_id = eos_token_id[0]

    if num_heads % num_kv_heads != 0:
        raise ValueError(f"numHeads ({num_heads}) must be divisible by numKVHeads ({num_kv_heads})")
    if hidden % num_heads != 0:
        raise ValueError(f"hiddenSize ({hidden}) must be divisible by numHeads ({num_heads})")
    head_dim = hidden // num_heads
    if head_dim * num_heads != hidden:
        raise ValueError("headDim*numHeads != hiddenSize")
    if max_context is None:
        raise ValueError("config.json missing max_position_embeddings")
    max_context = int(max_context)
    if max_context > 32768:
        raise ValueError(f"maxContext ({max_context}) exceeds the 32768 ceiling (data-model.md s1)")
    if not tied_embeddings:
        # The spec targets Qwen2.5-0.5B exactly (research R1), which always ties
        # embeddings. A future untied checkpoint would need a separate lm_head
        # code path this converter does not implement.
        raise NotImplementedError(
            "tie_word_embeddings=false is not supported: convert.py only implements "
            "the tied-embedding path (Qwen2.5-0.5B, research R1)"
        )
    if eos_token_id is None:
        raise ValueError("config.json missing eos_token_id")

    return {
        "hiddenSize": hidden,
        "numLayers": num_layers,
        "numHeads": num_heads,
        "numKVHeads": num_kv_heads,
        "headDim": head_dim,
        "intermediateSize": intermediate,
        "vocabSize": vocab,
        "maxContext": max_context,
        "ropeTheta": rope_theta,
        "rmsNormEps": rms_norm_eps,
        "qkvBias": qkv_bias,
        "tiedEmbeddings": tied_embeddings,
        "eosTokenId": int(eos_token_id),
    }


# ---------------------------------------------------------------------------
# Tensor plan: canonical tensor names in emission order (HF-native names --
# the contract's own manifest example ("model.embed_tokens.weight") uses the
# raw HF name for the tied embedding, so this converter preserves source
# names verbatim throughout rather than inventing a renaming scheme).
# ---------------------------------------------------------------------------


def build_tensor_plan(model_config: dict) -> list[tuple[str, str]]:
    """Returns [(canonical_name, kind)], kind in {'matmul', 'norm', 'bias'}.

    'matmul' tensors are 2-D and get int4-quantised in the shipping build.
    'norm'/'bias' tensors are 1-D and always stay fp16 (contract s int4-g32-sym).
    Tied embedding is listed once; no separate lm_head is emitted.
    """
    plan: list[tuple[str, str]] = [("model.embed_tokens.weight", "matmul")]
    qkv_bias = model_config["qkvBias"]
    for i in range(model_config["numLayers"]):
        p = f"model.layers.{i}."
        plan.append((p + "input_layernorm.weight", "norm"))
        plan.append((p + "self_attn.q_proj.weight", "matmul"))
        if qkv_bias:
            plan.append((p + "self_attn.q_proj.bias", "bias"))
        plan.append((p + "self_attn.k_proj.weight", "matmul"))
        if qkv_bias:
            plan.append((p + "self_attn.k_proj.bias", "bias"))
        plan.append((p + "self_attn.v_proj.weight", "matmul"))
        if qkv_bias:
            plan.append((p + "self_attn.v_proj.bias", "bias"))
        plan.append((p + "self_attn.o_proj.weight", "matmul"))
        plan.append((p + "post_attention_layernorm.weight", "norm"))
        plan.append((p + "mlp.gate_proj.weight", "matmul"))
        plan.append((p + "mlp.up_proj.weight", "matmul"))
        plan.append((p + "mlp.down_proj.weight", "matmul"))
    plan.append(("model.norm.weight", "norm"))
    return plan


def detect_qkv_bias(reader: ModelReader) -> bool:
    return reader.has("model.layers.0.self_attn.q_proj.bias")


# ---------------------------------------------------------------------------
# int4 group-32 symmetric quantiser (contracts/weight-format.md)
# ---------------------------------------------------------------------------


def pack_int4_group32(weight_2d: np.ndarray) -> tuple[bytes, bytes]:
    """Quantise a 2-D fp32 weight matrix [rows, K] along K in groups of 32.

    Returns (packed_nibble_bytes, scale_fp16_bytes). K must be a multiple of
    GROUP_SIZE; grouping walks the row-major flattened array, which (since
    K % 32 == 0) never spans a row boundary -- i.e. is exactly "along K".
    """
    rows, k = weight_2d.shape
    if k % GROUP_SIZE != 0:
        raise ValueError(f"K dim {k} is not a multiple of {GROUP_SIZE}")

    flat = np.ascontiguousarray(weight_2d, dtype=np.float32).reshape(-1)
    groups = flat.reshape(-1, GROUP_SIZE)

    max_abs = np.max(np.abs(groups), axis=1)
    scale_fp32 = max_abs / 7.0
    scale_fp16 = scale_fp32.astype(np.float16)
    # Divide using the fp16-rounded scale (the value the WGSL dequant kernel
    # will actually read back), so packer and unpacker agree bit-for-bit.
    scale_div = scale_fp16.astype(np.float32)

    nonzero = scale_div > 0
    q = np.zeros_like(groups, dtype=np.float32)
    q[nonzero] = groups[nonzero] / scale_div[nonzero, None]
    q = np.clip(np.round(q), -8, 7).astype(np.int8)

    u4 = (q + 8).astype(np.uint8)  # unsigned nibble, 0..15
    low = u4[:, 0::2]  # even-index weights -> low nibble
    high = u4[:, 1::2]  # odd-index weights -> high nibble
    packed = (low | (high << 4)).astype(np.uint8)

    return packed.reshape(-1).tobytes(), scale_fp16.reshape(-1).tobytes()


def to_fp16_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr, dtype=np.float16).tobytes()


# ---------------------------------------------------------------------------
# Build assembly: places every tensor's bytes with 16-byte-aligned offsets
# ---------------------------------------------------------------------------


def _align16(n: int) -> int:
    return (n + 15) // 16 * 16


class _DataPlacer:
    """Sequentially places byte chunks, 16-byte-aligning the start of each."""

    def __init__(self):
        self.cursor = 0
        self.chunks: list[bytes] = []

    def place(self, data: bytes) -> int:
        offset = self.cursor
        self.chunks.append(data)
        self.cursor += len(data)
        pad = _align16(self.cursor) - self.cursor
        if pad:
            self.chunks.append(b"\x00" * pad)
            self.cursor += pad
        return offset

    def data(self) -> bytes:
        return b"".join(self.chunks)


def build_build(reader: ModelReader, model_config: dict, plan: list[tuple[str, str]], quant: str):
    """quant in {'int4-g32-sym', 'fp16'}. Returns (manifest_dict, data_bytes)."""
    placer = _DataPlacer()
    tensors_manifest = []

    for name, kind in plan:
        arr = reader.get_fp32(name)
        shape = list(arr.shape)

        if kind == "matmul" and quant == "int4-g32-sym":
            if arr.ndim != 2:
                raise ValueError(f"matmul tensor {name!r} expected 2-D, got shape {shape}")
            packed, scale_bytes = pack_int4_group32(arr)
            data_offset = placer.place(packed)
            scale_offset = placer.place(scale_bytes)
            tensors_manifest.append(
                {
                    "name": name,
                    "shape": shape,
                    "dtype": "int4-g32",
                    "dataOffset": data_offset,
                    "dataBytes": len(packed),
                    "scaleOffset": scale_offset,
                    "scaleBytes": len(scale_bytes),
                    "groupSize": GROUP_SIZE,
                }
            )
        else:
            # fp16 build (all kinds) or norm/bias in either build: plain fp16.
            fp16_bytes = to_fp16_bytes(arr)
            data_offset = placer.place(fp16_bytes)
            tensors_manifest.append(
                {
                    "name": name,
                    "shape": shape,
                    "dtype": "fp16",
                    "dataOffset": data_offset,
                    "dataBytes": len(fp16_bytes),
                }
            )

    manifest = {
        "formatVersion": FORMAT_VERSION,
        "quant": quant,
        "config": model_config,
        "tensors": tensors_manifest,
    }
    return manifest, placer.data()


def write_weights_file(out_path: Path, manifest: dict, data: bytes) -> bytes:
    """Writes MAGIC + HEADER_LEN + MANIFEST(+pad) + DATA. Returns the exact
    manifest JSON bytes written (so a sidecar manifest.json can be byte-identical)."""
    manifest_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    prefix = MAGIC + struct.pack("<I", len(manifest_bytes)) + manifest_bytes
    pad = _align16(len(prefix)) - len(prefix)
    prefix += b"\x00" * pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(prefix)
        f.write(data)

    return manifest_bytes


def read_weights_file(path: Path) -> tuple[dict, bytes]:
    """Inverse of write_weights_file: returns (manifest_dict, data_section_bytes)."""
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != MAGIC:
            raise ValueError(f"bad magic {magic!r} in {path}")
        (header_len,) = struct.unpack("<I", f.read(4))
        manifest_bytes = f.read(header_len)
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        prefix_len = 8 + 4 + header_len
        pad = _align16(prefix_len) - prefix_len
        f.read(pad)
        data = f.read()
    return manifest, data


# ---------------------------------------------------------------------------
# Top-level conversion
# ---------------------------------------------------------------------------


def _download_model(model_id: str) -> Path:
    """Optional network path: resolve a HF Hub model id to a local snapshot dir.

    Guarded behind a lazy import so importing/using convert.py never requires
    huggingface_hub or network access unless this path is actually hit.
    """
    from huggingface_hub import snapshot_download

    local_dir = snapshot_download(
        repo_id=model_id,
        allow_patterns=["*.safetensors", "*.json"],
    )
    return Path(local_dir)


def convert(model: str, out: str) -> dict:
    model_path = Path(model)
    if not model_path.is_dir():
        model_path = _download_model(model)

    out_path = Path(out)
    out_path.mkdir(parents=True, exist_ok=True)

    config_path = model_path / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"{config_path} not found")
    config_raw = json.loads(config_path.read_text(encoding="utf-8"))

    reader = ModelReader(model_path)
    qkv_bias = detect_qkv_bias(reader)
    model_config = build_model_config(config_raw, qkv_bias)
    plan = build_tensor_plan(model_config)

    int4_manifest, int4_data = build_build(reader, model_config, plan, "int4-g32-sym")
    fp16_manifest, fp16_data = build_build(reader, model_config, plan, "fp16")

    int4_manifest_bytes = write_weights_file(out_path / "weights.int4.bin", int4_manifest, int4_data)
    write_weights_file(out_path / "weights.fp16.bin", fp16_manifest, fp16_data)

    (out_path / "manifest.json").write_bytes(int4_manifest_bytes)

    return {"int4_manifest": int4_manifest, "fp16_manifest": fp16_manifest, "out_dir": str(out_path)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="local safetensors dir, or a HF Hub model id to download")
    ap.add_argument("--out", required=True, help="output directory for weights.int4.bin / weights.fp16.bin / manifest.json")
    args = ap.parse_args()
    result = convert(args.model, args.out)
    print(f"wrote {result['out_dir']}")


if __name__ == "__main__":
    main()
