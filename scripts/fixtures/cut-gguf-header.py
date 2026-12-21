#!/usr/bin/env python3
"""Cut a header-only GGUF fixture from a real model file (T019).

Writes the GGUF header, the metadata and the tensor infos, with no tensor data, so model-config
tests can run against the real layout without the weights. The big tokeniser arrays
(tokenizer.ggml.tokens / token_type / merges, about 7 MB) are dropped by default to keep the
fixture small; pass --keep-tokenizer to keep them. Standard library only.

Usage:
    python -I scripts/fixtures/cut-gguf-header.py <model.gguf> <out.gguf> [--keep-tokenizer]

Ollama stores models as blobs: resolve
~/.ollama/models/manifests/registry.ollama.ai/library/<name>/<tag>, take the layer whose
mediaType is application/vnd.ollama.image.model, and read ~/.ollama/models/blobs/sha256-<hex>.
"""

import argparse
import struct
import sys

DROP = {"tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges"}
FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
STRING, ARRAY = 8, 9


class Reader:
    def __init__(self, f):
        self.f = f

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            sys.exit("truncated GGUF file")
        return b

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        return self.read(self.u64())

    def value(self, ty):
        """Returns the raw bytes of one value of type `ty`, as stored."""
        if ty in FIXED:
            return self.read(FIXED[ty])
        if ty == STRING:
            s = self.string()
            return struct.pack("<Q", len(s)) + s
        if ty == ARRAY:
            elem = self.u32()
            n = self.u64()
            parts = [struct.pack("<IQ", elem, n)]
            if elem in FIXED:
                parts.append(self.read(FIXED[elem] * n))
            else:
                parts.extend(self.value(elem) for _ in range(n))
            return b"".join(parts)
        sys.exit(f"unknown metadata type {ty}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--keep-tokenizer", action="store_true")
    a = ap.parse_args()

    with open(a.src, "rb") as f:
        r = Reader(f)
        if r.read(4) != b"GGUF":
            sys.exit(f"{a.src}: not a GGUF file")
        version = r.u32()
        n_tensors = r.u64()
        n_kv = r.u64()
        kvs = []
        dropped = []
        for _ in range(n_kv):
            key = r.string()
            ty = r.u32()
            raw = r.value(ty)
            if not a.keep_tokenizer and key.decode() in DROP:
                dropped.append(key.decode())
                continue
            kvs.append(struct.pack("<Q", len(key)) + key + struct.pack("<I", ty) + raw)
        infos = []
        for _ in range(n_tensors):
            name = r.string()
            n_dims = r.u32()
            dims = r.read(8 * n_dims)
            rest = r.read(4 + 8)
            infos.append(struct.pack("<Q", len(name)) + name + struct.pack("<I", n_dims) + dims + rest)

    with open(a.dst, "wb") as o:
        o.write(b"GGUF" + struct.pack("<IQQ", version, n_tensors, len(kvs)))
        o.writelines(kvs)
        o.writelines(infos)
    print(f"{a.dst}: {n_tensors} tensors, {len(kvs)} metadata keys, dropped {dropped or 'nothing'}")


if __name__ == "__main__":
    main()
