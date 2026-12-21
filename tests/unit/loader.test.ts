import { describe, it, expect } from 'vitest';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { parseWeightsFile } from '../../src/engine/loader.js';

// Validates the loader parses convert.py's real output byte-for-byte, on a tiny
// synthetic model (no big download). Skips cleanly if the Python convert env is
// absent so the rest of the unit suite still runs.

function pyExe(): string | null {
  const venv = join(process.cwd(), '.venv-convert', 'Scripts', 'python.exe');
  if (existsSync(venv)) return venv;
  return null;
}

/** Minimal single-shard safetensors writer (F32 tensors). */
function writeSafetensors(tensors: { name: string; shape: number[]; data: Float32Array }[]): Buffer {
  let offset = 0;
  const header: Record<string, unknown> = {};
  const chunks: Buffer[] = [];
  for (const t of tensors) {
    const bytes = Buffer.from(t.data.buffer, t.data.byteOffset, t.data.byteLength);
    header[t.name] = { dtype: 'F32', shape: t.shape, data_offsets: [offset, offset + bytes.length] };
    offset += bytes.length;
    chunks.push(bytes);
  }
  const headerJson = Buffer.from(JSON.stringify(header), 'utf8');
  const lenBuf = Buffer.alloc(8);
  lenBuf.writeBigUint64LE(BigInt(headerJson.length));
  return Buffer.concat([lenBuf, headerJson, ...chunks]);
}

function rand(n: number, seed: number): Float32Array {
  let a = seed;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    a = (Math.imul(a ^ (a >>> 15), 1 | a) + 0x6d2b79f5) | 0;
    out[i] = ((a >>> 9) / 8388608 - 1) * 0.5;
  }
  return out;
}

// Dequantise an int4-g32 tensor straight from the parsed file bytes.
function dequantFromParsed(
  buffer: ArrayBuffer,
  dataStart: number,
  t: { dataOffset: number; scaleOffset: number; shape: number[] },
): Float32Array {
  const [N, K] = t.shape;
  const dv = new DataView(buffer);
  const out = new Float32Array(N! * K!);
  const groupsPerRow = K! / 32;
  for (let n = 0; n < N!; n++) {
    for (let k = 0; k < K!; k++) {
      const byte = dv.getUint8(dataStart + t.dataOffset + n * (K! / 2) + (k >> 1));
      const nib = k % 2 === 0 ? byte & 0xf : (byte >> 4) & 0xf;
      // scale is fp16
      const half = dv.getUint16(dataStart + t.scaleOffset + (n * groupsPerRow + (k >> 5)) * 2, true);
      const s = (half & 0x8000 ? -1 : 1) *
        (((half & 0x7c00) >> 10) === 0
          ? Math.pow(2, -14) * ((half & 0x3ff) / 1024)
          : Math.pow(2, ((half & 0x7c00) >> 10) - 15) * (1 + (half & 0x3ff) / 1024));
      out[n * K! + k] = (nib - 8) * s;
    }
  }
  return out;
}

describe('loader parses convert.py output', () => {
  it('round-trips a tiny model through convert.py', () => {
    const py = pyExe();
    if (!py) {
      console.warn('[skip] .venv-convert python not found — loader/convert cross-check skipped');
      return;
    }

    const H = 32, L = 1, QH = 4, KVH = 2, HD = 8, IM = 64, V = 48;
    const qDim = QH * HD;
    const kvDim = KVH * HD;
    const dir = mkdtempSync(join(tmpdir(), 'fowgpu-'));
    const modelDir = join(dir, 'model');
    mkdirSync(modelDir, { recursive: true });

    const config = {
      hidden_size: H,
      num_hidden_layers: L,
      num_attention_heads: QH,
      num_key_value_heads: KVH,
      intermediate_size: IM,
      vocab_size: V,
      max_position_embeddings: 64,
      rope_theta: 1e6,
      rms_norm_eps: 1e-6,
      tie_word_embeddings: true,
      eos_token_id: 47,
    };
    writeFileSync(join(modelDir, 'config.json'), JSON.stringify(config));

    let seed = 7;
    const rw = (n: number) => rand(n, (seed += 101));
    const embedW = rw(V * H);
    const tensors = [{ name: 'model.embed_tokens.weight', shape: [V, H], data: embedW }];
    tensors.push({ name: 'model.layers.0.input_layernorm.weight', shape: [H], data: rw(H) });
    tensors.push({ name: 'model.layers.0.self_attn.q_proj.weight', shape: [qDim, H], data: rw(qDim * H) });
    tensors.push({ name: 'model.layers.0.self_attn.q_proj.bias', shape: [qDim], data: rw(qDim) });
    tensors.push({ name: 'model.layers.0.self_attn.k_proj.weight', shape: [kvDim, H], data: rw(kvDim * H) });
    tensors.push({ name: 'model.layers.0.self_attn.k_proj.bias', shape: [kvDim], data: rw(kvDim) });
    tensors.push({ name: 'model.layers.0.self_attn.v_proj.weight', shape: [kvDim, H], data: rw(kvDim * H) });
    tensors.push({ name: 'model.layers.0.self_attn.v_proj.bias', shape: [kvDim], data: rw(kvDim) });
    tensors.push({ name: 'model.layers.0.self_attn.o_proj.weight', shape: [H, qDim], data: rw(H * qDim) });
    tensors.push({ name: 'model.layers.0.post_attention_layernorm.weight', shape: [H], data: rw(H) });
    tensors.push({ name: 'model.layers.0.mlp.gate_proj.weight', shape: [IM, H], data: rw(IM * H) });
    tensors.push({ name: 'model.layers.0.mlp.up_proj.weight', shape: [IM, H], data: rw(IM * H) });
    tensors.push({ name: 'model.layers.0.mlp.down_proj.weight', shape: [H, IM], data: rw(H * IM) });
    tensors.push({ name: 'model.norm.weight', shape: [H], data: rw(H) });
    writeFileSync(join(modelDir, 'model.safetensors'), writeSafetensors(tensors));

    const outDir = join(dir, 'out');
    execFileSync(py, [join(process.cwd(), 'scripts', 'convert.py'), '--model', modelDir, '--out', outDir]);

    const fileBytes = readFileSync(join(outDir, 'weights.int4.bin'));
    const ab = fileBytes.buffer.slice(fileBytes.byteOffset, fileBytes.byteOffset + fileBytes.byteLength);
    const parsed = parseWeightsFile(ab);

    // config pinned correctly
    expect(parsed.manifest.config.hiddenSize).toBe(H);
    expect(parsed.manifest.config.numKVHeads).toBe(KVH);
    expect(parsed.manifest.config.headDim).toBe(HD);
    expect(parsed.manifest.config.qkvBias).toBe(true);
    expect(parsed.manifest.config.eosTokenId).toBe(47);

    // embedding dequantises close to the original (int4 error bounded by group scale)
    const embedInfo = parsed.manifest.tensors.find((t) => t.name === 'model.embed_tokens.weight')!;
    const deq = dequantFromParsed(ab, parsed.dataStart, embedInfo as never);
    let maxErr = 0;
    for (let i = 0; i < embedW.length; i++) maxErr = Math.max(maxErr, Math.abs(deq[i]! - embedW[i]!));
    // group max-abs ~0.5, scale = maxAbs/7 ~0.07 → error bounded ~0.07
    expect(maxErr).toBeLessThan(0.1);

    // no separate lm_head; embedding present once
    expect(parsed.manifest.tensors.filter((t) => t.name.includes('lm_head')).length).toBe(0);
  });
});
