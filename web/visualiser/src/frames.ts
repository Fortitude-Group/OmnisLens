// Decoders for the two kinds of binary frame: `OILT` token traces and prefill matrices.

import { f16ToF32 } from './f16.js';
import {
  PROTOCOL_MAJOR,
  type MemoryHead,
  type TraceFrame,
  type TraceSection,
} from './protocol.js';

export class FrameError extends Error {
  override readonly name = 'FrameError';
}

const HEADER = 32;
const TOPK_SLOTS = 32;
const EMPTY_POS = 0xffffffff;
const decoder = new TextDecoder('utf-8', { fatal: true });

/** FNV-1a 64 of a request id, as 16 hex digits. Matches `request_hash` in the Rust server. */
export function requestHash(id: string): string {
  let h = 0xcbf29ce484222325n;
  for (const b of new TextEncoder().encode(id)) {
    h ^= BigInt(b);
    h = (h * 0x100000001b3n) & 0xffffffffffffffffn;
  }
  return h.toString(16).padStart(16, '0');
}

function view(buf: ArrayBuffer | Uint8Array): DataView {
  return buf instanceof Uint8Array
    ? new DataView(buf.buffer, buf.byteOffset, buf.byteLength)
    : new DataView(buf);
}

export function decodeTraceFrame(buf: ArrayBuffer | Uint8Array): TraceFrame {
  const dv = view(buf);
  if (dv.byteLength < HEADER) throw new FrameError('frame is shorter than its header');
  if (dv.getUint32(0, false) !== 0x4f494c54) throw new FrameError('bad magic, expected OILT');
  const major = dv.getUint16(4, true);
  if (major !== PROTOCOL_MAJOR) throw new FrameError(`unsupported protocol major ${major}`);
  const nSections = dv.getUint32(28, true);
  const sections: TraceSection[] = [];
  let at = HEADER;
  for (let i = 0; i < nSections; i++) {
    if (at + 8 > dv.byteLength) throw new FrameError('section header runs past the frame');
    const kind = dv.getUint16(at, true);
    const layer = dv.getUint16(at + 2, true);
    const len = dv.getUint32(at + 4, true);
    at += 8;
    if (at + len > dv.byteLength) throw new FrameError('section data runs past the frame');
    sections.push(decodeSection(kind, layer, new DataView(dv.buffer, dv.byteOffset + at, len)));
    at += len;
  }
  const hi = dv.getUint32(12, true).toString(16).padStart(8, '0');
  const lo = dv.getUint32(8, true).toString(16).padStart(8, '0');
  return {
    major,
    flags: dv.getUint16(6, true),
    request_hash: hi + lo,
    index: dv.getUint32(16, true),
    token_id: dv.getUint32(20, true),
    t_ms: dv.getFloat32(24, true),
    sections,
  };
}

function f16s(dv: DataView, at: number, n: number): number[] {
  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) out[i] = f16ToF32(dv.getUint16(at + i * 2, true));
  return out;
}

function decodeSection(kind: number, layer: number, dv: DataView): TraceSection {
  const bad = (): never => {
    throw new FrameError(`section kind ${kind} has a bad length (${dv.byteLength})`);
  };
  switch (kind) {
    case 1: {
      if (dv.byteLength % (TOPK_SLOTS * 8) !== 0) bad();
      const heads: { pos: number; w: number }[][] = [];
      for (let h = 0; h < dv.byteLength / (TOPK_SLOTS * 8); h++) {
        const row: { pos: number; w: number }[] = [];
        for (let s = 0; s < TOPK_SLOTS; s++) {
          const o = (h * TOPK_SLOTS + s) * 8;
          const pos = dv.getUint32(o, true);
          if (pos !== EMPTY_POS) row.push({ pos, w: f16ToF32(dv.getUint16(o + 4, true)) });
        }
        heads.push(row);
      }
      return { kind: 'attn_topk', layer, heads };
    }
    case 2:
      if (dv.byteLength % 2 !== 0) bad();
      return { kind: 'attn_gate', layer, gates: f16s(dv, 0, dv.byteLength / 2) };
    case 3: {
      if (dv.byteLength % 12 !== 0) bad();
      const heads: MemoryHead[] = [];
      for (let h = 0; h < dv.byteLength / 12; h++) {
        const [decay, write, surprise, write_norm, state_norm, out_gate] = f16s(dv, h * 12, 6) as [
          number, number, number, number, number, number,
        ];
        heads.push({ decay, write, surprise, write_norm, state_norm, out_gate });
      }
      return { kind: 'memory', layer, heads };
    }
    case 4: {
      if (dv.byteLength < 64 || (dv.byteLength - 64) % 32 !== 0) bad();
      const ids = Array.from({ length: 16 }, (_, i) => dv.getUint32(i * 4, true));
      const layers: number[][] = [];
      for (let l = 0; l < (dv.byteLength - 64) / 32; l++) layers.push(f16s(dv, 64 + l * 32, 16));
      return { kind: 'lens', ids, layers };
    }
    case 5: {
      if (dv.byteLength !== 128) bad();
      const entries = Array.from({ length: 16 }, (_, i) => ({
        id: dv.getUint32(i * 8, true),
        prob: f16ToF32(dv.getUint16(i * 8 + 4, true)),
      }));
      return { kind: 'final_topk', entries };
    }
    case 6:
      return {
        kind: 'text',
        text: decoder.decode(new Uint8Array(dv.buffer, dv.byteOffset, dv.byteLength)),
      };
    default:
      throw new FrameError(`unknown section kind ${kind}`);
  }
}

/** The binary frame after `prefill_attention`: `n * n` f16 values, row-major `[query][key]`. */
export function decodeMatrix(buf: ArrayBuffer | Uint8Array): { n: number; data: Float32Array } {
  const dv = view(buf);
  const count = dv.byteLength / 2;
  const n = Math.round(Math.sqrt(count));
  if (dv.byteLength % 2 !== 0 || n * n !== count) {
    throw new FrameError(`prefill matrix of ${dv.byteLength} bytes is not square`);
  }
  const data = new Float32Array(count);
  for (let i = 0; i < count; i++) data[i] = f16ToF32(dv.getUint16(i * 2, true));
  return { n, data };
}
