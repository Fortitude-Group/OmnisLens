// What the page knows about the model and the requests it has seen. The websocket client
// feeds it; the views read it. Nothing here touches the DOM.

import type { InternalsClient } from './client.js';
import { requestHash } from './frames.js';
import type {
  ContextToken,
  ControlState,
  FinishReason,
  ModelInfo,
  RequestSource,
  ServerMessage,
  SteeringControl,
  TopToken,
  TraceFrame,
} from './protocol.js';

/** How many generated tokens keep their full trace. Older ones are marked evicted, which is
 *  also what the server does with its own ring (FR-019). */
export const TRACE_RING = 512;

export interface LensTrace {
  ids: number[];
  /** `layers[l][k]`: logit of candidate `k` at layer `l`. */
  layers: number[][];
}

export interface TokenRecord {
  /** Position in the whole sequence (prompt tokens first). */
  index: number;
  id: number;
  text: string;
  tMs: number;
  /** Attention over earlier positions at the followed layer, averaged over heads. */
  attention?: number[];
  /** Per linear-attention layer: `heads * 3` values, decay, write, surprise per head. */
  memory: Map<number, Float32Array>;
  lens?: LensTrace;
  finalTop?: { id: number; prob: number }[];
  evicted: boolean;
}

export interface RequestState {
  id: string;
  hash: string;
  source: RequestSource;
  context: ContextToken[];
  promptLen: number;
  tokens: TokenRecord[];
  end?: { reason: FinishReason; tokens: number; ttftMs: number; tokPerS: number };
  /** Words from `lens_full` replies, keyed by token id, to label lens candidates. */
  words: Map<number, string>;
  lensFull: Map<string, TopToken[]>;
  evictedLens: Set<string>;
  influence?: { baseLogp: number; drops: Map<number, number> };
}

export type StoreChange =
  | { kind: 'hello' }
  | { kind: 'start'; request: RequestState }
  | { kind: 'token'; request: RequestState; token: TokenRecord }
  | { kind: 'prefill'; request: RequestState; layer: number; n: number; data: Float32Array }
  | { kind: 'end'; request: RequestState }
  | { kind: 'lens'; request: RequestState; index: number; layer: number }
  | { kind: 'steering' }
  | { kind: 'influence'; request: RequestState }
  | { kind: 'dropped'; count: number }
  | { kind: 'error'; code: string; message: string; requestId?: string; index?: number };

export const lensKey = (index: number, layer: number): string => `${index}:${layer}`;

export class Store {
  model: ModelInfo | null = null;
  device = { name: '', backend: '' };
  controls: SteeringControl[] = [];
  readonly requests = new Map<string, RequestState>();
  private readonly byHash = new Map<string, RequestState>();
  /** The layer whose attention rows are followed. */
  followLayer = 0;
  droppedFrames = 0;
  private readonly listeners = new Set<(c: StoreChange) => void>();

  constructor(client: InternalsClient) {
    client.on('message', (m) => this.onMessage(m));
    client.on('trace', (t) => this.onTrace(t));
    client.on('prefill', (p) => {
      const r = this.requests.get(p.request_id);
      if (r) this.emit({ kind: 'prefill', request: r, layer: p.layer, n: p.n, data: p.data });
    });
  }

  onChange(fn: (c: StoreChange) => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  private emit(c: StoreChange): void {
    for (const fn of this.listeners) fn(c);
  }

  /** Layers with full attention, the ones a client can follow live. */
  get attentionLayers(): number[] {
    return (this.model?.layer_kinds ?? []).flatMap((k, i) => (k === 'full_attention' ? [i] : []));
  }

  /** Layers that carry Gated DeltaNet memory. */
  get memoryLayers(): number[] {
    return (this.model?.layer_kinds ?? []).flatMap((k, i) => (k === 'linear_attention' ? [i] : []));
  }

  latest(): RequestState | null {
    let last: RequestState | null = null;
    for (const r of this.requests.values()) last = r;
    return last;
  }

  /** The request a word belongs to: its token text, with `#id` as the fallback. */
  wordFor(r: RequestState, id: number): string {
    return r.words.get(id) ?? `#${id}`;
  }

  private onMessage(m: ServerMessage): void {
    switch (m.type) {
      case 'hello':
        this.model = m.model;
        this.device = m.device;
        this.controls = m.steering_controls;
        this.followLayer = this.attentionLayers[Math.floor(this.attentionLayers.length / 2)] ?? 0;
        this.emit({ kind: 'hello' });
        break;
      case 'request_start': {
        const r: RequestState = {
          id: m.request_id,
          hash: requestHash(m.request_id),
          source: m.source,
          context: m.context_tokens,
          promptLen: m.prompt_len,
          tokens: [],
          words: new Map(m.context_tokens.map((t) => [t.id, t.text])),
          lensFull: new Map(),
          evictedLens: new Set(),
        };
        this.requests.set(r.id, r);
        this.byHash.set(r.hash, r);
        while (this.requests.size > 8) {
          const [oldId, old] = this.requests.entries().next().value as [string, RequestState];
          this.requests.delete(oldId);
          this.byHash.delete(old.hash);
        }
        this.emit({ kind: 'start', request: r });
        break;
      }
      case 'request_end': {
        const r = this.requests.get(m.request_id);
        if (!r) break;
        r.end = {
          reason: m.finish_reason,
          tokens: m.tokens,
          ttftMs: m.ttft_ms,
          tokPerS: m.tok_per_s,
        };
        this.emit({ kind: 'end', request: r });
        break;
      }
      case 'lens_full': {
        const r = this.requests.get(m.request_id);
        if (!r) break;
        for (const t of m.top) r.words.set(t.id, t.text);
        r.lensFull.set(lensKey(m.index, m.layer), m.top);
        this.emit({ kind: 'lens', request: r, index: m.index, layer: m.layer });
        break;
      }
      case 'steering_state':
        for (const s of m.controls) this.setStrength(s);
        this.emit({ kind: 'steering' });
        break;
      case 'ablation_result': {
        const r = this.requests.get(m.request_id);
        if (!r) break;
        r.influence = {
          baseLogp: m.base_logp,
          drops: new Map(m.tokens.map((t) => [t.index, t.drop])),
        };
        this.emit({ kind: 'influence', request: r });
        break;
      }
      case 'frames_dropped':
        this.droppedFrames += m.count;
        this.emit({ kind: 'dropped', count: m.count });
        break;
      case 'error': {
        if (m.code === 'trace_evicted' && m.request_id !== undefined && m.index !== undefined) {
          this.requests.get(m.request_id)?.evictedLens.add(String(m.index));
        }
        const e: StoreChange = { kind: 'error', code: m.code, message: m.message };
        if (m.request_id !== undefined) e.requestId = m.request_id;
        if (m.index !== undefined) e.index = m.index;
        this.emit(e);
        break;
      }
      case 'prefill_attention':
        break; // the matrix arrives as its own event
    }
  }

  private setStrength(s: ControlState): void {
    const c = this.controls.find((x) => x.id === s.id);
    if (c) c.strength = s.strength;
  }

  private onTrace(t: TraceFrame): void {
    const r = this.byHash.get(t.request_hash);
    if (!r) return; // a frame for a request this page never saw start
    const rec: TokenRecord = {
      index: t.index,
      id: t.token_id,
      text: '',
      tMs: t.t_ms,
      memory: new Map(),
      evicted: false,
    };
    for (const s of t.sections) {
      switch (s.kind) {
        case 'text':
          rec.text = s.text;
          break;
        case 'attn_topk':
          if (s.layer === this.followLayer) rec.attention = meanRow(s.heads, t.index);
          break;
        case 'memory': {
          const a = new Float32Array(s.heads.length * 3);
          s.heads.forEach((h, i) => a.set([h.decay, h.write, h.surprise], i * 3));
          rec.memory.set(s.layer, a);
          break;
        }
        case 'lens':
          rec.lens = { ids: s.ids, layers: s.layers };
          break;
        case 'final_topk':
          rec.finalTop = s.entries;
          break;
        case 'attn_gate':
          break;
      }
    }
    if (rec.text) r.words.set(rec.id, rec.text);
    r.tokens.push(rec);
    const old = r.tokens[r.tokens.length - 1 - TRACE_RING];
    if (old) {
      old.evicted = true;
      old.memory.clear();
      delete old.lens;
      delete old.attention;
    }
    this.emit({ kind: 'token', request: r, token: rec });
  }
}

/** Average the top-k rows of every head into one dense row over the earlier positions. */
export function meanRow(heads: { pos: number; w: number }[][], index: number): number[] {
  const row = new Array<number>(index).fill(0);
  if (!heads.length) return row;
  for (const head of heads) for (const { pos, w } of head) if (pos < index) row[pos] = (row[pos] ?? 0) + w / heads.length;
  return row;
}
