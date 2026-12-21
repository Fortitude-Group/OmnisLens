// Websocket client for /v1/internals. It decodes the JSON and binary frames the server sends
// and hands them out as typed events. It replaces the in-page engine the old demo imported.

import { FrameError, decodeMatrix, decodeTraceFrame } from './frames.js';
import {
  PROTOCOL_VERSION,
  type ClientMessage,
  type ControlState,
  type ServerMessage,
  type TraceFrame,
} from './protocol.js';

export type ConnectionState = 'connecting' | 'open' | 'closed';

export interface PrefillMatrix {
  request_id: string;
  layer: number;
  head: 'mean' | number;
  n: number;
  /** Row-major `[query][key]`. */
  data: Float32Array;
}

export interface ClientEvents {
  state: ConnectionState;
  message: ServerMessage;
  trace: TraceFrame;
  prefill: PrefillMatrix;
  /** A frame that could not be decoded. The connection stays up. */
  problem: Error;
}

type Listener<T> = (value: T) => void;

/** The part of the browser `WebSocket` this client uses, so tests can supply a fake. */
export interface SocketLike {
  binaryType: string;
  onopen: ((ev: unknown) => void) | null;
  onclose: ((ev: unknown) => void) | null;
  onerror: ((ev: unknown) => void) | null;
  onmessage: ((ev: { data: unknown }) => void) | null;
  send(data: string): void;
  close(): void;
  readyState: number;
}

export interface ClientOptions {
  url?: string;
  makeSocket?: (url: string) => SocketLike;
  /** Reconnect delays in ms, doubling up to `maxDelayMs`. Set `reconnect: false` to stay down. */
  reconnect?: boolean;
  minDelayMs?: number;
  maxDelayMs?: number;
}

const OPEN = 1;

/** Where the visualiser connects: `?ws=` overrides it (handy against a dev server), otherwise
 *  the page's own host. */
export function defaultUrl(loc: Pick<Location, 'protocol' | 'host' | 'search'>): string {
  const override = new URLSearchParams(loc.search).get('ws');
  if (override) return override;
  const scheme = loc.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${scheme}//${loc.host}/v1/internals?protocol=${PROTOCOL_VERSION}`;
}

/**
 * The body of a chat the page itself sends. Answers are short (`maxTokens`), so thinking is
 * turned off: a model that thinks by default (Qwen3.5 4B and up) would spend the whole budget
 * on its reasoning and the answer box would never show an answer.
 */
export function pageChat(messages: { role: string; content: string }[], maxTokens: number): Record<string, unknown> {
  return { messages, max_tokens: maxTokens, temperature: 0, chat_template_kwargs: { enable_thinking: false } };
}

export class InternalsClient {
  private socket: SocketLike | null = null;
  private readonly listeners = new Map<keyof ClientEvents, Set<Listener<never>>>();
  private pendingMatrix: Omit<PrefillMatrix, 'n' | 'data'> | null = null;
  private lastSubscribe: ClientMessage | null = null;
  private delay: number;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private stopped = false;
  private current: ConnectionState = 'closed';

  constructor(private readonly opts: ClientOptions = {}) {
    this.delay = opts.minDelayMs ?? 400;
  }

  get state(): ConnectionState {
    return this.current;
  }

  on<K extends keyof ClientEvents>(type: K, fn: Listener<ClientEvents[K]>): () => void {
    let set = this.listeners.get(type);
    if (!set) this.listeners.set(type, (set = new Set()));
    set.add(fn as Listener<never>);
    return () => set.delete(fn as Listener<never>);
  }

  private emit<K extends keyof ClientEvents>(type: K, value: ClientEvents[K]): void {
    for (const fn of this.listeners.get(type) ?? []) (fn as Listener<ClientEvents[K]>)(value);
  }

  private setState(s: ConnectionState): void {
    this.current = s;
    this.emit('state', s);
  }

  connect(): void {
    this.stopped = false;
    const url = this.opts.url ?? defaultUrl(location);
    const make = this.opts.makeSocket ?? ((u: string) => new WebSocket(u) as unknown as SocketLike);
    this.pendingMatrix = null;
    this.setState('connecting');
    const ws = make(url);
    ws.binaryType = 'arraybuffer';
    this.socket = ws;
    ws.onopen = () => {
      this.delay = this.opts.minDelayMs ?? 400;
      this.setState('open');
      if (this.lastSubscribe) this.send(this.lastSubscribe);
    };
    ws.onmessage = (ev) => this.onData(ev.data);
    ws.onerror = () => undefined; // onclose follows and does the work
    ws.onclose = () => {
      if (this.socket === ws) this.socket = null;
      this.setState('closed');
      if (this.stopped || this.opts.reconnect === false) return;
      this.timer = setTimeout(() => this.connect(), this.delay);
      this.delay = Math.min(this.delay * 2, this.opts.maxDelayMs ?? 5000);
    };
  }

  close(): void {
    this.stopped = true;
    if (this.timer) clearTimeout(this.timer);
    this.socket?.close();
  }

  /** Feed one raw frame in. Exposed for tests; the socket calls it. */
  onData(data: unknown): void {
    try {
      if (typeof data === 'string') {
        const msg = JSON.parse(data) as ServerMessage;
        if (msg.type === 'prefill_attention') {
          this.pendingMatrix = { request_id: msg.request_id, layer: msg.layer, head: msg.head };
        }
        this.emit('message', msg);
      } else if (data instanceof ArrayBuffer || ArrayBuffer.isView(data)) {
        const bytes = data instanceof ArrayBuffer ? data : (data as ArrayBufferView);
        if (this.pendingMatrix) {
          // The binary frame straight after a `prefill_attention` message is its matrix.
          const meta = this.pendingMatrix;
          this.pendingMatrix = null;
          const { n, data: m } = decodeMatrix(toBytes(bytes));
          this.emit('prefill', { ...meta, n, data: m });
        } else {
          this.emit('trace', decodeTraceFrame(toBytes(bytes)));
        }
      }
    } catch (e) {
      this.emit('problem', e instanceof Error ? e : new FrameError(String(e)));
    }
  }

  private send(msg: ClientMessage): boolean {
    if (!this.socket || this.socket.readyState !== OPEN) return false;
    this.socket.send(JSON.stringify(msg));
    return true;
  }

  /** Turn tracing on and pick the full-attention layers to follow. Re-sent after a reconnect. */
  subscribe(attentionLayers: number[], fullRows = true): void {
    this.lastSubscribe = { type: 'subscribe', attention_layers: attentionLayers, full_rows: fullRows };
    this.send(this.lastSubscribe);
  }

  chat(body: Record<string, unknown>): boolean {
    return this.send({ ...body, type: 'chat' });
  }

  steer(id: string, strength: number): boolean {
    return this.send({ type: 'steer', id, strength });
  }

  /** Set every control back to strength 0. */
  resetSteering(controls: readonly ControlState[]): void {
    for (const c of controls) this.steer(c.id, 0);
  }

  lensRequest(requestId: string, index: number, layer: number): boolean {
    return this.send({ type: 'lens_request', request_id: requestId, index, layer });
  }

  ablate(requestId: string, tokenIndexes: number[]): boolean {
    return this.send({ type: 'ablate', request_id: requestId, token_indexes: tokenIndexes });
  }
}

function toBytes(v: ArrayBuffer | ArrayBufferView): Uint8Array {
  return v instanceof ArrayBuffer ? new Uint8Array(v) : new Uint8Array(v.buffer, v.byteOffset, v.byteLength);
}
