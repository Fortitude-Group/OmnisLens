import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { InternalsClient, defaultUrl, pageChat, type PrefillMatrix, type SocketLike } from '../src/client.js';
import { FrameError, decodeMatrix, decodeTraceFrame, requestHash } from '../src/frames.js';
import type { ServerMessage, TraceFrame } from '../src/protocol.js';

const fixture = (name: string): Buffer => readFileSync(join(import.meta.dirname, 'fixtures', name));
const json = (name: string): unknown => JSON.parse(fixture(name).toString('utf8'));

interface Expected extends TraceFrame {
  request_id: string;
}

describe('golden TokenTrace frame', () => {
  const expected = json('token_trace.expected.json') as Expected;

  it('decodes to exactly what the Rust encoder was given', () => {
    const want: Partial<Expected> = { ...expected };
    delete want.request_id;
    expect(decodeTraceFrame(fixture('token_trace.bin'))).toEqual(want);
  });

  it('hashes the request id the way the server does', () => {
    expect(requestHash(expected.request_id)).toBe(expected.request_hash);
    expect(requestHash('')).toBe('cbf29ce484222325');
  });

  it('keeps unicode text intact', () => {
    const f = decodeTraceFrame(fixture('token_trace.bin'));
    expect(f.sections.find((s) => s.kind === 'text')).toEqual({ kind: 'text', text: 'Hello \u00e9' });
  });

  it('works on a Uint8Array view that does not start at byte 0', () => {
    const raw = fixture('token_trace.bin');
    const padded = new Uint8Array(raw.length + 5);
    padded.set(raw, 5);
    expect(decodeTraceFrame(padded.subarray(5)).token_id).toBe(1234);
  });

  it('rejects bad magic, a foreign major version and truncation', () => {
    const raw = new Uint8Array(fixture('token_trace.bin'));
    const badMagic = raw.slice();
    badMagic[0] = 0x58;
    expect(() => decodeTraceFrame(badMagic)).toThrow(FrameError);
    const v2 = raw.slice();
    v2[4] = 2;
    expect(() => decodeTraceFrame(v2)).toThrow(/major 2/);
    expect(() => decodeTraceFrame(raw.slice(0, 20))).toThrow(FrameError);
    expect(() => decodeTraceFrame(raw.slice(0, raw.length - 3))).toThrow(/past the frame/);
  });
});

describe('golden prefill matrix', () => {
  it('is a 3 x 3 causal matrix', () => {
    const { n, data } = decodeMatrix(fixture('prefill_matrix.bin'));
    expect(n).toBe(3);
    const third = 1 / 3;
    expect(Array.from(data)).toEqual([
      1, 0, 0,
      0.5, 0.5, 0,
      expect.closeTo(third, 3), expect.closeTo(third, 3), expect.closeTo(third, 3),
    ]);
  });

  it('refuses a payload that is not square', () => {
    expect(() => decodeMatrix(new Uint8Array(10))).toThrow(/not square/);
  });
});

class FakeSocket implements SocketLike {
  binaryType = '';
  readyState = 0;
  onopen: SocketLike['onopen'] = null;
  onclose: SocketLike['onclose'] = null;
  onerror: SocketLike['onerror'] = null;
  onmessage: SocketLike['onmessage'] = null;
  sent: string[] = [];
  constructor(readonly url: string) {}
  send(d: string): void {
    this.sent.push(d);
  }
  close(): void {
    this.readyState = 3;
    this.onclose?.({});
  }
  open(): void {
    this.readyState = 1;
    this.onopen?.({});
  }
  push(data: unknown): void {
    this.onmessage?.({ data });
  }
}

function harness(opts: { reconnect?: boolean } = {}) {
  const sockets: FakeSocket[] = [];
  const client = new InternalsClient({
    url: 'ws://test/v1/internals',
    makeSocket: (u) => {
      const s = new FakeSocket(u);
      sockets.push(s);
      return s;
    },
    minDelayMs: 1,
    ...opts,
  });
  const messages: ServerMessage[] = [];
  const traces: TraceFrame[] = [];
  const prefills: PrefillMatrix[] = [];
  const problems: Error[] = [];
  client.on('message', (m) => messages.push(m));
  client.on('trace', (t) => traces.push(t));
  client.on('prefill', (p) => prefills.push(p));
  client.on('problem', (e) => problems.push(e));
  return { client, sockets, messages, traces, prefills, problems };
}

const buffer = (b: Buffer): ArrayBuffer => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;

describe('InternalsClient', () => {
  it('decodes the hello fixture', () => {
    const h = harness();
    h.client.connect();
    h.sockets[0]!.open();
    h.sockets[0]!.push(fixture('hello.json').toString('utf8'));
    const hello = h.messages[0];
    expect(hello?.type).toBe('hello');
    if (hello?.type === 'hello') {
      expect(hello.protocol).toBe('1.0.0');
      expect(hello.model.layer_kinds).toHaveLength(hello.model.n_layers);
      expect(hello.steering_controls[0]?.range).toEqual([-4, 4]);
    }
  });

  it('treats the binary frame after prefill_attention as the matrix, and later ones as traces', () => {
    const h = harness();
    h.client.connect();
    const s = h.sockets[0]!;
    s.open();
    s.push(JSON.stringify({ type: 'prefill_attention', request_id: 'r', layer: 11, head: 'mean' }));
    s.push(buffer(fixture('prefill_matrix.bin')));
    s.push(buffer(fixture('token_trace.bin')));
    expect(h.prefills).toHaveLength(1);
    expect(h.prefills[0]).toMatchObject({ request_id: 'r', layer: 11, head: 'mean', n: 3 });
    expect(h.traces).toHaveLength(1);
    expect(h.traces[0]?.index).toBe(7);
    expect(h.problems).toEqual([]);
  });

  it('reports a corrupt frame and keeps going', () => {
    const h = harness();
    h.client.connect();
    const s = h.sockets[0]!;
    s.open();
    s.push(new Uint8Array([1, 2, 3]).buffer);
    s.push('{not json');
    s.push(buffer(fixture('token_trace.bin')));
    expect(h.problems).toHaveLength(2);
    expect(h.traces).toHaveLength(1);
  });

  it('sends the contract messages', () => {
    const h = harness();
    h.client.connect();
    const s = h.sockets[0]!;
    expect(h.client.steer('brevity', 1)).toBe(false); // not open yet
    s.open();
    h.client.subscribe([3, 7]);
    h.client.chat({ messages: [{ role: 'user', content: 'hi' }], max_tokens: 8 });
    h.client.steer('brevity', 2.5);
    h.client.resetSteering([{ id: 'brevity', strength: 2.5 }, { id: 'formality', strength: -1 }]);
    h.client.lensRequest('r', 4, 10);
    h.client.ablate('r', [1, 2]);
    expect(s.sent.map((m) => JSON.parse(m))).toEqual([
      { type: 'subscribe', attention_layers: [3, 7], full_rows: true },
      { type: 'chat', messages: [{ role: 'user', content: 'hi' }], max_tokens: 8 },
      { type: 'steer', id: 'brevity', strength: 2.5 },
      { type: 'steer', id: 'brevity', strength: 0 },
      { type: 'steer', id: 'formality', strength: 0 },
      { type: 'lens_request', request_id: 'r', index: 4, layer: 10 },
      { type: 'ablate', request_id: 'r', token_indexes: [1, 2] },
    ]);
  });

  it('reconnects and re-sends its subscription', async () => {
    const h = harness();
    h.client.connect();
    h.sockets[0]!.open();
    h.client.subscribe([11]);
    h.sockets[0]!.close();
    await new Promise((r) => setTimeout(r, 30));
    expect(h.sockets).toHaveLength(2);
    h.sockets[1]!.open();
    expect(h.sockets[1]!.sent.map((m) => JSON.parse(m).type)).toEqual(['subscribe']);
    h.client.close();
  });

  it('does not reconnect after close()', async () => {
    const h = harness();
    h.client.connect();
    h.client.close();
    await new Promise((r) => setTimeout(r, 30));
    expect(h.sockets).toHaveLength(1);
  });
});

describe('defaultUrl', () => {
  it('follows the page, and ?ws= overrides it', () => {
    expect(defaultUrl({ protocol: 'http:', host: 'localhost:8080', search: '' })).toBe(
      'ws://localhost:8080/v1/internals?protocol=1.0.0',
    );
    expect(defaultUrl({ protocol: 'https:', host: 'x.test', search: '' })).toMatch(/^wss:\/\/x\.test/);
    expect(defaultUrl({ protocol: 'http:', host: 'a', search: '?ws=ws://127.0.0.1:8765/v1/internals' })).toBe(
      'ws://127.0.0.1:8765/v1/internals',
    );
  });
});

describe('pageChat', () => {
  it('turns thinking off so a short answer is an answer, not the start of a reasoning trace', () => {
    expect(pageChat([{ role: 'user', content: 'hi' }], 48)).toEqual({
      messages: [{ role: 'user', content: 'hi' }],
      max_tokens: 48,
      temperature: 0,
      chat_template_kwargs: { enable_thinking: false },
    });
  });
});
