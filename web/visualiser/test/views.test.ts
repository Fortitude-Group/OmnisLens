import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { InternalsClient } from '../src/client.js';
import { extent, ramp } from '../src/ui/heatmap.js';
import { Store, meanRow, lensKey } from '../src/store.js';
import { EXPLANATIONS } from '../src/views/explain.js';
import { COMPANY, PRODUCTS, withUtm } from '../src/views/footer.js';
import { beliefs } from '../src/views/lens.js';
import { describe as describeMemory } from '../src/views/memory.js';
import { clamp } from '../src/views/steering.js';

const fixture = (n: string): Buffer => readFileSync(join(import.meta.dirname, 'fixtures', n));
const ab = (b: Buffer): ArrayBuffer => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;

describe('explanations', () => {
  it('give every figure a what, a why and a what-follows', () => {
    for (const [id, e] of Object.entries(EXPLANATIONS)) {
      for (const field of ['title', 'what', 'why', 'next'] as const) {
        expect(e[field].length, `${id}.${field}`).toBeGreaterThan(20 * Number(field !== 'title'));
      }
    }
  });
  it('contain no em dashes and no hype', () => {
    const all = JSON.stringify(EXPLANATIONS);
    expect(all).not.toMatch(/\u2014|\u2013/);
    expect(all).not.toMatch(/revolutionary|seamless|cutting-edge|unleash/i);
  });
});

describe('footer', () => {
  it('links the company and at least two products, all UTM tagged', () => {
    expect(COMPANY.url).toBe('https://fortitude-omnis.group');
    expect(PRODUCTS.length).toBeGreaterThanOrEqual(2);
    for (const l of [COMPANY, ...PRODUCTS]) {
      const u = new URL(withUtm(l.url));
      expect(u.searchParams.get('utm_source')).toBe('omnislens');
      expect(u.searchParams.get('utm_medium')).toBe('visualiser');
    }
  });
  it('keeps an existing query string', () => {
    expect(withUtm('https://x.test/a?b=1')).toBe('https://x.test/a?b=1&utm_source=omnislens&utm_medium=visualiser');
  });
});

describe('store', () => {
  function feed() {
    const client = new InternalsClient({ url: 'x', makeSocket: () => { throw new Error('unused'); } });
    const store = new Store(client);
    const changes: string[] = [];
    store.onChange((c) => changes.push(c.kind));
    store.followLayer = 3;
    client.onData(fixture('hello.json').toString('utf8'));
    store.followLayer = 3;
    client.onData(
      JSON.stringify({
        type: 'request_start',
        request_id: 'req-golden',
        source: 'api',
        context_tokens: Array.from({ length: 7 }, (_, i) => ({ id: i, text: `w${i}`, special: false })),
        prompt_len: 7,
      }),
    );
    return { client, store, changes };
  }

  it('turns a golden trace into a token record', () => {
    const { client, store, changes } = feed();
    client.onData(ab(fixture('token_trace.bin')));
    const req = store.requests.get('req-golden');
    const tok = req?.tokens[0];
    expect(changes).toEqual(['hello', 'start', 'token']);
    expect(tok?.index).toBe(7);
    expect(tok?.text).toBe('Hello \u00e9');
    expect(tok?.memory.get(0)).toHaveLength(6); // two heads, three values each
    expect(tok?.memory.get(0)?.[0]).toBe(0.5); // head 0 decay
    expect(tok?.lens?.layers).toHaveLength(2);
    // Followed layer 3: head 0 attends to 0 (0.5) and 4 (0.25), head 1 to 1 (0.75); mean of two heads.
    expect(tok?.attention?.slice(0, 5)).toEqual([0.25, 0.375, 0, 0, 0.125]);
  });

  it('ignores a trace for a request it never saw start', () => {
    const client = new InternalsClient({ url: 'x', makeSocket: () => { throw new Error('unused'); } });
    const store = new Store(client);
    client.onData(ab(fixture('token_trace.bin')));
    expect(store.requests.size).toBe(0);
  });

  it('keeps lens replies and eviction errors', () => {
    const { client, store } = feed();
    client.onData(JSON.stringify({ type: 'lens_full', request_id: 'req-golden', index: 7, layer: 5, top: [{ id: 9, text: ' cat', prob: 0.6 }] }));
    const req = store.requests.get('req-golden');
    expect(req?.lensFull.get(lensKey(7, 5))?.[0]?.text).toBe(' cat');
    expect(store.wordFor(req!, 9)).toBe(' cat');
    expect(store.wordFor(req!, 77)).toBe('#77');
    client.onData(JSON.stringify({ type: 'error', code: 'trace_evicted', message: 'gone', request_id: 'req-golden', index: 2 }));
    expect(req?.evictedLens.has('2')).toBe(true);
  });

  it('follows steering broadcasts and the hello layer kinds', () => {
    const { client, store } = feed();
    expect(store.attentionLayers).toEqual([3, 7, 11, 15, 19, 23]);
    expect(store.memoryLayers).toHaveLength(18);
    client.onData(JSON.stringify({ type: 'steering_state', controls: [{ id: 'brevity', strength: 2 }] }));
    expect(store.controls.find((c) => c.id === 'brevity')?.strength).toBe(2);
  });

  it('averages head rows into one dense row', () => {
    expect(meanRow([[{ pos: 0, w: 1 }], [{ pos: 1, w: 1 }]], 3)).toEqual([0.5, 0.5, 0]);
    expect(meanRow([[{ pos: 9, w: 1 }]], 3)).toEqual([0, 0, 0]); // a position at or after the token is ignored
  });
});

describe('view helpers', () => {
  it('softmax beliefs sum to one and keep the order', () => {
    const b = beliefs([1, 3, 2]);
    expect(b.reduce((a, c) => a + c, 0)).toBeCloseTo(1, 6);
    expect(b[1]).toBeGreaterThan(b[2] ?? 1);
  });
  it('clamps steering to the control range', () => {
    expect(clamp(9, [-4, 4])).toBe(4);
    expect(clamp(-9, [-4, 4])).toBe(-4);
    expect(clamp(1.5, [-4, 4])).toBe(1.5);
  });
  it('reads memory values in plain words', () => {
    expect(describeMemory('decay', 0.1)).toMatch(/forgetting/);
    expect(describeMemory('decay', 0.95)).toMatch(/holding on/);
    expect(describeMemory('surprise', 2)).toMatch(/surprise/);
  });
  it('heatmap helpers handle empty data and ramps', () => {
    expect(extent(2, 2, () => null)).toEqual([0, 1]);
    expect(extent(1, 3, (_r, c) => c)).toEqual([0, 2]);
    expect(ramp([[0, 0, 0], [255, 255, 255]])(0.5)).toEqual([127.5, 127.5, 127.5]);
  });
});
