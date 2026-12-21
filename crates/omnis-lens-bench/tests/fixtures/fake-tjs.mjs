// Fake of bench/transformersjs/run.mjs: same line protocol, no browser. FAKE_MODE=hang makes `run` never answer.
import { createInterface } from 'node:readline';
const out = (o) => process.stdout.write(JSON.stringify(o) + '\n');
if (process.env.FAKE_MODE === 'nostart') { out({ event: 'failed', error: 'no WebGPU adapter' }); process.exit(1); }
out({ event: 'ready', load_ms: 5, transformers: '4.3.2', chrome: '150.0.1', adapter: { vendor: 'nvidia', architecture: 'ampere', device: '', description: 'RTX' } });
for await (const line of createInterface({ input: process.stdin })) {
  const r = JSON.parse(line);
  if (r.cmd === 'quit') break;
  if (process.env.FAKE_MODE === 'hang') continue;
  if (r.depth === 999) { out({ ok: false, error: 'generated 3 of 8 tokens' }); continue; }
  out({ ok: true, sample: { load_ms: null, ttft_ms: 100 + r.depth, prefill_tok_s: 1000, decode_tok_s: 50 } });
}
