// transformers.js runner for the OmnisLens benchmark (T079).
//
// Chrome + WebGPU, driven line by line over stdin/stdout so the Rust harness can interleave it with
// other engines run by run:
//
//   node run.mjs --model onnx-community/Qwen3.5-4B-ONNX-OPT --dtype q4f16 [--gpu high|low] [--vulkan]
//
//   stdout, one JSON object per line (logs go to stderr):
//     {"event":"ready","load_ms":..,"transformers":"4.3.2","chrome":"..","adapter":{..}}
//     {"ok":true,"sample":{"load_ms":null,"ttft_ms":..,"prefill_tok_s":..,"decode_tok_s":..}}
//     {"ok":false,"error":".."}
//   stdin, one JSON object per line:
//     {"cmd":"run","depth":512,"prompt_tokens":512,"gen_tokens":128}
//     {"cmd":"quit"}
//
// What one "run" measures (token ids are fixed and pre-tokenised, so tokenisation is excluded):
//   A: prefill depth+prompt_tokens tokens and generate 1  -> ttft_a
//   B: prefill depth tokens (1 if depth is 0) and generate gen_tokens -> ttft_b, decode speed
//   ttft_ms = ttft_a; decode_tok_s = (gen_tokens - 1) / (time from first to last token);
//   prefill_tok_s = prompt_tokens / (ttft_a - ttft_b) at depth > 0, prompt_tokens / ttft_a at depth 0.
// Chrome's profile (and so the ONNX download cache) lives under OIL_CACHE_DIR.
import { createServer } from 'node:http';
import { createReadStream, mkdirSync, existsSync, statSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { join, extname, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const here = dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const opt = (name, def) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 && args[i + 1] ? args[i + 1] : def;
};
const model = opt('model', 'onnx-community/Qwen3.5-4B-ONNX-OPT');
const dtype = opt('dtype', 'q4f16');
const gpu = opt('gpu', 'high');
const vulkan = args.includes('--vulkan');
const loadTimeoutMs = Number(opt('load-timeout-s', '1800')) * 1000;
const cache = process.env.OIL_CACHE_DIR ?? join(process.env.LOCALAPPDATA ?? process.env.HOME ?? '.', 'omnis-lens', 'cache');
const profile = join(cache, `chrome-profile-tjs-${gpu}${vulkan ? '-vulkan' : ''}`);
mkdirSync(profile, { recursive: true });

const log = (...a) => console.error('[tjs]', ...a);
const out = (o) => process.stdout.write(JSON.stringify(o) + '\n');

// Static server: the page, the transformers.js web bundle, and onnxruntime-web's bundle and wasm files.
const roots = {
  '/dist/': resolve(here, 'node_modules/@huggingface/transformers/dist'),
  '/ort/': resolve(here, 'node_modules/onnxruntime-web/dist'),
};
const types = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json' };
// The web bundle imports onnxruntime by bare name, so map both names to one ORT build (one Tensor class).
const page = `<!doctype html><meta charset=utf-8><title>tjs bench</title>
<script type=importmap>{"imports":{"onnxruntime-web/webgpu":"/ort/ort.webgpu.bundle.min.mjs","onnxruntime-common":"/shim/common.js"}}</script>
<script type=module>
import * as T from '/dist/transformers.web.min.js';
T.env.backends.onnx.wasm.wasmPaths = '/ort/';
window.T = T;
window.ready = true;
</script>`;
const server = createServer((req, res) => {
  const url = new URL(req.url, 'http://x').pathname;
  if (url === '/shim/common.js') return res.writeHead(200, { 'content-type': 'text/javascript' }).end("export * from '/ort/ort.webgpu.bundle.min.mjs';");
  if (url === '/') return res.writeHead(200, { 'content-type': 'text/html' }).end(page);
  const prefix = Object.keys(roots).find((p) => url.startsWith(p));
  const file = prefix ? resolve(roots[prefix], '.' + url.slice(prefix.length - 1)) : null;
  if (!file || !file.startsWith(roots[prefix]) || !existsSync(file) || !statSync(file).isFile()) {
    return res.writeHead(404).end();
  }
  res.writeHead(200, { 'content-type': types[extname(file)] ?? 'application/octet-stream' });
  createReadStream(file).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const port = server.address().port;

const ctx = await chromium.launchPersistentContext(profile, {
  channel: 'chrome',
  headless: false,
  args: [
    '--enable-unsafe-webgpu',
    gpu === 'low' ? '--force_low_power_gpu' : '--force_high_performance_gpu',
    `--use-webgpu-power-preference=${gpu === 'low' ? 'low-power' : 'high-performance'}`,
    ...(vulkan ? ['--use-angle=vulkan', '--enable-features=Vulkan,UseSkiaRenderer'] : []),
  ],
});
const shutdown = async (code) => {
  try { await ctx.close(); } catch {}
  server.close();
  process.exit(code);
};
const pg = ctx.pages()[0] ?? (await ctx.newPage());
pg.on('console', (m) => m.type() === 'error' && log('console:', m.text().slice(0, 200)));
pg.on('pageerror', (e) => log('pageerror:', String(e.message).slice(0, 300)));
pg.on('response', (r) => r.status() >= 400 && log('http', r.status(), r.url().slice(0, 160)));
pg.on('crash', () => { out({ event: 'crashed' }); shutdown(2); });

try {
  await pg.goto(`http://127.0.0.1:${port}/`);
  await pg.waitForFunction('window.ready === true', undefined, { timeout: 60_000 });
  const info = await pg.evaluate(
    async ({ model, dtype }) => {
      const T = window.T;
      const a = await navigator.gpu?.requestAdapter();
      if (!a) throw new Error('no WebGPU adapter');
      const t0 = performance.now();
      const tok = await T.AutoTokenizer.from_pretrained(model);
      const lm = await T.AutoModelForCausalLM.from_pretrained(model, { dtype, device: 'webgpu' });
      const load_ms = performance.now() - t0;
      const text = 'The quick brown fox jumps over the lazy dog while the committee reviews the budget for the harbour crossing. '.repeat(400);
      const ids = Array.from(tok(text, { add_special_tokens: false }).input_ids.data, Number);
      window.bench = { tok, lm, ids };
      const i = a.info;
      return { load_ms, ids: ids.length, adapter: { vendor: i.vendor, architecture: i.architecture, device: i.device, description: i.description } };
    },
    { model, dtype },
  );
  const version = await pg.evaluate(() => window.T.env.version ?? null);
  out({ event: 'ready', load_ms: info.load_ms, transformers: version, chrome: ctx.browser()?.version() ?? 'unknown', adapter: info.adapter, token_pool: info.ids });
} catch (e) {
  out({ event: 'failed', error: String(e.message ?? e).split('\n')[0] });
  await shutdown(1);
}

// One timed generation inside the page. Returns { ttft_ms, decode_s, tokens }.
const timeGen = `async ({ n, gen }) => {
  const { T } = window; const { lm, ids } = window.bench;
  if (n > ids.length) throw new Error('need ' + n + ' token ids, pool has ' + ids.length);
  const input_ids = new T.Tensor('int64', BigInt64Array.from(ids.slice(0, n), BigInt), [1, n]);
  const attention_mask = new T.Tensor('int64', new BigInt64Array(n).fill(1n), [1, n]);
  let first = 0, last = 0, count = 0, seenPrompt = false;
  const t0 = performance.now();
  const streamer = { put() { if (!seenPrompt) { seenPrompt = true; return; } const t = performance.now(); if (count === 0) first = t; last = t; count++; }, end() {} };
  await lm.generate({ input_ids, attention_mask, max_new_tokens: gen, min_new_tokens: gen, do_sample: false, streamer });
  if (count < gen) throw new Error('generated ' + count + ' of ' + gen + ' tokens');
  return { ttft_ms: first - t0, decode_s: (last - first) / 1000, tokens: count };
}`;

const timed = (n, gen) => pg.evaluate(({ src, n, gen }) => (0, eval)(src)({ n, gen }), { src: timeGen, n, gen });

async function run({ depth, prompt_tokens, gen_tokens }) {
  const a = await timed(depth + prompt_tokens, 1);
  const b = await timed(Math.max(depth, 1), gen_tokens);
  const prefill_s = depth > 0 ? (a.ttft_ms - b.ttft_ms) / 1000 : a.ttft_ms / 1000;
  if (!(prefill_s > 0) || !(b.decode_s > 0)) throw new Error('non-positive timing');
  return { load_ms: null, ttft_ms: a.ttft_ms, prefill_tok_s: prompt_tokens / prefill_s, decode_tok_s: (gen_tokens - 1) / b.decode_s };
}

const rl = createInterface({ input: process.stdin });
for await (const line of rl) {
  let req;
  try { req = JSON.parse(line); } catch { out({ ok: false, error: 'bad request' }); continue; }
  if (req.cmd === 'quit') break;
  if (req.cmd !== 'run') { out({ ok: false, error: 'unknown cmd' }); continue; }
  try {
    out({ ok: true, sample: await run(req) });
  } catch (e) {
    out({ ok: false, error: String(e.message ?? e).split('\n')[0] });
  }
}
await shutdown(0);
