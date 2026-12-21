// T104: greedy output in the browser equals the native engine's for 5 prompts (AB#2874).
//
// The demo page loads the OmnisLens core compiled to wasm32 (scripts/wasm/build.ps1) and the
// Qwen2.5 0.5B Q8_0 GGUF, then generates 64 greedy tokens for each of the first five prompts of
// the llama.cpp parity fixture (raw prompt ids, no chat template). The reference is the same
// core running natively: the ignored test crates/omnis-lens-core/tests/browser_parity_ref.rs.
// (`oil run --temp 0` is the eventual reference; it wraps the same Session::generate, so once
// it lands the ids it prints for these prompts must match too.)
//
// Run:  node tests/e2e/browser_parity.spec.ts
// Needs: a WebGPU-capable GPU, Chrome, the wasm package, the model at
// D:\omnis-lens-cache\models\qwen2.5-0.5b-instruct-q8_0.gguf (or OIL_QWEN25_GGUF).
// OIL_BROWSER_PARITY_REF=<json> reuses a reference written earlier instead of running cargo.
// Not picked up by `pnpm test` (it isn't a *.test.ts): it needs a GPU and a 675 MB model.

import { spawn } from 'node:child_process';
import { createReadStream, existsSync, readFileSync, statSync } from 'node:fs';
import { createServer as createHttpServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { chromium, type Browser } from 'playwright';
import { createServer as createViteServer, type ViteDevServer } from 'vite';

const ROOT = resolve(import.meta.dirname, '../..');
const MODEL =
  process.env.OIL_QWEN25_GGUF ?? 'D:\\omnis-lens-cache\\models\\qwen2.5-0.5b-instruct-q8_0.gguf';
const NEW_TOKENS = 64;

interface RefCase {
  id: string;
  prompt_ids: number[];
  ids: number[];
  llamacpp_ids: number[];
}

/** Rejects after `ms`: every wait in this test is bounded. */
function bounded<T>(p: Promise<T>, ms: number, what: string): Promise<T> {
  let timer: NodeJS.Timeout | undefined;
  const t = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new Error(`${what} took longer than ${ms / 1000} s`)), ms);
  });
  return Promise.race([p, t]).finally(() => clearTimeout(timer));
}

function run(cmd: string, args: string[], env: NodeJS.ProcessEnv, ms: number): Promise<void> {
  return bounded(
    new Promise<void>((res, rej) => {
      const child = spawn(cmd, args, { cwd: ROOT, env, stdio: 'inherit', shell: false });
      const timer = setTimeout(() => child.kill(), ms);
      child.on('exit', (code) => {
        clearTimeout(timer);
        if (code === 0) res();
        else rej(new Error(`${cmd} ${args.join(' ')} exited ${code}`));
      });
      child.on('error', rej);
    }),
    ms + 5_000,
    `${cmd} ${args[0]}`,
  );
}

async function nativeReference(): Promise<RefCase[]> {
  let path = process.env.OIL_BROWSER_PARITY_REF;
  if (!path) {
    path = join(tmpdir(), `oil-browser-parity-${process.pid}.json`);
    const args = ['test', '-p', 'omnis-lens-core', '--test', 'browser_parity_ref', '--', '--ignored', '--nocapture'];
    await run('cargo', args, { ...process.env, OIL_BROWSER_PARITY_OUT: path }, 20 * 60_000);
  }
  if (!existsSync(path)) throw new Error(`no native reference at ${path} (was the model or GPU missing?)`);
  return (JSON.parse(readFileSync(path, 'utf8')) as { cases: RefCase[] }).cases;
}

/** Serves the GGUF with CORS so the Vite page can fetch it. */
function serveModel(): Promise<Server> {
  const size = statSync(MODEL).size;
  const server = createHttpServer((req, res) => {
    if (req.url !== '/model.gguf') {
      res.writeHead(404).end();
      return;
    }
    res.writeHead(200, {
      'content-type': 'application/octet-stream',
      'content-length': String(size),
      'access-control-allow-origin': '*',
    });
    createReadStream(MODEL).pipe(res);
  });
  return new Promise((res) => server.listen(0, '127.0.0.1', () => res(server)));
}

function firstDiff(a: number[], b: number[]): number {
  let i = 0;
  while (i < a.length && i < b.length && a[i] === b[i]) i++;
  return i === a.length && i === b.length ? -1 : i;
}

async function main(): Promise<number> {
  if (!existsSync(join(ROOT, 'target/wasm-pkg/omnis_lens_core.js'))) {
    console.error('FAIL: no wasm package. Run scripts/wasm/build.ps1 first.');
    return 1;
  }
  if (!existsSync(MODEL)) {
    console.log(`SKIP: model not found at ${MODEL} (set OIL_QWEN25_GGUF)`);
    return 0;
  }
  const ref = await nativeReference();

  let model: Server | undefined;
  let vite: ViteDevServer | undefined;
  let browser: Browser | undefined;
  try {
    model = await serveModel();
    const modelUrl = `http://127.0.0.1:${(model.address() as AddressInfo).port}/model.gguf`;
    vite = await createViteServer({ configFile: join(ROOT, 'vite.config.ts'), logLevel: 'warn' });
    await bounded(vite.listen(), 30_000, 'starting Vite');
    const base = vite.resolvedUrls?.local[0];
    if (!base) throw new Error('Vite reported no local URL');

    // Headed system Chrome: headless Chromium refuses a WebGPU adapter on this box (see
    // vitest.gpu.config.ts). No SwiftShader: parity is about the real GPU path.
    browser = await bounded(
      chromium.launch({ channel: 'chrome', headless: false, args: ['--enable-unsafe-webgpu'] }),
      60_000,
      'launching Chrome',
    );
    const page = await browser.newPage();
    let shown = 0;
    page.on('console', (m) => {
      // Errors and warnings (Chrome reports WebGPU validation as warnings), capped.
      if ((m.type() === 'error' || m.type() === 'warning') && shown++ < 40) console.error(`[page] ${m.text()}`);
    });
    page.on('pageerror', (e) => console.error(`[page] ${e.message}`));
    await page.goto(`${base}?model=${encodeURIComponent(modelUrl)}`, { timeout: 60_000 });
    // Ready (`__lens` set) or failed (the page offers its file picker instead).
    await page.waitForFunction(
      () => '__lens' in window || document.getElementById('pickrow')?.hidden === false,
      null,
      { timeout: 10 * 60_000, polling: 500 },
    );
    if (!(await page.evaluate(() => '__lens' in window))) {
      const label = await page.textContent('#loadlabel').catch(() => '');
      throw new Error(`the page never loaded the model: ${label}`);
    }

    let failed = 0;
    const rates: number[] = [];
    for (const c of ref) {
      const got = await page.evaluate(
        async ({ ids, n }) => {
          type Tok = { id: number; tail: boolean; timeMs: number };
          const lens = (window as unknown as {
            __lens: { generateIds(ids: number[], o: object): AsyncGenerator<Tok> };
          }).__lens;
          const out: number[] = [];
          const times: number[] = [];
          for await (const t of lens.generateIds(ids, { maxNewTokens: n, temperature: 0 })) {
            if (t.tail) continue;
            out.push(t.id);
            times.push(t.timeMs);
          }
          return { ids: out, times };
        },
        { ids: c.prompt_ids, n: NEW_TOKENS },
      );
      const t = got.times;
      const first = t[0];
      const last = t[t.length - 1];
      if (t.length > 1 && first !== undefined && last !== undefined && last > first) {
        rates.push(((t.length - 1) * 1000) / (last - first));
      }
      const d = firstDiff(got.ids, c.ids);
      const vsLlama = firstDiff(got.ids, c.llamacpp_ids.slice(0, got.ids.length));
      if (d === -1) {
        console.log(`ok   ${c.id}: ${got.ids.length} ids identical to native` +
          ` (llama.cpp: ${vsLlama === -1 ? 'identical' : `first divergence at ${vsLlama}`})`);
      } else {
        failed++;
        console.log(`FAIL ${c.id}: first divergence from native at token ${d}` +
          ` (browser ${got.ids[d]}, native ${c.ids[d]}; lengths ${got.ids.length}/${c.ids.length})`);
      }
    }
    rates.sort((a, b) => a - b);
    const median = rates[Math.floor(rates.length / 2)];
    if (median !== undefined) console.log(`browser decode: median ${median.toFixed(1)} tok/s over ${rates.length} prompts`);
    console.log(failed === 0 ? `PASS: ${ref.length}/${ref.length} prompts identical` : `FAIL: ${failed}/${ref.length} prompts differ`);
    return failed === 0 ? 0 : 1;
  } finally {
    await bounded(browser?.close() ?? Promise.resolve(), 15_000, 'closing Chrome').catch(() => {});
    await bounded(vite?.close() ?? Promise.resolve(), 15_000, 'closing Vite').catch(() => {});
    model?.closeAllConnections();
    model?.close();
  }
}

main().then(
  (code) => process.exit(code),
  (e: unknown) => {
    console.error(`FAIL: ${(e as Error).message}`);
    process.exit(1);
  },
);
