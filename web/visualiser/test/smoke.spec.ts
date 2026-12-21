// T070 smoke test (SC-006): a real `oil serve` with a real model, a real browser, one API
// request, and the glass box drawing it. Checks the attention ribbon's answer, the memory view
// and the lens all render within 1 s of the reply, and saves a screenshot.
//
// Needs a built `oil`, a GPU and qwen3.5:0.8b, so it only runs when asked:
//   cd web/visualiser && OIL_SMOKE=1 ../../node_modules/.bin/vitest run --config vite.config.ts smoke
// (vitest.config.ts only picks up *.test.ts, so the normal visualiser run never starts a model.)
// Optional: OIL_BIN (default target/debug/oil[.exe]), OIL_SMOKE_MODEL (default qwen3.5:0.8b),
// OIL_SMOKE_SHOT (screenshot path, default web/visualiser/test-results/glass-box.png).

import { spawn, type ChildProcess } from 'node:child_process';
import { mkdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { chromium, type Browser } from 'playwright';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';

const repo = resolve(import.meta.dirname, '../../..');
const bin = process.env['OIL_BIN'] ?? join(repo, 'target', 'debug', process.platform === 'win32' ? 'oil.exe' : 'oil');
const model = process.env['OIL_SMOKE_MODEL'] ?? 'qwen3.5:0.8b';
const shot = process.env['OIL_SMOKE_SHOT'] ?? join(repo, 'web', 'visualiser', 'test-results', 'glass-box.png');
const port = 18_000 + Math.floor(Math.random() * 1000);
const base = `http://127.0.0.1:${port}`;
const run = process.env['OIL_SMOKE'] === '1';

let server: ChildProcess | undefined;
let browser: Browser | undefined;
let log = '';

async function waitForHealth(timeoutMs: number): Promise<void> {
  const until = Date.now() + timeoutMs;
  while (Date.now() < until) {
    if (server?.exitCode != null) throw new Error(`oil serve exited ${server.exitCode}:\n${log}`);
    try {
      const r = await fetch(`${base}/health`, { signal: AbortSignal.timeout(2000) });
      if (r.ok) return;
    } catch {
      // not up yet
    }
    await new Promise((r) => setTimeout(r, 500));
  }
  throw new Error(`oil serve was not healthy after ${timeoutMs} ms:\n${log}`);
}

describe.skipIf(!run)('glass box against a real model', () => {
  beforeAll(async () => {
    server = spawn(bin, ['serve', model, '--port', String(port), '--log', 'error'], { cwd: repo });
    server.stdout?.on('data', (d) => (log += String(d)));
    server.stderr?.on('data', (d) => (log += String(d)));
    await waitForHealth(240_000);
    // The glass box draws with WebGL (three.js). The full Chromium build in new headless mode
    // keeps GPU rasterisation; the old headless shell falls back to software and lags.
    browser = await chromium.launch({ channel: 'chromium', args: ['--ignore-gpu-blocklist'] });
  }, 300_000);

  afterAll(async () => {
    server?.kill();
    await browser?.close();
  }, 30_000);

  it('draws the ribbon, memory and lens within 1 s of an API reply', async () => {
    const page = await browser!.newPage({ viewport: { width: 1600, height: 900 } });
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(String(e)));
    const frames: string[] = [];
    page.on('websocket', (ws) =>
      ws.on('framereceived', (f) => {
        const kind = typeof f.payload === 'string' ? (/"type":"(\w+)"/.exec(f.payload)?.[1] ?? 'json') : 'binary';
        if (frames.at(-1) !== kind) frames.push(kind);
      }),
    );
    await page.goto(`${base}/`);
    await page.waitForSelector('#conn[data-state="open"]', { timeout: 15_000 });
    await expect.poll(() => page.textContent('#model-line'), { timeout: 15_000 }).toContain(model);
    // Let the render loop warm up (shaders compiled, frames flowing) before the request.
    // On a machine with a GPU this reads 60 fps; the old headless shell's software path reads 2.
    await expect
      .poll(async () => parseInt((await page.textContent('#fps')) ?? '', 10) || 0, { timeout: 20_000 })
      .toBeGreaterThanOrEqual(20);
    const fps = await page.textContent('#fps');

    const res = await fetch(`${base}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        model,
        messages: [{ role: 'user', content: 'Why is the sky blue? Answer in two sentences.' }],
        max_tokens: 48,
        temperature: 0,
      }),
      signal: AbortSignal.timeout(120_000),
    });
    expect(res.status).toBe(200);
    const body = (await res.json()) as { choices: { message: { content: string } }[] };
    const reply = body.choices[0]!.message.content;
    expect(reply.length).toBeGreaterThan(0);
    const t0 = Date.now();

    // Poll the DOM (not requestAnimationFrame: the 3D loop keeps the main thread busy) until
    // the ribbon's answer, the memory view and the lens all have this request's data.
    const state = () =>
      page.evaluate(() => ({
        answer: document.getElementById('answerA')?.hidden === false
          ? (document.getElementById('answerTextA')?.textContent ?? '')
          : '',
        memory: document.querySelector('#pane-memory .empty')?.hasAttribute('hidden') ?? false,
        lens: document.querySelector('#pane-lens .empty')?.hasAttribute('hidden') ?? false,
      }));
    // The lens only draws while its tab is open, so open it once the memory view has data.
    let seen = await state();
    let lensOpen = false;
    while (!(seen.answer && seen.memory && seen.lens) && Date.now() - t0 < 1000) {
      if (seen.memory && !lensOpen) {
        await page.click('#tab-lens');
        lensOpen = true;
      }
      await page.waitForTimeout(25);
      seen = await state();
    }
    const elapsed = Date.now() - t0;
    expect(seen, `after ${elapsed} ms (${fps}); websocket: ${frames.join(', ')}`).toEqual({
      answer: expect.stringMatching(/\S/),
      memory: true,
      lens: true,
    });
    await page.click('#tab-memory');
    await page.waitForTimeout(500);
    mkdirSync(dirname(shot), { recursive: true });
    await page.screenshot({ path: shot });
    console.log(`reply: ${reply}\nrendered ${elapsed} ms after the reply (${fps}); screenshot ${shot}`);
    expect(errors).toEqual([]);
  }, 180_000);
});
