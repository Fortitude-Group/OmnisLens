/**
 * T013: run the app's race (our TS engine vs transformers.js, Qwen2.5-0.5B) in Chrome and record tok/s.
 *
 *   node scripts/baseline/browser-baseline.ts --gpu high --runs 10 --out results/baseline/browser-engine-3080ti.json
 *   node scripts/baseline/browser-baseline.ts --gpu low  --out results/baseline/browser-engine-uhd750.json
 *   (add --vulkan to run Chrome with --use-angle=vulkan --enable-features=Vulkan)
 *
 * Needs: node_modules (playwright, vite), real Chrome at its default path, public/weights.int4.bin,
 * public/vocab.json, public/merges.txt, and network for the transformers.js ONNX model on first use.
 * One warm-up race is run first and recorded separately (it downloads and compiles the transformers.js
 * model); the `runs` races after it are the measurement. The page is reused between races, as a visitor's would be.
 * Chrome's profile (and so the ONNX download cache) lives under OIL_CACHE_DIR (default D:\omnis-lens-cache).
 */
import { spawn } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { chromium } from 'playwright';

const args = process.argv.slice(2);
const opt = (name: string, def: string): string => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 && args[i + 1] ? args[i + 1]! : def;
};
const gpu = opt('gpu', 'high');
const runs = Number(opt('runs', '10'));
const out = opt('out', `results/baseline/browser-engine-${gpu}.json`);
const vulkan = args.includes('--vulkan');
const port = Number(opt('port', '5199'));
const cache = process.env.OIL_CACHE_DIR ?? 'D:\\omnis-lens-cache';
const profile = join(cache, `chrome-profile-${gpu}${vulkan ? '-vulkan' : ''}`);
mkdirSync(profile, { recursive: true });

const vite = spawn(process.execPath, ['node_modules/vite/bin/vite.js', '--port', String(port), '--strictPort'], {
  env: { ...process.env, NO_COLOR: '1' },
  stdio: ['ignore', 'pipe', 'pipe'],
});
await new Promise<void>((resolve, reject) => {
  const t = setTimeout(() => reject(new Error('vite did not start in 120 s')), 120_000);
  vite.stdout.on('data', (d: Buffer) => {
    if (String(d).includes('Local')) {
      clearTimeout(t);
      resolve();
    }
  });
  vite.on('exit', (c) => reject(new Error(`vite exited ${c}`)));
});

const chromeArgs = [
  '--enable-unsafe-webgpu',
  '--enable-features=WebGPUDeveloperFeatures',
  gpu === 'low' ? '--force_low_power_gpu' : '--force_high_performance_gpu',
  `--use-webgpu-power-preference=${gpu === 'low' ? 'low-power' : 'high-performance'}`,
  ...(vulkan ? ['--use-angle=vulkan', '--enable-features=Vulkan,UseSkiaRenderer'] : []),
];
const ctx = await chromium.launchPersistentContext(profile, {
  channel: 'chrome',
  headless: false,
  args: chromeArgs,
  viewport: { width: 1280, height: 900 },
});
const page = ctx.pages()[0] ?? (await ctx.newPage());
page.on('crash', () => console.error('page crashed'));
page.on('close', () => console.error('page closed'));
page.on('console', (m) => m.type() === 'error' && console.error('console:', m.text().slice(0, 200)));
page.on('pageerror', (e) => console.error('pageerror', e.message));
try {
  await page.goto(`http://localhost:${port}/`);
  await page.waitForSelector('#app:not([hidden])', { timeout: 10 * 60_000 });
  const adapter = await page.evaluate(async () => {
    const a = await navigator.gpu.requestAdapter({ powerPreference: undefined });
    const i = a?.info;
    return i ? { vendor: i.vendor, architecture: i.architecture, device: i.device, description: i.description } : null;
  });
  const capsText = await page.locator('#caps').innerText();
  const version = ctx.browser()?.version() ?? 'unknown';
  console.log('chrome', version, 'adapter', JSON.stringify(adapter), '\n' + capsText);

  const prompt = 'Explain how a transformer language model works, step by step.';
  const race = async () => {
    await page.fill('#prompt', prompt);
    await page.click('#raceLongBtn');
    await page.waitForFunction(
      () => {
        const v = document.getElementById('raceVerdict') as HTMLElement;
        const s = document.getElementById('raceStatus')!.textContent ?? '';
        return !v.hidden || s.includes('failed');
      },
      undefined,
      { timeout: 15 * 60_000 },
    );
    const status = await page.locator('#raceStatus').innerText();
    if (status.includes('failed')) throw new Error(status);
    const t = (id: string) => page.locator(`#${id}`).innerText();
    const num = (s: string) => (Number.isFinite(parseFloat(s)) ? parseFloat(s) : null);
    return {
      ours_tps: num(await t('oursTps')),
      ours_ttft_ms: num(await t('oursTtft')),
      tjs_tps: num(await t('tjTps')),
      tjs_ttft_ms: num(await t('tjTtft')),
      ours_tokens: num(await t('count')),
      verdict: await t('raceVerdict'),
    };
  };
  const warmup = await race();
  console.log('warmup', JSON.stringify(warmup));
  const results = [];
  let error: string | null = null;
  for (let i = 0; i < runs; i++) {
    try {
      const r = await race();
      results.push(r);
      console.log(i + 1, JSON.stringify(r));
    } catch (e) {
      // Keep what finished: a hung race on the iGPU must not throw away the earlier ones.
      error = `race ${i + 1} failed: ${(e as Error).message.split('\n')[0]}`;
      console.error(error);
      break;
    }
  }
  const stat = (xs: (number | null)[]) => {
    const v = xs.filter((x): x is number => x !== null);
    const mean = v.reduce((a, b) => a + b, 0) / v.length;
    const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, v.length - 1));
    const s = [...v].sort((a, b) => a - b);
    return { n: v.length, mean, sd, median: s[Math.floor(s.length / 2)], min: s[0], max: s[s.length - 1] };
  };
  const doc = {
    task: 'T013 browser baseline (a)',
    date: new Date().toISOString(),
    chrome: version,
    chrome_args: chromeArgs,
    gpu_preference: gpu,
    adapter,
    caps_panel: capsText,
    prompt,
    max_new_tokens: 200,
    published: { ours_tps: 11.6, transformers_js_tps: 20.3 },
    warmup,
    error,
    runs: results,
    summary: {
      ours_tps: stat(results.map((r) => r.ours_tps)),
      tjs_tps: stat(results.map((r) => r.tjs_tps)),
      ours_ttft_ms: stat(results.map((r) => r.ours_ttft_ms)),
      tjs_ttft_ms: stat(results.map((r) => r.tjs_ttft_ms)),
    },
  };
  mkdirSync(dirname(out), { recursive: true });
  writeFileSync(out, JSON.stringify(doc, null, 2));
  console.log('wrote', out, JSON.stringify(doc.summary));
} finally {
  await ctx.close();
  vite.kill();
}
