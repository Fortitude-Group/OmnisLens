// Record the glass-box demo (T095): start `oil serve`, drive the visualiser through the shots
// below (ask, memory, lens, steering, fly-round), and save every frame Chrome paints with its time.
//
//   node scripts/record_demo.mjs [model] [outDir] [WxH]
//
// Defaults: qwen3.5:4b, docs/launch/video/capture. Writes frames/NNNNNN.jpg, frames.txt (an
// ffmpeg concat list with each frame's real duration) and segments.json (when each shot starts).
// scripts/build_demo_videos.mjs turns that into the landscape cut and the vertical short.
import { spawn } from 'node:child_process';
import { mkdirSync, rmSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';

const model = process.argv[2] ?? 'qwen3.5:4b';
const out = path.resolve(process.argv[3] ?? 'docs/launch/video/capture');
const port = 8093;
const base = `http://127.0.0.1:${port}`;
const bin = path.resolve(process.platform === 'win32' ? 'target/release/oil.exe' : 'target/release/oil');
const [W, H] = (process.argv[4] ?? '1920x1080').split('x').map(Number);

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function waitForHealth(server, ms) {
  const until = Date.now() + ms;
  while (Date.now() < until) {
    if (server.exitCode != null) throw new Error(`oil serve exited ${server.exitCode}`);
    try {
      if ((await fetch(`${base}/health`, { signal: AbortSignal.timeout(2000) })).ok) return;
    } catch {
      // not up yet
    }
    await sleep(500);
  }
  throw new Error('oil serve never became healthy');
}

// Type like a person: steady, with a little variation.
async function typeInto(page, sel, text) {
  await page.click(sel);
  await page.fill(sel, '');
  for (const ch of text) {
    await page.keyboard.type(ch);
    await sleep(38 + Math.random() * 40);
  }
}

// Click, then park the pointer off to the side and dismiss any explain tooltip it raised.
async function tap(page, sel) {
  await page.click(sel);
  await page.mouse.move(4, H / 2);
  await page.keyboard.press('Escape');
}

// Fold or unfold the prompt panel so it doesn't cover the beams.
async function panel(page, open) {
  const folded = await page.$eval('.atn-min', (b) => b.getAttribute('aria-expanded') === 'false').catch(() => null);
  if (folded === null) return;
  if (folded === open) await tap(page, '.atn-min');
}

async function setRange(page, sel, value) {
  await page.$eval(
    sel,
    (el, v) => {
      el.value = String(v);
      el.dispatchEvent(new Event('input', { bubbles: true }));
      el.dispatchEvent(new Event('change', { bubbles: true }));
    },
    value,
  );
}

// Slide a range input smoothly from its current value to `to` over `ms`.
async function glideRange(page, sel, to, ms) {
  const from = await page.$eval(sel, (el) => parseFloat(el.value));
  const steps = Math.max(1, Math.round(ms / 50));
  for (let i = 1; i <= steps; i++) {
    await setRange(page, sel, from + ((to - from) * i) / steps);
    await sleep(ms / steps);
  }
}

async function waitAnswer(page, panel, quietMs = 1200, maxMs = 30000) {
  const sel = `#answerText${panel}`;
  const until = Date.now() + maxMs;
  let last = '';
  let since = Date.now();
  while (Date.now() < until) {
    const t = (await page.textContent(sel).catch(() => '')) ?? '';
    if (t !== last) {
      last = t;
      since = Date.now();
    } else if (t.length > 0 && Date.now() - since > quietMs) {
      return t;
    }
    await sleep(100);
  }
  return last;
}

async function main() {
  rmSync(out, { recursive: true, force: true });
  mkdirSync(path.join(out, 'frames'), { recursive: true });

  const env = { ...process.env, OIL_CACHE_DIR: process.env.OIL_CACHE_DIR ?? 'D:\\omnis-lens-cache' };
  const server = spawn(bin, ['serve', model, '--port', String(port), '--log', 'error'], { env });
  server.stderr.on('data', (d) => process.stderr.write(d));
  try {
    await waitForHealth(server, 240_000);
    const browser = await chromium.launch({ channel: 'chromium', args: ['--ignore-gpu-blocklist'] });
    const page = await browser.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
    await page.goto(`${base}/`);
    await page.waitForSelector('#conn[data-state="open"]', { timeout: 20_000 });
    await page.waitForFunction(() => (document.querySelector('#model-line')?.textContent ?? '').length > 5);
    // Let shaders compile and the frame rate settle before recording.
    for (let i = 0; i < 60; i++) {
      if ((parseInt((await page.textContent('#fps')) ?? '', 10) || 0) >= 45) break;
      await sleep(250);
    }
    await page.click('#tab-view');
    await setRange(page, '#spinspeed', 0.5);
    await page.selectOption('select#effect', 'embers').catch(() => {});
    await setRange(page, '#bloom', 0.55).catch(() => {});
    await page.click('#tab-memory');
    await page.click('#clear').catch(() => {});

    // Every painted frame, with Chrome's own timestamp.
    const cdp = await page.context().newCDPSession(page);
    const frames = [];
    cdp.on('Page.screencastFrame', async (f) => {
      const n = frames.length;
      const file = `frames/${String(n).padStart(6, '0')}.jpg`;
      writeFileSync(path.join(out, file), Buffer.from(f.data, 'base64'));
      frames.push({ file, t: f.metadata.timestamp });
      cdp.send('Page.screencastFrameAck', { sessionId: f.sessionId }).catch(() => {});
    });
    const segments = [];
    const mark = (id) => {
      segments.push({ id, t: Date.now() / 1000 });
      console.log(`${id} at frame ${frames.length}`);
    };
    await cdp.send('Page.startScreencast', { format: 'jpeg', quality: 92, maxWidth: W, maxHeight: H });
    await sleep(800);

    // 1. Ask it something, and watch attention build token by token.
    mark('ask');
    await sleep(1500);
    await typeInto(page, '#promptA', 'Write about the ocean');
    await sleep(400);
    await tap(page, '#goA');
    await waitAnswer(page, 'A');
    await sleep(2500);
    await panel(page, false);
    await sleep(3000);

    // 2. Memory: the Gated DeltaNet state, three ways.
    mark('memory');
    for (const label of ['Decay', 'Write', 'Surprise']) {
      await tap(page, `#pane-memory .seg .seg-btn:has-text("${label}")`).catch(() => {});
      await sleep(3200);
    }

    // 3. The logit lens: what each layer would say, scrubbed across the answer.
    mark('lens');
    await tap(page, '#tab-lens');
    await sleep(1500);
    const lensRange = '#pane-lens input[type=range]';
    const max = await page.$eval(lensRange, (el) => parseFloat(el.max)).catch(() => 0);
    if (max > 0) {
      await setRange(page, lensRange, 1);
      await sleep(600);
      await glideRange(page, lensRange, max, 7000);
    }
    await sleep(2500);

    // 4. Steering: same prompt, cheerful in A, gloomy in B.
    mark('steer');
    await tap(page, '#tab-steering');
    await panel(page, true);
    await sleep(1200);
    const slider = '#pane-steering .steer-ctl:has(.steer-name:has-text("heerful")) input[type=range]';
    const prompt = 'Describe a rainy Monday morning in two sentences.';
    await glideRange(page, slider, 5.5, 1500);
    await sleep(500);
    await typeInto(page, '#promptA', prompt);
    await tap(page, '#goA');
    await waitAnswer(page, 'A');
    await sleep(1500);
    await glideRange(page, slider, -5.5, 2200);
    await sleep(500);
    await typeInto(page, '#promptB', prompt);
    await tap(page, '#goB');
    await waitAnswer(page, 'B');
    await sleep(4000);
    await glideRange(page, slider, 0, 900);

    // 5. Fly around it.
    mark('fly');
    await tap(page, '#tab-view');
    await panel(page, false);
    await glideRange(page, '#spinspeed', 1.6, 2000);
    await sleep(6000);
    await glideRange(page, '#spinspeed', 0.4, 2000);
    await sleep(1500);
    mark('end');

    await cdp.send('Page.stopScreencast');
    await sleep(300);
    await browser.close();

    // The concat list: each frame lasts until the next one was painted.
    const lines = ['ffconcat version 1.0'];
    for (let i = 0; i < frames.length; i++) {
      const dur = i + 1 < frames.length ? frames[i + 1].t - frames[i].t : 1 / 30;
      lines.push(`file '${frames[i].file}'`, `duration ${Math.max(dur, 0.001).toFixed(4)}`);
    }
    lines.push(`file '${frames.at(-1).file}'`);
    writeFileSync(path.join(out, 'frames.txt'), lines.join('\n') + '\n');
    const t0 = frames[0].t;
    writeFileSync(
      path.join(out, 'segments.json'),
      JSON.stringify(
        { model, t0, length: frames.at(-1).t - t0, segments: segments.map((s) => ({ id: s.id, at: s.t - t0 })) },
        null,
        1,
      ),
    );
    console.log(`${frames.length} frames over ${(frames.at(-1).t - t0).toFixed(1)} s in ${out}`);
  } finally {
    server.kill();
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
