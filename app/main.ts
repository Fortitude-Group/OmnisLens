/// <reference types="vite/client" />
import { hasWebGPU, type LensEngine, type LoadProgress } from './engine/lens.js';
import { loadFromFile, loadFromUrl } from './engine/model.js';
import { loadBench, runBench, type BenchResult } from './bench.js';
import prompts from '../examples/prompts.json';

const MAXNEW = 200;
const MAX_CTX = 2048;
const DEFAULT_SYSTEM = 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.';

// The OmnisLens core (Rust, compiled to wasm32) runs any GGUF it supports. `?model=<url>`
// or VITE_MODEL_URL picks the file; without one that loads, the page offers a file picker.
const MODEL_URL =
  new URLSearchParams(location.search).get('model') ??
  import.meta.env.VITE_MODEL_URL ??
  '/models/qwen2.5-0.5b-instruct-q8_0.gguf';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const caps = $('caps');
const loading = $('loading');
const loadfill = $<HTMLDivElement>('loadfill');
const loadlabel = $('loadlabel');
const nowebgpu = $('nowebgpu');
const app = $('app');
const chips = $('chips');
const promptEl = $<HTMLTextAreaElement>('prompt');
const go = $<HTMLButtonElement>('go');
const stream = $('stream');
const tps = $('tps');
const ttft = $('ttft');
const count = $('count');
const systemEl = $<HTMLTextAreaElement>('system');
const usesysEl = $<HTMLInputElement>('usesys');
const clearBtn = $<HTMLButtonElement>('clear');
const raceBtn = $<HTMLButtonElement>('raceBtn');
const raceLongBtn = $<HTMLButtonElement>('raceLongBtn');
const raceStatus = $('raceStatus');
const raceResults = $('raceResults');
const raceVerdict = $('raceVerdict');
const tjStream = $('tjStream');
const oursTps = $('oursTps');
const oursTtft = $('oursTtft');
const pickRow = $('pickrow');
const pickFile = $<HTMLInputElement>('pickfile');
const tjTps = $('tjTps');
const tjTtft = $('tjTtft');

systemEl.value = DEFAULT_SYSTEM;
systemEl.disabled = !usesysEl.checked;
usesysEl.addEventListener('change', () => (systemEl.disabled = !usesysEl.checked));

/** undefined would mean Qwen default; we pass an explicit string or null (none). */
const systemOption = (): string | null => (usesysEl.checked ? systemEl.value : null);

let engine: LensEngine | null = null;
let busy = false;

function renderCaps(): void {
  if (!engine) return;
  const r = engine.report();
  const feats = (r.granted_features as string[] | undefined) ?? [];
  const has = (f: string): string => (feats.includes(f) ? 'yes' : 'no');
  caps.innerHTML =
    `<b>WebGPU</b> ready\n${String(r.name || 'WebGPU adapter')}\n` +
    `subgroups: ${has('SUBGROUP')}  ·  f16: ${has('SHADER_F16')}\n` +
    `core: OmnisLens wasm  ·  ${engine.arch}  ·  ${(engine.weightBytes / 2 ** 20).toFixed(0)} MB`;
}

function renderChips(): void {
  for (const p of prompts as string[]) {
    const b = document.createElement('button');
    b.className = 'chip';
    b.textContent = p.length > 46 ? p.slice(0, 44) + '…' : p;
    b.title = p;
    b.addEventListener('click', () => {
      promptEl.value = p;
      void run();
    });
    chips.appendChild(b);
  }
}

interface Metrics {
  text: string;
  ttftMs: number;
  tps: number;
  tokens: number;
}

/** Stream our engine to the readout and return the same metrics the race panel shows. */
async function generateOurs(prompt: string): Promise<Metrics> {
  stream.textContent = '';
  tps.textContent = '—';
  ttft.textContent = '—';
  count.textContent = '0';

  let n = 0;
  let firstMs: number | null = null;
  let text = '';
  const t0 = performance.now();
  // Qwen's recommended sampling: greedy decoding loops on a model this small.
  for await (const tok of engine!.generate(prompt, {
    maxNewTokens: MAXNEW,
    system: systemOption(),
    temperature: 0.7,
    topK: 20,
    topP: 0.8,
    seed: Math.floor(Math.random() * 2 ** 31),
  })) {
    stream.textContent += tok.text;
    text += tok.text;
    if (tok.tail) continue; // held-back text, not a new token
    n++;
    const at = tok.timeMs - t0;
    if (firstMs === null) {
      firstMs = at;
      ttft.textContent = firstMs.toFixed(0);
    } else {
      const elapsed = (at - firstMs) / 1000;
      if (elapsed > 0) tps.textContent = ((n - 1) / elapsed).toFixed(1);
    }
    count.textContent = String(n);
  }
  const tpsVal = parseFloat(tps.textContent) || 0;
  return { text: text.trim(), ttftMs: firstMs ?? 0, tps: tpsVal, tokens: n };
}

function setBusy(v: boolean): void {
  busy = v;
  go.disabled = v;
  raceBtn.disabled = v;
  raceLongBtn.disabled = v;
}

async function run(): Promise<void> {
  if (!engine || busy) return;
  const prompt = promptEl.value.trim();
  if (!prompt) return;
  setBusy(true);
  try {
    await generateOurs(prompt);
  } catch (e) {
    stream.textContent += `\n\n[error: ${(e as Error).message}]`;
  } finally {
    setBusy(false);
  }
}

/** Words that both outputs share from the start, then where they part. */
function agreement(a: string, b: string): string {
  const aw = a.split(/\s+/).filter(Boolean);
  const bw = b.split(/\s+/).filter(Boolean);
  let i = 0;
  while (i < aw.length && i < bw.length && aw[i] === bw[i]) i++;
  if (i === aw.length && i === bw.length) return 'identical';
  if (i === 0) return 'diverge immediately';
  return `agree for ${i} words, then diverge`;
}

function showRace(ours: Metrics, tj: BenchResult): void {
  const fmtTps = (m: { tokens: number; tps: number }): string =>
    m.tokens > 1 && m.tps > 0 ? m.tps.toFixed(1) : '—';
  oursTps.textContent = fmtTps(ours);
  oursTtft.textContent = ours.ttftMs.toFixed(0);
  tjTps.textContent = fmtTps(tj);
  tjTtft.textContent = tj.ttftMs.toFixed(0);
  raceResults.hidden = false;

  const bits: string[] = [];
  if (ours.ttftMs > 0 && tj.ttftMs > 0) {
    const r = (Math.max(ours.ttftMs, tj.ttftMs) / Math.min(ours.ttftMs, tj.ttftMs)).toFixed(1);
    bits.push(`${ours.ttftMs <= tj.ttftMs ? 'ours' : 'transformers.js'} reaches the first token ${r}× sooner`);
  }
  if (ours.tokens > 1 && tj.tokens > 1 && ours.tps > 0 && tj.tps > 0) {
    const r = (Math.max(ours.tps, tj.tps) / Math.min(ours.tps, tj.tps)).toFixed(2);
    bits.push(`${ours.tps >= tj.tps ? 'ours' : 'transformers.js'} streams ${r}× faster`);
  }
  bits.push(`outputs ${agreement(ours.text, tj.text)}`);
  raceVerdict.textContent = bits.join('  ·  ');
  raceVerdict.hidden = false;
}

async function race(prompt: string): Promise<void> {
  if (!engine || busy) return;
  const trimmed = prompt.trim();
  if (!trimmed) return;
  setBusy(true);
  raceResults.hidden = true;
  raceVerdict.hidden = true;
  try {
    raceStatus.textContent = 'running OmnisLens…';
    const ours = await generateOurs(trimmed);

    raceStatus.textContent = 'loading transformers.js…';
    const generator = await loadBench((p) => {
      raceStatus.textContent =
        p.status === 'download'
          ? `downloading ONNX model… ${Math.round((p.frac ?? 0) * 100)}%`
          : `transformers.js: ${p.status}`;
    });

    raceStatus.textContent = 'running transformers.js…';
    tjStream.hidden = false;
    tjStream.textContent = '';
    const tj = await runBench(generator, trimmed, systemOption(), MAXNEW, (c) => {
      tjStream.textContent += c;
    });

    raceStatus.textContent = '';
    showRace(ours, tj);
  } catch (e) {
    raceStatus.textContent = `race failed: ${(e as Error).message}`;
  } finally {
    setBusy(false);
  }
}

function progress({ phase, frac }: LoadProgress): void {
  if (phase === 'download') {
    loadfill.style.width = `${Math.round(frac * 100)}%`;
    loadlabel.textContent = `Loading the model… ${Math.round(frac * 100)}%`;
  } else {
    loadfill.style.width = '100%';
    loadlabel.textContent = 'Uploading to the GPU and building kernels…';
  }
}

async function ready(e: LensEngine): Promise<void> {
  engine = e;
  // Warm-up pass so the first real generation excludes one-off pipeline creation.
  loadlabel.textContent = 'Warming up kernels…';
  for await (const _ of engine.generate('Hi', { maxNewTokens: 1 })) {
    void _;
  }
  loading.hidden = true;
  pickRow.hidden = true;
  app.hidden = false;
  renderCaps();
  renderChips();
  // The browser parity test drives the engine directly.
  (window as unknown as { __lens?: LensEngine }).__lens = engine;
}

async function boot(): Promise<void> {
  if (!(await hasWebGPU())) {
    caps.textContent = 'WebGPU: unavailable';
    nowebgpu.hidden = false;
    return;
  }
  loading.hidden = false;
  try {
    await ready(await loadFromUrl(MODEL_URL, MAX_CTX, progress));
  } catch (e) {
    loadlabel.textContent = `Couldn't load ${MODEL_URL}: ${(e as Error).message}. Pick a GGUF instead.`;
    pickRow.hidden = false;
  }
}

pickFile.addEventListener('change', () => {
  const file = pickFile.files?.[0];
  if (!file || engine) return;
  pickRow.hidden = true;
  loadFromFile(file, MAX_CTX, progress)
    .then(ready)
    .catch((e: unknown) => {
      loadlabel.textContent = `Load failed: ${(e as Error).message}`;
      pickRow.hidden = false;
    });
});

go.addEventListener('click', () => void run());
raceBtn.addEventListener('click', () => void race(promptEl.value));
raceLongBtn.addEventListener('click', () => {
  promptEl.value = 'Explain how a transformer language model works, step by step.';
  void race(promptEl.value);
});
promptEl.addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') void run();
});
clearBtn.addEventListener('click', () => {
  stream.textContent = '';
  tps.textContent = '—';
  ttft.textContent = '—';
  count.textContent = '0';
  promptEl.value = '';
  tjStream.textContent = '';
  tjStream.hidden = true;
  raceResults.hidden = true;
  raceVerdict.hidden = true;
  raceStatus.textContent = '';
});

void boot();
