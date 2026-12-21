// The logit lens: how belief in the final top tokens builds up layer by layer. Approximate,
// and labelled so. The chart comes from the trace itself, so it appears with the token; the
// full-vocabulary list is asked for from the server when you scrub.

import { lensKey, type RequestState, type TokenRecord } from '../store.js';
import { explain } from './explain.js';
import { h, type View, type ViewContext } from './types.js';

const COLORS = ['#4ade80', '#38bdf8', '#fbbf24', '#f472b6', '#a78bfa', '#2dd4bf'];
const SHOWN = COLORS.length;

/** Softmax over the 16 candidate logits of one layer. */
export function beliefs(logits: readonly number[]): number[] {
  const max = Math.max(...logits);
  const exps = logits.map((x) => Math.exp(x - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

export function createLensView(ctx: ViewContext): View {
  const el = h('section', 'view view-lens');
  const badge = h('span', 'badge', 'approximate (logit lens)');
  explain(badge, 'lens-chart');
  const head = h('div', 'lens-head');
  const title = h('div', 'sub-title', 'Belief by layer');
  head.append(title, badge);

  const scrubRow = h('label', 'scrub');
  const scrubText = h('span', 'scrub-text', 'token');
  const scrub = h('input');
  scrub.type = 'range';
  scrub.min = '0';
  scrub.max = '0';
  scrub.value = '0';
  const scrubVal = h('span', 'scrub-val', '-');
  const live = h('label', 'live');
  const liveBox = h('input');
  liveBox.type = 'checkbox';
  liveBox.checked = true;
  live.append(liveBox, document.createTextNode(' follow newest'));
  scrubRow.append(scrubText, scrub, scrubVal);

  const chart = h('canvas', 'lens-chart');
  chart.height = 150;
  explain(chart, 'lens-chart');
  const key = h('ul', 'lens-key');
  const vocabTitle = h('div', 'sub-title');
  const vocab = h('ol', 'lens-vocab');
  explain(vocab, 'lens-vocab');
  const note = h('div', 'note');
  const empty = h('p', 'empty', 'Run a request and the lens fills as tokens arrive.');
  el.append(head, scrubRow, live, chart, key, vocabTitle, vocab, note, empty);

  let layer = 0;
  let pending: ReturnType<typeof setTimeout> | null = null;

  const selected = (req: RequestState): TokenRecord | undefined => req.tokens[Number(scrub.value)];

  function ask(req: RequestState, tok: TokenRecord): void {
    if (pending) clearTimeout(pending);
    pending = setTimeout(() => {
      if (!tok.evicted && !req.lensFull.has(lensKey(tok.index, layer))) ctx.client.lensRequest(req.id, tok.index, layer);
    }, 120);
  }

  function drawChart(req: RequestState, tok: TokenRecord): void {
    const lens = tok.lens;
    const g = chart.getContext('2d');
    if (!g || !lens) return;
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const w = chart.clientWidth || 320;
    const hgt = 150;
    chart.width = Math.round(w * dpr);
    chart.height = Math.round(hgt * dpr);
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, hgt);
    const L = lens.layers.length;
    const padL = 28;
    const padB = 16;
    const x = (l: number): number => padL + (L <= 1 ? 0 : (l / (L - 1)) * (w - padL - 6));
    const y = (p: number): number => 6 + (1 - p) * (hgt - padB - 12);
    g.strokeStyle = 'rgba(255,255,255,0.08)';
    g.fillStyle = 'rgba(139,147,164,0.9)';
    g.font = '10px ui-monospace, monospace';
    for (const p of [0, 0.5, 1]) {
      g.beginPath();
      g.moveTo(padL, y(p));
      g.lineTo(w - 6, y(p));
      g.stroke();
      g.fillText(`${Math.round(p * 100)}%`, 0, y(p) + 3);
    }
    g.fillText('layer', padL, hgt - 3);
    g.fillText(String(L - 1), w - 22, hgt - 3);
    const probs = lens.layers.map(beliefs);
    const last = probs[L - 1] ?? [];
    const order = last.map((p, k) => ({ p, k })).sort((a, b) => b.p - a.p).slice(0, SHOWN);
    order.forEach(({ k }, rank) => {
      g.strokeStyle = COLORS[rank] ?? '#fff';
      g.lineWidth = rank === 0 ? 2.4 : 1.6;
      g.beginPath();
      probs.forEach((row, l) => {
        const px = x(l);
        const py = y(row[k] ?? 0);
        if (l === 0) g.moveTo(px, py);
        else g.lineTo(px, py);
      });
      g.stroke();
    });
    // The layer you picked.
    g.strokeStyle = 'rgba(255,255,255,0.5)';
    g.lineWidth = 1;
    g.setLineDash([3, 3]);
    g.beginPath();
    g.moveTo(x(layer), 4);
    g.lineTo(x(layer), hgt - padB);
    g.stroke();
    g.setLineDash([]);
    key.replaceChildren(
      ...order.map(({ k, p }, rank) => {
        const li = h('li');
        const dot = h('span', 'dot');
        dot.style.background = COLORS[rank] ?? '#fff';
        const id = lens.ids[k] ?? 0;
        li.append(dot, h('span', 'word', req.words.get(id)?.trim() || `#${id}`), h('span', 'pct', `${(p * 100).toFixed(0)}% at the end`));
        return li;
      }),
    );
  }

  function drawVocab(req: RequestState, tok: TokenRecord): void {
    vocabTitle.textContent = `Full vocabulary at layer ${layer}`;
    const top = req.lensFull.get(lensKey(tok.index, layer));
    if (req.evictedLens.has(String(tok.index)) || tok.evicted) {
      vocab.replaceChildren(h('li', 'evicted', 'trace evicted'));
      return;
    }
    if (!top) {
      vocab.replaceChildren(h('li', 'wait', 'asking the engine...'));
      return;
    }
    vocab.replaceChildren(
      ...top.slice(0, 8).map((t) => {
        const li = h('li');
        li.append(h('span', 'word', t.text.trim() || '·'), h('span', 'pct', `${(t.prob * 100).toFixed(1)}%`));
        li.style.setProperty('--bar', `${Math.round(t.prob * 100)}%`);
        return li;
      }),
    );
  }

  function refresh(): void {
    const req = ctx.request();
    const n = req?.tokens.length ?? 0;
    const has = !!req && n > 0;
    empty.hidden = has;
    for (const e of [head, scrubRow, live, chart, key, vocabTitle, vocab]) e.hidden = !has;
    if (!has || !req) return;
    layer = Math.min(layer, (ctx.store.model?.n_layers ?? 1) - 1);
    scrub.max = String(n - 1);
    if (liveBox.checked) scrub.value = String(n - 1);
    const tok = selected(req);
    if (!tok) return;
    scrubVal.textContent = `${tok.text.trim() || '·'} (${tok.index})`;
    if (tok.evicted || !tok.lens) {
      const g = chart.getContext('2d');
      g?.clearRect(0, 0, chart.width, chart.height);
      key.replaceChildren();
      note.textContent = tok.evicted ? 'trace evicted' : 'This model sent no lens data for this token.';
    } else {
      note.textContent = 'Shares are among the final 16 candidates, so they are approximate.';
      drawChart(req, tok);
    }
    drawVocab(req, tok);
    ask(req, tok);
  }

  scrub.addEventListener('input', () => {
    liveBox.checked = false;
    refresh();
  });
  liveBox.addEventListener('change', refresh);
  chart.addEventListener('click', (ev) => {
    const req = ctx.request();
    const tok = req && selected(req);
    if (!tok?.lens) return;
    const b = chart.getBoundingClientRect();
    const L = tok.lens.layers.length;
    const f = (ev.clientX - b.left - 28) / Math.max(1, b.width - 34);
    layer = Math.min(L - 1, Math.max(0, Math.round(f * (L - 1))));
    refresh();
  });
  refresh();
  return { el, refresh };
}
