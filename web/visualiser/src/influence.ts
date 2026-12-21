// "Which words mattered": the ablation analysis. The server removes each prompt word in turn
// and re-scores the answer (the `ablate` message); this file buckets the drops by word kind
// and draws them. It was "Measure steering" in the browser demo; the name changed because
// steering now means the activation controls.

import { CATEGORIES, CATEGORY_COLOR, type Category } from './classify.js';
import { $, render } from './scene.js';
import { ribbonA, ribbonB, type Ribbon } from './ribbon.js';

export type Which = 'a' | 'b';
export const ribbonFor = (w: Which): Ribbon => (w === 'a' ? ribbonA : ribbonB);

type Share = { byCat: Record<Category, number>; total: number };

const catShare = (s: Share, c: Category): number => (s.total > 0 ? Math.round((s.byCat[c] / s.total) * 100) : 0);
const leadCat = (s: Share): Category =>
  CATEGORIES.reduce((m, c) => (s.byCat[c] > s.byCat[m] ? c : m), 'directive' as Category);

/** Indexes of the prompt tokens the user wrote, the ones worth removing. */
export function userIndexes(rib: Ribbon): number[] {
  const out: number[] = [];
  for (let i = 0; i < rib.nPrompt; i++) if (rib.nodes[i]?.user) out.push(i);
  return out;
}

/** Apply an `ablation_result` to a ribbon: per-word influence, then the category totals. */
export function applyDrops(rib: Ribbon, drops: ReadonlyMap<number, number>): void {
  const byCat: Record<Category, number> = { directive: 0, task: 0, context: 0 };
  for (const [i, d] of drops) {
    const node = rib.nodes[i];
    if (!node?.user) continue;
    node.influence = d;
    byCat[node.category ?? 'context'] += d;
  }
  rib.steering = { byCat, total: byCat.directive + byCat.task + byCat.context };
  rib.applyInfluenceTint();
}

export function renderBars(which: Which): void {
  const rib = ribbonFor(which);
  const box = $(which === 'a' ? 'steerA' : 'steerB');
  const s = rib.steering;
  if (!s || s.total <= 0) {
    box.replaceChildren();
    return;
  }
  box.replaceChildren(
    ...CATEGORIES.map((cat) => {
      const pct = catShare(s, cat);
      const row = document.createElement('div');
      row.className = 'steer-row';
      const lab = document.createElement('span');
      lab.className = 'steer-lab';
      lab.textContent = cat;
      const track = document.createElement('span');
      track.className = 'steer-track';
      const fill = document.createElement('span');
      fill.className = 'steer-fill';
      fill.style.width = `${pct}%`;
      fill.style.background = CATEGORY_COLOR[cat];
      track.appendChild(fill);
      const val = document.createElement('span');
      val.className = 'steer-val';
      val.textContent = `${pct}%`;
      row.append(lab, track, val);
      return row;
    }),
  );
}

export function renderVerdict(enabled: boolean, showA: boolean, showB: boolean): void {
  const el = $('verdict');
  const a = showA ? ribbonA.steering : null;
  const b = showB ? ribbonB.steering : null;
  if (!enabled || (!a && !b)) {
    el.hidden = true;
    return;
  }
  const parts: string[] = [];
  if (a) parts.push(`A leans on ${leadCat(a)} words (${catShare(a, leadCat(a))}%)`);
  if (b) parts.push(`B leans on ${leadCat(b)} words (${catShare(b, leadCat(b))}%)`);
  let tail = '';
  if (a && b) {
    tail =
      Math.abs(a.total - b.total) < 1e-6
        ? ', evenly matched'
        : `, and ${a.total > b.total ? 'A' : 'B'} is steered harder overall`;
  }
  const main = document.createElement('div');
  main.className = 'verdict-main';
  main.textContent = parts.join('; ') + tail;
  const note = document.createElement('div');
  note.className = 'verdict-note';
  note.textContent = 'A first-order estimate: each word is removed on its own, so it misses how words work together.';
  el.replaceChildren(main, note);
  el.hidden = false;
}

export function clearInfluence(): void {
  for (const w of ['a', 'b'] as const) {
    const rib = ribbonFor(w);
    rib.steering = null;
    rib.clearInfluenceTint();
    $(w === 'a' ? 'steerA' : 'steerB').replaceChildren();
  }
  $('verdict').hidden = true;
  render();
}
