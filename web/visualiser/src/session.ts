// Turns what the store hears into what the 3D scene and the answer boxes show.

import { pageChat, type InternalsClient } from './client.js';
import { classify } from './classify.js';
import { applyDrops, renderBars, renderVerdict, ribbonFor, userIndexes, type Which } from './influence.js';
import { fitBoth, type Ribbon } from './ribbon.js';
import { $, render } from './scene.js';
import { computeHotness } from './sparkles.js';
import type { RequestState, Store, StoreChange } from './store.js';

export const MAX_NEW = 48;

const els = (w: Which) => ({
  answer: $(w === 'a' ? 'answerA' : 'answerB'),
  text: $(w === 'a' ? 'answerTextA' : 'answerTextB'),
  count: $(w === 'a' ? 'countA' : 'countB'),
  show: $<HTMLInputElement>(w === 'a' ? 'showA' : 'showB'),
  tag: $(w === 'a' ? 'tagA' : 'tagB'),
});

export class Session {
  /** The panel whose Generate button was pressed, waiting for its request to start. */
  pending: Which | null = null;
  private readonly byRequest = new Map<string, Which>();

  constructor(
    private readonly store: Store,
    private readonly client: InternalsClient,
    private readonly opts: { influence(): boolean; onSelect(): void },
  ) {
    store.onChange((c) => this.handle(c));
  }

  /** Ask the engine to answer a prompt in one of the two panels. */
  generate(which: Which, prompt: string, system: string | null): boolean {
    const messages: { role: string; content: string }[] = [];
    if (system) messages.push({ role: 'system', content: system });
    messages.push({ role: 'user', content: prompt });
    this.pending = which;
    const sent = this.client.chat(pageChat(messages, MAX_NEW));
    if (!sent) this.pending = null;
    return sent;
  }

  /** Ask for the which-words-mattered numbers for whatever is on screen. */
  measureAll(): void {
    for (const [id, w] of this.byRequest) {
      const rib = ribbonFor(w);
      const idx = userIndexes(rib);
      if (rib.answerIds.length && idx.length) this.client.ablate(id, idx);
    }
  }

  private handle(c: StoreChange): void {
    switch (c.kind) {
      case 'start':
        return this.start(c.request);
      case 'token': {
        const w = this.byRequest.get(c.request.id);
        if (!w) return;
        const rib = ribbonFor(w);
        rib.addNode(c.token.text || '·', 'gen', c.token.id);
        rib.answerIds.push(c.token.id);
        const at = rib.nodes.length - 1;
        if (c.token.attention) {
          rib.setNodeAttention(at, c.token.attention);
          rib.drawBeams(at, c.token.attention);
        }
        const e = els(w);
        e.text.textContent = (e.text.textContent ?? '') + c.token.text;
        this.count(w, c.request);
        fitBoth();
        render();
        return;
      }
      case 'prefill': {
        const w = this.byRequest.get(c.request.id);
        if (!w || c.layer !== this.store.followLayer) return;
        const rows: Float32Array[] = [];
        for (let q = 0; q < c.n; q++) rows.push(c.data.subarray(q * c.n, (q + 1) * c.n));
        ribbonFor(w).prefillAttn = rows;
        return;
      }
      case 'end': {
        const w = this.byRequest.get(c.request.id);
        if (!w) return;
        const rib = ribbonFor(w);
        computeHotness(rib);
        const idx = userIndexes(rib);
        if (this.opts.influence() && idx.length) this.client.ablate(c.request.id, idx);
        return;
      }
      case 'influence': {
        const w = this.byRequest.get(c.request.id);
        if (!w || !c.request.influence) return;
        applyDrops(ribbonFor(w), c.request.influence.drops);
        renderBars(w);
        renderVerdict(this.opts.influence(), els('a').show.checked, els('b').show.checked);
        render();
        return;
      }
      default:
    }
  }

  private start(r: RequestState): void {
    // A request started from this page goes where it was asked for; anything else (the API,
    // the terminal, another window) shows in panel A.
    const w: Which = r.source === 'visualiser' && this.pending ? this.pending : 'a';
    if (r.source === 'visualiser') this.pending = null;
    for (const [id, which] of this.byRequest) if (which === w) this.byRequest.delete(id);
    this.byRequest.set(r.id, w);
    const rib: Ribbon = ribbonFor(w);
    rib.clear();
    rib.setVisible(true);
    this.opts.onSelect();
    const e = els(w);
    e.show.checked = true;
    e.answer.hidden = false;
    e.text.hidden = this.opts.influence();
    e.text.textContent = '';
    e.tag.textContent = r.source === 'visualiser' ? '' : `from ${r.source}`;
    // Tag the user's own words so they can be removed one at a time later.
    let expectRole = false;
    let role = '';
    for (const t of r.context) {
      const node = rib.addNode(t.text, t.special ? 'special' : 'prompt', t.id);
      rib.promptIds.push(t.id);
      if (t.special) {
        if (t.text.includes('im_start')) expectRole = true;
        else role = '';
        continue;
      }
      if (expectRole) {
        role = t.text.trim().toLowerCase();
        expectRole = false;
      } else if (role === 'user') {
        node.user = true;
        node.category = classify(t.text);
      }
    }
    rib.nPrompt = rib.nodes.length;
    this.count(w, r);
    fitBoth();
    render();
  }

  private count(w: Which, r: RequestState): void {
    const out = ribbonFor(w).nodes.length - r.context.length;
    els(w).count.innerHTML = `in <b>${r.context.length}</b> · out <b>${Math.max(0, out)}</b>`;
  }
}
