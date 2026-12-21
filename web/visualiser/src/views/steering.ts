// Steering controls: one slider per control the model offers, clamped to its range. Every
// open window sees every change, because the server broadcasts the state.

import { explain } from './explain.js';
import { h, type View, type ViewContext } from './types.js';

export const clamp = (v: number, [lo, hi]: readonly [number, number]): number => Math.min(hi, Math.max(lo, v));

export function createSteeringView(ctx: ViewContext): View {
  const el = h('section', 'view view-steering');
  const list = h('div', 'steer-list');
  const reset = h('button', 'go ghost', 'Reset all');
  reset.type = 'button';
  explain(reset, 'steering-reset');
  const empty = h('p', 'empty', 'This model offers no steering controls.');
  el.append(list, reset, empty);

  interface Row {
    input: HTMLInputElement;
    value: HTMLElement;
    timer: ReturnType<typeof setTimeout> | null;
  }
  const rows = new Map<string, Row>();
  let built = '';

  const fmt = (v: number): string => (Math.abs(v) < 0.005 ? '0' : v.toFixed(2));

  function build(): void {
    list.replaceChildren();
    rows.clear();
    for (const c of ctx.store.controls) {
      const row = h('div', 'steer-ctl');
      const top = h('div', 'steer-top');
      top.append(h('span', 'steer-name', c.name), h('span', 'steer-layer', `layer ${c.layer}`));
      const input = h('input');
      input.type = 'range';
      input.min = String(c.range[0]);
      input.max = String(c.range[1]);
      input.step = String((c.range[1] - c.range[0]) / 100);
      input.value = String(clamp(c.strength, c.range));
      const value = h('span', 'steer-value', fmt(c.strength));
      const r: Row = { input, value, timer: null };
      input.addEventListener('input', () => {
        const v = clamp(Number(input.value), c.range);
        value.textContent = fmt(v);
        // Sliders fire far faster than the model takes a step; send at most every 50 ms.
        if (r.timer) clearTimeout(r.timer);
        r.timer = setTimeout(() => {
          r.timer = null;
          ctx.client.steer(c.id, v);
        }, 50);
      });
      const track = h('div', 'steer-track');
      track.append(h('span', 'lo', fmt(c.range[0])), input, h('span', 'hi', fmt(c.range[1])), value);
      const desc = h('p', 'steer-desc', c.description);
      row.append(top, track, desc);
      explain(row, 'steering-slider');
      list.append(row);
      rows.set(c.id, r);
    }
    built = ctx.store.controls.map((c) => c.id).join(',');
  }

  reset.addEventListener('click', () => {
    for (const [id, r] of rows) {
      if (r.timer) clearTimeout(r.timer);
      r.timer = null;
      r.input.value = '0';
      r.value.textContent = '0';
      ctx.client.steer(id, 0);
    }
  });

  function refresh(): void {
    const controls = ctx.store.controls;
    empty.hidden = controls.length > 0;
    reset.hidden = controls.length === 0;
    if (controls.map((c) => c.id).join(',') !== built) build();
    for (const c of controls) {
      const r = rows.get(c.id);
      // Do not move a slider the person is dragging; the broadcast will catch up when they let go.
      if (!r || r.timer || document.activeElement === r.input) continue;
      r.input.value = String(clamp(c.strength, c.range));
      r.value.textContent = fmt(c.strength);
    }
  }
  refresh();
  return { el, refresh };
}
