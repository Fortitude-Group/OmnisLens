// Gated DeltaNet memory: decay, write and surprise for every linear-attention layer and head,
// over the tokens of the request. Overview on top (a row per layer), heads of one layer below.

import { RAMPS, cellAt, cssRgb, drawHeatmap, extent, type HeatmapData } from '../ui/heatmap.js';
import type { RequestState } from '../store.js';
import { explain, type FigureId } from './explain.js';
import { h, type View, type ViewContext } from './types.js';

type Metric = 'decay' | 'write' | 'surprise';
const METRICS: { id: Metric; label: string; offset: number; fig: FigureId }[] = [
  { id: 'decay', label: 'Decay', offset: 0, fig: 'memory-decay' },
  { id: 'write', label: 'Write', offset: 1, fig: 'memory-write' },
  { id: 'surprise', label: 'Surprise', offset: 2, fig: 'memory-surprise' },
];

/** The newest tokens shown. Older columns scroll off the left. */
export const MAX_COLS = 160;

/** Plain-language reading of one value, shown on hover. */
export function describe(metric: Metric, v: number): string {
  const p = (x: number): string => `${Math.round(x * 100)}%`;
  switch (metric) {
    case 'decay':
      return `keeps ${p(v)} of its old memory here${v < 0.3 ? ', so it is mostly forgetting' : v > 0.9 ? ', so it is holding on' : ''}`;
    case 'write':
      return v < 0.15 ? `barely writes this token in (${v.toFixed(2)})` : `writes this token in at strength ${v.toFixed(2)}`;
    case 'surprise':
      return v < 0.15 ? `its memory predicted this token well (${v.toFixed(2)})` : `its memory was off by ${v.toFixed(2)}, so this token was a surprise`;
  }
}

export function createMemoryView(ctx: ViewContext): View {
  const el = h('section', 'view view-memory');
  let metric: Metric = 'decay';
  let layer: number | null = null;

  const bar = h('div', 'seg');
  const buttons = METRICS.map((m) => {
    const b = h('button', 'seg-btn', m.label);
    b.type = 'button';
    explain(b, m.fig);
    b.addEventListener('click', () => {
      metric = m.id;
      refresh();
    });
    bar.append(b);
    return b;
  });

  const overview = h('canvas', 'heat heat-overview');
  const detail = h('canvas', 'heat heat-detail');
  explain(overview, 'memory-overview');
  explain(detail, 'memory-detail');
  const readout = h('div', 'readout', 'Hover a cell to read it.');
  const detailTitle = h('div', 'sub-title');
  const legend = h('div', 'legend-ramp');
  const empty = h('p', 'empty', 'Waiting for a model with memory layers. Run a request and the heatmaps fill as tokens arrive.');
  el.append(bar, h('div', 'sub-title', 'All memory layers'), overview, detailTitle, detail, legend, readout, empty);

  function data(req: RequestState): { cols: number; first: number; layers: number[] } {
    const first = Math.max(0, req.tokens.length - MAX_COLS);
    return { cols: Math.min(req.tokens.length, MAX_COLS), first, layers: ctx.store.memoryLayers };
  }

  function valueAt(req: RequestState, tokenCol: number, lyr: number, head: number | 'mean'): number | null {
    const a = req.tokens[tokenCol]?.memory.get(lyr);
    if (!a) return null;
    const off = METRICS.find((m) => m.id === metric)?.offset ?? 0;
    if (head !== 'mean') return a[head * 3 + off] ?? null;
    const heads = a.length / 3;
    let s = 0;
    for (let i = 0; i < heads; i++) s += a[i * 3 + off] ?? 0;
    return heads ? s / heads : null;
  }

  function refresh(): void {
    const req = ctx.request();
    buttons.forEach((b, i) => b.classList.toggle('on', METRICS[i]?.id === metric));
    const { cols, first, layers } = req ? data(req) : { cols: 0, first: 0, layers: [] as number[] };
    const has = !!req && cols > 0 && layers.length > 0;
    empty.hidden = has;
    for (const e of [overview, detail, legend, readout, detailTitle]) e.hidden = !has;
    if (!has || !req) return;
    if (layer === null || !layers.includes(layer)) layer = layers[0] ?? null;
    const color = RAMPS[metric];
    const ovAt = (r: number, c: number): number | null => valueAt(req, first + c, layers[r] ?? 0, 'mean');
    const [lo, hi] = metric === 'decay' ? [0, 1] : extent(layers.length, cols, ovAt);
    drawHeatmap(overview, { rows: layers.length, cols, at: ovAt, color, lo, hi });
    const nHeads = (ctx.store.model?.n_v_heads ?? 0) || 1;
    const dtAt = (r: number, c: number): number | null => valueAt(req, first + c, layer ?? 0, r);
    drawHeatmap(detail, { rows: nHeads, cols, at: dtAt, color, lo, hi } satisfies HeatmapData);
    overview.style.height = `${Math.max(48, layers.length * 7)}px`;
    detail.style.height = `${Math.max(64, nHeads * 8)}px`;
    detailTitle.textContent = `Layer ${layer} · ${nHeads} heads`;
    legend.style.background = `linear-gradient(90deg, ${cssRgb(color(0))}, ${cssRgb(color(0.5))}, ${cssRgb(color(1))})`;
    legend.dataset['lo'] = lo.toFixed(2);
    legend.dataset['hi'] = hi.toFixed(2);
    legend.textContent = `${lo.toFixed(2)}  to  ${hi.toFixed(2)}`;
  }

  function hover(canvas: HTMLCanvasElement, kind: 'overview' | 'detail') {
    return (ev: PointerEvent): void => {
      const req = ctx.request();
      const cell = cellAt(canvas, ev);
      if (!req || !cell) return;
      const { first, layers } = data(req);
      const tok = req.tokens[first + cell.col];
      const lyr = kind === 'overview' ? (layers[cell.row] ?? 0) : (layer ?? 0);
      const head = kind === 'overview' ? 'mean' : cell.row;
      const v = valueAt(req, first + cell.col, lyr, head);
      const who = `Layer ${lyr}, ${head === 'mean' ? 'all heads on average' : `head ${head}`}`;
      const word = tok ? `"${tok.text.trim() || '·'}" (token ${tok.index})` : 'this token';
      readout.textContent =
        v === null ? `${who}, ${word}: no trace kept.` : `${who}, ${word}: ${metric} ${v.toFixed(3)}. The head ${describe(metric, v)}.`;
    };
  }
  overview.addEventListener('pointermove', hover(overview, 'overview'));
  detail.addEventListener('pointermove', hover(detail, 'detail'));
  overview.addEventListener('click', (ev) => {
    const req = ctx.request();
    const cell = cellAt(overview, ev);
    if (!req || !cell) return;
    layer = data(req).layers[cell.row] ?? layer;
    refresh();
  });
  overview.title = 'Click a row to open that layer below';
  refresh();
  return { el, refresh };
}
