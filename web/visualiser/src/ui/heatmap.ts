// A small canvas heatmap. One canvas pixel per cell, scaled up with CSS, so a layer by token
// grid of several thousand cells redraws in well under a millisecond.

export type Rgb = readonly [number, number, number];

/** Linear ramp through colour stops, `t` in 0..1. */
export function ramp(stops: readonly Rgb[]): (t: number) => Rgb {
  return (t) => {
    const x = Math.min(1, Math.max(0, t)) * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(x));
    const f = x - i;
    const a = stops[i] as Rgb;
    const b = stops[i + 1] as Rgb;
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  };
}

export const RAMPS = {
  decay: ramp([[10, 18, 38], [28, 78, 140], [56, 189, 248], [224, 242, 254]]),
  write: ramp([[8, 24, 18], [20, 88, 56], [74, 222, 128], [220, 252, 231]]),
  surprise: ramp([[26, 16, 4], [120, 64, 8], [251, 191, 36], [255, 247, 214]]),
} as const;

export interface HeatmapData {
  rows: number;
  cols: number;
  /** The value of a cell, or `null` when there is no data (for example an evicted token). */
  at(row: number, col: number): number | null;
  color: (t: number) => Rgb;
  /** Value range mapped to the ramp. */
  lo: number;
  hi: number;
}

const NO_DATA: Rgb = [20, 24, 32];

export function drawHeatmap(canvas: HTMLCanvasElement, d: HeatmapData): void {
  const rows = Math.max(1, d.rows);
  const cols = Math.max(1, d.cols);
  if (canvas.width !== cols) canvas.width = cols;
  if (canvas.height !== rows) canvas.height = rows;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const img = ctx.createImageData(cols, rows);
  const span = d.hi - d.lo || 1;
  for (let r = 0; r < d.rows; r++) {
    for (let c = 0; c < d.cols; c++) {
      const v = d.at(r, c);
      const [R, G, B] = v === null || !Number.isFinite(v) ? NO_DATA : d.color((v - d.lo) / span);
      const o = (r * cols + c) * 4;
      img.data[o] = R;
      img.data[o + 1] = G;
      img.data[o + 2] = B;
      img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

/** Which cell a pointer event is over, or `null`. */
export function cellAt(
  canvas: HTMLCanvasElement,
  ev: { clientX: number; clientY: number },
): { row: number; col: number } | null {
  const b = canvas.getBoundingClientRect();
  if (b.width === 0 || b.height === 0) return null;
  const col = Math.floor(((ev.clientX - b.left) / b.width) * canvas.width);
  const row = Math.floor(((ev.clientY - b.top) / b.height) * canvas.height);
  if (col < 0 || row < 0 || col >= canvas.width || row >= canvas.height) return null;
  return { row, col };
}

/** Min and max of the finite values `at` returns. */
export function extent(rows: number, cols: number, at: (r: number, c: number) => number | null): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = at(r, c);
      if (v === null || !Number.isFinite(v)) continue;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  return lo === Infinity ? [0, 1] : [lo, hi];
}

export function cssRgb(c: Rgb): string {
  return `rgb(${Math.round(c[0])},${Math.round(c[1])},${Math.round(c[2])})`;
}
