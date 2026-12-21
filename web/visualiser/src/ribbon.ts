import * as THREE from 'three';
import { CATEGORY_COLOR, type Category } from './classify.js';
import { world } from './scene.js';

// ---------------------------------------------------------------- palette
const SPACING = 2.4;
// Horizontal spread multiplier, driven by the spacing slider (1 = default).
let spreadMul = 1;
export const setSpread = (v: number): void => {
  spreadMul = v;
};
// Corkscrew radius multiplier, driven by the radius slider (1 = default). Capped by the
// slider max so ribbons A and B never overlap at the widest setting.
let spiralRadius = 1;
export const setRadius = (v: number): void => {
  spiralRadius = v;
};
export const PROMPT_COLOR = new THREE.Color(0x38bdf8);
const SPECIAL_COLOR = new THREE.Color(0x3a4256);
export const DIM_NODE = new THREE.Color(0x141a24);
const BEAM_DIM = new THREE.Color(0x0c2a1e);
// Focus tint by direction relative to the selected token. Green: the beams this token
// drew, i.e. what it attends to (the same set the panel lists). Amber: beams other,
// later tokens drew back at it, i.e. what attends to it. Every beam also carries a
// brightness gradient, lit at the querying end and fading toward the attended end, so
// the direction reads off a still frame without needing the highlight.
export const BEAM_OUT = new THREE.Color(0x7dffb0);
export const BEAM_IN = new THREE.Color(0xffb454);
const sphereGeo = new THREE.SphereGeometry(0.16, 16, 16);

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function accentRGBA(hex: string, a: number): string {
  const col = new THREE.Color(hex);
  return `rgba(${Math.round(col.r * 255)},${Math.round(col.g * 255)},${Math.round(col.b * 255)},${a})`;
}

/** Draw a token's rounded pill. An accent tints the pill's wash + border by `strength`
 *  (0..1); the text always stays light, so a hot pill is coloured but still readable. */
function labelCanvas(text: string, dim: boolean, accent?: string, strength = 0): HTMLCanvasElement {
  const clean = text.replace(/\n/g, '⏎').slice(0, 14) || '·';
  const c = document.createElement('canvas');
  const ctx = c.getContext('2d')!;
  const font = '600 40px ui-monospace, monospace';
  ctx.font = font;
  const pad = 16;
  c.width = Math.ceil(ctx.measureText(clean).width + pad * 2);
  c.height = 64;
  ctx.font = font;
  ctx.textBaseline = 'middle';
  ctx.fillStyle = 'rgba(6,9,14,0.82)';
  roundRect(ctx, 1, 8, c.width - 2, 48, 12);
  ctx.fill();
  if (accent && strength > 0) {
    ctx.fillStyle = accentRGBA(accent, 0.1 + 0.24 * strength);
    roundRect(ctx, 1, 8, c.width - 2, 48, 12);
    ctx.fill();
    ctx.strokeStyle = accentRGBA(accent, 0.5 + 0.45 * strength);
    ctx.lineWidth = 2.5;
  } else {
    ctx.strokeStyle = accent ? accentRGBA(accent, 0.4) : 'rgba(120,140,160,0.25)';
    ctx.lineWidth = accent ? 2 : 1.5;
  }
  roundRect(ctx, 1, 8, c.width - 2, 48, 12);
  ctx.stroke();
  ctx.fillStyle = dim ? 'rgba(150,160,178,0.85)' : '#e8edf5';
  ctx.fillText(clean, pad, 33);
  return c;
}

function makeLabel(text: string, dim: boolean): THREE.Sprite {
  const c = labelCanvas(text, dim);
  const tex = new THREE.CanvasTexture(c);
  tex.minFilter = THREE.LinearFilter;
  const sprite = new THREE.Sprite(
    new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false, depthTest: false }),
  );
  sprite.scale.set((c.width / 64) * 0.8, 0.8, 1);
  sprite.position.y = 0.75;
  sprite.renderOrder = 20;
  return sprite;
}

// ---------------------------------------------------------------- a ribbon = one prompt's render
export type Kind = 'prompt' | 'gen' | 'special';
export interface RNode {
  pos: THREE.Vector3;
  mesh: THREE.Mesh;
  mat: THREE.MeshBasicMaterial;
  label: THREE.Sprite;
  kind: Kind;
  text: string;
  id: number;
  base: THREE.Color;
  attention?: ArrayLike<number>;
  user?: boolean; // part of the user turn, so eligible for steering ablation
  category?: Category;
  influence?: number;
  hot?: number; // incoming attention, normalised 0..1, drives the particle effects
}
export interface RBeam {
  mesh: THREE.Mesh;
  mat: THREE.MeshBasicMaterial;
  birth: number;
  fromIdx: number;
  toIdx: number;
  weight: number;
  base: THREE.Color; // resting colour, restored when nothing is focused
}

export class Ribbon {
  readonly group = new THREE.Group();
  readonly nodes: RNode[] = [];
  readonly beams: RBeam[] = [];
  readonly pickables: THREE.Object3D[] = [];
  // Full prompt-vs-prompt attention at the captured layer, rows[q][k]; null until captured.
  prefillAttn: ArrayLike<number>[] | null = null;
  // Steering: the prompt/context token ids, the generated answer ids, and the scored result.
  promptIds: number[] = [];
  answerIds: number[] = [];
  nPrompt = 0;
  steering: { byCat: Record<Category, number>; total: number } | null = null;
  private readonly tempBeams: RBeam[] = [];
  private readonly bright: THREE.Color;

  constructor(
    readonly accent: THREE.Color,
    readonly yOffset: number,
    private readonly arcDir: number,
  ) {
    world.add(this.group);
    this.group.position.y = yOffset;
    this.bright = accent.clone().lerp(new THREE.Color(0xffffff), 0.4);
  }

  private localPos(i: number): THREE.Vector3 {
    return new THREE.Vector3(i * SPACING, Math.sin(i * 0.5) * 0.75, Math.cos(i * 0.4) * 1.8);
  }

  addNode(text: string, kind: Kind, id: number): RNode {
    const i = this.nodes.length;
    const pos = this.localPos(i);
    const base = kind === 'gen' ? this.accent : kind === 'special' ? SPECIAL_COLOR : PROMPT_COLOR;
    const mat = new THREE.MeshBasicMaterial({ color: base.clone() });
    const mesh = new THREE.Mesh(sphereGeo, mat);
    mesh.position.copy(pos);
    const label = makeLabel(text, kind === 'special');
    mesh.add(label);
    this.group.add(mesh);
    mesh.userData = { ribbon: this, nodeIdx: i };
    label.userData = { ribbon: this, nodeIdx: i };
    this.pickables.push(mesh, label);
    const node: RNode = { pos, mesh, mat, label, kind, text, id, base };
    this.nodes.push(node);
    return node;
  }

  private makeBeam(
    from: RNode,
    to: RNode,
    t: number,
    fromIdx: number,
    toIdx: number,
    weight: number,
    list: RBeam[],
  ): void {
    const mid = from.pos.clone().lerp(to.pos, 0.5);
    mid.y += this.arcDir * (Math.min(from.pos.distanceTo(to.pos) * 0.16, 4) + 1.2);
    mid.z += 1.4;
    const curve = new THREE.QuadraticBezierCurve3(from.pos, mid, to.pos);
    const TUBULAR = 24;
    const RADIAL = 8;
    const geo = new THREE.TubeGeometry(curve, TUBULAR, 0.015 + t * 0.07, RADIAL, false);
    // Brightness ramp along the tube, full at the querying end (u=0, the `from` node)
    // and dropping toward the attended end. It multiplies the material colour, so the
    // fade rides on whatever hue is in force, resting or focus tint. This is what makes
    // the direction legible in a still screenshot: bright end does the attending.
    const colors = new Float32Array((TUBULAR + 1) * (RADIAL + 1) * 3);
    for (let i = 0; i <= TUBULAR; i++) {
      const g = 1 - (i / TUBULAR) * 0.82;
      for (let j = 0; j <= RADIAL; j++) {
        const o = (i * (RADIAL + 1) + j) * 3;
        colors[o] = g;
        colors[o + 1] = g;
        colors[o + 2] = g;
      }
    }
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    const base = new THREE.Color().lerpColors(BEAM_DIM, this.bright, t);
    const mat = new THREE.MeshBasicMaterial({
      color: base.clone(),
      vertexColors: true,
      transparent: true,
      opacity: 1,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const mesh = new THREE.Mesh(geo, mat);
    this.group.add(mesh);
    list.push({ mesh, mat, birth: performance.now(), fromIdx, toIdx, weight, base });
  }

  drawBeams(fromIdx: number, attention: ArrayLike<number>): void {
    const from = this.nodes[fromIdx];
    if (!from) return;
    const limit = Math.min(attention.length, fromIdx);
    const ranked = Array.from({ length: limit }, (_, j) => ({ j, w: attention[j] ?? 0 }))
      .filter((x) => x.j > 0 && this.nodes[x.j]?.kind !== 'special')
      .sort((a, b) => b.w - a.w)
      .slice(0, 7)
      .filter((x) => x.w > 0.015);
    const maxW = ranked[0]?.w ?? 1;
    for (const { j, w } of ranked) {
      const to = this.nodes[j];
      if (!to) continue;
      const t = Math.min(1, w / maxW);
      this.makeBeam(from, to, t, fromIdx, j, w, this.beams);
      to.mat.color.lerp(this.bright, 0.5 * t);
    }
    from.mat.color.copy(new THREE.Color(0xffffff).lerp(this.accent, 0.3));
  }

  setNodeAttention(i: number, attention: ArrayLike<number>): void {
    const n = this.nodes[i];
    if (n) n.attention = attention;
  }

  /** The attention row for query q: a generated token's captured row, else its prefill row. */
  attentionRow(q: number): ArrayLike<number> | undefined {
    return this.nodes[q]?.attention ?? this.prefillAttn?.[q];
  }

  /** Every later, non-special token that attends to token i, ranked by weight. */
  incomingTo(i: number): { j: number; w: number }[] {
    const out: { j: number; w: number }[] = [];
    for (let q = i + 1; q < this.nodes.length; q++) {
      if (this.nodes[q]?.kind === 'special') continue;
      const w = this.attentionRow(q)?.[i];
      if (w && w > 0) out.push({ j: q, w });
    }
    return out.sort((a, b) => b.w - a.w);
  }

  /** Transient beams from each attender to token i, for the focused-token highlight. */
  drawIncomingBeams(i: number, entries: { j: number; w: number }[]): void {
    this.clearFocusBeams();
    const to = this.nodes[i];
    if (!to) return;
    const maxW = entries[0]?.w ?? 1;
    for (const { j, w } of entries) {
      const from = this.nodes[j];
      if (!from) continue;
      this.makeBeam(from, to, Math.min(1, w / maxW), j, i, w, this.tempBeams);
      // These are all beams other tokens drew at the selection, so paint them amber to
      // match the focus convention (the render loop only tints the permanent beams).
      const b = this.tempBeams[this.tempBeams.length - 1];
      if (b) {
        b.base.copy(BEAM_IN);
        b.mat.color.copy(BEAM_IN);
      }
    }
  }

  clearFocusBeams(): void {
    for (const b of this.tempBeams) {
      this.group.remove(b.mesh);
      b.mesh.geometry.dispose();
      b.mat.dispose();
    }
    this.tempBeams.length = 0;
  }

  private retintLabel(n: RNode, accent: string | undefined, strength: number): void {
    const c = labelCanvas(n.text, n.kind === 'special', accent, strength);
    const tex = new THREE.CanvasTexture(c);
    tex.minFilter = THREE.LinearFilter;
    const m = n.label.material as THREE.SpriteMaterial;
    m.map?.dispose();
    m.map = tex;
    m.needsUpdate = true;
  }

  /** Colour each user pill by its category, the wash and border stronger the more it
   *  steers. The pill text stays light, so even a hot pill is readable. */
  applyInfluenceTint(): void {
    let maxInf = 0;
    for (const n of this.nodes) if (n.user) maxInf = Math.max(maxInf, n.influence ?? 0);
    for (const n of this.nodes) {
      if (!n.user || !n.category) continue;
      const norm = maxInf > 0 ? (n.influence ?? 0) / maxInf : 0;
      this.retintLabel(n, CATEGORY_COLOR[n.category], norm);
    }
  }

  clearInfluenceTint(): void {
    for (const n of this.nodes) if (n.user) this.retintLabel(n, undefined, 0);
  }

  clear(): void {
    this.clearFocusBeams();
    for (const n of this.nodes) {
      this.group.remove(n.mesh);
      n.mesh.geometry.dispose?.();
    }
    for (const b of this.beams) {
      this.group.remove(b.mesh);
      b.mesh.geometry.dispose();
      b.mat.dispose();
    }
    this.nodes.length = 0;
    this.beams.length = 0;
    this.pickables.length = 0;
    this.prefillAttn = null;
    this.promptIds = [];
    this.answerIds = [];
    this.nPrompt = 0;
    this.steering = null;
  }

  setVisible(v: boolean): void {
    this.group.visible = v;
  }
}

export const ribbonA = new Ribbon(new THREE.Color(0x4ade80), 3.2, 1); // green, above, arcs up
export const ribbonB = new Ribbon(new THREE.Color(0x2dd4bf), -3.2, -1); // teal, below, arcs down
export const ribbons = [ribbonA, ribbonB] as const;

// Both ribbons share one horizontal scale + offset so identical tokens line up vertically.
// spiralRadius scales the corkscrew's y/z cross-section; the spheres and labels are
// counter-scaled so only the winding radius grows, not the tokens.
export function fitBoth(): void {
  const n = Math.max(ribbonA.nodes.length, ribbonB.nodes.length);
  const scaleX = n < 2 ? 1 : Math.min(1, 42 / (n * SPACING)) * spreadMul;
  const posX = n < 2 ? 0 : -((n - 1) * SPACING * scaleX) / 2;
  for (const r of ribbons) {
    r.group.scale.set(scaleX, spiralRadius, spiralRadius);
    r.group.position.x = posX;
    for (const nd of r.nodes) nd.mesh.scale.set(1 / scaleX, 1 / spiralRadius, 1 / spiralRadius);
  }
}
