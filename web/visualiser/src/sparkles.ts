import { CATEGORY_COLOR } from './classify.js';
import { THREE, field, type EffectMode } from './scene.js';
import { ribbons, type RNode, type Ribbon } from './ribbon.js';

let effectMode: EffectMode = 'off';

export function setEffectMode(mode: EffectMode): void {
  effectMode = mode;
  field.clear();
  field.setVisible(mode !== 'off');
  if (mode !== 'off') for (const r of ribbons) computeHotness(r);
}

/** Advance the sparkles by `dt` seconds. A no-op while the effect is off. */
export function runEffects(dt: number): void {
  if (effectMode === 'off') return;
  if (effectMode === 'embers') emitEmbers(dt);
  else if (effectMode === 'flow') emitFlow(dt);
  else emitPulse(dt);
  field.update(dt);
}

const wpos = new THREE.Vector3();
const tpos = new THREE.Vector3();
let emberAcc = 0;
let flowAcc = 0;
let pulseAcc = 0;

/** How much attention each token receives, normalised 0..1 across the ribbon. */
export function computeHotness(rib: Ribbon): void {
  const hot = new Array<number>(rib.nodes.length).fill(0);
  let maxH = 0;
  for (let i = 0; i < rib.nodes.length; i++) {
    if (rib.nodes[i]?.kind === 'special') continue;
    let h = 0;
    for (let q = i + 1; q < rib.nodes.length; q++) {
      if (rib.nodes[q]?.kind === 'special') continue;
      h += rib.attentionRow(q)?.[i] ?? 0;
    }
    hot[i] = h;
    if (h > maxH) maxH = h;
  }
  for (let i = 0; i < rib.nodes.length; i++) rib.nodes[i]!.hot = maxH > 0 ? hot[i]! / maxH : 0;
}

const sparkColor = (rib: Ribbon, node: RNode): THREE.Color =>
  node.category ? new THREE.Color(CATEGORY_COLOR[node.category]) : rib.accent;

interface Emitter {
  rib: Ribbon;
  i: number;
  w: number;
}
function hotEmitters(): Emitter[] {
  const out: Emitter[] = [];
  for (const r of ribbons) {
    if (!r.group.visible) continue;
    for (let i = 0; i < r.nodes.length; i++) {
      const n = r.nodes[i]!;
      if (n.kind !== 'special' && (n.hot ?? 0) > 0.03) out.push({ rib: r, i, w: n.hot! });
    }
  }
  return out;
}

// Embers: hot tokens shed a steady drift of sparks that rise and fade outward.
function emitEmbers(dt: number): void {
  const list = hotEmitters();
  const total = list.reduce((s, e) => s + e.w, 0);
  if (total <= 0) return;
  emberAcc += 150 * dt;
  let n = Math.floor(emberAcc);
  emberAcc -= n;
  while (n-- > 0 && field.freeCount > 0) {
    let r = Math.random() * total;
    let e = list[0]!;
    for (const c of list) {
      r -= c.w;
      if (r <= 0) {
        e = c;
        break;
      }
    }
    const node = e.rib.nodes[e.i]!;
    node.mesh.getWorldPosition(wpos);
    const c = sparkColor(e.rib, node);
    const d = new THREE.Vector3(Math.random() - 0.5, Math.random() - 0.5, Math.random() - 0.5).normalize();
    const sp = 0.8 + Math.random() * 0.8;
    field.spawn(wpos.x, wpos.y, wpos.z, d.x * sp, d.y * sp + 0.6, d.z * sp, 0.9 + Math.random() * 0.7, c.r, c.g, c.b);
  }
}

// Flow: sparks run along the beams, from the attended token to the one attending to it.
function emitFlow(dt: number): void {
  const beams: { rib: Ribbon; from: number; to: number; w: number }[] = [];
  for (const r of ribbons) {
    if (!r.group.visible) continue;
    for (const b of r.beams) beams.push({ rib: r, from: b.fromIdx, to: b.toIdx, w: b.weight });
  }
  const total = beams.reduce((s, b) => s + b.w, 0);
  if (total <= 0) return;
  flowAcc += 130 * dt;
  let n = Math.floor(flowAcc);
  flowAcc -= n;
  while (n-- > 0 && field.freeCount > 0) {
    let r = Math.random() * total;
    let beam = beams[0]!;
    for (const bb of beams) {
      r -= bb.w;
      if (r <= 0) {
        beam = bb;
        break;
      }
    }
    const src = beam.rib.nodes[beam.to];
    const dst = beam.rib.nodes[beam.from];
    if (!src || !dst) continue;
    src.mesh.getWorldPosition(wpos);
    dst.mesh.getWorldPosition(tpos);
    const life = 0.7 + Math.random() * 0.5;
    const c = beam.rib.accent;
    field.spawn(
      wpos.x, wpos.y, wpos.z,
      (tpos.x - wpos.x) / life, (tpos.y - wpos.y) / life, (tpos.z - wpos.z) / life,
      life,
      Math.min(1, c.r + 0.3), Math.min(1, c.g + 0.3), Math.min(1, c.b + 0.3),
    );
  }
}

// Pulse: every so often every token beats out a burst sized by its attention.
function emitPulse(dt: number): void {
  pulseAcc += dt;
  if (pulseAcc < 1.1) return;
  pulseAcc = 0;
  for (const e of hotEmitters()) {
    const node = e.rib.nodes[e.i]!;
    node.mesh.getWorldPosition(wpos);
    const c = sparkColor(e.rib, node);
    const count = Math.round(2 + e.w * 8);
    for (let k = 0; k < count && field.freeCount > 0; k++) {
      const d = new THREE.Vector3(Math.random() - 0.5, Math.random() - 0.5, Math.random() - 0.5).normalize();
      const sp = 1.4 + Math.random();
      field.spawn(wpos.x, wpos.y, wpos.z, d.x * sp, d.y * sp, d.z * sp, 0.7 + Math.random() * 0.4, c.r, c.g, c.b);
    }
  }
}
