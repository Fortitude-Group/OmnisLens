import { $, THREE, CAM_HOME, TARGET_HOME, camera, controls, render, renderer } from './scene.js';
import { BEAM_IN, BEAM_OUT, DIM_NODE, ribbonA, ribbonB, ribbons, type Ribbon } from './ribbon.js';
import { runEffects } from './sparkles.js';

const raycaster = new THREE.Raycaster();
const ndc = new THREE.Vector2();
export let focusRibbon: Ribbon | null = null;
let focusIdx = -1;
let focusSet = new Set<number>();

const panel = $('panel');
const panelToken = $('panel-token');
const panelKind = $('panel-kind');
const panelSub = $('panel-sub');
const panelList = $('panel-list');

// Beam-direction key, shown while a token is selected. Swatch colours track
// BEAM_OUT / BEAM_IN so the map stays honest if those hues ever change.
const legendRow = (hex: string, label: string): HTMLDivElement => {
  const row = document.createElement('div');
  row.style.cssText = 'display:flex;align-items:center;gap:8px;';
  const sw = document.createElement('span');
  sw.style.cssText = `width:22px;height:3px;border-radius:2px;background:${hex};box-shadow:0 0 6px ${hex};`;
  const tx = document.createElement('span');
  tx.textContent = label;
  row.append(sw, tx);
  return row;
};
const beamLegendOut = legendRow(`#${BEAM_OUT.getHexString()}`, 'attends to');
const beamLegendIn = legendRow(`#${BEAM_IN.getHexString()}`, 'attended by');
const beamLegend = document.createElement('div');
// Lives at the foot of the render/status box, so it reads as part of the same
// controls and never sits over the scene or the header copy.
beamLegend.style.cssText =
  'display:none;flex-direction:column;gap:6px;padding-top:0.6rem;' +
  'border-top:1px solid var(--line);font-family:var(--mono);font-size:11px;' +
  'letter-spacing:0.04em;color:var(--muted);';
beamLegend.append(beamLegendOut, beamLegendIn);
$('panel').append(beamLegend);

function pick(clientX: number, clientY: number): { ribbon: Ribbon; idx: number } | null {
  const rect = renderer.domElement.getBoundingClientRect();
  ndc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
  ndc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(ndc, camera);
  const hits = raycaster.intersectObjects([...ribbonA.pickables, ...ribbonB.pickables], false);
  if (!hits.length) return null;
  const ud = hits[0]!.object.userData as { ribbon: Ribbon; nodeIdx: number };
  return { ribbon: ud.ribbon, idx: ud.nodeIdx };
}

const nodeText = (r: Ribbon, i: number) => (r.nodes[i]?.text ?? '').trim() || r.nodes[i]?.text || '·';

function updatePanel(r: Ribbon, i: number): void {
  const node = r.nodes[i]!;
  panelToken.textContent = nodeText(r, i);
  panelKind.textContent = `${node.kind} · ${r === ribbonA ? 'A' : 'B'}`;
  let rows: { j: number; w: number }[];
  if (node.attention) {
    rows = Array.from(node.attention)
      .map((w, j) => ({ j, w }))
      .filter((x) => x.j > 0 && x.j < i && r.nodes[x.j]?.kind !== 'special')
      .sort((a, b) => b.w - a.w)
      .slice(0, 8);
    panelSub.textContent = 'this word attends most to';
  } else {
    rows = r.incomingTo(i).slice(0, 8);
    panelSub.textContent = rows.length ? 'words that attend to this one' : 'nothing attends to this token';
  }
  const maxW = rows[0]?.w ?? 1;
  panelList.replaceChildren(
    ...rows.map((row) => {
      const li = document.createElement('li');
      const tok = document.createElement('span');
      tok.className = 'atn-panel-tok';
      tok.textContent = nodeText(r, row.j);
      tok.style.setProperty('--bar', `${Math.round((row.w / maxW) * 100)}%`);
      const w = document.createElement('span');
      w.className = 'atn-panel-w';
      w.textContent = `${(row.w * 100).toFixed(1)}%`;
      li.append(tok, w);
      return li;
    }),
  );
  // A generated token has both green (its own) and amber (later tokens') beams; a
  // prompt token only ever has amber ones. Show the key that matches, and skip it
  // when there's nothing pointing at this token at all.
  const hasOutgoing = !!node.attention;
  beamLegendOut.style.display = hasOutgoing ? 'flex' : 'none';
  beamLegend.style.display = hasOutgoing || rows.length > 0 ? 'flex' : 'none';
  panel.hidden = false;
}

export function setFocus(r: Ribbon, i: number): void {
  ribbons.forEach((x) => x.clearFocusBeams());
  focusRibbon = r;
  focusIdx = i;
  focusSet = new Set([i]);
  if (r.nodes[i]?.attention) {
    // Generated token: highlight the outgoing beams it already drew.
    for (const b of r.beams) {
      if (b.fromIdx === i) focusSet.add(b.toIdx);
      if (b.toIdx === i) focusSet.add(b.fromIdx);
    }
  } else {
    // Prompt token: draw who attends to it, pulled from the full attention matrix.
    const inc = r.incomingTo(i).slice(0, 8);
    r.drawIncomingBeams(i, inc);
    for (const e of inc) focusSet.add(e.j);
  }
  controls.autoRotate = false;
  updatePanel(r, i);
}
export function clearFocus(): void {
  ribbons.forEach((r) => r.clearFocusBeams());
  focusRibbon = null;
  focusIdx = -1;
  focusSet = new Set();
  panel.hidden = true;
  beamLegend.style.display = 'none';
}

// Hold space to turn left-drag into a pan; release to go back to orbiting.
let spaceHeld = false;
addEventListener('keydown', (e) => {
  if (e.code !== 'Space' || spaceHeld) return;
  const t = e.target;
  if (
    t instanceof HTMLTextAreaElement ||
    t instanceof HTMLInputElement ||
    t instanceof HTMLButtonElement
  )
    return;
  spaceHeld = true;
  controls.mouseButtons.LEFT = THREE.MOUSE.PAN;
  renderer.domElement.style.cursor = 'move';
  e.preventDefault(); // stop the page scrolling on space
});
addEventListener('keyup', (e) => {
  if (e.code !== 'Space') return;
  spaceHeld = false;
  controls.mouseButtons.LEFT = THREE.MOUSE.ROTATE;
  renderer.domElement.style.cursor = '';
});

/** Return the camera to its default framing and resume the idle spin. */
export function resetView(): void {
  clearFocus();
  camera.position.copy(CAM_HOME);
  controls.target.copy(TARGET_HOME);
  controls.autoRotate = true;
  controls.update();
  render();
}

let downX = 0;
let downY = 0;
renderer.domElement.addEventListener('pointerdown', (e) => {
  downX = e.clientX;
  downY = e.clientY;
});
renderer.domElement.addEventListener('pointerup', (e) => {
  if (spaceHeld) return; // panning, not selecting
  if (Math.hypot(e.clientX - downX, e.clientY - downY) > 6) return;
  const hit = pick(e.clientX, e.clientY);
  if (hit) {
    if (focusRibbon === hit.ribbon && focusIdx === hit.idx) clearFocus();
    else setFocus(hit.ribbon, hit.idx);
  } else {
    clearFocus();
  }
});

// ---------------------------------------------------------------- frame loop
let tickLast = performance.now();
export function tick(): void {
  requestAnimationFrame(tick);
  const now = performance.now();
  const dt = Math.min(0.05, (now - tickLast) / 1000);
  tickLast = now;
  for (const r of ribbons) {
    for (const b of r.beams) {
      const age = (now - b.birth) / 2600;
      let o = Math.max(0.3, 1 - age);
      let tint = b.base;
      if (focusRibbon) {
        const on = r === focusRibbon && (b.fromIdx === focusIdx || b.toIdx === focusIdx);
        o = on ? 1 : 0.03;
        // Green when the selected token drew the beam (what it attends to), amber when a
        // later token drew it back at the selection (what attends to it).
        if (on) tint = b.fromIdx === focusIdx ? BEAM_OUT : BEAM_IN;
      }
      b.mat.opacity = o;
      b.mat.color.lerp(tint, 0.25);
    }
    r.nodes.forEach((n, i) => {
      const on = focusRibbon === null || (r === focusRibbon && focusSet.has(i));
      n.mat.color.lerp(on ? n.base : DIM_NODE, 0.18);
      const lm = n.label.material as THREE.SpriteMaterial;
      lm.opacity += ((on ? 1 : 0.12) - lm.opacity) * 0.25;
    });
  }
  runEffects(dt);
  render();
}

export function startLoop(): void {
  tick();
}
