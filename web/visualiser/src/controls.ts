// The prompt panel and the render settings: plain DOM wiring.

import type { InternalsClient } from './client.js';
import { CATEGORIES, CATEGORY_COLOR } from './classify.js';
import { resetView } from './focus.js';
import { ribbonA, ribbonB, fitBoth, setRadius, setSpread } from './ribbon.js';
import { $, bloom, controls, render, type EffectMode } from './scene.js';
import type { Session } from './session.js';
import { setEffectMode } from './sparkles.js';
import type { Store } from './store.js';
import { explain } from './views/explain.js';

interface Deps {
  store: Store;
  client: InternalsClient;
  session: Session;
  prompts: string[];
  clear(): void;
  influenceChanged(on: boolean): void;
}

const input = (id: string): HTMLInputElement => $<HTMLInputElement>(id);

export function bindControls(d: Deps): void {
  renderSettings();
  foldPanel();
  const systemEl = $<HTMLTextAreaElement>('system');
  const usesys = input('usesys');
  const promptEl = { a: $<HTMLTextAreaElement>('promptA'), b: $<HTMLTextAreaElement>('promptB') };
  const go = { a: $<HTMLButtonElement>('goA'), b: $<HTMLButtonElement>('goB') };
  let active: 'a' | 'b' = 'a';

  const run = (w: 'a' | 'b'): void => {
    const prompt = promptEl[w].value.trim();
    if (!prompt) return;
    d.session.generate(w, prompt, usesys.checked ? systemEl.value.trim() || null : null);
  };
  usesys.addEventListener('change', () => (systemEl.disabled = !usesys.checked));
  for (const w of ['a', 'b'] as const) {
    go[w].addEventListener('click', () => run(w));
    promptEl[w].addEventListener('focus', () => (active = w));
    promptEl[w].addEventListener('keydown', (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') run(w);
    });
  }
  const showToggle = (w: 'a' | 'b'): void => {
    const rib = w === 'a' ? ribbonA : ribbonB;
    input(w === 'a' ? 'showA' : 'showB').addEventListener('change', (e) => {
      const on = (e.target as HTMLInputElement).checked;
      rib.setVisible(on);
      $(w === 'a' ? 'answerA' : 'answerB').hidden = !on;
      render();
    });
  };
  showToggle('a');
  showToggle('b');
  $('clear').addEventListener('click', () => {
    d.clear();
    for (const id of ['answerTextA', 'answerTextB', 'countA', 'countB']) $(id).textContent = '';
    for (const id of ['answerA', 'answerB']) $(id).hidden = true;
    promptEl.a.value = '';
    promptEl.b.value = '';
  });

  // Which words mattered
  const legend = $('legend');
  legend.replaceChildren(
    ...CATEGORIES.map((cat) => {
      const item = document.createElement('span');
      item.className = 'leg-item';
      const dot = document.createElement('span');
      dot.className = 'leg-dot';
      dot.style.background = CATEGORY_COLOR[cat];
      item.append(dot, document.createTextNode(cat));
      return item;
    }),
  );
  const note = document.createElement('span');
  note.className = 'leg-note';
  note.textContent = 'brighter pill = the answer leaned on it more';
  legend.append(note);
  input('steer').addEventListener('change', (e) => {
    const on = (e.target as HTMLInputElement).checked;
    legend.hidden = !on;
    $('answerTextA').hidden = on;
    $('answerTextB').hidden = on;
    d.influenceChanged(on);
  });

  // Follow layer: only full-attention layers carry live attention rows.
  const layerEl = input('layer');
  layerEl.addEventListener('input', () => {
    const layer = d.store.attentionLayers[Number(layerEl.value)];
    if (layer === undefined) return;
    $('layerval').textContent = `${layer} / ${(d.store.model?.n_layers ?? 1) - 1}`;
    d.store.followLayer = layer;
    d.client.subscribe([layer], true);
  });

  // Example prompts, and enabling the buttons once there is a model to talk to.
  const chips = $('chips');
  for (const p of d.prompts) {
    const b = document.createElement('button');
    b.className = 'chip';
    b.textContent = p.length > 40 ? `${p.slice(0, 38)}…` : p;
    b.title = p;
    b.addEventListener('click', () => {
      promptEl[active].value = p;
      run(active);
    });
    chips.append(b);
  }
  d.store.onChange((c) => {
    if (c.kind !== 'hello') return;
    const layers = d.store.attentionLayers;
    layerEl.max = String(Math.max(0, layers.length - 1));
    layerEl.value = String(Math.max(0, layers.indexOf(d.store.followLayer)));
    $('layerval').textContent = `${d.store.followLayer} / ${(d.store.model?.n_layers ?? 1) - 1}`;
    layerEl.disabled = layers.length === 0;
  });
  d.client.on('state', (s) => {
    for (const w of ['a', 'b'] as const) go[w].disabled = s !== 'open';
  });
}

/** The glow, spacing, radius, spin and effect settings of the View tab. */
function renderSettings(): void {
  input('bloom').addEventListener('input', (e) => {
    bloom.strength = Number((e.target as HTMLInputElement).value);
    render();
  });
  input('spread').addEventListener('input', (e) => {
    setSpread(Number((e.target as HTMLInputElement).value));
    fitBoth();
    render();
  });
  input('spiral').addEventListener('input', (e) => {
    setRadius(Number((e.target as HTMLInputElement).value));
    fitBoth();
    render();
  });
  input('spinspeed').addEventListener('input', (e) => {
    controls.autoRotateSpeed = Number((e.target as HTMLInputElement).value);
    controls.autoRotate = true; // dialling the speed implies you want it spinning
    render();
  });
  $<HTMLSelectElement>('effect').addEventListener('change', (e) => {
    setEffectMode((e.target as HTMLSelectElement).value as EffectMode);
  });
  $('reset').addEventListener('click', resetView);
  $('spin').addEventListener('click', () => {
    controls.autoRotate = true;
    render();
  });
  explain($('fps'), 'scene');
}

/** A minimise button on the prompt panel, remembered per browser. */
function foldPanel(): void {
  const panel = $('controls');
  const head = document.createElement('header');
  head.className = 'atn-controls-head';
  const title = document.createElement('span');
  title.className = 'atn-controls-title';
  title.textContent = 'Prompts';
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'atn-min';
  head.append(title, btn);
  panel.querySelector('.atn-controls-head-slot')?.replaceWith(head);
  const KEY = 'omnislens.controls.min';
  const apply = (min: boolean): void => {
    panel.classList.toggle('min', min);
    btn.textContent = min ? '+' : '−';
    btn.setAttribute('aria-expanded', String(!min));
    btn.setAttribute('aria-label', min ? 'Expand the prompt panel' : 'Minimise the prompt panel');
  };
  let min = false;
  try {
    min = localStorage.getItem(KEY) === '1';
  } catch {
    // site data can be blocked; default to open
  }
  apply(min);
  btn.addEventListener('click', () => {
    const next = !panel.classList.contains('min');
    apply(next);
    try {
      localStorage.setItem(KEY, next ? '1' : '0');
    } catch {
      // the toggle still works for this visit
    }
  });
}
