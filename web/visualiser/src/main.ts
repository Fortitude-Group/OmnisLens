import './base.css';
import './style.css';
import './views.css';
import prompts from '../../../examples/prompts.json';
import { InternalsClient } from './client.js';
import { clearInfluence, renderVerdict } from './influence.js';
import { bindControls } from './controls.js';
import { clearFocus, startLoop } from './focus.js';
import { fitBoth, ribbonA, ribbonB } from './ribbon.js';
import { $, render } from './scene.js';
import { Session } from './session.js';
import { Store } from './store.js';
import { createLensView } from './views/lens.js';
import { createMemoryView } from './views/memory.js';
import { renderFooter } from './views/footer.js';
import { createSteeringView } from './views/steering.js';
import { explain } from './views/explain.js';
import type { View, ViewContext } from './views/types.js';

const client = new InternalsClient();
const store = new Store(client);
const ctx: ViewContext = { store, client, request: () => store.latest() };

// ---- the three views, in tabs
const views: Record<string, View> = {
  memory: createMemoryView(ctx),
  lens: createLensView(ctx),
  steering: createSteeringView(ctx),
};
for (const [name, v] of Object.entries(views)) $(`pane-${name}`).append(v.el);
const tabs = ['memory', 'lens', 'steering', 'view'];
let active = 'memory';
function selectTab(name: string): void {
  active = name;
  for (const t of tabs) {
    $(`tab-${t}`).setAttribute('aria-selected', String(t === name));
    $(`pane-${t}`).hidden = t !== name;
  }
  views[name]?.refresh();
}
for (const t of tabs) $(`tab-${t}`).addEventListener('click', () => selectTab(t));

// Redraw the visible view at most once a frame, however fast tokens arrive.
let queued = false;
function scheduleRefresh(): void {
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => {
    queued = false;
    views[active]?.refresh();
  });
}

// ---- the 3D scene and the answer boxes
const influenceOn = (): boolean => $<HTMLInputElement>('steer').checked;
const session = new Session(store, client, { influence: influenceOn, onSelect: clearFocus });
explain($('scene'), 'scene');
explain($('panel'), 'token-panel');
explain($('answerA'), 'influence');
explain($('answerB'), 'influence');

bindControls({
  store,
  client,
  session,
  prompts: prompts as string[],
  clear: () => {
    clearFocus();
    ribbonA.clear();
    ribbonB.clear();
    fitBoth();
    render();
  },
  influenceChanged: (on) => {
    if (on) session.measureAll();
    else clearInfluence();
    renderVerdict(on, $<HTMLInputElement>('showA').checked, $<HTMLInputElement>('showB').checked);
  },
});

// ---- connection and model status
const conn = $('conn');
client.on('state', (s) => {
  conn.dataset['state'] = s;
  $('conn-text').textContent = s === 'open' ? 'live' : s === 'connecting' ? 'connecting' : 'offline, retrying';
});
store.onChange((c) => {
  if (c.kind === 'hello' && store.model) {
    const m = store.model;
    $('model-line').textContent = `${m.id} on ${store.device.name} (${store.device.backend}) · ${m.n_layers} layers`;
    client.subscribe([store.followLayer], true);
  }
  if (c.kind === 'dropped') {
    const el = $('dropped');
    el.hidden = false;
    el.textContent = `skipped ${store.droppedFrames} frames to keep up`;
  }
  scheduleRefresh();
});

renderFooter($('credit'));
startLoop();
client.connect();
