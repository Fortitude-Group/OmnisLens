// Every figure on the page carries a short explanation: what it shows, why it matters, and
// what follows from reading it. They appear as a tooltip on hover or keyboard focus.

export interface Explanation {
  title: string;
  what: string;
  why: string;
  next: string;
}

export const EXPLANATIONS = {
  scene: {
    title: 'Attention ribbon',
    what: 'Each sphere is a token, in order along the ribbon. A beam joins a generated token to an earlier token it looked at, and a brighter, thicker beam means more weight.',
    why: 'Attention is how a token pulls in information from earlier ones. Strong beams mark the words the model leaned on for that step.',
    next: 'Click a token to see its strongest links listed. Change the layer to see how different layers look at different words.',
  },
  'token-panel': {
    title: 'Selected token',
    what: 'The words this token attends to most, or for a prompt token, the later words that attend to it. Percentages are the share of attention, averaged over the heads of the followed layer.',
    why: 'It is the plain-text version of the beams, so you can read the numbers rather than judge them by eye.',
    next: 'Compare layers, or open the Lens tab to see when the model settled on this word.',
  },
  'memory-overview': {
    title: 'Memory overview',
    what: 'One row per linear-attention layer, one column per token, each cell the average over that layer\'s heads for the chosen measure.',
    why: 'These layers keep a running memory instead of looking back at every token. The overview shows which layers change their memory, and when.',
    next: 'Click a row to open that layer in the head view below.',
  },
  'memory-detail': {
    title: 'Memory by head',
    what: 'One row per head in the chosen layer, one column per token. Brighter means a higher value of the chosen measure.',
    why: 'Heads in one layer often do different jobs. A head that forgets quickly and one that holds on show up as different textures.',
    next: 'Hover a cell for its exact value. Switch the measure to compare decay, write and surprise for the same head.',
  },
  'memory-decay': {
    title: 'Decay',
    what: 'How much of the old memory a head keeps at this token. 1 keeps everything, 0 wipes it.',
    why: 'Low decay means the head is forgetting. It often drops at a change of subject or at the end of a sentence.',
    next: 'Look for columns where many heads drop together; that is a reset.',
  },
  'memory-write': {
    title: 'Write strength',
    what: 'How strongly a head writes the current token into its memory.',
    why: 'A strong write means the token is judged worth keeping. Weak writes let filler words pass through.',
    next: 'Compare with surprise: a strong write on a low-surprise token is the head storing something it already expected.',
  },
  'memory-surprise': {
    title: 'Surprise',
    what: 'How far the head\'s memory was from predicting this token. High means the memory had it wrong.',
    why: 'Surprise is the error signal that drives what gets stored. Memory updates are largest where surprise is.',
    next: 'Find bright columns, then read the token underneath; those are the words the memory did not see coming.',
  },
  'lens-chart': {
    title: 'Belief by layer (approximate, logit lens)',
    what: 'For one generated token, each line follows one of the final top candidates through the layers. The height is its share among those candidates at that layer.',
    why: 'It shows where in the stack the model settled on its answer. This is the logit lens, an approximation, and early layers can look odd because they were not trained to be read this way.',
    next: 'Drag the token slider to move to another token. Click a layer to see the full-vocabulary top list for it.',
  },
  'lens-vocab': {
    title: 'Full-vocabulary top at one layer',
    what: 'The most likely tokens across the whole vocabulary at the selected layer, with their probabilities.',
    why: 'The chart above only compares the final candidates. This list can show a word that was strong in the middle layers and then lost.',
    next: 'Move the layer or the token. A token that has left the trace ring shows "trace evicted" and cannot be looked up.',
  },
  'steering-slider': {
    title: 'Steering control',
    what: 'Adds a learned direction to the model\'s activations at one layer. The slider is clamped to the range the control was tuned for.',
    why: 'It nudges behaviour, such as shorter answers, without changing the prompt. Zero leaves the model untouched.',
    next: 'Changes apply from the next token. Run a request, then compare the answer with the slider at zero.',
  },
  'steering-reset': {
    title: 'Reset all',
    what: 'Sets every steering control back to strength 0.',
    why: 'At zero the model behaves exactly as it does without steering.',
    next: 'Every connected window sees the reset.',
  },
  influence: {
    title: 'Which words mattered',
    what: 'Each prompt word is removed in turn and the answer is scored again. The share is how much of the total drop came from words of that kind.',
    why: 'It separates the words that steer how the model answers from the words that only say what it is about.',
    next: 'It is a first-order estimate: words are removed one at a time, so it misses how words work together.',
  },
  'prefill-note': {
    title: 'Prompt attention',
    what: 'The attention the prompt tokens paid to each other while the prompt was read, at the followed layer.',
    why: 'It is what lets you click a prompt token and see which later words attend to it.',
    next: 'Select a token in the prompt part of the ribbon.',
  },
} as const satisfies Record<string, Explanation>;

export type FigureId = keyof typeof EXPLANATIONS;

let tip: HTMLDivElement | null = null;

function ensureTip(): HTMLDivElement {
  if (tip) return tip;
  tip = document.createElement('div');
  tip.className = 'tip';
  tip.id = 'tip';
  tip.setAttribute('role', 'tooltip');
  tip.hidden = true;
  document.body.append(tip);
  return tip;
}

function row(label: string, text: string): HTMLElement {
  const p = document.createElement('p');
  const b = document.createElement('b');
  b.textContent = label;
  p.append(b, document.createTextNode(text));
  return p;
}

function show(target: HTMLElement): void {
  const id = target.dataset['explain'] as FigureId | undefined;
  const e = id ? EXPLANATIONS[id] : undefined;
  if (!e) return;
  const t = ensureTip();
  const h = document.createElement('h4');
  h.textContent = e.title;
  t.replaceChildren(h, row('What it shows', e.what), row('Why it matters', e.why), row('What follows', e.next));
  t.hidden = false;
  const r = target.getBoundingClientRect();
  const w = t.offsetWidth;
  const hgt = t.offsetHeight;
  const left = Math.min(Math.max(8, r.left), innerWidth - w - 8);
  const below = r.bottom + 8 + hgt < innerHeight;
  t.style.left = `${left}px`;
  t.style.top = `${below ? r.bottom + 8 : Math.max(8, r.top - hgt - 8)}px`;
}

function hide(): void {
  if (tip) tip.hidden = true;
}

let wired = false;
function wire(): void {
  if (wired) return;
  wired = true;
  const find = (e: Event): HTMLElement | null =>
    e.target instanceof Element ? e.target.closest<HTMLElement>('[data-explain]') : null;
  document.addEventListener('pointerover', (e) => {
    const el = find(e);
    if (el) show(el);
  });
  document.addEventListener('pointerout', (e) => {
    if (find(e)) hide();
  });
  document.addEventListener('focusin', (e) => {
    const el = find(e);
    if (el) show(el);
  });
  document.addEventListener('focusout', hide);
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') hide();
  });
}

/** Give an element its explanation. It becomes keyboard focusable if it was not already. */
export function explain<T extends HTMLElement>(el: T, id: FigureId): T {
  wire();
  el.dataset['explain'] = id;
  if (!el.hasAttribute('tabindex') && !['BUTTON', 'INPUT', 'SELECT', 'A', 'TEXTAREA'].includes(el.tagName)) {
    el.tabIndex = 0;
  }
  el.setAttribute('aria-describedby', 'tip');
  return el;
}
