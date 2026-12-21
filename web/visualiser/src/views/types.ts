import type { InternalsClient } from '../client.js';
import type { RequestState, Store } from '../store.js';

export interface ViewContext {
  store: Store;
  client: InternalsClient;
  /** The request the page is showing. */
  request(): RequestState | null;
}

export interface View {
  el: HTMLElement;
  /** Redraw from the store. Called at most once per frame, and only while the view is visible. */
  refresh(): void;
}

export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  cls?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
