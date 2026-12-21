// Where the demo's GGUF comes from: a URL (fetched once, then kept in Cache Storage) or a file
// the visitor picks. Either way the bytes stream into the wasm core in chunks, so the page
// never holds a second whole copy of a model that can be hundreds of megabytes.

import { LensEngine, type LoadProgress } from './lens.js';

// GGUFs are far too big for the HTTP cache to keep reliably. Cache Storage survives reloads,
// so a model downloads once per browser. Bump the tag to force fresh downloads.
const MODEL_CACHE = 'omnis-lens-models-v1';

async function openCache(): Promise<Cache | null> {
  try {
    if (typeof caches === 'undefined') return null;
    return await caches.open(MODEL_CACHE);
  } catch {
    return null; // storage blocked (private window and the like): plain fetch instead
  }
}

async function pump(body: ReadableStream<Uint8Array>, push: (c: Uint8Array) => void): Promise<void> {
  const reader = body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    push(value);
  }
}

/** Loads a GGUF from `url`, from Cache Storage when an earlier visit kept it. */
export async function loadFromUrl(
  url: string,
  maxCtx: number,
  onProgress?: (p: LoadProgress) => void,
): Promise<LensEngine> {
  const cache = await openCache();
  const hit = cache ? await cache.match(url).catch(() => undefined) : undefined;
  const resp = hit ?? (await fetch(url));
  if (!resp.ok) throw new Error(`${resp.status} ${resp.statusText} for ${url}`);
  if (!resp.body) throw new Error(`no body for ${url}`);
  const size = Number(resp.headers.get('content-length') ?? 0);
  let body = resp.body;
  let stored: Promise<void> = Promise.resolve();
  if (cache && !hit) {
    // Tee: one branch feeds the core, the other goes into the cache. A failed put (over quota)
    // must not stop the model loading now.
    const [a, b] = body.tee();
    body = a;
    const headers = new Headers({ 'content-type': 'application/octet-stream' });
    if (size) headers.set('content-length', String(size));
    stored = cache.put(url, new Response(b, { headers })).catch(() => {});
  }
  const engine = await LensEngine.load(size, (push) => pump(body, push), maxCtx, onProgress);
  await stored;
  return engine;
}

/** Loads a GGUF the visitor picked from disk. */
export function loadFromFile(
  file: File,
  maxCtx: number,
  onProgress?: (p: LoadProgress) => void,
): Promise<LensEngine> {
  return LensEngine.load(file.size, (push) => pump(file.stream(), push), maxCtx, onProgress);
}
