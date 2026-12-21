import { describe, it, expect, beforeAll } from 'vitest';
import { BpeTokeniser, type TokeniserData } from '../../src/tokeniser/bpe.js';
import { formatUserPrompt, SPECIAL } from '../../src/tokeniser/chatml.js';

// --- Local copy of the GPT-2 byte→unicode map, to build synthetic vocabularies and
// to compute expected token counts independently of the implementation. ---
function byteToUnicode(): Map<number, string> {
  const bs: number[] = [];
  for (let i = 0x21; i <= 0x7e; i++) bs.push(i);
  for (let i = 0xa1; i <= 0xac; i++) bs.push(i);
  for (let i = 0xae; i <= 0xff; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const map = new Map<number, string>();
  for (let i = 0; i < bs.length; i++) map.set(bs[i]!, String.fromCodePoint(cs[i]!));
  return map;
}

/** A vocab of all 256 single byte-unicode chars, ids 0..255, and no merges. */
function singleByteVocab(extra: Record<string, number> = {}, merges: string[] = []): TokeniserData {
  const enc = byteToUnicode();
  const vocab: Record<string, number> = {};
  for (const [, ch] of enc) vocab[ch] = vocab[ch] ?? Object.keys(vocab).length;
  // Reassign deterministic ids 0..255 in byte order for clarity.
  const ordered: Record<string, number> = {};
  let id = 0;
  for (let b = 0; b < 256; b++) ordered[enc.get(b)!] = id++;
  for (const [k, v] of Object.entries(extra)) ordered[k] = v;
  return { vocab: ordered, merges };
}

function utf8Len(s: string): number {
  return new TextEncoder().encode(s).length;
}

describe('BpeTokeniser (synthetic vocab)', () => {
  it('with no merges, encodes one token per UTF-8 byte and round-trips', () => {
    const tok = new BpeTokeniser(singleByteVocab());
    for (const s of ['hello world', 'a1 b2 c3', 'café — déjà', '🚀 grüße', 'tabs\tand\nlines']) {
      const ids = tok.encode(s);
      expect(ids.length).toBe(utf8Len(s));
      expect(tok.decode(ids)).toBe(s);
    }
  });

  it('applies a merge by rank', () => {
    const enc = byteToUnicode();
    const h = enc.get('h'.charCodeAt(0))!;
    const e = enc.get('e'.charCodeAt(0))!;
    // add the merged token "he" to the vocab with a fresh id, and a rank-0 merge
    const data = singleByteVocab({ [h + e]: 300 }, [`${h} ${e}`]);
    const tok = new BpeTokeniser(data);
    const ids = tok.encode('he');
    expect(ids).toEqual([300]);
    expect(tok.decode(ids)).toBe('he');
  });

  it('throws a clear error on an out-of-vocab symbol', () => {
    // vocab missing the byte-char for "z"
    const enc = byteToUnicode();
    const data = singleByteVocab();
    delete data.vocab[enc.get('z'.charCodeAt(0))!];
    const tok = new BpeTokeniser(data);
    expect(() => tok.encode('zoo')).toThrow(/out-of-vocab/);
  });
});

describe('ChatML formatting (synthetic vocab)', () => {
  it('splices special-token ids around encoded text', () => {
    const tok = new BpeTokeniser(singleByteVocab());
    const ids = formatUserPrompt('hi', tok, { defaultSystem: null });
    // <|im_start|> user \n hi <|im_end|> \n <|im_start|> assistant \n
    expect(ids[0]).toBe(SPECIAL.im_start);
    expect(ids).toContain(SPECIAL.im_end);
    // last three: <|im_start|>, then "assistant\n" bytes (>=2 tokens), no trailing im_end
    expect(ids.at(-1)).not.toBe(SPECIAL.im_end);
    const startCount = ids.filter((i) => i === SPECIAL.im_start).length;
    expect(startCount).toBe(2); // user turn + assistant generation prompt
  });
});

// --- Integration: validate against the REAL Qwen tokeniser via transformers.js.
// Gated on network; skips cleanly offline so the unit suite is always runnable. ---
const HF = 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main';
let realTok: BpeTokeniser | null = null;
let refTokenizer: { encode: (t: string, o?: unknown) => number[]; apply_chat_template: (m: unknown, o?: unknown) => number[] } | null = null;
let netOk = false;

async function tryFetchText(url: string): Promise<string | null> {
  try {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 20000);
    const r = await fetch(url, { signal: ctrl.signal });
    clearTimeout(t);
    if (!r.ok) return null;
    return await r.text();
  } catch {
    return null;
  }
}

beforeAll(async () => {
  const vocabTxt = await tryFetchText(`${HF}/vocab.json`);
  const mergesTxt = await tryFetchText(`${HF}/merges.txt`);
  if (!vocabTxt || !mergesTxt) return;
  const vocab = JSON.parse(vocabTxt) as Record<string, number>;
  const merges = mergesTxt
    .split('\n')
    .filter((l) => l && !l.startsWith('#'))
    .map((l) => l.trim());
  realTok = new BpeTokeniser({ vocab, merges });
  try {
    const { AutoTokenizer } = (await import('@huggingface/transformers')) as {
      AutoTokenizer: { from_pretrained: (id: string) => Promise<typeof refTokenizer & object> };
    };
    refTokenizer = (await AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct')) as typeof refTokenizer;
    netOk = true;
  } catch {
    netOk = false;
  }
}, 120000);

describe('BpeTokeniser vs real Qwen tokeniser (transformers.js oracle)', () => {
  const samples = [
    'Hello, world!',
    'The quick brown fox jumps over the lazy dog.',
    'Numbers: 1234567 and 0.5B params.',
    'Unicode: café, déjà vu, 你好世界, 🚀🔥',
    '  leading and   multiple   spaces\tand\ttabs',
    "Contractions don't, can't, it's, we'll, I'd, you're",
    'function matmul(a, b) { return a * b; } // WGSL vibes',
  ];

  it('matches token ids on a sample corpus', () => {
    if (!netOk || !realTok || !refTokenizer) {
      console.warn('[skip] network/transformers.js unavailable — Qwen oracle test skipped');
      return;
    }
    for (const s of samples) {
      const mine = realTok.encode(s);
      const ref = refTokenizer.encode(s, { add_special_tokens: false });
      expect(mine, `mismatch on: ${s}`).toEqual(ref);
    }
  });

  it('matches the ChatML generation prompt', async () => {
    if (!netOk || !realTok || !refTokenizer) return;
    const { formatMessages } = await import('../../src/tokeniser/chatml.js');
    const messages = [{ role: 'user' as const, content: 'Explain what a matmul is in one sentence.' }];
    const mine = formatMessages(messages, realTok, { addGenerationPrompt: true });
    // Render the template to TEXT, then tokenise via the same .encode path that
    // matched on the corpus — transformers.js maps the <|im_start|> specials in
    // the text to their ids, so this avoids apply_chat_template's Tensor wrapping.
    const refText = refTokenizer.apply_chat_template(messages, {
      tokenize: false,
      add_generation_prompt: true,
    }) as unknown as string;
    const ref = refTokenizer.encode(refText, { add_special_tokens: false });
    expect(mine).toEqual(ref);
  });
});
