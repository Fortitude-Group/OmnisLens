// ChatML prompt formatting for Qwen2.5-Instruct. Produces a token-id sequence by
// splicing the fixed special-token ids around BPE-encoded text segments, so the
// special tokens are never routed through BPE (which would mis-split them).

import type { BpeTokeniser } from './bpe.js';

/** Qwen2.5 special-token ids (from tokenizer_config.json, verified in research R1). */
export const SPECIAL = {
  endoftext: 151643,
  im_start: 151644,
  im_end: 151645,
} as const;

/** Generation stops at <|im_end|> for the instruct model. */
export const EOS_TOKEN_ID = SPECIAL.im_end;

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

/** Qwen2.5-Instruct default system prompt (used when no system message is supplied). */
export const DEFAULT_SYSTEM =
  'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.';

export interface FormatOptions {
  addGenerationPrompt?: boolean; // default true — append "<|im_start|>assistant\n"
  defaultSystem?: string | null; // default DEFAULT_SYSTEM; null = no auto system
}

/**
 * Format a conversation to token ids following the Qwen2.5 ChatML template:
 *   <|im_start|>{role}\n{content}<|im_end|>\n   (per message)
 *   <|im_start|>assistant\n                     (generation prompt)
 */
export function formatMessages(
  messages: ChatMessage[],
  tok: BpeTokeniser,
  opts: FormatOptions = {},
): number[] {
  const addGen = opts.addGenerationPrompt ?? true;
  const defaultSystem = opts.defaultSystem === undefined ? DEFAULT_SYSTEM : opts.defaultSystem;

  const withSystem: ChatMessage[] =
    defaultSystem !== null && !messages.some((m) => m.role === 'system')
      ? [{ role: 'system', content: defaultSystem }, ...messages]
      : messages;

  const ids: number[] = [];
  for (const m of withSystem) {
    ids.push(SPECIAL.im_start);
    ids.push(...tok.encode(`${m.role}\n${m.content}`));
    ids.push(SPECIAL.im_end);
    ids.push(...tok.encode('\n'));
  }
  if (addGen) {
    ids.push(SPECIAL.im_start);
    ids.push(...tok.encode('assistant\n'));
  }
  return ids;
}

/** Convenience: format a single user turn. */
export function formatUserPrompt(
  userText: string,
  tok: BpeTokeniser,
  opts: FormatOptions = {},
): number[] {
  return formatMessages([{ role: 'user', content: userText }], tok, opts);
}
