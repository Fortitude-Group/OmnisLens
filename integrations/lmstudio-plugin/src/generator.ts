/**
 * The generator body, kept free of any LM Studio runtime import so it can be
 * tested against a mock server. index.ts adapts the real SDK controller to it.
 */

export const DEFAULT_BASE_URL = "http://127.0.0.1:8080";

export interface MessageLike {
  getRole(): "assistant" | "system" | "tool" | "user";
  getText(): string;
}

export interface ChatLike {
  getMessagesArray(): MessageLike[];
}

export interface GeneratorControl {
  readonly abortSignal: AbortSignal;
  fragmentGenerated(
    content: string,
    opts?: { reasoningType?: "none" | "reasoning" },
  ): void;
}

export interface GeneratorSettings {
  baseUrl: string;
  /** Empty means "use the first model oil serve lists". */
  model: string;
  temperature?: number;
  showVisualiserLink: boolean;
}

export interface WireMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

/** Strip trailing slashes and any /v1 suffix so users can paste either form. */
export function normaliseBaseUrl(raw: string): string {
  const trimmed = (raw.trim() || DEFAULT_BASE_URL).replace(/\/+$/, "");
  return trimmed.replace(/\/v1$/, "");
}

export function visualiserUrl(baseUrl: string): string {
  return `${normaliseBaseUrl(baseUrl)}/`;
}

export function toWireMessages(history: ChatLike): WireMessage[] {
  const out: WireMessage[] = [];
  for (const m of history.getMessagesArray()) {
    const role = m.getRole();
    if (role === "tool") continue; // oil serve rejects tools (FR-010)
    out.push({ role, content: m.getText() });
  }
  return out;
}

export class OilServeError extends Error {
  constructor(
    message: string,
    readonly status?: number,
    readonly code?: string | null,
  ) {
    super(message);
    this.name = "OilServeError";
  }
}

function notRunningMessage(baseUrl: string): string {
  return (
    `Could not reach oil serve at ${baseUrl}. Start it with "oil serve" ` +
    `(it listens on ${DEFAULT_BASE_URL} by default), or change the server address in this plugin's settings.`
  );
}

function isAbort(err: unknown): boolean {
  return err instanceof Error && err.name === "AbortError";
}

async function request(
  url: string,
  baseUrl: string,
  init: RequestInit,
): Promise<Response> {
  let res: Response;
  try {
    res = await fetch(url, init);
  } catch (err) {
    if (isAbort(err)) throw err;
    throw new OilServeError(notRunningMessage(baseUrl));
  }
  if (!res.ok) throw await errorFromResponse(res);
  return res;
}

async function errorFromResponse(res: Response): Promise<OilServeError> {
  const text = await res.text().catch(() => "");
  try {
    const body = JSON.parse(text) as {
      error?: { message?: string; code?: string | null; type?: string };
    };
    if (body.error?.message) {
      const code = body.error.code ?? body.error.type ?? null;
      return new OilServeError(
        `oil serve returned ${res.status}${code ? ` (${code})` : ""}: ${body.error.message}`,
        res.status,
        code,
      );
    }
  } catch {
    // not JSON, fall through
  }
  return new OilServeError(
    `oil serve returned ${res.status} ${res.statusText}`.trim(),
    res.status,
  );
}

async function pickModel(
  baseUrl: string,
  configured: string,
  signal: AbortSignal,
): Promise<string> {
  if (configured.trim()) return configured.trim();
  const res = await request(`${baseUrl}/v1/models`, baseUrl, { signal });
  const body = (await res.json()) as { data?: { id: string }[] };
  const first = body.data?.[0]?.id;
  if (!first) {
    throw new OilServeError(
      "oil serve is running but reports no loaded model. Start it with a model, for example: oil serve <model>.",
    );
  }
  return first;
}

interface ChunkDelta {
  content?: string | null;
  reasoning_content?: string | null;
}

/** Yield the payload of each `data:` event in an SSE byte stream. */
export async function* sseData(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<string> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx: number;
      while ((idx = buf.search(/\r?\n\r?\n/)) >= 0) {
        const block = buf.slice(0, idx);
        buf = buf.slice(idx).replace(/^\r?\n\r?\n/, "");
        const data = block
          .split(/\r?\n/)
          .filter((l) => l.startsWith("data:"))
          .map((l) => l.slice(5).replace(/^ /, ""))
          .join("\n");
        if (data) yield data;
      }
    }
    buf += decoder.decode();
    const tail = buf
      .split(/\r?\n/)
      .filter((l) => l.startsWith("data:"))
      .map((l) => l.slice(5).replace(/^ /, ""))
      .join("\n");
    if (tail) yield tail;
  } finally {
    reader.cancel().catch(() => undefined);
  }
}

export async function generate(
  ctl: GeneratorControl,
  history: ChatLike,
  settings: GeneratorSettings,
): Promise<void> {
  const baseUrl = normaliseBaseUrl(settings.baseUrl);
  const signal = ctl.abortSignal;

  const model = await pickModel(baseUrl, settings.model, signal);
  const payload: Record<string, unknown> = {
    model,
    messages: toWireMessages(history),
    stream: true,
  };
  if (settings.temperature !== undefined) payload.temperature = settings.temperature;

  const res = await request(`${baseUrl}/v1/chat/completions`, baseUrl, {
    method: "POST",
    headers: { "content-type": "application/json", accept: "text/event-stream" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.body) throw new OilServeError("oil serve sent an empty response.");

  try {
    for await (const data of sseData(res.body)) {
      if (data.trim() === "[DONE]") break;
      let chunk: {
        error?: { message?: string; code?: string | null; type?: string };
        choices?: { delta?: ChunkDelta }[];
      };
      try {
        chunk = JSON.parse(data);
      } catch {
        continue; // ignore keep-alives and malformed lines
      }
      if (chunk.error) {
        const code = chunk.error.code ?? chunk.error.type ?? null;
        throw new OilServeError(
          `oil serve reported an error mid-stream${code ? ` (${code})` : ""}: ${chunk.error.message ?? "unknown error"}`,
          undefined,
          code,
        );
      }
      const delta = chunk.choices?.[0]?.delta;
      if (!delta) continue;
      if (delta.reasoning_content) {
        ctl.fragmentGenerated(delta.reasoning_content, { reasoningType: "reasoning" });
      }
      if (delta.content) {
        ctl.fragmentGenerated(delta.content, { reasoningType: "none" });
      }
    }
  } catch (err) {
    if (isAbort(err) || signal.aborted) {
      const e = new Error("Generation aborted");
      e.name = "AbortError";
      throw e;
    }
    throw err;
  }

  if (settings.showVisualiserLink) {
    ctl.fragmentGenerated(
      `\n\n---\nGlass-box visualiser: ${visualiserUrl(baseUrl)}`,
      { reasoningType: "none" },
    );
  }
}
