import http from "node:http";
import type { AddressInfo } from "node:net";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
  generate,
  normaliseBaseUrl,
  toWireMessages,
  type ChatLike,
  type GeneratorControl,
  type GeneratorSettings,
} from "../src/generator.js";

type Handler = (req: http.IncomingMessage, res: http.ServerResponse, body: string) => void;

let server: http.Server;
let baseUrl: string;
let handler: Handler;
let requests: { url: string; body: string }[];

beforeEach(async () => {
  requests = [];
  handler = () => undefined;
  server = http.createServer((req, res) => {
    let body = "";
    req.on("data", (c) => (body += c));
    req.on("end", () => {
      requests.push({ url: req.url ?? "", body });
      handler(req, res, body);
    });
  });
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  baseUrl = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

afterEach(async () => {
  server.closeAllConnections();
  await new Promise<void>((r) => server.close(() => r()));
});

const chat = (msgs: [string, string][]): ChatLike => ({
  getMessagesArray: () =>
    msgs.map(([role, text]) => ({
      getRole: () => role as "user",
      getText: () => text,
    })),
});

function control(signal = new AbortController().signal) {
  const frags: { text: string; reasoning: boolean }[] = [];
  const ctl: GeneratorControl = {
    abortSignal: signal,
    fragmentGenerated: (text, opts) =>
      frags.push({ text, reasoning: opts?.reasoningType === "reasoning" }),
  };
  return { ctl, frags };
}

const settings = (over: Partial<GeneratorSettings> = {}): GeneratorSettings => ({
  baseUrl,
  model: "test-model",
  showVisualiserLink: false,
  ...over,
});

const sse = (res: http.ServerResponse, events: unknown[], done = true) => {
  res.writeHead(200, { "content-type": "text/event-stream" });
  for (const e of events) res.write(`data: ${JSON.stringify(e)}\n\n`);
  if (done) res.write("data: [DONE]\n\n");
  return res;
};
const chunk = (delta: object, finish: string | null = null) => ({
  id: "chatcmpl-1",
  object: "chat.completion.chunk",
  choices: [{ index: 0, delta, finish_reason: finish }],
});

describe("helpers", () => {
  it("normalises base urls", () => {
    expect(normaliseBaseUrl("http://x:1/v1/")).toBe("http://x:1");
    expect(normaliseBaseUrl("")).toBe("http://127.0.0.1:8080");
  });
  it("drops tool messages and keeps order", () => {
    const m = toWireMessages(chat([["system", "s"], ["user", "u"], ["tool", "t"], ["assistant", "a"]]));
    expect(m.map((x) => x.role)).toEqual(["system", "user", "assistant"]);
  });
});

describe("generate", () => {
  it("streams content fragments and sends the right request", async () => {
    handler = (_q, res) =>
      sse(res, [
        chunk({ role: "assistant", content: "" }),
        chunk({ content: "Hel" }),
        chunk({ content: "lo" }),
        chunk({}, "stop"),
      ]).end();
    const { ctl, frags } = control();
    await generate(ctl, chat([["user", "hi"]]), settings());
    expect(frags.map((f) => f.text).join("")).toBe("Hello");
    expect(frags.every((f) => !f.reasoning)).toBe(true);
    const sent = JSON.parse(requests[0]!.body);
    expect(requests[0]!.url).toBe("/v1/chat/completions");
    expect(sent).toMatchObject({ model: "test-model", stream: true, messages: [{ role: "user", content: "hi" }] });
  });

  it("splits reasoning_content from content", async () => {
    handler = (_q, res) =>
      sse(res, [
        chunk({ reasoning_content: "thinking " }),
        chunk({ reasoning_content: "hard" }),
        chunk({ content: "42" }),
      ]).end();
    const { ctl, frags } = control();
    await generate(ctl, chat([["user", "q"]]), settings());
    expect(frags).toEqual([
      { text: "thinking ", reasoning: true },
      { text: "hard", reasoning: true },
      { text: "42", reasoning: false },
    ]);
  });

  it("handles events split across network chunks and CRLF", async () => {
    handler = (_q, res) => {
      res.writeHead(200, { "content-type": "text/event-stream" });
      const full = `data: ${JSON.stringify(chunk({ content: "ab" }))}\r\n\r\ndata: [DONE]\r\n\r\n`;
      res.write(full.slice(0, 20));
      setTimeout(() => res.end(full.slice(20)), 20);
    };
    const { ctl, frags } = control();
    await generate(ctl, chat([["user", "q"]]), settings());
    expect(frags.map((f) => f.text).join("")).toBe("ab");
  });

  it("picks the first listed model when none is configured", async () => {
    handler = (req, res) => {
      if (req.url === "/v1/models") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ object: "list", data: [{ id: "qwen-x", object: "model" }] }));
      } else sse(res, [chunk({ content: "ok" })]).end();
    };
    const { ctl } = control();
    await generate(ctl, chat([["user", "q"]]), settings({ model: "" }));
    expect(JSON.parse(requests[1]!.body).model).toBe("qwen-x");
  });

  it("appends the visualiser link when enabled", async () => {
    handler = (_q, res) => sse(res, [chunk({ content: "x" })]).end();
    const { ctl, frags } = control();
    await generate(ctl, chat([["user", "q"]]), settings({ showVisualiserLink: true }));
    expect(frags.at(-1)!.text).toContain(`${baseUrl}/`);
  });

  it("aborts mid-stream and closes the request", async () => {
    let closed: () => void;
    const clientGone = new Promise<void>((r) => (closed = r));
    handler = (_q, res) => {
      sse(res, [chunk({ content: "first" })], false);
      res.on("close", () => closed());
    };
    const ac = new AbortController();
    const { ctl, frags } = control(ac.signal);
    const done = generate(ctl, chat([["user", "q"]]), settings());
    const check = expect(done).rejects.toMatchObject({ name: "AbortError" });
    await new Promise((r) => setTimeout(r, 150));
    ac.abort();
    await Promise.race([check, new Promise((_, rej) => setTimeout(() => rej(new Error("abort timeout")), 3000))]);
    await Promise.race([clientGone, new Promise((_, rej) => setTimeout(() => rej(new Error("no disconnect")), 3000))]);
    expect(frags[0]?.text).toBe("first");
  });

  it("reports a 400 JSON error with its code and message", async () => {
    handler = (_q, res) => {
      res.writeHead(400, { "content-type": "application/json" });
      res.end(JSON.stringify({ error: { message: "tools are not supported", type: "invalid_request_error", param: "tools", code: "unsupported_parameter" } }));
    };
    const { ctl } = control();
    await expect(generate(ctl, chat([["user", "q"]]), settings())).rejects.toThrow(
      /400 \(unsupported_parameter\): tools are not supported/,
    );
  });

  it("reports a 409 context length error", async () => {
    handler = (_q, res) => {
      res.writeHead(409, { "content-type": "application/json" });
      res.end(JSON.stringify({ error: { message: "prompt is 9000 tokens, context is 8192", type: "invalid_request_error", param: null, code: "context_length_exceeded" } }));
    };
    const { ctl } = control();
    await expect(generate(ctl, chat([["user", "q"]]), settings())).rejects.toThrow(/context_length_exceeded.*9000/);
  });

  it("reports a 500 with a non-JSON body", async () => {
    handler = (_q, res) => {
      res.writeHead(500);
      res.end("boom");
    };
    const { ctl } = control();
    await expect(generate(ctl, chat([["user", "q"]]), settings())).rejects.toThrow(/returned 500/);
  });

  it("surfaces an error event sent after the stream started", async () => {
    handler = (_q, res) =>
      sse(res, [chunk({ content: "partial" }), { error: { message: "device lost", type: "server_error", param: null, code: "server_error" } }]).end();
    const { ctl, frags } = control();
    await expect(generate(ctl, chat([["user", "q"]]), settings())).rejects.toThrow(/mid-stream.*device lost/);
    expect(frags[0]?.text).toBe("partial");
  });

  it("tells the user to run oil serve when nothing is listening", async () => {
    const dead = http.createServer();
    await new Promise<void>((r) => dead.listen(0, "127.0.0.1", r));
    const port = (dead.address() as AddressInfo).port;
    await new Promise<void>((r) => dead.close(() => r()));
    const { ctl } = control();
    const err = await generate(ctl, chat([["user", "q"]]), settings({ baseUrl: `http://127.0.0.1:${port}` })).then(
      () => null,
      (e: Error) => e,
    );
    expect(err?.message).toMatch(/oil serve/);
    expect(err?.message).toContain(`127.0.0.1:${port}`);
    expect(err?.message).toMatch(/Start it with/);
  });

  it("explains an empty model list", async () => {
    handler = (_q, res) => {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ object: "list", data: [] }));
    };
    const { ctl } = control();
    await expect(generate(ctl, chat([["user", "q"]]), settings({ model: "" }))).rejects.toThrow(/no loaded model/);
  });
});
