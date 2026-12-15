import { describe, expect, it } from "vitest";

import {
  askStream,
  QUESTION_MAX_LENGTH,
  readQuestion,
  resultOf,
  type AskDeps,
  type QuestionCache,
} from "../src/ask";
import type { Chunk } from "../src/chunk";
import { failed, type AskResponse } from "../src/contract";
import { mayCache } from "../src/failure";
import { ModelFailed, type StartModel } from "../src/model";
import type { Message } from "../src/prompt";
import { resultEvent } from "../src/stream";
import { readResultEvent as resultIn } from "./support/events";
import { pacedStreamOf, streamOf } from "./support/streams";

const chunk = (chunkId: string): Chunk => ({
  chunkId,
  sourceId: "resume",
  title: "Resume",
  attribution: "self_report",
  url: null,
  headingPath: ["Resume", "Soulbound"],
  text: "Soulbound\n\nBuilt the minting service.",
});
const CHUNKS = [chunk("resume:1"), chunk("resume:2")];

const sse = (content: string): string =>
  `data: ${JSON.stringify({ choices: [{ delta: { content } }] })}\n\ndata: [DONE]\n\n`;

const replying =
  (content: string, seen: Message[][] = []): StartModel =>
  async (messages) => {
    seen.push(messages);
    return { model: "test-model", body: streamOf(sse(content)) };
  };

/** Runs askStream with fakes; returns the response, its body, and every log line. */
async function ask(question: string, deps: Partial<AskDeps> = {}) {
  const pending: Promise<unknown>[] = [];
  const logs: Record<string, unknown>[] = [];
  const response = await askStream(question, {
    requestId: "req1",
    retrieve: async () => CHUNKS,
    startModel: replying('{"status":"unknown","reason":"not covered"}'),
    waitUntil: (promise) => pending.push(promise),
    log: (event) => logs.push(event),
    ...deps,
  });
  const text = await response.text();
  await Promise.all(pending);
  return { response, text, logs };
}

describe("readQuestion", () => {
  it("accepts a question", () => {
    expect(readQuestion({ question: "What did he build?" })).toEqual({
      question: "What did he build?",
    });
  });

  it.each([
    [null],
    ["What did he build?"],
    [{}],
    [{ question: 3 }],
    [{ question: "  \n" }],
    [{ question: "x".repeat(QUESTION_MAX_LENGTH + 1) }],
  ])("refuses %j", (body) => {
    expect(readQuestion(body)).toHaveProperty("problem");
  });

  it("counts characters, not UTF-16 units, as Python does", () => {
    expect(readQuestion({ question: "😀".repeat(QUESTION_MAX_LENGTH) })).toHaveProperty("question");
  });
});

describe("resultOf", () => {
  it("builds the cited response for a valid answer", () => {
    const result = resultOf(
      '{"status":"answered","answer":"He built the minting service.","citations":["resume:2"]}',
      CHUNKS,
      "test-model",
      "req1",
    );
    expect(result).toMatchObject({
      status: "answered",
      answer: "He built the minting service.",
      model: "test-model",
      citations: [{ chunk_id: "resume:2", source_id: "resume", section: "Soulbound" }],
    });
  });

  it("fails with invented_citation for a chunk that was not retrieved", () => {
    const reply = '{"status":"answered","answer":"Yes.","citations":["resume:9"]}';
    expect(resultOf(reply, CHUNKS, "m", "req1")).toEqual(failed("invented_citation", "req1"));
  });

  it.each([[""], ["I think he built things."], ['{"status":"answered","answer":"Yes."}']])(
    "fails with bad_reply for %j",
    (reply) => {
      expect(resultOf(reply, CHUNKS, "m", "req1")).toEqual(failed("bad_reply", "req1"));
    },
  );
});

describe("askStream", () => {
  it("streams the model's events and then the checked result", async () => {
    const seen: Message[][] = [];
    const reply =
      '{"status":"answered","answer":"He built the minting service.","citations":["resume:1"]}';
    const { response, text, logs } = await ask("What did he build?", {
      startModel: replying(reply, seen),
    });
    expect(response.status).toBe(200);
    expect(response.headers.get("Content-Type")).toBe("text/event-stream");
    expect(response.headers.get("X-Request-ID")).toBe("req1");
    expect(text.startsWith(sse(reply))).toBe(true);
    expect(resultIn(text)).toMatchObject({ status: "answered", model: "test-model" });
    expect(seen[0]?.[1]?.content).toContain("What did he build?");
    expect(seen[0]?.[1]?.content).toContain("resume:1");
    expect(logs).toContainEqual(
      expect.objectContaining({ event: "answer", status: "answered", model: "test-model" }),
    );
  });

  it("answers 503 retrieval_failed when search fails, without calling the model", async () => {
    const seen: Message[][] = [];
    const { response, text } = await ask("q", {
      retrieve: async () => {
        throw new Error("Neon is suspended");
      },
      startModel: replying("{}", seen),
    });
    expect(response.status).toBe(503);
    expect(JSON.parse(text)).toEqual(failed("retrieval_failed", "req1"));
    expect(seen).toEqual([]);
  });

  it("answers 502 pi_failed when no model starts", async () => {
    const { response, text, logs } = await ask("q", {
      startModel: async () => {
        throw new ModelFailed("Groq answered HTTP 429");
      },
    });
    expect(response.status).toBe(502);
    expect(JSON.parse(text)).toEqual(failed("pi_failed", "req1"));
    expect(logs).toContainEqual(
      expect.objectContaining({ cause: "ModelFailed: Groq answered HTTP 429" }),
    );
  });

  it("answers 504 pi_timeout when the model times out before streaming", async () => {
    const controller = new AbortController();
    const { response, text } = await ask("q", {
      answerDeadline: () => controller.signal,
      startModel: async () => {
        controller.abort();
        throw new Error("aborted");
      },
    });
    expect(response.status).toBe(504);
    expect(JSON.parse(text)).toEqual(failed("pi_timeout", "req1"));
  });

  describe("giving a counted question back", () => {
    /** Limits that record each call. */
    const counting = () => {
      const calls: string[] = [];
      const deps: Partial<AskDeps> = {
        takeQuestion: async () => {
          calls.push("take");
          return { ok: true };
        },
        giveBackQuestion: async () => {
          calls.push("give back");
        },
      };
      return { calls, deps };
    };

    it("gives the question back when search fails", async () => {
      const { calls, deps } = counting();
      const { response } = await ask("q", {
        ...deps,
        retrieve: async () => {
          throw new Error("Neon is suspended");
        },
      });
      expect(response.status).toBe(503);
      expect(calls).toEqual(["take", "give back"]);
    });

    it("gives the question back when no model starts", async () => {
      const { calls, deps } = counting();
      const { response } = await ask("q", {
        ...deps,
        startModel: async () => {
          throw new ModelFailed("Groq answered HTTP 429");
        },
      });
      expect(response.status).toBe(502);
      expect(calls).toEqual(["take", "give back"]);
    });

    it("keeps the question counted once the model has started, whatever the result", async () => {
      const answered = counting();
      await ask("q", answered.deps);
      const badReply = counting();
      await ask("q", { ...badReply.deps, startModel: replying("not json") });
      const broken = counting();
      await ask("q", {
        ...broken.deps,
        startModel: async () => ({
          model: "test-model",
          body: new ReadableStream({
            start: (controller) => controller.error(new Error("the model's stream broke")),
          }),
        }),
      });
      expect([answered.calls, badReply.calls, broken.calls]).toEqual([
        ["take"],
        ["take"],
        ["take"],
      ]);
    });

    it("still answers the failure when giving back fails", async () => {
      const { response, text, logs } = await ask("q", {
        takeQuestion: async () => ({ ok: true }),
        giveBackQuestion: async () => {
          throw new Error("the limiter is unreachable");
        },
        retrieve: async () => {
          throw new Error("Neon is suspended");
        },
      });
      expect(response.status).toBe(503);
      expect(JSON.parse(text)).toEqual(failed("retrieval_failed", "req1"));
      expect(logs).toContainEqual(
        expect.objectContaining({
          event: "give_back_failed",
          cause: "Error: the limiter is unreachable",
        }),
      );
    });
  });

  it("ends a stream with bad_reply when the model's reply is not the JSON answer", async () => {
    const { response, text } = await ask("q", { startModel: replying("Sure! He is great.") });
    expect(response.status).toBe(200);
    expect(resultIn(text)).toEqual(failed("bad_reply", "req1"));
  });

  it("logs the start of a stream that holds an error instead of the answer", async () => {
    const error = 'data: {"errors":[{"message":"daily free allocation used up","code":4006}]}\n\n';
    const { text, logs } = await ask("q", {
      startModel: async () => ({ model: "test-model", body: streamOf(error) }),
    });
    expect(resultIn(text)).toEqual(failed("bad_reply", "req1"));
    const answer = logs.find((line) => line["event"] === "answer");
    expect(answer?.["events_head"]).toContain("4006");
  });

  it("logs the invented and the retrieved chunk IDs when the answer cites one it was not given", async () => {
    const reply = '{"status":"answered","answer":"Yes.","citations":["resume:1","resume:9"]}';
    const { text, logs } = await ask("q", {
      retrieve: async () => [chunk("resume:1"), chunk("resume:2")],
      startModel: replying(reply),
    });
    expect(resultIn(text)).toEqual(failed("invented_citation", "req1"));
    const answer = logs.find((line) => line["event"] === "answer");
    expect(answer?.["invented"]).toEqual(["resume:9"]);
    expect(answer?.["retrieved"]).toEqual(["resume:1", "resume:2"]);
  });

  it("ends a stream with internal_error, not a model failure, when building the result has a bug", async () => {
    // A chunk with no heading path makes toCitation throw a TypeError: a bug, not a bad reply.
    const broken: Chunk = { ...chunk("resume:1"), headingPath: undefined as never };
    const reply = '{"status":"answered","answer":"Yes.","citations":["resume:1"]}';
    const writes: AskResponse[] = [];
    const { response, text, logs } = await ask("q", {
      retrieve: async () => [broken],
      startModel: replying(reply),
      cache: { read: async () => null, write: async (r) => void writes.push(r) },
    });
    expect(response.status).toBe(200);
    expect(resultIn(text)).toEqual(failed("internal_error", "req1"));
    expect(logs).toContainEqual(
      expect.objectContaining({ event: "ask_failed", error: "internal_error" }),
    );
    expect(logs.find((line) => line["event"] === "ask_failed")?.["cause"]).toContain("TypeError");
    expect(writes).toEqual([]);
  });

  it("starts the deadline after search, just before the model call", async () => {
    const calls: string[] = [];
    const deadline = new AbortController().signal;
    let given: AbortSignal | undefined;
    await ask("q", {
      retrieve: async () => {
        calls.push("retrieve");
        return CHUNKS;
      },
      answerDeadline: () => {
        calls.push("deadline");
        return deadline;
      },
      startModel: async (messages, signal) => {
        calls.push("model");
        given = signal;
        return replying('{"status":"unknown","reason":"x"}')(messages, signal);
      },
    });
    expect(calls).toEqual(["retrieve", "deadline", "model"]);
    expect(given).toBe(deadline);
  });

  it("never starts the deadline when search fails", async () => {
    const calls: string[] = [];
    await ask("q", {
      retrieve: async () => {
        throw new Error("Neon is suspended");
      },
      answerDeadline: () => {
        calls.push("deadline");
        return new AbortController().signal;
      },
    });
    expect(calls).toEqual([]);
  });

  it("never logs a model stream that has choices, which can echo the question", async () => {
    const { logs } = await ask("q", { startModel: replying("Sure! He is great.") });
    const answer = logs.find((line) => line["event"] === "answer");
    expect(answer?.["error"]).toBe("bad_reply");
    expect(answer).not.toHaveProperty("events_head");
  });
});

describe("askStream with the cache and the limits", () => {
  const UNKNOWN = { status: "unknown", reason: "not covered", model: "test-model" } as const;

  /** A cache in memory that records what was written. */
  const memoryCache = (stored: AskResponse | null = null) => {
    const writes: AskResponse[] = [];
    const cache: QuestionCache = {
      read: async () => (stored && mayCache(stored) ? stored : null),
      write: async (response) => {
        writes.push(response);
      },
    };
    return { cache, writes };
  };

  it("answers a cache hit with the result event alone, before the limits and the model", async () => {
    const { cache, writes } = memoryCache(UNKNOWN);
    const calls: string[] = [];
    const { response, text } = await ask("q", {
      cache,
      takeQuestion: async () => {
        calls.push("limits");
        return { ok: true };
      },
      retrieve: async () => {
        calls.push("retrieve");
        return CHUNKS;
      },
    });
    expect(response.status).toBe(200);
    expect(response.headers.get("Content-Type")).toBe("text/event-stream");
    expect(text).toBe(resultEvent({ ...UNKNOWN, cached: true }));
    expect(calls).toEqual([]);
    expect(writes).toEqual([]);
  });

  it("never starts the deadline for a cache hit or a question over a limit", async () => {
    const calls: string[] = [];
    const answerDeadline = () => {
      calls.push("deadline");
      return new AbortController().signal;
    };
    await ask("q", { cache: memoryCache(UNKNOWN).cache, answerDeadline });
    await ask("q", { takeQuestion: async () => ({ ok: false, limit: "day" }), answerDeadline });
    expect(calls).toEqual([]);
  });

  it("stores the result of a fresh answer", async () => {
    const { cache, writes } = memoryCache();
    const { text } = await ask("q", { cache, takeQuestion: async () => ({ ok: true }) });
    expect(resultIn(text)).toEqual(UNKNOWN);
    expect(writes).toEqual([UNKNOWN]);
  });

  it("stores a fresh answer when the visitor leaves part-way, and logs that they left", async () => {
    const { cache, writes } = memoryCache();
    const pending: Promise<unknown>[] = [];
    const logs: Record<string, unknown>[] = [];
    const events = sse('{"status":"unknown","reason":"not covered"}');
    const middle = Math.floor(events.length / 2);
    const response = await askStream("q", {
      requestId: "req1",
      cache,
      retrieve: async () => CHUNKS,
      startModel: async () => ({
        model: "test-model",
        body: pacedStreamOf([events.slice(0, middle), events.slice(middle)], 20),
      }),
      waitUntil: (promise) => pending.push(promise),
      log: (event) => logs.push(event),
    });
    const reader = response.body?.getReader();
    await reader?.read();
    await reader?.cancel(new Error("client disconnected"));
    // The cache write is added to `pending` while the forward is still running.
    for (let settled = -1; settled !== pending.length;) {
      settled = pending.length;
      await Promise.allSettled(pending);
    }
    expect(writes).toEqual([UNKNOWN]);
    expect(logs.map((line) => line["event"])).toEqual(["answer", "client_gone"]);
  });

  it("passes a failed result to the cache, which refuses to store it", async () => {
    // writeCached drops failures (test/cache.test.ts); askStream does not filter.
    const { cache, writes } = memoryCache();
    await ask("q", { cache, startModel: replying("not json") });
    expect(writes).toEqual([failed("bad_reply", "req1")]);
  });

  it("refuses a fresh question over a limit with 429 rate_limited, without searching", async () => {
    const calls: string[] = [];
    const { response, text } = await ask("q", {
      takeQuestion: async () => ({ ok: false, limit: "visitor" }),
      retrieve: async () => {
        calls.push("retrieve");
        return CHUNKS;
      },
    });
    expect(response.status).toBe(429);
    expect(JSON.parse(text)).toEqual(failed("rate_limited", "req1"));
    expect(calls).toEqual([]);
  });

  it("fails closed with 500 internal_error when the limiter fails", async () => {
    const calls: string[] = [];
    const { response, text } = await ask("q", {
      takeQuestion: async () => {
        throw new Error("Durable Object reset");
      },
      retrieve: async () => {
        calls.push("retrieve");
        return CHUNKS;
      },
    });
    expect(response.status).toBe(500);
    expect(JSON.parse(text)).toEqual(failed("internal_error", "req1"));
    expect(calls).toEqual([]);
  });
});
