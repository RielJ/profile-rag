import { describe, expect, it } from "vitest";

import { env } from "cloudflare:workers";

import { kvCursor, WARM_CURSOR_KEY, WARM_QUESTIONS, warmOne } from "../src/warm";

/** A cursor held in memory, starting at `start`. */
const cursorAt = (start = 0) => {
  let next = start;
  const writes: number[] = [];
  return {
    cursor: {
      read: async () => next,
      write: async (value: number) => {
        next = value;
        writes.push(value);
      },
    },
    writes,
  };
};

const streamed = (text: string) => {
  let drained = false;
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new TextEncoder().encode(text));
      controller.close();
    },
  });
  const response = new Response(
    body.pipeThrough(
      new TransformStream({
        flush() {
          drained = true;
        },
      }),
    ),
  );
  return { response, drained: () => drained };
};

describe("WARM_QUESTIONS", () => {
  it("are the portfolio's suggested questions, exactly as the chips send them", () => {
    // web-portfollio app/routes/home/lib/ask-engine.ts, SUGGESTED (QA order).
    expect(WARM_QUESTIONS).toEqual([
      "Does he know Kubernetes?",
      "Has he shipped payments?",
      "What has he built with AI?",
      "Can he own deployments?",
      "Has he owned a product end to end?",
      "Does he write Rust?",
    ]);
  });
});

describe("warmOne", () => {
  it("answers only the first question that is not cached, and reads its answer to the end", async () => {
    const asked: string[] = [];
    const stream = streamed("event: result\ndata: {}\n\n");
    const warmed = await warmOne({
      questions: ["a", "b", "c"],
      cursor: cursorAt().cursor,
      isCached: async (q) => q === "a",
      ask: async (q) => {
        asked.push(q);
        return stream.response;
      },
    });
    expect(warmed).toEqual({ question: "b", status: 200 });
    expect(asked).toEqual(["b"]);
    expect(stream.drained()).toBe(true);
  });

  it("asks nothing when every question is cached", async () => {
    let asks = 0;
    const { cursor, writes } = cursorAt(1);
    const warmed = await warmOne({
      questions: ["a", "b"],
      cursor,
      isCached: async () => true,
      ask: async () => {
        asks += 1;
        return new Response("");
      },
    });
    expect(warmed).toBeNull();
    expect(asks).toBe(0);
    expect(writes).toEqual([]);
  });

  it("reports a refused answer without throwing", async () => {
    const warmed = await warmOne({
      questions: ["a"],
      cursor: cursorAt().cursor,
      isCached: async () => false,
      ask: async () => Response.json({ status: "failed" }, { status: 503 }),
    });
    expect(warmed).toEqual({ question: "a", status: 503 });
  });

  it("starts at the cursor, wraps around, and moves the cursor past the question it tried", async () => {
    const { cursor, writes } = cursorAt(2);
    const asked: string[] = [];
    const run = () =>
      warmOne({
        questions: ["a", "b", "c"],
        cursor,
        isCached: async () => false,
        ask: async (q) => {
          asked.push(q);
          return new Response("");
        },
      });
    await run();
    await run();
    expect(asked).toEqual(["c", "a"]);
    expect(writes).toEqual([0, 1]);
  });

  it("warms the other questions when the first one can never be cached", async () => {
    const { cursor } = cursorAt();
    const cached = new Set<string>();
    const asked: string[] = [];
    for (let hour = 0; hour < 4; hour++) {
      await warmOne({
        questions: ["a", "b", "c"],
        cursor,
        isCached: async (q) => cached.has(q),
        ask: async (q) => {
          asked.push(q);
          // "a" gets an answer that is never stored, such as a bad reply.
          if (q !== "a") cached.add(q);
          return new Response("");
        },
      });
    }
    expect(asked).toEqual(["a", "b", "c", "a"]);
    expect([...cached]).toEqual(["b", "c"]);
  });

  it("moves the cursor before it asks, so a run that dies does not repeat its question", async () => {
    const { cursor, writes } = cursorAt();
    const deps = {
      questions: ["a", "b"],
      cursor,
      isCached: async () => false,
      ask: async (): Promise<Response> => {
        throw new Error("the run was cut off");
      },
    };
    await expect(warmOne(deps)).rejects.toThrow("the run was cut off");
    expect(writes).toEqual([1]);
  });

  it.each([[99], [-1], [1.5], [Number.NaN]])(
    "starts at the first question when the cursor is %j",
    async (start) => {
      const warmed = await warmOne({
        questions: ["a", "b", "c"],
        cursor: cursorAt(start).cursor,
        isCached: async () => false,
        ask: async () => new Response(""),
      });
      expect(warmed).toEqual({ question: "a", status: 200 });
    },
  );
});

describe("kvCursor", () => {
  it("reads 0 when nothing is stored, and reads back what it wrote", async () => {
    await env.ANSWERS.delete(WARM_CURSOR_KEY);
    const cursor = kvCursor(env.ANSWERS);
    expect(await cursor.read()).toBe(0);
    await cursor.write(4);
    expect(await cursor.read()).toBe(4);
  });

  it("reads 0 and drops the write when KV fails", async () => {
    const broken = {
      get: async () => {
        throw new Error("KV is over its daily limit");
      },
      put: async () => {
        throw new Error("KV is over its daily limit");
      },
    } as unknown as KVNamespace;
    const cursor = kvCursor(broken);
    expect(await cursor.read()).toBe(0);
    await expect(cursor.write(1)).resolves.toBeUndefined();
  });
});
