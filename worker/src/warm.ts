/**
 * Keeps the portfolio's suggested questions in the answer cache.
 *
 * Most visitors tap a suggested question instead of typing one, and a cached
 * answer skips the question limits, Workers AI and the database. An entry
 * goes away when it expires (CACHE_TTL_SECONDS) or when a deploy changes
 * CORPUS_VERSION or CACHE_VERSION, which changes every key.
 *
 * The cron trigger in wrangler.jsonc runs `warmOne` every hour. It answers at
 * most one question per run: one answer is what a request's CPU limit on the
 * Free plan is sized for, and it spreads the Workers AI neurons over the
 * day.
 *
 * Each run starts at a cursor stored in KV and moves it past the question it
 * tries, so the runs take the uncached questions in turn. Some answers are
 * never cached: a failure, a reply that is not the JSON answer, or an answer
 * found by keyword search alone. Such a question does not hold up the others;
 * it is tried again when its turn comes round. After a deploy, every question
 * whose answer can be cached is cached within six hours.
 */

/**
 * The suggested questions, exactly as the portfolio's chips send them
 * (web-portfollio app/routes/home/lib/ask-engine.ts, SUGGESTED). The cache
 * key ignores case, spacing and trailing ?!. but not other wording.
 */
export const WARM_QUESTIONS: readonly string[] = [
  "Does he know Kubernetes?",
  "Has he shipped payments?",
  "What has he built with AI?",
  "Can he own deployments?",
  "Has he owned a product end to end?",
  "Does he write Rust?",
];

/** Where the next run starts in the list of questions. */
export interface WarmCursor {
  /** The index to start this run at. Never throws. */
  read: () => Promise<number>;
  /** Stores the index for the next run. Never throws. */
  write: (next: number) => Promise<void>;
}

/** The KV key of the cursor, next to the `answer:` entries. */
export const WARM_CURSOR_KEY = "warm:next";

/**
 * The cursor in Workers KV. Like the answer cache, it never breaks a run: a
 * KV error on read starts at the first question, and a KV error on write is
 * logged and dropped. One write per run is 24 a day, of the 1,000 KV Free allows.
 */
export function kvCursor(kv: KVNamespace): WarmCursor {
  return {
    read: async () => {
      try {
        return Number(await kv.get(WARM_CURSOR_KEY));
      } catch (error) {
        console.warn("warm cursor read failed", { error: String(error) });
        return 0;
      }
    },
    write: async (next) => {
      try {
        await kv.put(WARM_CURSOR_KEY, String(next));
      } catch (error) {
        console.warn("warm cursor write failed", { error: String(error) });
      }
    },
  };
}

export interface WarmDeps {
  questions: readonly string[];
  cursor: WarmCursor;
  isCached: (question: string) => Promise<boolean>;
  /** Asks the question the way a visitor would, without the question limits. */
  ask: (question: string) => Promise<Response>;
}

/**
 * The question this run answered and the answer's HTTP status, or null if all
 * were cached. It asks the first uncached question at or after the cursor,
 * wrapping round, and moves the cursor past it before asking, so a run that
 * is cut off does not repeat its question next hour.
 */
export async function warmOne(
  deps: WarmDeps,
): Promise<{ question: string; status: number } | null> {
  const { questions } = deps;
  const stored = await deps.cursor.read();
  // A cursor from a longer list, or one that is not an index, starts at the first question.
  const start = Number.isInteger(stored) && stored >= 0 && stored < questions.length ? stored : 0;
  for (let step = 0; step < questions.length; step++) {
    const index = (start + step) % questions.length;
    const question = questions[index];
    if (question === undefined || (await deps.isCached(question))) continue;
    await deps.cursor.write((index + 1) % questions.length);
    const response = await deps.ask(question);
    // Read the stream to the end: the answer is checked and cached as it finishes.
    await response.body?.pipeTo(new WritableStream());
    return { question, status: response.status };
  }
  return null;
}
