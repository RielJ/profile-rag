/**
 * Send the model's server-sent events to the visitor untouched, then one
 * last event written by the Worker:
 *
 *     event: result
 *     data: {"status": "answered", ...}
 *
 * Any JavaScript that runs once per chunk is billed as CPU; the Free plan
 * allows 10 ms per request and a model stream has a few hundred chunks. So
 * the stream is teed and neither branch is read in JavaScript:
 *
 * - One branch is piped natively into the response.
 * - The other, the copy, is read natively with `new Response(copy).text()`,
 *   but only once the pipe has settled (or the deadline has passed). Read
 *   while the pipe runs, it held back the piped branch until the model's
 *   stream had ended, so the visitor got the whole answer at once.
 *
 * Measured on deployed Workers with a recorded 239-chunk answer (15 Dec):
 * reading the copy chunk by chunk in JavaScript cost 38 to 54 ms CPU; this
 * costs 1 to 2 ms, and the visitor still gets the chunks over 2.9 s.
 *
 * The copy decides the result, not the pipe. The pipe also depends on the
 * visitor, who can close the tab or read slowly after the model has answered;
 * the copy depends on the model alone. So an answer the model finished is
 * built (and cached by `finish`) even if no one is left to receive it.
 */

import type { AskResponse, FailedResponse } from "./contract";

export interface ForwardOptions {
  /** The model's server-sent events. */
  body: ReadableStream<Uint8Array>;
  /**
   * The answer's deadline. The model call gets the same signal and errors
   * `body` when it aborts, which ends the forward with `fail`'s result. If
   * `body` ignores it, the forward builds `fail`'s result `graceMs` later and
   * writes it once `body` ends (MAX_TOKENS ends a real model stream).
   */
  signal: AbortSignal;
  graceMs?: number;
  /**
   * How long to wait for the pipe once the result is built. The pipe holds
   * the visitor's stream, and nothing else can write to it, until `body` has
   * ended (it may have ignored the deadline) and the visitor has read it all.
   * Past this, the forward gives up and the stream stays open.
   */
  stuckMs?: number;
  /** The result for the whole event stream, once it has ended. */
  finish: (events: string) => AskResponse;
  /** The result when the model's stream fails or `signal` aborts it. */
  fail: (error: unknown) => FailedResponse;
  /** Called when the result could not be written because the visitor left. */
  gone?: () => void;
  /** Keeps the Worker alive until the result is written (ExecutionContext.waitUntil). */
  waitUntil: (promise: Promise<unknown>) => void;
}

/** The model's events, then the `result` event. */
export function forwardWithResult({
  body,
  signal,
  finish,
  fail,
  gone,
  waitUntil,
  graceMs = 5_000,
  stuckMs = 30_000,
}: ForwardOptions): ReadableStream<Uint8Array> {
  const [toVisitor, toRead] = body.tee();
  const out = new IdentityTransformStream();
  // preventAbort keeps `out` open after a failure, so the result can follow.
  // No `signal` here: in workerd an aborted pipe still waits for the model's
  // next read, so it releases `out` no sooner than waiting for the pipe does.
  const piped = toVisitor.pipeTo(out.writable, { preventClose: true, preventAbort: true });
  // The pipe rejects when the visitor leaves, and nothing waits for it until
  // the copy has ended.
  piped.catch(() => {});
  // The pipe settles when the model's stream has ended and the visitor has
  // read it, or when the visitor leaves. A visitor who reads too slowly
  // holds it open, so the deadline starts the read too; from then on the
  // rest of their stream may arrive at once.
  const read = Promise.race([piped.then(nothing, nothing), abortOf(signal)]).then(() =>
    new Response(toRead).text(),
  );
  // After an abort the copy may never finish; nothing waits for it then.
  read.catch(() => {});

  waitUntil(
    (async () => {
      let result: AskResponse;
      try {
        // Not `piped`: that rejects when the visitor leaves and waits when
        // the visitor reads slowly, and neither says the model failed.
        result = finish(await Promise.race([read, abortedAfter(signal, graceMs)]));
      } catch (error) {
        result = fail(error);
      }
      // The pipe holds `out` until the model's stream has ended or failed (it
      // may have ignored the abort) and the visitor has read it, or the
      // visitor has left. Wait for that, but not forever.
      if (!(await settlesWithin(piped, stuckMs))) return;
      try {
        const writer = out.writable.getWriter();
        await writer.write(new TextEncoder().encode(resultEvent(result)));
        await writer.close();
      } catch {
        // The visitor has gone; there is no one to tell.
        gone?.();
      }
    })(),
  );
  return out.readable;
}

const nothing = (): void => {};

/** Resolves when `signal` aborts; never settles otherwise. */
function abortOf(signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal.aborted) resolve();
    else signal.addEventListener("abort", () => resolve(), { once: true });
  });
}

/** True once `promise` settles either way, false if `ms` passes first. */
async function settlesWithin(promise: Promise<unknown>, ms: number): Promise<boolean> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const late = new Promise<false>((resolve) => {
    timer = setTimeout(() => resolve(false), ms);
  });
  try {
    return await Promise.race([
      promise.then(
        () => true,
        () => true,
      ),
      late,
    ]);
  } finally {
    clearTimeout(timer);
  }
}

/** Rejects `graceMs` after `signal` aborts; never settles otherwise. */
function abortedAfter(signal: AbortSignal, graceMs: number): Promise<never> {
  return new Promise((_, reject) => {
    const later = () => setTimeout(() => reject(signal.reason), graceMs);
    if (signal.aborted) later();
    else signal.addEventListener("abort", later, { once: true });
  });
}

/**
 * The `result` event. It starts with a blank line, so it stays a separate
 * event even after a stream that broke off in the middle of a line.
 * `cached` marks a response served from the answer cache (src/cache.ts).
 */
export function resultEvent(response: AskResponse & { cached?: boolean }): string {
  return `\n\nevent: result\ndata: ${JSON.stringify(response)}\n\n`;
}
