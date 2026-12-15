/**
 * Send the model's server-sent events to the visitor untouched, then one
 * last event written by the Worker:
 *
 *     event: result
 *     data: {"status": "answered", ...}
 *
 * Reading the events in JavaScript one by one costs over 100 ms CPU per
 * answer (the plan's spike); the Free plan allows 10 ms. So the stream is
 * teed. One branch is piped natively into the response, the other is read
 * with one native `Response.text()`, and the reply is parsed once at the end.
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
  const read = new Response(toRead).text();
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
