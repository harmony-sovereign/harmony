import { HarmonySovereignError } from "./errors.js";

/**
 * Parse an SSE `ReadableStream<Uint8Array>` into raw `data:` payload strings,
 * stopping cleanly at `[DONE]` and honoring `AbortSignal` cancellation.
 */
export async function* parseSseDataStream(
  body: ReadableStream<Uint8Array>,
  signal?: AbortSignal,
): AsyncGenerator<string> {
  const reader = body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const onAbort = () => {
    void reader.cancel(signal?.reason);
  };
  signal?.addEventListener("abort", onAbort, { once: true });

  try {
    while (true) {
      if (signal?.aborted) {
        throw signal.reason ?? new DOMException("The operation was aborted.", "AbortError");
      }
      const { value, done } = await reader.read();
      if (signal?.aborted) {
        throw signal.reason ?? new DOMException("The operation was aborted.", "AbortError");
      }
      if (done) {
        break;
      }
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");

      let boundary = buffer.indexOf("\n\n");
      while (boundary !== -1) {
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        const dataLines: string[] = [];
        for (const rawLine of frame.split("\n")) {
          if (rawLine.startsWith("data:")) {
            dataLines.push(rawLine.slice(5).trimStart());
          }
        }
        if (dataLines.length > 0) {
          const payload = dataLines.join("\n");
          if (payload === "[DONE]") {
            return;
          }
          yield payload;
        }
        boundary = buffer.indexOf("\n\n");
      }
    }

    const tail = (buffer + decoder.decode()).trim();
    if (tail.length > 0) {
      const dataLines: string[] = [];
      for (const rawLine of tail.split("\n")) {
        if (rawLine.startsWith("data:")) {
          dataLines.push(rawLine.slice(5).trimStart());
        }
      }
      const payload = dataLines.join("\n");
      if (payload.length > 0 && payload !== "[DONE]") {
        yield payload;
      }
    }
  } catch (err) {
    if (signal?.aborted) {
      throw signal.reason ?? new HarmonySovereignError("SSE stream aborted", { cause: err });
    }
    throw err;
  } finally {
    signal?.removeEventListener("abort", onAbort);
    try {
      reader.releaseLock();
    } catch {
      // Ignore lock release errors
    }
  }
}
