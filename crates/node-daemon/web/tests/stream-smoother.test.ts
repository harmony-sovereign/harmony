import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { StreamTextSmoother } from "../src/chat/stream-smoother.js";

function installFakeRaf() {
  let nextId = 1;
  const callbacks = new Map<number, FrameRequestCallback>();
  const raf = vi.fn((cb: FrameRequestCallback) => {
    const id = nextId++;
    callbacks.set(id, cb);
    return id;
  });
  const caf = vi.fn((id: number) => {
    callbacks.delete(id);
  });
  vi.stubGlobal("requestAnimationFrame", raf);
  vi.stubGlobal("cancelAnimationFrame", caf);

  return {
    raf,
    caf,
    activeCount: () => callbacks.size,
    stepFrame: (nowMs: number) => {
      const pending = Array.from(callbacks.entries());
      callbacks.clear();
      for (const [, cb] of pending) {
        cb(nowMs);
      }
    },
  };
}

describe("StreamTextSmoother (Red -> Green)", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(1000);
    vi.stubGlobal("matchMedia", vi.fn(() => ({ matches: false })));
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("holds loader until both 1200ms lead-in and 75-char buffer threshold are met, then paces via rAF", () => {
    const fakeRaf = installFakeRaf();
    const renders: Array<{ text: string; streaming: boolean }> = [];
    const onRelease = vi.fn();

    const smoother = new StreamTextSmoother({
      leadInMs: 1200,
      minInitialChars: 75,
      onRelease,
      onRender: (text, streaming) => renders.push({ text, streaming }),
    });

    // Push 40 chars (< 75) at t=0: must remain behind loader.
    smoother.pushDelta("First forty characters of buffered text.");
    expect(onRelease).not.toHaveBeenCalled();
    expect(renders).toHaveLength(0);

    // Advance past 1200ms with still < 75 chars: must still hold loader!
    vi.advanceTimersByTime(1250);
    expect(onRelease).not.toHaveBeenCalled();
    expect(renders).toHaveLength(0);

    // Push another 45 chars (total 85 >= 75) after 1200ms elapsed: releases immediately!
    smoother.pushDelta(" And forty-five more characters to cross 75.");
    expect(onRelease).toHaveBeenCalledTimes(1);
    expect(fakeRaf.activeCount()).toBe(1);

    // Step two rAF ticks (~32ms each) -> drains smoothly without dumping all 85 chars at once.
    fakeRaf.stepFrame(2282);
    fakeRaf.stepFrame(2314);
    expect(renders.length).toBeGreaterThanOrEqual(1);
    const lastRender = renders[renders.length - 1]!;
    expect(lastRender.streaming).toBe(true);
    expect(lastRender.text.length).toBeGreaterThan(0);
    expect(lastRender.text.length).toBeLessThan(85);

    smoother.finish();
    const finalRender = renders[renders.length - 1]!;
    expect(finalRender.streaming).toBe(false);
    expect(finalRender.text).toBe(
      "First forty characters of buffered text. And forty-five more characters to cross 75.",
    );
    expect(fakeRaf.activeCount()).toBe(0);
  });

  it("flushes short streams immediately on finish before lead-in or char threshold", () => {
    const fakeRaf = installFakeRaf();
    const renders: Array<{ text: string; streaming: boolean }> = [];
    const onRelease = vi.fn();
    const onComplete = vi.fn();

    const smoother = new StreamTextSmoother({
      leadInMs: 1200,
      minInitialChars: 75,
      onRelease,
      onRender: (text, streaming) => renders.push({ text, streaming }),
      onComplete,
    });

    smoother.pushDelta("Yes.");
    vi.advanceTimersByTime(150);
    expect(onRelease).not.toHaveBeenCalled();

    smoother.finish();
    expect(onRelease).toHaveBeenCalledTimes(1);
    expect(onComplete).toHaveBeenCalledWith("Yes.");
    expect(renders[renders.length - 1]).toEqual({ text: "Yes.", streaming: false });
    expect(fakeRaf.activeCount()).toBe(0);
  });

  it("drains partial buffered text on flushAndStop without leaking rAF or timer handles", () => {
    const fakeRaf = installFakeRaf();
    const renders: Array<{ text: string; streaming: boolean }> = [];

    const smoother = new StreamTextSmoother({
      leadInMs: 1200,
      minInitialChars: 75,
      onRender: (text, streaming) => renders.push({ text, streaming }),
    });

    smoother.pushDelta("Partial response buffered while thinking");
    vi.advanceTimersByTime(400);
    const flushed = smoother.flushAndStop();

    expect(flushed).toBe("Partial response buffered while thinking");
    expect(renders[renders.length - 1]).toEqual({
      text: "Partial response buffered while thinking",
      streaming: false,
    });
    expect(fakeRaf.activeCount()).toBe(0);

    // Further timer/rAF ticks must not trigger extra renders after stop.
    const renderCountAtStop = renders.length;
    vi.advanceTimersByTime(2000);
    fakeRaf.stepFrame(5000);
    expect(renders.length).toBe(renderCountAtStop);
  });

  it("respects prefers-reduced-motion by flushing buffered text per frame without char pacing", () => {
    vi.stubGlobal("matchMedia", vi.fn(() => ({ matches: true })));
    const fakeRaf = installFakeRaf();
    const renders: Array<{ text: string; streaming: boolean }> = [];

    const smoother = new StreamTextSmoother({
      leadInMs: 1200,
      minInitialChars: 75,
      onRender: (text, streaming) => renders.push({ text, streaming }),
    });

    const msg = "A".repeat(80);
    smoother.pushDelta(msg);
    vi.advanceTimersByTime(1200);
    fakeRaf.stepFrame(2250);

    expect(renders[renders.length - 1]).toEqual({ text: msg, streaming: true });
    smoother.finish();
    expect(renders[renders.length - 1]).toEqual({ text: msg, streaming: false });
    expect(fakeRaf.activeCount()).toBe(0);
  });

  it("renders thinking loader immediately on submit and finalizes partial stream on Stop click", async () => {
    vi.useRealTimers();
    localStorage.clear();
    sessionStorage.clear();
    document.body.className = "chat-page chat-body";
    document.body.innerHTML = `
      <section class="shell">
        <span id="model"></span><span id="peers"></span><span id="layers"></span><span id="kv-badge"></span>
        <button class="mode-btn active" data-mode="chat"></button>
        <span id="compaction-pill" hidden></span><span id="context-budget-pill"></span><span id="mode-hint"></span>
        <button id="new-chat-btn"></button><button id="attach-context-btn"></button>
        <section id="context-drawer" hidden><div id="context-dropzone"><button id="paste-snippet-btn"></button><input id="context-file-input" type="file" hidden /></div><div id="context-doc-pills"></div><div id="context-upload-status"></div></section>
        <div id="messages"></div>
        <form id="chat-form"><textarea id="prompt"></textarea><button id="stop-btn" type="button"></button><button id="send" type="submit"></button></form>
      </section>
      <div id="snippet-modal" hidden><input id="snippet-filename" /><textarea id="snippet-content"></textarea><input id="snippet-tags" /><button id="snippet-cancel"></button><button id="snippet-submit"></button></div>
    `;

    let controllerAborted = false;
    let chunkEnqueued = false;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url === "/v1/models") return new Response(JSON.stringify({ data: [{ id: "m" }] }), { status: 200 });
        if (url.startsWith("/v1/swarm/status")) return new Response(JSON.stringify({ known_peers: 1, total_layers: 8 }), { status: 200 });
        if (url === "/v1/rag/documents") return new Response(JSON.stringify({ documents: [], total_documents: 0 }), { status: 200 });
        if (url === "/v1/chat/completions") {
          const encoder = new TextEncoder();
          const stream = new ReadableStream<Uint8Array>({
            start(controller) {
              controller.enqueue(encoder.encode('data: {"choices":[{"delta":{"content":"Partial token"}}]}\n\n'));
              chunkEnqueued = true;
              init?.signal?.addEventListener("abort", () => {
                controllerAborted = true;
                controller.error(new DOMException("Aborted", "AbortError"));
              });
            },
          });
          return new Response(stream, { status: 200, headers: { "content-type": "text/event-stream" } });
        }
        return new Response("{}", { status: 404 });
      }),
    );

    vi.resetModules();
    await import("../src/chat/app.js");

    const promptEl = document.getElementById("prompt") as HTMLTextAreaElement;
    const form = document.getElementById("chat-form") as HTMLFormElement;
    const stopBtn = document.getElementById("stop-btn") as HTMLButtonElement;
    promptEl.value = "Hello swarm";
    form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));

    // Immediately after submit: loader is visible and Stop button is active.
    expect(document.querySelector(".thinking-loader")).not.toBeNull();
    expect(document.querySelector(".thinking-dots")).not.toBeNull();
    expect(document.querySelector(".thinking-status")?.textContent).toBeTruthy();
    expect(stopBtn.style.display).toBe("inline-block");

    await vi.waitFor(() => expect(chunkEnqueued).toBe(true));
    await new Promise((r) => setTimeout(r, 40));
    stopBtn.click();

    await vi.waitFor(() => expect(controllerAborted).toBe(true));
    await vi.waitFor(() => expect(stopBtn.style.display).toBe("none"));
    expect(document.getElementById("messages")?.textContent).toContain("Partial token");
    expect(document.getElementById("messages")?.textContent).not.toContain("Network error");
    expect(document.querySelector(".stream-caret")).toBeNull();
  });
});
