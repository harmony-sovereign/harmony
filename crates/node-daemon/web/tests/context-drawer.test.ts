import { beforeEach, describe, expect, it, vi } from "vitest";
import { ContextDrawerController } from "../src/chat/context-drawer.js";

function mountChatDom(): void {
  document.body.className = "chat-page chat-body";
  document.body.dataset.storageKey = "harmony.console.state.v2";
  document.body.dataset.emptyRagLabel = "0 matching knowledge chunks";
  document.body.innerHTML = `
    <section class="shell">
      <header>
        <div class="header-top"><h1>Harmony Sovereign Console</h1></div>
        <div class="meta">
          <span class="badge" id="model"></span>
          <span class="badge" id="peers"></span>
          <span class="badge" id="layers"></span>
          <span class="badge" id="kv-badge"></span>
        </div>
      </header>
      <main>
        <div class="toolbar">
          <div class="toolbar-left">
            <button type="button" class="mode-btn active" data-mode="chat">Chat</button>
            <button type="button" class="mode-btn" data-mode="rag">Federated RAG</button>
            <button type="button" class="mode-btn" data-mode="research">Deep Research</button>
            <button type="button" id="new-chat-btn">New Chat</button>
            <button type="button" id="attach-context-btn">Attach Context</button>
          </div>
          <div class="toolbar-right">
            <span id="compaction-pill" hidden></span>
            <span id="context-budget-pill"></span>
            <span id="mode-hint"></span>
          </div>
        </div>
        <section class="context-drawer" id="context-drawer" hidden>
          <div class="context-dropzone" id="context-dropzone">
            <button type="button" id="paste-snippet-btn">Paste Snippet</button>
            <input id="context-file-input" type="file" multiple hidden />
          </div>
          <div class="doc-pills" id="context-doc-pills"></div>
          <div id="context-upload-status"></div>
        </section>
        <div class="messages" id="messages"></div>
        <form id="chat-form">
          <textarea id="prompt"></textarea>
          <button id="stop-btn" type="button"></button>
          <button id="send" type="submit">Send</button>
        </form>
      </main>
    </section>
    <div class="modal-backdrop" id="snippet-modal" hidden>
      <input id="snippet-filename" type="text" />
      <textarea id="snippet-content"></textarea>
      <input id="snippet-tags" type="text" />
      <button type="button" id="snippet-cancel">Cancel</button>
      <button type="button" id="snippet-submit">Ingest</button>
    </div>
  `;
}

describe("ContextDrawerController (Phase 7 Red->Green)", () => {
  beforeEach(() => {
    mountChatDom();
    localStorage.clear();
    sessionStorage.clear();
    vi.restoreAllMocks();
  });

  it("instantiates synchronously before restoreState and binds upload, paste, snippet, and delete", async () => {
    const docs: Array<Record<string, unknown>> = [];
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? "GET").toUpperCase();
      if (url === "/v1/rag/documents" && method === "GET") {
        return new Response(JSON.stringify({ documents: docs, total_documents: docs.length }), { status: 200 });
      }
      if (url === "/v1/rag/documents" && method === "POST") {
        const isForm = init?.body instanceof FormData;
        const filename = isForm
          ? ((init.body as FormData).get("file") as File | null)?.name ?? "upload.png"
          : (JSON.parse(String(init?.body)) as { filename: string }).filename;
        const docId = `doc-${docs.length + 1}`;
        docs.push({
          document_id: docId,
          blake3: "a".repeat(64),
          filename,
          chunks: 3,
          compressed_bytes: 512,
          source_peer: "peer-1",
          timestamp: 1730000000000,
          tags: [],
          vectors_ready: true,
        });
        return new Response(
          JSON.stringify({
            document_id: docId,
            blake3: "a".repeat(64),
            deduplicated: false,
            filename,
            chunks_indexed: 3,
            total_documents: docs.length,
          }),
          { status: 200 },
        );
      }
      if (url.startsWith("/v1/rag/documents/") && method === "DELETE") {
        const id = decodeURIComponent(url.slice("/v1/rag/documents/".length));
        const idx = docs.findIndex((d) => d.document_id === id);
        if (idx >= 0) docs.splice(idx, 1);
        return new Response(
          JSON.stringify({
            document_id: id,
            deleted: idx >= 0,
            tag_detached_only: false,
            chunks_removed: 3,
            total_documents: docs.length,
          }),
          { status: 200 },
        );
      }
      return new Response("{}", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    const onDocumentsChanged = vi.fn();
    const onLayoutChange = vi.fn();
    const drawer = new ContextDrawerController({ onDocumentsChanged, onLayoutChange });
    expect(drawer).toBeDefined();
    expect(typeof drawer.syncVisibility).toBe("function");

    const drawerEl = document.getElementById("context-drawer") as HTMLElement;
    drawer.syncVisibility("chat");
    expect(drawerEl.hidden).toBe(true);
    drawer.togglePinned("chat");
    expect(drawerEl.hidden).toBe(false);
    expect(onLayoutChange).toHaveBeenCalled();

    (document.getElementById("paste-snippet-btn") as HTMLButtonElement).click();
    expect((document.getElementById("snippet-modal") as HTMLElement).hidden).toBe(false);
    (document.getElementById("snippet-filename") as HTMLInputElement).value = "notes.md";
    (document.getElementById("snippet-content") as HTMLTextAreaElement).value = "Swarm topology notes.";
    (document.getElementById("snippet-submit") as HTMLButtonElement).click();
    await vi.waitFor(() => expect(drawer.getDocuments()).toHaveLength(1));

    expect(drawer.getAttachedDocumentIds()).toEqual(["doc-1"]);
    expect(drawer.getTotalTokens()).toBeGreaterThan(0);

    const file = new File([new Uint8Array([137, 80, 78, 71])], "image.png", { type: "image/png" });
    const pasteEvent = new Event("paste", { bubbles: true, cancelable: true }) as Event & {
      clipboardData?: { files: File[] };
    };
    pasteEvent.clipboardData = { files: [file] };
    window.dispatchEvent(pasteEvent);
    await vi.waitFor(() => expect(drawer.getDocuments()).toHaveLength(2));
    expect(drawer.getAttachedDocumentIds()).toEqual(["doc-1", "doc-2"]);

    (document.querySelector('[data-delete-id="doc-1"]') as HTMLButtonElement).click();
    await vi.waitFor(() => expect(drawer.getDocuments()).toHaveLength(1));
    expect(drawer.getAttachedDocumentIds()).toEqual(["doc-2"]);
  });

  it("boots chat app without global race and routes attached document_ids to /v1/rag/query and /v1/research/deep", async () => {
    localStorage.setItem(
      "harmony.console.state.v2",
      JSON.stringify({ version: 2, mode: "chat", compactedSummary: "", history: [{ role: "user", content: "hi" }] }),
    );
    const postedBodies: Array<{ url: string; body: Record<string, unknown> }> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url === "/v1/models") {
          return new Response(JSON.stringify({ object: "list", data: [{ id: "swarm-auto" }] }), { status: 200 });
        }
        if (url.startsWith("/v1/swarm/status")) {
          return new Response(
            JSON.stringify({
              known_peers: 1,
              total_layers: 28,
              rag_max_context_tokens: 1500,
              kv_quant_mode: "turboquant",
              kv_compression_ratio: 4.5,
            }),
            { status: 200 },
          );
        }
        if (url === "/v1/rag/documents") {
          return new Response(
            JSON.stringify({
              documents: [
                {
                  document_id: "doc-abc",
                  blake3: "b".repeat(64),
                  filename: "spec.pdf",
                  chunks: 2,
                  compressed_bytes: 256,
                  source_peer: "peer-1",
                  timestamp: 1730000000000,
                  tags: [],
                  vectors_ready: true,
                },
              ],
              total_documents: 1,
            }),
            { status: 200 },
          );
        }
        if (url === "/v1/rag/query") {
          postedBodies.push({ url, body: JSON.parse(String(init?.body)) as Record<string, unknown> });
          return new Response(
            JSON.stringify({
              chunks: [{ peer_id: "peer-1", source_id: "spec.pdf#0", text: "Fact", score: 0.9, hamming_distance: 1 }],
              queried_peers: 1,
              latency_ms: 4.0,
              kv_quant_mode: "turboquant",
              rag_route_peers: ["peer-1"],
            }),
            { status: 200 },
          );
        }
        if (url === "/v1/chat/completions") {
          postedBodies.push({ url, body: JSON.parse(String(init?.body)) as Record<string, unknown> });
          const sse =
            'data: {"choices":[{"delta":{"content":"Answer"}}]}\n\n' +
            'data: {"swarm_telemetry":{"ttft_ms":5,"tokens_per_second":20,"kv_quant_mode":"turboquant"}}\n\n' +
            "data: [DONE]\n\n";
          return new Response(sse, { status: 200, headers: { "content-type": "text/event-stream" } });
        }
        if (url === "/v1/research/deep") {
          postedBodies.push({ url, body: JSON.parse(String(init?.body)) as Record<string, unknown> });
          const sse =
            'data: {"type":"progress","message":"synthesizing"}\n\n' +
            'data: {"type":"final_answer","answer":"Done","ttft_ms":3,"tokens_per_second":15,"stage_hops":1,"kv_quant_mode":"turboquant"}\n\n' +
            "data: [DONE]\n\n";
          return new Response(sse, { status: 200, headers: { "content-type": "text/event-stream" } });
        }
        return new Response("{}", { status: 404 });
      }),
    );

    vi.resetModules();
    await import("../src/chat/app.js");
    await vi.waitFor(() => expect(document.querySelectorAll("#context-doc-pills .doc-pill").length).toBe(1));

    const promptEl = document.getElementById("prompt") as HTMLTextAreaElement;
    const form = document.getElementById("chat-form") as HTMLFormElement;
    const sendBtn = document.getElementById("send") as HTMLButtonElement;

    // In Chat mode with no per-chat attachments, corpus docs are NOT auto-attached.
    promptEl.value = "General chat question";
    form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    await vi.waitFor(() => expect(postedBodies.some((p) => p.url === "/v1/chat/completions")).toBe(true));
    expect(postedBodies.some((p) => p.url === "/v1/rag/query")).toBe(false);
    expect(postedBodies.find((p) => p.url === "/v1/chat/completions")?.body.rag).toBe(false);

    await vi.waitFor(() => expect(sendBtn.disabled).toBe(false));

    // Explicitly attach the document pill in Chat mode -> routes document_ids to /v1/rag/query.
    (document.querySelector('#context-doc-pills .doc-pill[data-doc-id="doc-abc"]') as HTMLElement).click();
    promptEl.value = "Summarize attached spec";
    form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));

    await vi.waitFor(() => expect(postedBodies.some((p) => p.url === "/v1/rag/query")).toBe(true));
    expect(postedBodies.find((p) => p.url === "/v1/rag/query")?.body.document_ids).toEqual(["doc-abc"]);

    await vi.waitFor(() => expect(sendBtn.disabled).toBe(false));
    (document.querySelector('.mode-btn[data-mode="research"]') as HTMLButtonElement).click();
    (document.querySelector('#context-doc-pills .doc-pill[data-doc-id="doc-abc"]') as HTMLElement).click();
    promptEl.value = "Deep dive spec";
    form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));

    await vi.waitFor(() => expect(postedBodies.some((p) => p.url === "/v1/research/deep")).toBe(true));
    expect(postedBodies.find((p) => p.url === "/v1/research/deep")?.body.document_ids).toEqual(["doc-abc"]);
  });
});
