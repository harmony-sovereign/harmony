import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { SESSIONS_STORAGE_KEY } from "../src/chat/sessions.js";
import {
  decodeSessionPayload,
  getOriginScopedSessionKey,
} from "../src/console/sessionStorage.js";

function mountRealChatHtml(): void {
  const html = readFileSync(resolve(process.cwd(), "chat/index.html"), "utf8");
  const parsed = new DOMParser().parseFromString(html, "text/html");
  document.body.className = parsed.body.className;
  document.body.dataset.storageKey = parsed.body.dataset.storageKey ?? SESSIONS_STORAGE_KEY;
  document.body.dataset.emptyRagLabel = parsed.body.dataset.emptyRagLabel ?? "0 matching knowledge chunks";
  document.body.innerHTML = parsed.body.innerHTML;
}

interface RecordedCall {
  url: string;
  method: string;
  body: Record<string, unknown> | null;
}

function createSwarmMockFetch(initialDocs: Array<Record<string, unknown>> = []) {
  const docs = [...initialDocs];
  const calls: RecordedCall[] = [];

  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = (init?.method ?? "GET").toUpperCase();
    let parsedBody: Record<string, unknown> | null = null;
    if (typeof init?.body === "string") {
      try {
        parsedBody = JSON.parse(init.body) as Record<string, unknown>;
      } catch {
        parsedBody = null;
      }
    }
    calls.push({ url, method, body: parsedBody });

    if (url === "/v1/models") {
      return new Response(JSON.stringify({ object: "list", data: [{ id: "qwen2.5-7b" }] }), { status: 200 });
    }
    if (url.startsWith("/v1/swarm/status")) {
      return new Response(
        JSON.stringify({
          known_peers: 1,
          total_layers: 28,
          rag_max_context_tokens: 1500,
          kv_quant_mode: "turboquant",
          kv_compression_ratio: 4.0,
          api_auth_enabled: false,
        }),
        { status: 200 },
      );
    }
    if (url === "/v1/rag/documents" && method === "GET") {
      return new Response(JSON.stringify({ documents: docs, total_documents: docs.length }), { status: 200 });
    }
    if (url === "/v1/rag/documents" && method === "POST") {
      const isForm = init?.body instanceof FormData;
      const filename = isForm
        ? ((init.body as FormData).get("file") as File | null)?.name ?? "upload.pdf"
        : String(parsedBody?.filename ?? "snippet.md");
      const docId = `doc-${docs.length + 1}`;
      docs.push({
        document_id: docId,
        blake3: "c".repeat(64),
        filename,
        chunks: 3,
        compressed_bytes: 512,
        source_peer: "peer-1",
        timestamp: Date.now(),
        tags: [],
        vectors_ready: true,
      });
      return new Response(
        JSON.stringify({
          document_id: docId,
          blake3: "c".repeat(64),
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
    if (url === "/v1/rag/query") {
      return new Response(
        JSON.stringify({
          chunks: [{ peer_id: "peer-1", source_id: "doc.pdf#0", text: "Retrieved fact", score: 0.9, hamming_distance: 1 }],
          queried_peers: 1,
          latency_ms: 4.5,
          kv_quant_mode: "turboquant",
          rag_route_peers: ["peer-1"],
        }),
        { status: 200 },
      );
    }
    if (url === "/v1/chat/completions") {
      const lastUser = Array.isArray(parsedBody?.messages)
        ? [...(parsedBody.messages as Array<{ role?: string; content?: string }>)].reverse().find((m) => m.role === "user")?.content ?? "ok"
        : "ok";
      const sse =
        `data: ${JSON.stringify({ choices: [{ delta: { content: `Reply to: ${lastUser}` } }] })}\n\n` +
        'data: {"swarm_telemetry":{"ttft_ms":5,"tokens_per_second":22,"kv_quant_mode":"turboquant"}}\n\n' +
        "data: [DONE]\n\n";
      return new Response(sse, { status: 200, headers: { "content-type": "text/event-stream" } });
    }
    if (url === "/v1/research/deep") {
      const query = String(parsedBody?.query ?? "");
      const sse =
        'data: {"type":"progress","message":"planning"}\n\n' +
        `data: ${JSON.stringify({ type: "final_answer", answer: `Research result: ${query}`, ttft_ms: 4, tokens_per_second: 18, stage_hops: 1, kv_quant_mode: "turboquant" })}\n\n` +
        "data: [DONE]\n\n";
      return new Response(sse, { status: 200, headers: { "content-type": "text/event-stream" } });
    }
    return new Response("{}", { status: 404 });
  });

  return { fetchMock, calls, docs };
}

async function submitPrompt(text: string): Promise<void> {
  const promptEl = document.getElementById("prompt") as HTMLTextAreaElement;
  const form = document.getElementById("chat-form") as HTMLFormElement;
  const sendBtn = document.getElementById("send") as HTMLButtonElement;
  promptEl.value = text;
  form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
  await vi.waitFor(() => expect(sendBtn.disabled).toBe(false));
}

describe("Mode Isolation, Per-Chat Attachment Chips & Multi-Chat History Sidebar", () => {
  beforeEach(() => {
    localStorage.clear();
    sessionStorage.clear();
    document.body.innerHTML = "";
    vi.restoreAllMocks();
  });

  it("isolates Chat from documents uploaded in Deep Research or Federated RAG and routes each mode cleanly", async () => {
    const mock = createSwarmMockFetch();
    vi.stubGlobal("fetch", mock.fetchMock);
    mountRealChatHtml();
    vi.resetModules();
    await import("../src/chat/app.js");

    // 1. Switch to Deep Research and upload a document.
    (document.querySelector('.mode-btn[data-mode="research"]') as HTMLButtonElement).click();
    (document.getElementById("paste-snippet-btn") as HTMLButtonElement).click();
    (document.getElementById("snippet-filename") as HTMLInputElement).value = "research-brief.md";
    (document.getElementById("snippet-content") as HTMLTextAreaElement).value = "Deep research facts.";
    (document.getElementById("snippet-submit") as HTMLButtonElement).click();
    await vi.waitFor(() => expect(mock.docs).toHaveLength(1));

    await submitPrompt("Analyze research brief");
    expect(mock.calls.filter((c) => c.url === "/v1/research/deep")).toHaveLength(1);
    expect(mock.calls.filter((c) => c.url === "/v1/rag/query")).toHaveLength(0);
    expect(mock.calls.filter((c) => c.url === "/v1/chat/completions")).toHaveLength(0);

    // 2. Switch to Chat mode -> must NOT show chips, must NOT call /v1/rag/query or /v1/research/deep, sends rag: false.
    (document.querySelector('.mode-btn[data-mode="chat"]') as HTMLButtonElement).click();
    expect((document.getElementById("chat-attachment-chips") as HTMLElement).hidden).toBe(true);
    await submitPrompt("What is 2 + 2?");
    expect(mock.calls.filter((c) => c.url === "/v1/research/deep")).toHaveLength(1);
    expect(mock.calls.filter((c) => c.url === "/v1/rag/query")).toHaveLength(0);
    const chatCall = mock.calls.find((c) => c.url === "/v1/chat/completions");
    expect(chatCall?.body?.rag).toBe(false);

    // 3. Switch to Federated RAG, upload another doc, query RAG, then switch back to Chat -> still zero RAG leakage.
    (document.querySelector('.mode-btn[data-mode="rag"]') as HTMLButtonElement).click();
    (document.getElementById("paste-snippet-btn") as HTMLButtonElement).click();
    (document.getElementById("snippet-filename") as HTMLInputElement).value = "rag-doc.md";
    (document.getElementById("snippet-content") as HTMLTextAreaElement).value = "Federated RAG content.";
    (document.getElementById("snippet-submit") as HTMLButtonElement).click();
    await vi.waitFor(() => expect(mock.docs).toHaveLength(2));

    await submitPrompt("Search federated store");
    expect(mock.calls.filter((c) => c.url === "/v1/rag/query")).toHaveLength(1);
    expect(mock.calls.filter((c) => c.url === "/v1/research/deep")).toHaveLength(1);
    const ragChatCall = mock.calls.filter((c) => c.url === "/v1/chat/completions")[1];
    expect(ragChatCall?.body?.rag).toBe(true);

    (document.querySelector('.mode-btn[data-mode="chat"]') as HTMLButtonElement).click();
    await submitPrompt("Follow-up general chat");
    expect(mock.calls.filter((c) => c.url === "/v1/rag/query")).toHaveLength(1);
    expect(mock.calls.filter((c) => c.url === "/v1/research/deep")).toHaveLength(1);
    const followUpCall = mock.calls.filter((c) => c.url === "/v1/chat/completions")[2];
    expect(followUpCall?.body?.rag).toBe(false);
  });

  it("renders removable per-chat attachment chips that detach without deleting from node, and + New Chat starts clean", async () => {
    const mock = createSwarmMockFetch();
    vi.stubGlobal("fetch", mock.fetchMock);
    mountRealChatHtml();
    vi.resetModules();
    await import("../src/chat/app.js");

    // Attach a document while in Chat mode via Attach Context snippet modal.
    (document.getElementById("attach-context-btn") as HTMLButtonElement).click();
    (document.getElementById("paste-snippet-btn") as HTMLButtonElement).click();
    (document.getElementById("snippet-filename") as HTMLInputElement).value = "contract.pdf";
    (document.getElementById("snippet-content") as HTMLTextAreaElement).value = "Contract clause 42.";
    (document.getElementById("snippet-submit") as HTMLButtonElement).click();
    await vi.waitFor(() => expect(mock.docs).toHaveLength(1));

    const chipsHost = document.getElementById("chat-attachment-chips") as HTMLElement;
    await vi.waitFor(() => expect(chipsHost.hidden).toBe(false));
    expect(chipsHost.textContent).toContain("contract.pdf");

    await submitPrompt("Summarize contract");
    expect(mock.calls.filter((c) => c.url === "/v1/rag/query")).toHaveLength(1);
    expect(mock.calls.find((c) => c.url === "/v1/rag/query")?.body?.document_ids).toEqual(["doc-1"]);
    expect(mock.calls.find((c) => c.url === "/v1/chat/completions")?.body?.rag).toBe(true);

    // Click × on the per-chat chip -> detaches without calling DELETE /v1/rag/documents/doc-1.
    const detachBtn = document.querySelector('[data-detach-id="doc-1"]') as HTMLButtonElement;
    detachBtn.click();
    expect(chipsHost.hidden).toBe(true);
    expect(mock.calls.some((c) => c.method === "DELETE")).toBe(false);
    expect(mock.docs).toHaveLength(1);

    await submitPrompt("General question after detach");
    expect(mock.calls.filter((c) => c.url === "/v1/rag/query")).toHaveLength(1);
    expect(mock.calls.filter((c) => c.url === "/v1/chat/completions")[1]?.body?.rag).toBe(false);

    // Re-attach, then click + New Chat -> starts clean session with mode=chat, 0 messages, 0 attachments.
    (document.querySelector('#context-doc-pills .doc-pill[data-doc-id="doc-1"]') as HTMLElement).click();
    expect(chipsHost.hidden).toBe(false);

    (document.getElementById("new-chat-btn") as HTMLButtonElement).click();
    expect(chipsHost.hidden).toBe(true);
    expect(document.querySelectorAll("#messages .user-wrap")).toHaveLength(0);
    expect(document.querySelector('.mode-btn[data-mode="chat"]')?.classList.contains("active")).toBe(true);

    await submitPrompt("Brand new chat");
    expect(mock.calls.filter((c) => c.url === "/v1/rag/query")).toHaveLength(1);
    expect(mock.calls.filter((c) => c.url === "/v1/chat/completions")[2]?.body?.rag).toBe(false);
  });

  it("persists multiple sessions in localStorage, restores messages/mode/attachments on switch & reload, and supports delete & collapse", async () => {
    const mock = createSwarmMockFetch();
    vi.stubGlobal("fetch", mock.fetchMock);
    mountRealChatHtml();
    vi.resetModules();
    await import("../src/chat/app.js");

    // Thread 1: Chat with attached alpha.md and long prompt (>40 chars title truncation)
    (document.getElementById("attach-context-btn") as HTMLButtonElement).click();
    (document.getElementById("paste-snippet-btn") as HTMLButtonElement).click();
    (document.getElementById("snippet-filename") as HTMLInputElement).value = "alpha.md";
    (document.getElementById("snippet-content") as HTMLTextAreaElement).value = "Alpha specification.";
    (document.getElementById("snippet-submit") as HTMLButtonElement).click();
    await vi.waitFor(() => expect(mock.docs).toHaveLength(1));

    await submitPrompt("Alpha thread about distributed pipeline scheduling across nodes");

    // Thread 2: + New Chat -> Federated RAG
    (document.getElementById("new-chat-btn") as HTMLButtonElement).click();
    (document.querySelector('.mode-btn[data-mode="rag"]') as HTMLButtonElement).click();
    await submitPrompt("Beta RAG query");

    // Thread 3: + New Chat -> Deep Research
    (document.getElementById("new-chat-btn") as HTMLButtonElement).click();
    (document.querySelector('.mode-btn[data-mode="research"]') as HTMLButtonElement).click();
    await submitPrompt("Gamma research topic");

    const sessionItems = Array.from(document.querySelectorAll<HTMLElement>("#session-list .session-item"));
    expect(sessionItems).toHaveLength(3);
    // Most recently updated (Gamma) is first
    expect(sessionItems[0]?.textContent).toContain("Gamma research topic");
    expect(sessionItems[0]?.querySelector(".session-mode-badge")?.textContent).toBe("Research");
    expect(sessionItems[1]?.textContent).toContain("Beta RAG query");
    expect(sessionItems[1]?.querySelector(".session-mode-badge")?.textContent).toBe("RAG");
    const alphaTitle = sessionItems[2]?.querySelector(".session-title")?.textContent ?? "";
    expect(alphaTitle.length).toBeLessThanOrEqual(40);
    expect(alphaTitle).toContain("Alpha thread");
    expect(sessionItems[2]?.querySelector(".session-mode-badge")?.textContent).toBe("Chat");

    // Switch back to Thread 1 (Alpha) -> restores its messages, Chat mode, and alpha.md chip!
    const alphaId = sessionItems[2]?.dataset.sessionId ?? "";
    sessionItems[2]?.click();
    expect(document.getElementById("messages")?.textContent).toContain("Alpha thread about distributed pipeline scheduling");
    expect(document.querySelector('.mode-btn[data-mode="chat"]')?.classList.contains("active")).toBe(true);
    const chipsHost = document.getElementById("chat-attachment-chips") as HTMLElement;
    expect(chipsHost.hidden).toBe(false);
    expect(chipsHost.textContent).toContain("alpha.md");

    // Toggle sidebar collapse & simulate full page reload
    (document.getElementById("sidebar-toggle-btn") as HTMLButtonElement).click();
    expect((document.getElementById("chat-sidebar") as HTMLElement).classList.contains("collapsed")).toBe(true);

    const scopedKey = getOriginScopedSessionKey(SESSIONS_STORAGE_KEY);
    await vi.waitFor(async () => {
      const raw = localStorage.getItem(scopedKey);
      expect(raw).toBeTruthy();
      expect(raw?.startsWith("gz:v1:")).toBe(true);
      const decoded = raw ? await decodeSessionPayload(raw) : null;
      expect(decoded?.sidebarCollapsed).toBe(true);
      expect(decoded?.sessions).toHaveLength(3);
    });

    mountRealChatHtml();
    vi.resetModules();
    await import("../src/chat/app.js");

    await vi.waitFor(() => expect(document.querySelectorAll("#session-list .session-item")).toHaveLength(3));
    expect((document.getElementById("chat-sidebar") as HTMLElement).classList.contains("collapsed")).toBe(true);
    expect(document.getElementById("messages")?.textContent).toContain("Alpha thread about distributed pipeline scheduling");
    expect((document.getElementById("chat-attachment-chips") as HTMLElement).textContent).toContain("alpha.md");

    // Delete Alpha thread -> switches to most recent remaining (Gamma)
    (document.querySelector(`[data-delete-session="${alphaId}"]`) as HTMLButtonElement).click();
    expect(document.querySelectorAll("#session-list .session-item")).toHaveLength(2);
    expect(document.getElementById("messages")?.textContent).toContain("Gamma research topic");
    expect(document.querySelector('.mode-btn[data-mode="research"]')?.classList.contains("active")).toBe(true);

    // Clear All History confirmation purges storage immediately
    (document.getElementById("clear-history-btn") as HTMLButtonElement).click();
    expect((document.getElementById("clear-history-confirm") as HTMLElement).hidden).toBe(false);
    (document.getElementById("clear-history-confirm-btn") as HTMLButtonElement).click();
    expect(localStorage.getItem(scopedKey)).toBeNull();
    expect(document.querySelectorAll("#session-list .session-item")).toHaveLength(1);

    // Ephemeral Mode writes zero bytes to localStorage
    const ephemeralToggle = document.getElementById("ephemeral-mode-toggle") as HTMLInputElement;
    ephemeralToggle.checked = true;
    ephemeralToggle.dispatchEvent(new Event("change", { bubbles: true }));
    await submitPrompt("Sensitive air-gapped prompt");
    expect(localStorage.getItem(scopedKey)).toBeNull();
  });
});
