import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { CHAT_INVALID_TOKEN_MESSAGE, ChatAuthBannerController } from "../src/chat/auth-banner.js";
import { AuthModalController } from "../src/dashboard/auth-modal.js";
import {
  apiChatCompletion,
  apiChatStream,
  apiCreateA2aTask,
  apiDeepResearchStream,
  apiGetAgentCard,
  apiGetA2aTask,
  apiGetModels,
  apiRagQuery,
  apiUploadDocumentFile,
  getAuthToken,
  getAuthTokenStorageKey,
  setAuthToken,
} from "../src/shared/api-client.js";

function mountChatHtmlDom(): void {
  const html = readFileSync(resolve(process.cwd(), "chat/index.html"), "utf8");
  const parsed = new DOMParser().parseFromString(html, "text/html");
  document.body.className = parsed.body.className;
  document.body.innerHTML = parsed.body.innerHTML;
}

function mountDashboardAuthModalDom(): void {
  const html = readFileSync(resolve(process.cwd(), "dashboard/index.html"), "utf8");
  const parsed = new DOMParser().parseFromString(html, "text/html");
  const overlay = parsed.getElementById("auth-overlay");
  if (!overlay) throw new Error("Expected #auth-overlay in dashboard/index.html");
  document.body.innerHTML = "";
  document.body.appendChild(overlay);
}

describe("Unified Auth Token Storage, Header Injection & Chat Inline Token Banner", () => {
  beforeEach(() => {
    localStorage.clear();
    sessionStorage.clear();
    document.body.innerHTML = "";
    vi.restoreAllMocks();
  });

  it("shares port-scoped localStorage token between Dashboard AuthModal and Chat UI requests", async () => {
    const validToken = "tok_shared_gateway_123456";
    const expectedKey = `harmony_api_token_${window.location.port || "default"}`;
    expect(getAuthTokenStorageKey()).toBe(expectedKey);

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const headers = (init?.headers ?? {}) as Record<string, string>;
      if (headers.Authorization !== `Bearer ${validToken}`) {
        return new Response(
          JSON.stringify({
            error: { code: "invalid_api_key", message: "Missing bearer token", type: "invalid_request_error" },
          }),
          { status: 401, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/v1/swarm/status?format=json") {
        return new Response(
          JSON.stringify({ known_peers: 1, total_layers: 28, api_auth_enabled: true }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/v1/models") {
        return new Response(JSON.stringify({ object: "list", data: [{ id: "qwen2.5-7b" }] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/v1/rag/documents" || url === "/v1/rag/query") {
        return new Response(JSON.stringify({ documents: [], chunks: [] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/v1/chat/completions") {
        return new Response(
          'data: {"choices":[{"delta":{"content":"Authenticated reply"}}]}\n\ndata: [DONE]\n\n',
          { status: 200, headers: { "Content-Type": "text/event-stream" } },
        );
      }
      if (url === "/v1/research/deep") {
        return new Response(
          'data: {"type":"final_answer","answer":"Research done"}\n\ndata: [DONE]\n\n',
          { status: 200, headers: { "Content-Type": "text/event-stream" } },
        );
      }
      if (url === "/.well-known/agent.json") {
        return new Response(JSON.stringify({ name: "Harmony" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/v1/a2a/tasks" || url.startsWith("/v1/a2a/tasks/")) {
        return new Response(
          JSON.stringify({ id: "task-1", status: { state: "submitted", timestamp_ms: 1 } }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    mountDashboardAuthModalDom();
    const modal = new AuthModalController();
    modal.show();
    (document.getElementById("token-input") as HTMLInputElement).value = validToken;
    (document.getElementById("token-save") as HTMLButtonElement).click();
    await vi.waitFor(() => expect(modal.isOpen()).toBe(false));

    expect(localStorage.getItem(expectedKey)).toBe(validToken);
    expect(getAuthToken()).toBe(validToken);

    mountChatHtmlDom();
    vi.resetModules();
    await import("../src/chat/app.js");

    await vi.waitFor(() => {
      expect(document.getElementById("model")?.textContent).toBe("model: qwen2.5-7b");
    });
    expect((document.getElementById("chat-auth-banner") as HTMLElement).hidden).toBe(true);

    const promptEl = document.getElementById("prompt") as HTMLTextAreaElement;
    const form = document.getElementById("chat-form") as HTMLFormElement;
    promptEl.value = "Hello after dashboard unlock";
    form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));

    await vi.waitFor(() => {
      expect(document.getElementById("messages")?.textContent).toContain("Authenticated reply");
    });

    await apiGetModels();
    await apiRagQuery({ query: "test", top_k: 3 });
    await apiUploadDocumentFile(new File(["hello"], "note.txt", { type: "text/plain" }));
    await apiChatCompletion({
      model: "qwen2.5-7b",
      stream: false,
      max_tokens: 32,
      repetition_penalty: 1.1,
      messages: [{ role: "user", content: "non-stream" }],
    });
    await apiChatStream({
      model: "qwen2.5-7b",
      stream: true,
      max_tokens: 32,
      repetition_penalty: 1.1,
      messages: [{ role: "user", content: "stream" }],
    });
    await apiDeepResearchStream({ query: "deep" });
    await apiGetAgentCard();
    await apiCreateA2aTask({ message: "a2a" });
    await apiGetA2aTask("task-1");

    const authHeadersSent = fetchMock.mock.calls.map(
      ([url, init]) => [String(url), (init?.headers as Record<string, string> | undefined)?.Authorization] as const,
    );
    expect(authHeadersSent.length).toBeGreaterThanOrEqual(10);
    for (const [url, auth] of authHeadersSent) {
      expect(auth, `Missing Bearer header on ${url}`).toBe(`Bearer ${validToken}`);
    }
  });

  it("shows inline token banner when no token is stored or on 401, validates wrong token, and saves directly on /", async () => {
    const validToken = "tok_chat_direct_654321";
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const headers = (init?.headers ?? {}) as Record<string, string>;
      if (headers.Authorization !== `Bearer ${validToken}`) {
        return new Response(
          JSON.stringify({
            error: { code: "invalid_api_key", message: "Missing bearer token", type: "invalid_request_error" },
          }),
          { status: 401, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/v1/models") {
        return new Response(JSON.stringify({ object: "list", data: [{ id: "llama-3.2" }] }), { status: 200 });
      }
      if (url === "/v1/swarm/status?format=json") {
        return new Response(
          JSON.stringify({ known_peers: 2, total_layers: 16, api_auth_enabled: true }),
          { status: 200 },
        );
      }
      if (url === "/v1/rag/documents") {
        return new Response(JSON.stringify({ documents: [], total_documents: 0 }), { status: 200 });
      }
      if (url === "/v1/chat/completions") {
        return new Response(
          'data: {"choices":[{"delta":{"content":"Chat unlocked directly"}}]}\n\ndata: [DONE]\n\n',
          { status: 200, headers: { "Content-Type": "text/event-stream" } },
        );
      }
      return new Response("{}", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    mountChatHtmlDom();
    vi.resetModules();
    await import("../src/chat/app.js");

    const banner = document.getElementById("chat-auth-banner") as HTMLElement;
    const input = document.getElementById("chat-token-input") as HTMLInputElement;
    const toggleBtn = document.getElementById("chat-token-toggle-vis") as HTMLButtonElement;
    const saveBtn = document.getElementById("chat-token-save") as HTMLButtonElement;
    const errorEl = document.getElementById("chat-token-error") as HTMLElement;

    await vi.waitFor(() => {
      expect(banner.hidden).toBe(false);
    });
    expect(input.type).toBe("password");
    expect(input.getAttribute("autocomplete")).toBe("one-time-code");
    expect(input.hasAttribute("data-1p-ignore")).toBe(true);
    expect(input.getAttribute("data-lpignore")).toBe("true");
    expect(input.hasAttribute("data-bwignore")).toBe(true);

    toggleBtn.click();
    expect(input.type).toBe("text");
    expect(toggleBtn.textContent).toBe("Hide");
    toggleBtn.click();
    expect(input.type).toBe("password");

    input.value = "wrong-token";
    saveBtn.click();
    await vi.waitFor(() => {
      expect(errorEl.hidden).toBe(false);
      expect(errorEl.textContent).toBe(CHAT_INVALID_TOKEN_MESSAGE);
    });
    expect(banner.hidden).toBe(false);

    input.value = validToken;
    saveBtn.click();
    await vi.waitFor(() => {
      expect(banner.hidden).toBe(true);
      expect(document.getElementById("model")?.textContent).toBe("model: llama-3.2");
    });
    expect(getAuthToken()).toBe(validToken);

    const promptEl = document.getElementById("prompt") as HTMLTextAreaElement;
    const form = document.getElementById("chat-form") as HTMLFormElement;
    promptEl.value = "Test direct unlock";
    form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));

    await vi.waitFor(() => {
      expect(document.getElementById("messages")?.textContent).toContain("Chat unlocked directly");
    });
  });

  it("hides inline token banner automatically when gateway confirms api_auth_enabled is false, and re-opens on 401", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/v1/models") {
          return new Response(JSON.stringify({ object: "list", data: [{ id: "swarm-auto" }] }), { status: 200 });
        }
        if (url === "/v1/swarm/status?format=json") {
          return new Response(
            JSON.stringify({ known_peers: 1, total_layers: 8, api_auth_enabled: false }),
            { status: 200 },
          );
        }
        if (url === "/v1/rag/documents") {
          return new Response(JSON.stringify({ documents: [], total_documents: 0 }), { status: 200 });
        }
        return new Response("{}", { status: 404 });
      }),
    );

    mountChatHtmlDom();
    vi.resetModules();
    await import("../src/chat/app.js");

    const banner = document.getElementById("chat-auth-banner") as HTMLElement;
    await vi.waitFor(() => {
      expect(banner.hidden).toBe(true);
    });

    setAuthToken("stale-token");
    const ctrl = new ChatAuthBannerController();
    ctrl.handleUnauthorized("Missing bearer token");
    expect(banner.hidden).toBe(false);
    expect((document.getElementById("chat-token-error") as HTMLElement).hidden).toBe(false);
  });

  it("enforces strict blocking modal gate on / when auth is required until /v1/swarm/status returns 200 OK", async () => {
    const validToken = "tok_chat_strict_gate_999";
    let rejectWithStatus = 401;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const headers = (init?.headers ?? {}) as Record<string, string>;
      if (headers.Authorization !== `Bearer ${validToken}`) {
        return new Response(
          JSON.stringify({ error: { message: "Unauthorized" } }),
          { status: rejectWithStatus, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/v1/swarm/status?format=json") {
        return new Response(
          JSON.stringify({ known_peers: 1, total_layers: 28, api_auth_enabled: true }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/v1/models") {
        return new Response(JSON.stringify({ object: "list", data: [{ id: "qwen2.5-7b" }] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/v1/rag/documents") {
        return new Response(JSON.stringify({ documents: [], total_documents: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("{}", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    mountChatHtmlDom();
    vi.resetModules();
    await import("../src/chat/app.js");

    const overlay = document.getElementById("chat-auth-overlay") as HTMLElement;
    const banner = document.getElementById("chat-auth-banner") as HTMLElement;
    const shell = document.querySelector(".shell") as HTMLElement;
    const input = document.getElementById("chat-token-input") as HTMLInputElement;
    const dismissBtn = document.getElementById("chat-token-dismiss") as HTMLButtonElement;
    const errorEl = document.getElementById("chat-token-error") as HTMLElement;
    const openBtn = document.getElementById("chat-token-btn") as HTMLButtonElement;

    await vi.waitFor(() => {
      expect(banner.hidden).toBe(false);
    });
    expect(overlay.hidden).toBe(false);
    expect(document.body.classList.contains("auth-locked")).toBe(true);
    expect(shell.hasAttribute("inert")).toBe(true);
    expect(dismissBtn.hidden).toBe(true);
    expect(dismissBtn.disabled).toBe(true);

    // Backdrop click, Escape, and Cancel click must NOT dismiss while unauthenticated
    overlay.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    expect(banner.hidden).toBe(false);
    expect(overlay.hidden).toBe(false);
    expect(document.activeElement).toBe(input);
    expect(banner.classList.contains("auth-attention")).toBe(true);

    document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
    input.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
    expect(banner.hidden).toBe(false);

    dismissBtn.click();
    expect(banner.hidden).toBe(false);

    // 403 invalid token keeps modal open, does NOT persist token, focuses & selects input
    rejectWithStatus = 403;
    input.value = "wrong-chat-token";
    input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));
    await vi.waitFor(() => {
      expect(errorEl.hidden).toBe(false);
      expect(errorEl.textContent).toBe(CHAT_INVALID_TOKEN_MESSAGE);
    });
    expect(banner.hidden).toBe(false);
    expect(getAuthToken()).toBe("");
    expect(document.activeElement).toBe(input);
    expect(input.selectionStart).toBe(0);
    expect(input.selectionEnd).toBe("wrong-chat-token".length);

    // Valid token -> verifies /v1/swarm/status?format=json -> 200 OK -> persists & hydrates chat
    input.value = validToken;
    input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));
    await vi.waitFor(() => {
      expect(banner.hidden).toBe(true);
      expect(overlay.hidden).toBe(true);
      expect(document.getElementById("model")?.textContent).toBe("model: qwen2.5-7b");
    });
    expect(getAuthToken()).toBe(validToken);
    expect(document.body.classList.contains("auth-locked")).toBe(false);
    expect(shell.hasAttribute("inert")).toBe(false);
    expect(fetchMock).toHaveBeenCalledWith(
      "/v1/swarm/status?format=json",
      expect.objectContaining({
        headers: expect.objectContaining({
          Authorization: `Bearer ${validToken}`,
        }),
      }),
    );

    // Manually opening while authenticated shows Cancel and allows dismissal
    openBtn.click();
    expect(banner.hidden).toBe(false);
    expect(dismissBtn.hidden).toBe(false);
    expect(dismissBtn.disabled).toBe(false);
    document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
    expect(banner.hidden).toBe(true);

    openBtn.click();
    expect(banner.hidden).toBe(false);
    dismissBtn.click();
    expect(banner.hidden).toBe(true);
  });
});
