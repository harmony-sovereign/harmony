import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AuthModalController, INVALID_TOKEN_MESSAGE } from "../src/dashboard/auth-modal.js";
import { getAuthToken } from "../src/shared/api-client.js";

function mountDashboardAuthModalDom(): void {
  const html = readFileSync(resolve(process.cwd(), "dashboard/index.html"), "utf8");
  const parsed = new DOMParser().parseFromString(html, "text/html");
  const overlay = parsed.getElementById("auth-overlay");
  if (!overlay) {
    throw new Error("Expected #auth-overlay in dashboard/index.html");
  }
  document.body.innerHTML = "";
  document.body.appendChild(overlay);
}

function mountFullDashboardDom(): void {
  const html = readFileSync(resolve(process.cwd(), "dashboard/index.html"), "utf8");
  const parsed = new DOMParser().parseFromString(html, "text/html");
  document.body.className = parsed.body.className;
  document.body.innerHTML = parsed.body.innerHTML;
}

describe("AuthModalController & Dashboard Login Modal", () => {
  beforeEach(() => {
    localStorage.clear();
    sessionStorage.clear();
    mountDashboardAuthModalDom();
    vi.restoreAllMocks();
  });

  it("enforces password-manager-suppression attributes, show/hide toggle, and copy button on #token-input", async () => {
    const input = document.getElementById("token-input") as HTMLInputElement;
    expect(input.type).toBe("password");
    expect(input.getAttribute("autocomplete")).toBe("one-time-code");
    expect(input.getAttribute("spellcheck")).toBe("false");
    expect(input.hasAttribute("data-1p-ignore")).toBe(true);
    expect(input.getAttribute("data-lpignore")).toBe("true");
    expect(input.hasAttribute("data-bwignore")).toBe(true);

    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText },
    });

    const controller = new AuthModalController({
      verifyStatus: vi.fn().mockResolvedValue({}),
    });
    controller.show();

    const toggleBtn = document.getElementById("token-toggle-vis") as HTMLButtonElement;
    const copyBtn = document.getElementById("token-copy") as HTMLButtonElement;

    input.value = "  deadbeef01234567  ";
    toggleBtn.click();
    expect(input.type).toBe("text");
    expect(toggleBtn.textContent).toBe("Hide");
    expect(toggleBtn.getAttribute("aria-pressed")).toBe("true");

    toggleBtn.click();
    expect(input.type).toBe("password");
    expect(toggleBtn.textContent).toBe("Show");
    expect(toggleBtn.getAttribute("aria-pressed")).toBe("false");

    copyBtn.click();
    await vi.waitFor(() => {
      expect(writeText).toHaveBeenCalledWith("deadbeef01234567");
      expect(copyBtn.textContent).toBe("Copied");
    });
  });

  it("shows explicit 401 validation error inside modal, keeps user input when re-notified, and closes on 200 OK", async () => {
    const fetchMock = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      const headers = (init?.headers ?? {}) as Record<string, string>;
      if (headers.Authorization === "Bearer valid-256-bit-token") {
        return new Response(JSON.stringify({ known_peers: 1 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(
        JSON.stringify({ error: { message: "Incorrect API key provided" } }),
        {
          status: 401,
          headers: { "Content-Type": "application/json" },
        },
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    const onAuthenticated = vi.fn();
    const onAuthStatusChange = vi.fn();
    const controller = new AuthModalController({
      onAuthenticated,
      onAuthStatusChange,
    });
    controller.show();
    expect(controller.isOpen()).toBe(true);

    const input = document.getElementById("token-input") as HTMLInputElement;
    const errorEl = document.getElementById("token-error") as HTMLElement;
    const saveBtn = document.getElementById("token-save") as HTMLButtonElement;

    // Wrong token -> stays open and renders explicit validation error
    input.value = "wrong-token";
    saveBtn.click();
    await vi.waitFor(() => {
      expect(errorEl.hidden).toBe(false);
      expect(errorEl.textContent).toBe(INVALID_TOKEN_MESSAGE);
    });
    expect(controller.isOpen()).toBe(true);
    expect(onAuthStatusChange).toHaveBeenCalledWith(false, "401");
    expect(onAuthenticated).not.toHaveBeenCalled();

    // Background 401 poll while modal is open must NOT wipe typed input or error
    input.value = "valid-256-bit-";
    controller.show();
    expect(input.value).toBe("valid-256-bit-");

    // Valid token -> verifies against /v1/swarm/status?format=json, closes modal on 200 OK
    input.value = "valid-256-bit-token";
    saveBtn.click();
    await vi.waitFor(() => {
      expect(controller.isOpen()).toBe(false);
    });
    expect(errorEl.hidden).toBe(true);
    expect(getAuthToken()).toBe("valid-256-bit-token");
    expect(onAuthStatusChange).toHaveBeenCalledWith(true, "");
    expect(onAuthenticated).toHaveBeenCalledTimes(1);
    expect(fetchMock).toHaveBeenCalledWith(
      "/v1/swarm/status?format=json",
      expect.objectContaining({
        headers: expect.objectContaining({
          Authorization: "Bearer valid-256-bit-token",
        }),
      }),
    );
  });

  it("blocks backdrop click, Escape, and Cancel while unauthenticated, keeps page inert, rejects 401/403 without persisting, and unlocks on 200 OK via Enter", async () => {
    mountFullDashboardDom();
    let statusToReturn = 403;
    const fetchMock = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      const headers = (init?.headers ?? {}) as Record<string, string>;
      if (headers.Authorization === "Bearer good-secret-token") {
        return new Response(JSON.stringify({ known_peers: 1, api_auth_enabled: true }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(
        JSON.stringify({ error: { message: "Forbidden" } }),
        { status: statusToReturn, headers: { "Content-Type": "application/json" } },
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    const onAuthenticated = vi.fn();
    const controller = new AuthModalController({ onAuthenticated });
    controller.requireAuth();

    const overlay = document.getElementById("auth-overlay") as HTMLElement;
    const card = overlay.querySelector(".modal-card") as HTMLElement;
    const shell = document.querySelector(".dashboard-shell") as HTMLElement;
    const input = document.getElementById("token-input") as HTMLInputElement;
    const cancelBtn = document.getElementById("token-cancel") as HTMLButtonElement;
    const errorEl = document.getElementById("token-error") as HTMLElement;

    expect(controller.isOpen()).toBe(true);
    expect(controller.isBlocking()).toBe(true);
    expect(cancelBtn.hidden).toBe(true);
    expect(cancelBtn.disabled).toBe(true);
    expect(document.body.classList.contains("auth-locked")).toBe(true);
    expect(shell.hasAttribute("inert")).toBe(true);

    // Backdrop click must NOT dismiss; focuses input & triggers attention shake
    overlay.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    expect(controller.isOpen()).toBe(true);
    expect(document.activeElement).toBe(input);
    expect(card.classList.contains("auth-attention")).toBe(true);

    // Escape on document and input must NOT dismiss
    document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
    input.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
    expect(controller.isOpen()).toBe(true);

    // Cancel / hide() must NOT dismiss while unauthenticated
    cancelBtn.click();
    controller.hide();
    expect(controller.isOpen()).toBe(true);

    // 403 / 401 keeps modal open, does NOT persist bad token, focuses & selects input
    input.value = "bad-token-403";
    input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));
    await vi.waitFor(() => {
      expect(errorEl.hidden).toBe(false);
      expect(errorEl.textContent).toBe(INVALID_TOKEN_MESSAGE);
    });
    expect(controller.isOpen()).toBe(true);
    expect(getAuthToken()).toBe("");
    expect(document.activeElement).toBe(input);
    expect(input.selectionStart).toBe(0);
    expect(input.selectionEnd).toBe("bad-token-403".length);

    statusToReturn = 401;
    input.value = "bad-token-401";
    input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));
    await vi.waitFor(() => {
      expect(errorEl.hidden).toBe(false);
    });
    expect(getAuthToken()).toBe("");

    // Valid token via Enter -> 200 OK -> persists, unlocks inert, closes modal
    input.value = "good-secret-token";
    input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));
    await vi.waitFor(() => {
      expect(controller.isOpen()).toBe(false);
    });
    expect(getAuthToken()).toBe("good-secret-token");
    expect(document.body.classList.contains("auth-locked")).toBe(false);
    expect(shell.hasAttribute("inert")).toBe(false);
    expect(onAuthenticated).toHaveBeenCalledTimes(1);

    // Manually opening while already authenticated shows Cancel and allows Escape / backdrop / Cancel dismissal
    controller.openManual();
    expect(controller.isOpen()).toBe(true);
    expect(controller.isBlocking()).toBe(false);
    expect(cancelBtn.hidden).toBe(false);
    expect(cancelBtn.disabled).toBe(false);

    overlay.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    expect(controller.isOpen()).toBe(false);

    controller.openManual();
    document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
    expect(controller.isOpen()).toBe(false);

    controller.openManual();
    cancelBtn.click();
    expect(controller.isOpen()).toBe(false);
  });
});
