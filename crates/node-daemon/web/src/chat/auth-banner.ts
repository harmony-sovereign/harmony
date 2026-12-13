import {
  ApiError,
  apiVerifyTokenWithStatus,
  getAuthToken,
  setAuthToken,
} from "../shared/api-client.js";

export const CHAT_INVALID_TOKEN_MESSAGE =
  "Authentication failed: token does not match the gateway's active API token printed in your terminal.";

export interface ChatAuthBannerOptions {
  verifyToken?: (token: string) => Promise<unknown>;
  onAuthenticated?: () => void;
}

export class ChatAuthBannerController {
  private readonly overlayEl: HTMLElement | null;
  private readonly bannerEl: HTMLElement | null;
  private readonly messageEl: HTMLElement | null;
  private readonly inputEl: HTMLInputElement | null;
  private readonly toggleVisBtn: HTMLButtonElement | null;
  private readonly saveBtn: HTMLButtonElement | null;
  private readonly clearBtn: HTMLButtonElement | null;
  private readonly dismissBtn: HTMLButtonElement | null;
  private readonly errorEl: HTMLElement | null;
  private readonly openBtn: HTMLButtonElement | null;
  private readonly verifyToken: (token: string) => Promise<unknown>;
  private readonly onAuthenticated?: () => void;
  private verifying = false;
  private authRequired = false;
  private isAuthenticated = false;
  private manualOpen = false;
  private attentionTimer: ReturnType<typeof setTimeout> | null = null;

  constructor(options: ChatAuthBannerOptions = {}) {
    this.overlayEl = document.getElementById("chat-auth-overlay");
    this.bannerEl = document.getElementById("chat-auth-banner");
    this.messageEl = document.getElementById("chat-auth-message");
    this.inputEl = document.getElementById("chat-token-input") as HTMLInputElement | null;
    this.toggleVisBtn = document.getElementById("chat-token-toggle-vis") as HTMLButtonElement | null;
    this.saveBtn = document.getElementById("chat-token-save") as HTMLButtonElement | null;
    this.clearBtn = document.getElementById("chat-token-clear") as HTMLButtonElement | null;
    this.dismissBtn = document.getElementById("chat-token-dismiss") as HTMLButtonElement | null;
    this.errorEl = document.getElementById("chat-token-error");
    this.openBtn = document.getElementById("chat-token-btn") as HTMLButtonElement | null;
    this.verifyToken = options.verifyToken ?? ((token) => apiVerifyTokenWithStatus(token));
    this.onAuthenticated = options.onAuthenticated;
    this.syncDismissControls();
    this.bindEvents();
  }

  public initOnBoot(): void {
    this.authRequired = false;
    this.isAuthenticated = Boolean(getAuthToken());
    this.syncOpenButtonLabel();
    this.syncClearButton();
    this.hide(true);
  }

  public isVisible(): boolean {
    return Boolean(this.bannerEl && !this.bannerEl.hidden);
  }

  public isBlocking(): boolean {
    return this.authRequired && !this.isAuthenticated;
  }

  public isManualOpen(): boolean {
    return this.manualOpen;
  }

  public openManual(): void {
    this.manualOpen = true;
    this.show(undefined, true);
  }

  public show(promptMessage?: string, focusInput = true): void {
    if (!this.bannerEl) return;
    const wasVisible = this.isVisible();
    if (this.overlayEl) {
      this.overlayEl.hidden = false;
      this.overlayEl.setAttribute("aria-hidden", "false");
    }
    this.bannerEl.hidden = false;
    if (this.messageEl && promptMessage) {
      this.messageEl.textContent = promptMessage;
    }
    this.syncDismissControls();
    this.syncPageInert(this.isBlocking());
    if (!wasVisible && this.inputEl) {
      this.inputEl.type = "password";
      this.syncToggleButton();
      this.inputEl.value = getAuthToken();
      if (focusInput || this.isBlocking()) {
        this.inputEl.focus();
      }
    } else if ((focusInput || this.isBlocking()) && this.inputEl) {
      this.inputEl.focus();
    }
    this.syncClearButton();
    this.syncOpenButtonLabel();
  }

  public hide(force = false): void {
    if (!this.bannerEl) return;
    if (!force && this.isVisible() && this.isBlocking()) {
      this.triggerAttention();
      return;
    }
    this.bannerEl.hidden = true;
    if (this.overlayEl) {
      this.overlayEl.hidden = true;
      this.overlayEl.setAttribute("aria-hidden", "true");
    }
    this.manualOpen = false;
    this.syncPageInert(false);
    this.clearAttention();
    if (this.inputEl) {
      this.inputEl.type = "password";
      this.syncToggleButton();
    }
    this.clearError();
    this.syncOpenButtonLabel();
  }

  public confirmAuthNotRequired(): void {
    this.authRequired = false;
    this.isAuthenticated = true;
    if (!this.manualOpen && this.isVisible()) {
      this.hide(true);
    } else {
      this.syncDismissControls();
      this.syncPageInert(false);
    }
  }

  public confirmAuthenticated(authRequired: boolean): void {
    this.authRequired = authRequired;
    this.isAuthenticated = true;
    if (!this.manualOpen && this.isVisible()) {
      this.hide(true);
    } else {
      this.syncDismissControls();
      this.syncPageInert(false);
    }
    this.syncOpenButtonLabel();
  }

  public handleUnauthorized(serverMessage?: string, focusInput = false): void {
    this.authRequired = true;
    this.isAuthenticated = false;
    this.manualOpen = false;
    const clean = serverMessage?.trim();
    const detail = clean
      ? `API token required (${clean}). Paste your gateway bearer token below.`
      : "API token required. Paste your gateway bearer token below.";
    this.show(detail, focusInput || true);
    if (getAuthToken()) {
      this.showError(CHAT_INVALID_TOKEN_MESSAGE);
    }
    this.syncOpenButtonLabel();
  }

  public toggleVisibility(): void {
    if (!this.inputEl) return;
    this.inputEl.type = this.inputEl.type === "password" ? "text" : "password";
    this.syncToggleButton();
  }

  public clearToken(): void {
    setAuthToken("");
    if (this.authRequired) {
      this.isAuthenticated = false;
    }
    if (this.inputEl) {
      this.inputEl.value = "";
      this.inputEl.focus();
    }
    this.clearError();
    this.syncDismissControls();
    this.syncPageInert(this.isBlocking() && this.isVisible());
    this.syncClearButton();
    this.syncOpenButtonLabel();
  }

  public async saveToken(): Promise<boolean> {
    if (this.verifying || !this.inputEl || !this.saveBtn) return false;
    const candidate = this.inputEl.value.trim();
    if (!candidate) {
      this.showError("Please paste the API token printed in your gateway terminal.");
      this.focusAndSelectInput();
      return false;
    }

    this.verifying = true;
    this.saveBtn.disabled = true;
    this.saveBtn.textContent = "Verifying...";
    this.clearError();

    try {
      const status = await this.verifyToken(candidate);
      setAuthToken(candidate);
      this.isAuthenticated = true;
      if (status && typeof status === "object" && "api_auth_enabled" in status) {
        this.authRequired = Boolean((status as { api_auth_enabled?: unknown }).api_auth_enabled);
      }
      this.clearError();
      this.hide(true);
      this.syncClearButton();
      this.syncOpenButtonLabel();
      this.onAuthenticated?.();
      return true;
    } catch (err) {
      if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
        this.showError(CHAT_INVALID_TOKEN_MESSAGE);
      } else {
        const msg = err instanceof Error ? err.message : String(err);
        this.showError(`Failed to verify token: ${msg}`);
      }
      this.focusAndSelectInput();
      return false;
    } finally {
      this.verifying = false;
      this.saveBtn.disabled = false;
      this.saveBtn.textContent = "Save Token";
    }
  }

  private focusAndSelectInput(): void {
    if (!this.inputEl) return;
    this.inputEl.focus();
    if (typeof this.inputEl.select === "function") {
      this.inputEl.select();
    }
  }

  private syncDismissControls(): void {
    if (!this.dismissBtn) return;
    const blocking = this.isBlocking();
    this.dismissBtn.hidden = blocking;
    this.dismissBtn.disabled = blocking;
  }

  private syncPageInert(locked: boolean): void {
    document.body.classList.toggle("auth-locked", locked);
    for (const child of Array.from(document.body.children)) {
      if (child === this.overlayEl || child === this.bannerEl || child.tagName === "SCRIPT") continue;
      if (locked) {
        child.setAttribute("inert", "");
        if ("inert" in child) {
          (child as HTMLElement & { inert: boolean }).inert = true;
        }
      } else {
        child.removeAttribute("inert");
        if ("inert" in child) {
          (child as HTMLElement & { inert: boolean }).inert = false;
        }
      }
    }
  }

  private clearAttention(): void {
    if (this.attentionTimer !== null) {
      clearTimeout(this.attentionTimer);
      this.attentionTimer = null;
    }
    this.bannerEl?.classList.remove("auth-attention");
  }

  private triggerAttention(): void {
    this.inputEl?.focus();
    if (!this.bannerEl) return;
    this.clearAttention();
    void this.bannerEl.offsetWidth;
    this.bannerEl.classList.add("auth-attention");
    this.attentionTimer = setTimeout(() => {
      this.bannerEl?.classList.remove("auth-attention");
      this.attentionTimer = null;
    }, 300);
  }

  private showError(message: string): void {
    if (!this.errorEl) return;
    this.errorEl.textContent = message;
    this.errorEl.hidden = false;
  }

  private clearError(): void {
    if (!this.errorEl) return;
    this.errorEl.textContent = "";
    this.errorEl.hidden = true;
  }

  private syncToggleButton(): void {
    if (!this.inputEl || !this.toggleVisBtn) return;
    const isVisible = this.inputEl.type === "text";
    this.toggleVisBtn.textContent = isVisible ? "Hide" : "Show";
    this.toggleVisBtn.setAttribute("aria-label", isVisible ? "Hide token" : "Show token");
    this.toggleVisBtn.setAttribute("aria-pressed", isVisible ? "true" : "false");
  }

  private syncClearButton(): void {
    if (!this.clearBtn) return;
    const hasStored = Boolean(getAuthToken());
    const hasDraft = Boolean(this.inputEl?.value.trim());
    this.clearBtn.disabled = !hasStored && !hasDraft;
  }

  private syncOpenButtonLabel(): void {
    if (!this.openBtn) return;
    this.openBtn.textContent = getAuthToken() ? "API Token ✓" : "API Token";
  }

  private bindEvents(): void {
    this.openBtn?.addEventListener("click", () => {
      if (this.isVisible()) {
        if (this.isBlocking()) this.triggerAttention();
        else this.hide();
      } else {
        this.openManual();
      }
    });
    this.saveBtn?.addEventListener("click", () => {
      void this.saveToken();
    });
    this.clearBtn?.addEventListener("click", () => {
      this.clearToken();
    });
    this.dismissBtn?.addEventListener("click", () => {
      if (this.isBlocking()) {
        this.triggerAttention();
        return;
      }
      this.hide();
    });
    this.overlayEl?.addEventListener("click", (e) => {
      if (e.target !== this.overlayEl) return;
      if (this.isBlocking()) {
        this.triggerAttention();
      } else {
        this.hide();
      }
    });
    document.addEventListener(
      "keydown",
      (e) => {
        if (e.key !== "Escape" || !this.bannerEl?.isConnected || !this.isVisible()) return;
        e.preventDefault();
        e.stopImmediatePropagation();
        if (this.isBlocking()) {
          this.triggerAttention();
        } else {
          this.hide();
        }
      },
      true,
    );
    this.toggleVisBtn?.addEventListener("click", () => {
      this.toggleVisibility();
    });
    this.inputEl?.addEventListener("input", () => {
      this.clearError();
      this.syncClearButton();
    });
    this.inputEl?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        void this.saveToken();
      }
    });
  }
}
