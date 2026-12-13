import {
  ApiError,
  apiVerifyTokenWithStatus,
  getAuthToken,
  mustGetElementById,
  setAuthToken,
} from "../shared/api-client.js";

export const INVALID_TOKEN_MESSAGE =
  "Authentication failed: token does not match the gateway's active API token printed in your terminal.";

export interface AuthModalOptions {
  verifyStatus?: (token: string) => Promise<unknown>;
  onAuthenticated?: () => void;
  onAuthStatusChange?: (live: boolean, detail: string) => void;
}

export class AuthModalController {
  private readonly overlayEl: HTMLElement;
  private readonly cardEl: HTMLElement | null;
  private readonly inputEl: HTMLInputElement;
  private readonly toggleVisBtn: HTMLButtonElement;
  private readonly copyBtn: HTMLButtonElement;
  private readonly errorEl: HTMLElement;
  private readonly saveBtn: HTMLButtonElement;
  private readonly cancelBtn: HTMLButtonElement;
  private readonly verifyStatus: (token: string) => Promise<unknown>;
  private readonly onAuthenticated?: () => void;
  private readonly onAuthStatusChange?: (live: boolean, detail: string) => void;
  private verifying = false;
  private authRequired = true;
  private isAuthenticated = false;
  private manualOpen = false;
  private attentionTimer: ReturnType<typeof setTimeout> | null = null;

  constructor(options: AuthModalOptions = {}) {
    this.overlayEl = mustGetElementById("auth-overlay");
    this.cardEl = this.overlayEl.querySelector<HTMLElement>(".modal-card");
    this.inputEl = mustGetElementById<HTMLInputElement>("token-input");
    this.toggleVisBtn = mustGetElementById<HTMLButtonElement>("token-toggle-vis");
    this.copyBtn = mustGetElementById<HTMLButtonElement>("token-copy");
    this.errorEl = mustGetElementById("token-error");
    this.saveBtn = mustGetElementById<HTMLButtonElement>("token-save");
    this.cancelBtn = mustGetElementById<HTMLButtonElement>("token-cancel");
    this.verifyStatus = options.verifyStatus ?? ((token) => apiVerifyTokenWithStatus(token));
    this.onAuthenticated = options.onAuthenticated;
    this.onAuthStatusChange = options.onAuthStatusChange;
    this.syncDismissControls();
    this.bindEvents();
  }

  public isOpen(): boolean {
    return this.overlayEl.classList.contains("show");
  }

  public isBlocking(): boolean {
    return this.authRequired && !this.isAuthenticated;
  }

  public isManualOpen(): boolean {
    return this.manualOpen;
  }

  public setAuthState(authRequired: boolean, isAuthenticated: boolean): void {
    this.authRequired = authRequired;
    this.isAuthenticated = isAuthenticated;
    if (this.isOpen()) {
      this.syncDismissControls();
      this.syncPageInert(this.isBlocking());
    } else {
      this.syncPageInert(false);
    }
  }

  public requireAuth(): void {
    this.authRequired = true;
    this.isAuthenticated = false;
    this.manualOpen = false;
    this.show();
  }

  public openManual(): void {
    this.manualOpen = true;
    this.show();
  }

  public show(): void {
    const wasOpen = this.isOpen();
    this.overlayEl.classList.add("show");
    this.overlayEl.setAttribute("aria-hidden", "false");
    this.syncDismissControls();
    this.syncPageInert(this.isBlocking());
    if (!wasOpen) {
      this.inputEl.type = "password";
      this.syncToggleButton();
      this.inputEl.value = getAuthToken();
      this.clearError();
      this.inputEl.focus();
    }
  }

  public hide(force = false): void {
    if (!force && this.isOpen() && this.isBlocking()) {
      this.triggerAttention();
      return;
    }
    this.overlayEl.classList.remove("show");
    this.overlayEl.setAttribute("aria-hidden", "true");
    this.manualOpen = false;
    this.syncPageInert(false);
    this.clearAttention();
    this.inputEl.type = "password";
    this.syncToggleButton();
    this.clearError();
  }

  public toggleVisibility(): void {
    const showPlain = this.inputEl.type === "password";
    this.inputEl.type = showPlain ? "text" : "password";
    this.syncToggleButton();
  }

  public async copyToken(): Promise<void> {
    const value = this.inputEl.value.trim();
    if (!value) {
      this.showError("Nothing to copy: paste or enter a token first.");
      return;
    }
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(value);
        this.copyBtn.textContent = "Copied";
        setTimeout(() => {
          this.copyBtn.textContent = "Copy";
        }, 1200);
      } catch {
        this.showError("Clipboard copy is unavailable in this browser context.");
      }
    }
  }

  public async saveToken(): Promise<boolean> {
    if (this.verifying) return false;
    const candidate = this.inputEl.value.trim();
    if (!candidate) {
      this.showError("Please enter the API token printed in your terminal.");
      this.focusAndSelectInput();
      return false;
    }

    this.verifying = true;
    this.saveBtn.disabled = true;
    this.saveBtn.textContent = "Verifying...";
    this.clearError();

    try {
      const status = await this.verifyStatus(candidate);
      setAuthToken(candidate);
      this.isAuthenticated = true;
      if (status && typeof status === "object" && "api_auth_enabled" in status) {
        this.authRequired = Boolean((status as { api_auth_enabled?: unknown }).api_auth_enabled);
      }
      this.clearError();
      this.hide(true);
      this.onAuthStatusChange?.(true, "");
      this.onAuthenticated?.();
      return true;
    } catch (err) {
      if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
        this.showError(INVALID_TOKEN_MESSAGE);
        this.onAuthStatusChange?.(false, String(err.status));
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
    this.inputEl.focus();
    if (typeof this.inputEl.select === "function") {
      this.inputEl.select();
    }
  }

  private syncDismissControls(): void {
    const blocking = this.isBlocking();
    this.cancelBtn.hidden = blocking;
    this.cancelBtn.disabled = blocking;
  }

  private syncPageInert(locked: boolean): void {
    document.body.classList.toggle("auth-locked", locked);
    for (const child of Array.from(document.body.children)) {
      if (child === this.overlayEl || child.tagName === "SCRIPT") continue;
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
    this.cardEl?.classList.remove("auth-attention");
  }

  private triggerAttention(): void {
    this.inputEl.focus();
    if (!this.cardEl) return;
    this.clearAttention();
    void this.cardEl.offsetWidth;
    this.cardEl.classList.add("auth-attention");
    this.attentionTimer = setTimeout(() => {
      this.cardEl?.classList.remove("auth-attention");
      this.attentionTimer = null;
    }, 300);
  }

  private showError(message: string): void {
    this.errorEl.textContent = message;
    this.errorEl.hidden = false;
  }

  private clearError(): void {
    this.errorEl.textContent = "";
    this.errorEl.hidden = true;
  }

  private syncToggleButton(): void {
    const isVisible = this.inputEl.type === "text";
    this.toggleVisBtn.textContent = isVisible ? "Hide" : "Show";
    this.toggleVisBtn.setAttribute("aria-label", isVisible ? "Hide token" : "Show token");
    this.toggleVisBtn.setAttribute("aria-pressed", isVisible ? "true" : "false");
  }

  private bindEvents(): void {
    this.saveBtn.addEventListener("click", () => {
      void this.saveToken();
    });
    this.cancelBtn.addEventListener("click", () => {
      if (this.isBlocking()) {
        this.triggerAttention();
        return;
      }
      this.hide();
    });
    this.toggleVisBtn.addEventListener("click", () => this.toggleVisibility());
    this.copyBtn.addEventListener("click", () => {
      void this.copyToken();
    });
    this.overlayEl.addEventListener("click", (e) => {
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
        if (e.key !== "Escape" || !this.overlayEl.isConnected || !this.isOpen()) return;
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
    this.inputEl.addEventListener("input", () => {
      if (!this.errorEl.hidden) this.clearError();
    });
    this.inputEl.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        void this.saveToken();
      }
    });
  }
}
