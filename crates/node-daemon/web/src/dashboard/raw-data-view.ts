import { ApiError, apiGetMetrics, apiGetStatus } from "../shared/api-client.js";

export type RawSource = "json" | "prom";
export type RawFormat = "pretty" | "raw";

export interface RawDataControllerOptions {
  fetchStatus?: () => Promise<unknown>;
  fetchMetrics?: () => Promise<string>;
  onOpenAccess?: () => void;
}

export class RawDataController {
  private source: RawSource = "json";
  private format: RawFormat = "pretty";
  private lastJsonPayload: unknown = null;
  private lastPromText = "";

  private readonly viewTelemetryEl: HTMLElement | null;
  private readonly viewRawEl: HTMLElement | null;
  private readonly tabTelemetryBtn: HTMLButtonElement | null;
  private readonly tabRawBtn: HTMLButtonElement | null;
  private readonly sourceJsonBtn: HTMLButtonElement | null;
  private readonly sourcePromBtn: HTMLButtonElement | null;
  private readonly formatPrettyBtn: HTMLButtonElement | null;
  private readonly formatRawBtn: HTMLButtonElement | null;
  private readonly refreshBtn: HTMLButtonElement | null;
  private readonly copyBtn: HTMLButtonElement | null;
  private readonly downloadBtn: HTMLButtonElement | null;
  private readonly authPromptEl: HTMLElement | null;
  private readonly openAccessBtn: HTMLButtonElement | null;
  private readonly outputEl: HTMLElement | null;

  private readonly fetchStatus: () => Promise<unknown>;
  private readonly fetchMetrics: () => Promise<string>;
  private readonly onOpenAccess?: () => void;

  constructor(options: RawDataControllerOptions = {}) {
    this.viewTelemetryEl = document.getElementById("view-telemetry");
    this.viewRawEl = document.getElementById("view-raw");
    this.tabTelemetryBtn = document.getElementById("nav-tab-telemetry") as HTMLButtonElement | null;
    this.tabRawBtn = document.getElementById("nav-tab-raw") as HTMLButtonElement | null;
    this.sourceJsonBtn = document.getElementById("raw-source-json") as HTMLButtonElement | null;
    this.sourcePromBtn = document.getElementById("raw-source-prom") as HTMLButtonElement | null;
    this.formatPrettyBtn = document.getElementById("raw-format-pretty") as HTMLButtonElement | null;
    this.formatRawBtn = document.getElementById("raw-format-raw") as HTMLButtonElement | null;
    this.refreshBtn = document.getElementById("raw-refresh-btn") as HTMLButtonElement | null;
    this.copyBtn = document.getElementById("raw-copy-btn") as HTMLButtonElement | null;
    this.downloadBtn = document.getElementById("raw-download-btn") as HTMLButtonElement | null;
    this.authPromptEl = document.getElementById("raw-auth-prompt");
    this.openAccessBtn = document.getElementById("raw-open-access-btn") as HTMLButtonElement | null;
    this.outputEl = document.getElementById("raw-output");

    this.fetchStatus = options.fetchStatus ?? (() => apiGetStatus());
    this.fetchMetrics = options.fetchMetrics ?? (() => apiGetMetrics());
    this.onOpenAccess = options.onOpenAccess;
    this.bindEvents();
  }

  public showView(view: "telemetry" | "raw"): void {
    const isRaw = view === "raw";
    if (this.viewTelemetryEl) this.viewTelemetryEl.hidden = isRaw;
    if (this.viewRawEl) this.viewRawEl.hidden = !isRaw;
    this.tabTelemetryBtn?.classList.toggle("active", !isRaw);
    this.tabTelemetryBtn?.setAttribute("aria-pressed", String(!isRaw));
    this.tabRawBtn?.classList.toggle("active", isRaw);
    this.tabRawBtn?.setAttribute("aria-pressed", String(isRaw));
    if (isRaw) {
      void this.refresh();
    }
  }

  public async refresh(): Promise<void> {
    if (!this.outputEl) return;
    if (this.authPromptEl) this.authPromptEl.hidden = true;
    this.outputEl.textContent = "Loading...";
    try {
      if (this.source === "json") {
        this.lastJsonPayload = await this.fetchStatus();
      } else {
        this.lastPromText = await this.fetchMetrics();
      }
      this.renderOutput();
    } catch (err) {
      if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
        if (this.authPromptEl) this.authPromptEl.hidden = false;
        this.outputEl.textContent = "Unauthorized: set a valid Bearer token in Access.";
        return;
      }
      const msg = err instanceof Error ? err.message : String(err);
      this.outputEl.textContent = `Failed to load ${this.source === "json" ? "status JSON" : "Prometheus metrics"}: ${msg}`;
    }
  }

  public getFormattedText(): string {
    if (this.source === "json") {
      if (this.lastJsonPayload === null) return "";
      return this.format === "pretty"
        ? JSON.stringify(this.lastJsonPayload, null, 2)
        : JSON.stringify(this.lastJsonPayload);
    }
    if (this.format === "pretty") {
      return this.lastPromText;
    }
    return this.lastPromText
      .split(/\r?\n/)
      .filter((line) => line.trim().length > 0 && !line.trim().startsWith("#"))
      .join("\n");
  }

  private renderOutput(): void {
    if (!this.outputEl) return;
    this.outputEl.textContent = this.getFormattedText() || "No data available.";
  }

  private setSource(next: RawSource): void {
    this.source = next;
    this.sourceJsonBtn?.classList.toggle("active", next === "json");
    this.sourceJsonBtn?.setAttribute("aria-pressed", String(next === "json"));
    this.sourcePromBtn?.classList.toggle("active", next === "prom");
    this.sourcePromBtn?.setAttribute("aria-pressed", String(next === "prom"));
    void this.refresh();
  }

  private setFormat(next: RawFormat): void {
    this.format = next;
    this.formatPrettyBtn?.classList.toggle("active", next === "pretty");
    this.formatPrettyBtn?.setAttribute("aria-pressed", String(next === "pretty"));
    this.formatRawBtn?.classList.toggle("active", next === "raw");
    this.formatRawBtn?.setAttribute("aria-pressed", String(next === "raw"));
    this.renderOutput();
  }

  private bindEvents(): void {
    this.tabTelemetryBtn?.addEventListener("click", () => this.showView("telemetry"));
    this.tabRawBtn?.addEventListener("click", () => this.showView("raw"));
    this.sourceJsonBtn?.addEventListener("click", () => this.setSource("json"));
    this.sourcePromBtn?.addEventListener("click", () => this.setSource("prom"));
    this.formatPrettyBtn?.addEventListener("click", () => this.setFormat("pretty"));
    this.formatRawBtn?.addEventListener("click", () => this.setFormat("raw"));
    this.refreshBtn?.addEventListener("click", () => void this.refresh());
    this.openAccessBtn?.addEventListener("click", () => this.onOpenAccess?.());

    this.copyBtn?.addEventListener("click", () => {
      const text = this.getFormattedText();
      if (!text || !navigator.clipboard) return;
      void navigator.clipboard.writeText(text).then(() => {
        if (this.copyBtn) {
          this.copyBtn.textContent = "Copied";
          setTimeout(() => {
            if (this.copyBtn) this.copyBtn.textContent = "Copy";
          }, 1200);
        }
      }).catch(() => {});
    });

    this.downloadBtn?.addEventListener("click", () => {
      const text = this.getFormattedText();
      if (!text) return;
      const ext = this.source === "json" ? "json" : "prom";
      const mime = this.source === "json" ? "application/json;charset=utf-8" : "text/plain;charset=utf-8";
      const blob = new Blob([text], { type: mime });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `harmony-telemetry.${ext}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
  }
}
