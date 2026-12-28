import {
  apiAckCredentials,
  apiRevealCredentials,
  apiRotateToken,
  mustGetElementById,
  setAuthToken,
} from "../shared/api-client.js";
import type { RevealedCredentialsResponse, SwarmStatus } from "../shared/types.js";

export interface CredentialsControllerOptions {
  revealCredentials?: () => Promise<RevealedCredentialsResponse>;
  ackCredentials?: () => Promise<unknown>;
  rotateToken?: () => Promise<RevealedCredentialsResponse>;
  onCredentialsRotated?: (newToken: string) => void;
  onAcked?: () => void;
}

export function buildCredentialsEnvText(creds: {
  api_key: string;
  gateway_url: string;
  cluster_secret?: string | null;
  join_uri: string | null;
}): string {
  const lines = [
    "# Harmony Sovereign generated credentials (keep secret)",
    `HARMONY_API_KEY=${creds.api_key}`,
    `HARMONY_GATEWAY_URL=${creds.gateway_url}`,
  ];
  if (creds.cluster_secret && creds.cluster_secret.trim().length > 0) {
    lines.push(`HARMONY_CLUSTER_SECRET=${creds.cluster_secret}`);
  }
  if (creds.join_uri && creds.join_uri.trim().length > 0) {
    lines.push(`HARMONY_JOIN_URI=${creds.join_uri}`);
  }
  return `${lines.join("\n")}\n`;
}

export function buildCredentialsJsonText(
  creds: {
    api_key: string;
    cluster_secret?: string | null;
    join_uri: string | null;
    peer_id: string;
    gateway_url: string;
  },
  exportedAt = new Date().toISOString(),
): string {
  return JSON.stringify(
    {
      api_key: creds.api_key,
      cluster_secret: creds.cluster_secret ?? null,
      join_uri: creds.join_uri,
      peer_id: creds.peer_id,
      gateway_url: creds.gateway_url,
      exported_at: exportedAt,
    },
    null,
    2,
  );
}

function triggerBlobDownload(filename: string, mimeType: string, content: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.style.display = "none";
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export class CredentialsController {
  private readonly drawerEl: HTMLElement;
  private readonly openBtn: HTMLButtonElement;
  private readonly statusLineEl: HTMLElement;
  private readonly maskedTokenEl: HTMLElement;
  private readonly peerIdEl: HTMLElement;
  private readonly joinHostEl: HTMLElement;
  private readonly regenBtn: HTMLButtonElement;
  private readonly confirmBoxEl: HTMLElement;
  private readonly confirmYesBtn: HTMLButtonElement;
  private readonly confirmNoBtn: HTMLButtonElement;

  private readonly revealOverlayEl: HTMLElement;
  private readonly revealApiTokenEl: HTMLInputElement;
  private readonly revealApiToggleBtn: HTMLButtonElement;
  private readonly revealApiCopyBtn: HTMLButtonElement;
  private readonly revealClusterGroupEl: HTMLElement | null;
  private readonly revealClusterEl: HTMLInputElement | null;
  private readonly revealClusterToggleBtn: HTMLButtonElement | null;
  private readonly revealClusterCopyBtn: HTMLButtonElement | null;
  private readonly revealJoinGroupEl: HTMLElement;
  private readonly revealJoinUriEl: HTMLInputElement;
  private readonly revealJoinToggleBtn: HTMLButtonElement;
  private readonly revealJoinCopyBtn: HTMLButtonElement;
  private readonly downloadEnvBtn: HTMLButtonElement;
  private readonly downloadJsonBtn: HTMLButtonElement;
  private readonly revealStatusEl: HTMLElement;
  private readonly ackBtn: HTMLButtonElement;

  private readonly fetchReveal: () => Promise<RevealedCredentialsResponse>;
  private readonly sendAck: () => Promise<unknown>;
  private readonly sendRotate: () => Promise<RevealedCredentialsResponse>;
  private readonly onCredentialsRotated?: (newToken: string) => void;
  private readonly onAcked?: () => void;

  private activeReveal: RevealedCredentialsResponse | null = null;
  private revealAttemptedForBoot = false;
  private rotating = false;

  constructor(options: CredentialsControllerOptions = {}) {
    this.drawerEl = mustGetElementById("credentials-drawer");
    this.openBtn = mustGetElementById<HTMLButtonElement>("open-credentials");
    this.statusLineEl = mustGetElementById("cred-status-line");
    this.maskedTokenEl = mustGetElementById("cred-masked-token");
    this.peerIdEl = mustGetElementById("cred-peer-id");
    this.joinHostEl = mustGetElementById("cred-join-host");
    this.regenBtn = mustGetElementById<HTMLButtonElement>("cred-regenerate-btn");
    this.confirmBoxEl = mustGetElementById("cred-rotate-confirm");
    this.confirmYesBtn = mustGetElementById<HTMLButtonElement>("cred-rotate-confirm-btn");
    this.confirmNoBtn = mustGetElementById<HTMLButtonElement>("cred-rotate-cancel");

    this.revealOverlayEl = mustGetElementById("credentials-reveal-overlay");
    this.revealApiTokenEl = mustGetElementById<HTMLInputElement>("reveal-api-token");
    this.revealApiToggleBtn = mustGetElementById<HTMLButtonElement>("reveal-api-token-toggle");
    this.revealApiCopyBtn = mustGetElementById<HTMLButtonElement>("reveal-api-token-copy");
    this.revealClusterGroupEl = document.getElementById("reveal-cluster-secret-group");
    this.revealClusterEl = document.getElementById("reveal-cluster-secret") as HTMLInputElement | null;
    this.revealClusterToggleBtn = document.getElementById("reveal-cluster-secret-toggle") as HTMLButtonElement | null;
    this.revealClusterCopyBtn = document.getElementById("reveal-cluster-secret-copy") as HTMLButtonElement | null;
    this.revealJoinGroupEl = mustGetElementById("reveal-join-uri-group");
    this.revealJoinUriEl = mustGetElementById<HTMLInputElement>("reveal-join-uri");
    this.revealJoinToggleBtn = mustGetElementById<HTMLButtonElement>("reveal-join-uri-toggle");
    this.revealJoinCopyBtn = mustGetElementById<HTMLButtonElement>("reveal-join-uri-copy");
    this.downloadEnvBtn = mustGetElementById<HTMLButtonElement>("reveal-download-env");
    this.downloadJsonBtn = mustGetElementById<HTMLButtonElement>("reveal-download-json");
    this.revealStatusEl = mustGetElementById("reveal-status");
    this.ackBtn = mustGetElementById<HTMLButtonElement>("reveal-ack-btn");

    this.fetchReveal = options.revealCredentials ?? (() => apiRevealCredentials());
    this.sendAck = options.ackCredentials ?? (() => apiAckCredentials());
    this.sendRotate = options.rotateToken ?? (() => apiRotateToken());
    this.onCredentialsRotated = options.onCredentialsRotated;
    this.onAcked = options.onAcked;
    this.bindEvents();
  }

  public isRevealOpen(): boolean {
    return this.revealOverlayEl.classList.contains("show");
  }

  public hasPlaintextInMemory(): boolean {
    return this.activeReveal !== null;
  }

  public updateFromStatus(status: SwarmStatus): void {
    const creds = status.credentials;
    if (!creds) {
      this.statusLineEl.textContent = status.api_auth_enabled
        ? "Bearer auth active"
        : "Bearer auth disabled";
      this.maskedTokenEl.textContent = status.api_auth_enabled ? "••••••••" : "disabled";
      this.peerIdEl.textContent = status.peer_id || "--";
      this.joinHostEl.textContent = "--";
      return;
    }

    this.maskedTokenEl.textContent =
      creds.masked_token ?? (creds.api_auth_enabled ? "••••••••" : "disabled");
    this.peerIdEl.textContent = creds.peer_id || status.peer_id || "--";
    this.joinHostEl.textContent = creds.join_host ?? "--";
    if (!creds.api_auth_enabled) {
      this.statusLineEl.textContent = "Bearer auth disabled";
      this.regenBtn.disabled = true;
    } else if (creds.pending_ui_reveal) {
      this.statusLineEl.textContent = "One-time reveal pending acknowledgement";
      this.regenBtn.disabled = false;
    } else {
      this.statusLineEl.textContent = "Bearer auth active · keys already revealed (masked)";
      this.regenBtn.disabled = false;
    }

    if (creds.pending_ui_reveal && !this.revealAttemptedForBoot && !this.isRevealOpen()) {
      this.revealAttemptedForBoot = true;
      void this.openPendingReveal();
    }
  }

  public async openPendingReveal(): Promise<void> {
    try {
      const revealed = await this.fetchReveal();
      this.showRevealModal(revealed);
    } catch {
      // Ignore 410 Gone if already acknowledged
    }
  }

  public showRevealModal(revealed: RevealedCredentialsResponse): void {
    this.activeReveal = revealed;
    this.revealApiTokenEl.type = "password";
    this.revealApiTokenEl.value = revealed.api_key;
    this.syncToggle(this.revealApiTokenEl, this.revealApiToggleBtn, "API token");

    if (this.revealClusterGroupEl && this.revealClusterEl && this.revealClusterToggleBtn) {
      if (revealed.cluster_secret && revealed.cluster_secret.trim().length > 0) {
        this.revealClusterGroupEl.hidden = false;
        this.revealClusterEl.type = "password";
        this.revealClusterEl.value = revealed.cluster_secret;
        this.syncToggle(this.revealClusterEl, this.revealClusterToggleBtn, "Cluster Secret");
      } else {
        this.revealClusterGroupEl.hidden = true;
        this.revealClusterEl.value = "";
      }
    }

    if (revealed.join_uri && revealed.join_uri.trim().length > 0) {
      this.revealJoinGroupEl.hidden = false;
      this.revealJoinUriEl.type = "password";
      this.revealJoinUriEl.value = revealed.join_uri;
      this.syncToggle(this.revealJoinUriEl, this.revealJoinToggleBtn, "Join URI");
    } else {
      this.revealJoinGroupEl.hidden = true;
      this.revealJoinUriEl.value = "";
    }

    this.revealStatusEl.textContent = "";
    this.revealStatusEl.hidden = true;
    this.revealOverlayEl.classList.add("show");
    this.revealOverlayEl.setAttribute("aria-hidden", "false");
  }

  public async acknowledgeReveal(): Promise<void> {
    this.ackBtn.disabled = true;
    try {
      await this.sendAck();
      this.clearPlaintextAndClose();
      this.onAcked?.();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.revealStatusEl.textContent = `Failed to acknowledge credentials: ${msg}`;
      this.revealStatusEl.hidden = false;
    } finally {
      this.ackBtn.disabled = false;
    }
  }

  public clearPlaintextAndClose(): void {
    this.activeReveal = null;
    this.revealApiTokenEl.value = "";
    this.revealApiTokenEl.type = "password";
    this.syncToggle(this.revealApiTokenEl, this.revealApiToggleBtn, "API token");
    if (this.revealClusterGroupEl && this.revealClusterEl && this.revealClusterToggleBtn) {
      this.revealClusterEl.value = "";
      this.revealClusterEl.type = "password";
      this.syncToggle(this.revealClusterEl, this.revealClusterToggleBtn, "Cluster Secret");
      this.revealClusterGroupEl.hidden = true;
    }
    this.revealJoinUriEl.value = "";
    this.revealJoinUriEl.type = "password";
    this.syncToggle(this.revealJoinUriEl, this.revealJoinToggleBtn, "Join URI");
    this.revealJoinGroupEl.hidden = true;
    this.revealStatusEl.textContent = "";
    this.revealStatusEl.hidden = true;
    this.revealOverlayEl.classList.remove("show");
    this.revealOverlayEl.setAttribute("aria-hidden", "true");
  }

  public async confirmRotation(): Promise<void> {
    if (this.rotating) return;
    this.rotating = true;
    this.confirmYesBtn.disabled = true;
    this.confirmYesBtn.textContent = "Regenerating...";
    try {
      const rotated = await this.sendRotate();
      setAuthToken(rotated.api_key);
      this.confirmBoxEl.hidden = true;
      this.maskedTokenEl.textContent = rotated.masked_token;
      this.peerIdEl.textContent = rotated.peer_id;
      this.statusLineEl.textContent = "Keys rotated · save your new credentials";
      this.showRevealModal(rotated);
      this.onCredentialsRotated?.(rotated.api_key);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.statusLineEl.textContent = `Rotation failed: ${msg}`;
    } finally {
      this.rotating = false;
      this.confirmYesBtn.disabled = false;
      this.confirmYesBtn.textContent = "Confirm Regeneration";
    }
  }

  public downloadEnv(): void {
    if (!this.activeReveal) return;
    const text = buildCredentialsEnvText(this.activeReveal);
    triggerBlobDownload("harmony-credentials.env", "text/plain;charset=utf-8", text);
  }

  public downloadJson(): void {
    if (!this.activeReveal) return;
    const text = buildCredentialsJsonText(this.activeReveal);
    triggerBlobDownload("harmony-credentials.json", "application/json;charset=utf-8", text);
  }

  private syncToggle(input: HTMLInputElement, btn: HTMLButtonElement, label: string): void {
    const visible = input.type === "text";
    btn.textContent = visible ? "Hide" : "Show";
    btn.setAttribute("aria-label", visible ? `Hide ${label}` : `Show ${label}`);
    btn.setAttribute("aria-pressed", visible ? "true" : "false");
  }

  private async copyField(input: HTMLInputElement, btn: HTMLButtonElement): Promise<void> {
    const value = input.value.trim();
    if (!value) return;
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(value);
        btn.textContent = "Copied";
        setTimeout(() => {
          btn.textContent = "Copy";
        }, 1200);
      } catch {
        this.revealStatusEl.textContent = "Clipboard copy is unavailable in this browser context.";
        this.revealStatusEl.hidden = false;
      }
    }
  }

  private bindEvents(): void {
    const backdrop = document.getElementById("access-drawer-backdrop");
    const closeBtn = document.getElementById("access-drawer-close");
    const openDrawer = (): void => {
      if (backdrop) {
        backdrop.classList.add("open");
        backdrop.setAttribute("aria-hidden", "false");
      } else if (typeof this.drawerEl.scrollIntoView === "function") {
        this.drawerEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    };
    const closeDrawer = (): void => {
      if (backdrop) {
        backdrop.classList.remove("open");
        backdrop.setAttribute("aria-hidden", "true");
      }
    };

    this.openBtn.addEventListener("click", openDrawer);
    closeBtn?.addEventListener("click", closeDrawer);
    backdrop?.addEventListener("click", (ev) => {
      if (ev.target === backdrop) closeDrawer();
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && backdrop?.classList.contains("open")) {
        closeDrawer();
      }
    });
    this.regenBtn.addEventListener("click", () => {
      this.confirmBoxEl.hidden = false;
    });
    this.confirmNoBtn.addEventListener("click", () => {
      this.confirmBoxEl.hidden = true;
    });
    this.confirmYesBtn.addEventListener("click", () => {
      void this.confirmRotation();
    });

    this.revealApiToggleBtn.addEventListener("click", () => {
      this.revealApiTokenEl.type = this.revealApiTokenEl.type === "password" ? "text" : "password";
      this.syncToggle(this.revealApiTokenEl, this.revealApiToggleBtn, "API token");
    });
    if (this.revealClusterEl && this.revealClusterToggleBtn && this.revealClusterCopyBtn) {
      const clusterEl = this.revealClusterEl;
      const clusterToggle = this.revealClusterToggleBtn;
      const clusterCopy = this.revealClusterCopyBtn;
      clusterToggle.addEventListener("click", () => {
        clusterEl.type = clusterEl.type === "password" ? "text" : "password";
        this.syncToggle(clusterEl, clusterToggle, "Cluster Secret");
      });
      clusterCopy.addEventListener("click", () => {
        void this.copyField(clusterEl, clusterCopy);
      });
    }
    this.revealJoinToggleBtn.addEventListener("click", () => {
      this.revealJoinUriEl.type = this.revealJoinUriEl.type === "password" ? "text" : "password";
      this.syncToggle(this.revealJoinUriEl, this.revealJoinToggleBtn, "Join URI");
    });
    this.revealApiCopyBtn.addEventListener("click", () => {
      void this.copyField(this.revealApiTokenEl, this.revealApiCopyBtn);
    });
    this.revealJoinCopyBtn.addEventListener("click", () => {
      void this.copyField(this.revealJoinUriEl, this.revealJoinCopyBtn);
    });
    this.downloadEnvBtn.addEventListener("click", () => this.downloadEnv());
    this.downloadJsonBtn.addEventListener("click", () => this.downloadJson());
    this.ackBtn.addEventListener("click", () => {
      void this.acknowledgeReveal();
    });
  }
}
