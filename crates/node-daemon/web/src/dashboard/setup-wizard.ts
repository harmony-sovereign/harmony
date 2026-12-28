import { apiGetRecommendation, apiSaveProfile, mustGetElementById } from "../shared/api-client.js";
import type {
  ModelRecommendation,
  ResourcePreset,
  SaveProfileRequest,
  SetupRecommendation,
  SwarmStatus,
  WizardViewMode,
  WorkloadKind,
} from "../shared/types.js";
import {
  analyzeLayerCoverage,
  buildAugmentedCommands,
  countRestartRequiredChanges,
  type CpuRepackMode,
  DEFAULT_ENGINE_SETTINGS,
  deriveClusterComputeSummary,
  type EngineSettings,
  generateLauncherScript,
  getEngineStateBadges,
  isMoeModel,
  isPinnedSha,
  type LayerSliceInput,
  type MoeSplitMode,
  type OffloadMode,
  parseLayerInput,
  resolveDynamicEndpoints,
  type ShellTarget,
  type SpilloverPolicy,
  type WireQuantMode,
} from "./setup-wizard-model.js";

const WIZARD_DISMISSED_KEY = "harmony.wizard.dismissed";
const SLICE_PALETTE = ["#059669", "#0284c7", "#7c3aed", "#d97706", "#0d9488", "#db2777"];

export type { ShellTarget };

export function detectDefaultShellTarget(): ShellTarget {
  if (typeof navigator === "undefined") return "posix";
  const ua = navigator.userAgent ?? "";
  const platform = navigator.platform ?? "";
  if (/windows/i.test(ua) || /^win/i.test(platform)) {
    return "windows";
  }
  return "posix";
}

export function formatCommandForShell(rawCommand: string, shell: ShellTarget): string {
  const trimmed = rawCommand.trim();
  if (!trimmed) return "";

  let threads: string | null = null;
  let rest = trimmed;

  const posixThreadMatch = rest.match(/^RAYON_NUM_THREADS=(\S+)\s+([\s\S]+)$/);
  const psThreadMatch = rest.match(/^\$env:RAYON_NUM_THREADS\s*=\s*"([^"]+)"\s*;\s*([\s\S]+)$/);
  if (posixThreadMatch?.[1] && posixThreadMatch[2]) {
    threads = posixThreadMatch[1];
    rest = posixThreadMatch[2].trim();
  } else if (psThreadMatch?.[1] && psThreadMatch[2]) {
    threads = psThreadMatch[1];
    rest = psThreadMatch[2].trim();
  }

  rest = rest.replace(/^(?:\.\\target\\release\\|\.\/target\/release\/)?harmony(?:\.exe)?\b/, "").trim();

  if (shell === "windows") {
    const exe = rest ? `harmony.exe ${rest}` : "harmony.exe";
    return threads ? `$env:RAYON_NUM_THREADS="${threads}"; ${exe}` : exe;
  }
  const bin = rest ? `harmony ${rest}` : "harmony";
  return threads ? `RAYON_NUM_THREADS=${threads} ${bin}` : bin;
}

export function buildClusterSecretHint(shell: ShellTarget): { label: string; snippet: string } {
  if (shell === "windows") {
    return {
      label: "Non-loopback (0.0.0.0) admission requires the same --cluster-secret on all nodes:",
      snippet: "$env:HARMONY_CLUSTER_SECRET = (openssl rand -hex 32)",
    };
  }
  return {
    label: "Non-loopback (0.0.0.0) admission requires the same --cluster-secret on all nodes:",
    snippet: "export HARMONY_CLUSTER_SECRET=$(openssl rand -hex 32)",
  };
}

export function resolvePhysicalCores(host: {
  physical_cores?: number;
  logical_cores?: number;
}): number {
  const logical = Math.max(1, Math.floor(host.logical_cores || 1));
  const physical = Math.floor(host.physical_cores || 0);
  if (physical > 0) {
    return Math.min(physical, logical);
  }
  return logical > 1 ? Math.max(1, Math.floor(logical / 2)) : 1;
}

function escapeHtml(raw: string): string {
  return raw
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function copyText(text: string, statusEl: HTMLElement, label: string): void {
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    void navigator.clipboard
      .writeText(text)
      .then(() => {
        statusEl.textContent = `Copied ${label}`;
      })
      .catch(() => {
        statusEl.textContent = `${label}: ${text}`;
      });
  } else {
    statusEl.textContent = `${label}: ${text}`;
  }
}

function triggerDownload(filename: string, content: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

const GPU_ICON_SVG = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><rect x="3" y="6" width="18" height="12" rx="2"/><circle cx="9" cy="12" r="2.5"/><path d="M15 10h3M15 14h3M7 18v2M17 18v2"/></svg>`;
const CPU_ICON_SVG = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="1.5"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/></svg>`;

export class SetupWizardController {
  private readonly overlayEl: HTMLElement;
  private readonly openBtn: HTMLElement;
  private readonly closeBtn: HTMLElement;
  private readonly osPosixBtn: HTMLButtonElement | null;
  private readonly osWindowsBtn: HTMLButtonElement | null;
  private readonly modeSimpleBtn: HTMLButtonElement;
  private readonly modeDetailedBtn: HTMLButtonElement;
  private readonly simpleViewEl: HTMLElement;
  private readonly detailedViewEl: HTMLElement;
  private readonly statusEl: HTMLElement;
  private readonly capacityBannerEl: HTMLElement;
  private readonly layerMapEl: HTMLElement | null;
  private readonly guidedSummaryEl: HTMLElement | null;
  private readonly hardwareTableEl: HTMLElement;
  private readonly modelsTableEl: HTMLElement;
  private readonly ramSliderEl: HTMLInputElement;
  private readonly ramValueEl: HTMLElement;
  private readonly vramSliderEl: HTMLInputElement;
  private readonly vramValueEl: HTMLElement;
  private readonly ragTokensEl: HTMLInputElement;
  private readonly layersInputEl: HTMLInputElement;
  private readonly layersValidationEl: HTMLElement | null;
  private readonly spilloverSelectEl: HTMLSelectElement | null;
  private readonly spilloverWarningEl: HTMLElement | null;
  private readonly offloadSelectEl: HTMLSelectElement | null;
  private readonly offloadStateEl: HTMLElement | null;
  private readonly wireQuantSelectEl: HTMLSelectElement | null;
  private readonly noLanDiscoveryEl: HTMLInputElement | null;
  private readonly hfRevisionEl: HTMLInputElement | null;
  private readonly revisionWarningEl: HTMLElement | null;
  private readonly moeDetailsEl: HTMLDetailsElement | null;
  private readonly moeStateEl: HTMLElement | null;
  private readonly moeSplitSelectEl: HTMLSelectElement | null;
  private readonly moeRepackSelectEl: HTMLSelectElement | null;
  private readonly moeReplicasInputEl: HTMLInputElement | null;
  private readonly moeReplicasDecBtn: HTMLButtonElement | null;
  private readonly moeReplicasIncBtn: HTMLButtonElement | null;
  private readonly restartDiffEl: HTMLElement | null;
  private readonly commandsDrawerEl: HTMLElement | null;
  private readonly toggleCommandsBtn: HTMLButtonElement | null;
  private readonly copyActiveCmdBtn: HTMLButtonElement | null;
  private readonly downloadLauncherBtn: HTMLButtonElement | null;
  private readonly applySetupBtn: HTMLButtonElement;
  private readonly cmdTabsEl: HTMLElement;
  private readonly secretHintEl: HTMLElement | null;
  private readonly cmdPreviewEl: HTMLElement;
  private readonly endpointsListEl: HTMLElement;

  private rec: SetupRecommendation | null = null;
  private liveStatus: SwarmStatus | null = null;
  private readyzReady: boolean | null = null;
  private viewMode: WizardViewMode = "simple";
  private shellTarget: ShellTarget = detectDefaultShellTarget();
  private workload: WorkloadKind = "all-rounder";
  private preset: ResourcePreset = "balanced";
  private selectedModelId = "";
  private activeCmdIndex = 0;
  private commandsDrawerOpen = false;
  private engineSettings: EngineSettings = { ...DEFAULT_ENGINE_SETTINGS };

  constructor() {
    this.overlayEl = mustGetElementById("setup-wizard-overlay");
    this.openBtn = mustGetElementById("open-setup-wizard");
    this.closeBtn = mustGetElementById("wizard-close");
    this.osPosixBtn = document.getElementById("wizard-os-posix") as HTMLButtonElement | null;
    this.osWindowsBtn = document.getElementById("wizard-os-windows") as HTMLButtonElement | null;
    this.modeSimpleBtn = mustGetElementById<HTMLButtonElement>("wizard-mode-simple");
    this.modeDetailedBtn = mustGetElementById<HTMLButtonElement>("wizard-mode-detailed");
    this.simpleViewEl = mustGetElementById("wizard-simple-view");
    this.detailedViewEl = mustGetElementById("wizard-detailed-view");
    this.statusEl = mustGetElementById("wizard-status");
    this.capacityBannerEl = mustGetElementById("wizard-capacity-banner");
    this.layerMapEl = document.getElementById("wizard-layer-map");
    this.guidedSummaryEl = document.getElementById("wizard-guided-summary");
    this.hardwareTableEl = mustGetElementById("wizard-hardware-table");
    this.modelsTableEl = mustGetElementById("wizard-models-table");
    this.ramSliderEl = mustGetElementById<HTMLInputElement>("wizard-ram-slider");
    this.ramValueEl = mustGetElementById("wizard-ram-value");
    this.vramSliderEl = mustGetElementById<HTMLInputElement>("wizard-vram-slider");
    this.vramValueEl = mustGetElementById("wizard-vram-value");
    this.ragTokensEl = mustGetElementById<HTMLInputElement>("wizard-rag-tokens");
    this.layersInputEl = mustGetElementById<HTMLInputElement>("wizard-layers-input");
    this.layersValidationEl = document.getElementById("wizard-layers-validation");
    this.spilloverSelectEl = document.getElementById("wizard-spillover-policy") as HTMLSelectElement | null;
    this.spilloverWarningEl = document.getElementById("wizard-spillover-warning");
    this.offloadSelectEl = document.getElementById("wizard-offload-mode") as HTMLSelectElement | null;
    this.offloadStateEl = document.getElementById("wizard-offload-state");
    this.wireQuantSelectEl = document.getElementById("wizard-wire-quant") as HTMLSelectElement | null;
    this.noLanDiscoveryEl = document.getElementById("wizard-no-lan-discovery") as HTMLInputElement | null;
    this.hfRevisionEl = document.getElementById("wizard-hf-revision") as HTMLInputElement | null;
    this.revisionWarningEl = document.getElementById("wizard-revision-warning");
    this.moeDetailsEl = document.getElementById("wizard-moe-details") as HTMLDetailsElement | null;
    this.moeStateEl = document.getElementById("wizard-moe-state");
    this.moeSplitSelectEl = document.getElementById("wizard-moe-split-mode") as HTMLSelectElement | null;
    this.moeRepackSelectEl = document.getElementById("wizard-moe-cpu-repack") as HTMLSelectElement | null;
    this.moeReplicasInputEl = document.getElementById("wizard-moe-expert-replicas") as HTMLInputElement | null;
    this.moeReplicasDecBtn = document.getElementById("wizard-moe-replicas-dec") as HTMLButtonElement | null;
    this.moeReplicasIncBtn = document.getElementById("wizard-moe-replicas-inc") as HTMLButtonElement | null;
    this.restartDiffEl = document.getElementById("wizard-restart-diff");
    this.commandsDrawerEl = document.getElementById("wizard-commands-drawer");
    this.toggleCommandsBtn = document.getElementById("wizard-toggle-commands") as HTMLButtonElement | null;
    this.copyActiveCmdBtn = document.getElementById("wizard-copy-active-cmd") as HTMLButtonElement | null;
    this.downloadLauncherBtn = document.getElementById("wizard-download-launcher") as HTMLButtonElement | null;
    this.applySetupBtn = mustGetElementById<HTMLButtonElement>("wizard-apply-setup");
    this.cmdTabsEl = mustGetElementById("wizard-cmd-tabs");
    this.secretHintEl = document.getElementById("wizard-secret-hint");
    this.cmdPreviewEl = mustGetElementById("wizard-cmd-preview");
    this.endpointsListEl = mustGetElementById("wizard-endpoints-list");
    this.syncShellButtons();
    this.bindEvents();
  }

  public hasLoaded(): boolean {
    return this.rec !== null;
  }

  public updateSwarmStatus(status: SwarmStatus): void {
    this.liveStatus = status;
    this.updateHeaderStatus();
    if (this.rec) {
      this.renderHeroAndLayerMap(this.rec);
      this.renderCommandsAndEndpoints(this.rec);
    }
  }

  public async initOnBoot(): Promise<void> {
    try {
      const [rec] = await Promise.all([apiGetRecommendation(), this.pollReadyz()]);
      this.applyRecommendation(rec);
      const dismissed = this.isDismissed();
      if (!rec.is_configured && !dismissed) {
        this.setViewMode("simple");
        this.open();
      } else {
        this.close(false);
      }
    } catch (err) {
      this.statusEl.textContent = err instanceof Error ? err.message : "Advisor unavailable";
    }
  }

  private async pollReadyz(): Promise<void> {
    try {
      const res = await fetch("/readyz", { headers: { Accept: "application/json" } });
      const data = (await res.json().catch(() => null)) as { ready?: boolean } | null;
      this.readyzReady = data?.ready ?? res.ok;
    } catch {
      this.readyzReady = null;
    }
  }

  public open(): void {
    this.overlayEl.classList.add("show");
    this.overlayEl.setAttribute("aria-hidden", "false");
    document.body.classList.add("modal-open");
  }

  public close(rememberDismiss = true): void {
    this.overlayEl.classList.remove("show");
    this.overlayEl.setAttribute("aria-hidden", "true");
    document.body.classList.remove("modal-open");
    if (rememberDismiss) {
      try {
        sessionStorage.setItem(WIZARD_DISMISSED_KEY, "1");
      } catch {
        // ignore private-mode storage failures
      }
    }
  }

  private isDismissed(): boolean {
    try {
      return sessionStorage.getItem(WIZARD_DISMISSED_KEY) === "1";
    } catch {
      return false;
    }
  }

  private setViewMode(mode: WizardViewMode): void {
    this.viewMode = mode;
    const isSimple = mode === "simple";
    this.simpleViewEl.hidden = !isSimple;
    this.detailedViewEl.hidden = isSimple;
    this.modeSimpleBtn.classList.toggle("active", isSimple);
    this.modeDetailedBtn.classList.toggle("active", !isSimple);
    this.modeSimpleBtn.setAttribute("aria-pressed", String(isSimple));
    this.modeDetailedBtn.setAttribute("aria-pressed", String(!isSimple));
  }

  private setShellTarget(target: ShellTarget): void {
    this.shellTarget = target;
    this.syncShellButtons();
    if (this.rec) {
      this.renderCommandsAndEndpoints(this.rec);
    }
  }

  private syncShellButtons(): void {
    this.osPosixBtn?.classList.toggle("active", this.shellTarget === "posix");
    this.osWindowsBtn?.classList.toggle("active", this.shellTarget === "windows");
  }

  private bindEvents(): void {
    this.openBtn.addEventListener("click", () => {
      this.open();
      if (!this.rec) {
        void this.refreshRecommendation();
      }
    });
    this.closeBtn.addEventListener("click", () => this.close(true));
    this.osPosixBtn?.addEventListener("click", () => this.setShellTarget("posix"));
    this.osWindowsBtn?.addEventListener("click", () => this.setShellTarget("windows"));
    this.overlayEl.addEventListener("click", (e) => {
      if (e.target === this.overlayEl) this.close(true);
    });
    document.addEventListener("keydown", (e) => {
      if (
        e.key === "Escape" &&
        this.overlayEl.isConnected &&
        this.overlayEl.classList.contains("show") &&
        !document.body.classList.contains("auth-locked")
      ) {
        e.preventDefault();
        this.close(true);
      }
    });
    this.modeSimpleBtn.addEventListener("click", () => this.setViewMode("simple"));
    this.modeDetailedBtn.addEventListener("click", () => this.setViewMode("detailed"));

    const workloadCards = Array.from(this.overlayEl.querySelectorAll<HTMLElement>("[data-workload]"));
    workloadCards.forEach((card, idx) => {
      card.addEventListener("click", () => {
        const w = card.dataset.workload as WorkloadKind | undefined;
        if (!w) return;
        this.workload = w;
        this.syncWorkloadActive();
        void this.refreshRecommendation(true);
      });
      card.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight" || e.key === "ArrowDown") {
          e.preventDefault();
          workloadCards[(idx + 1) % workloadCards.length]?.focus();
        } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
          e.preventDefault();
          workloadCards[(idx - 1 + workloadCards.length) % workloadCards.length]?.focus();
        } else if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          card.click();
        }
      });
    });

    for (const btn of this.overlayEl.querySelectorAll<HTMLElement>("[data-preset]")) {
      btn.addEventListener("click", () => {
        const p = btn.dataset.preset as ResourcePreset | undefined;
        if (!p) return;
        this.preset = p;
        this.syncPresetActive();
        void this.refreshRecommendation(true);
      });
    }

    for (const tipBtn of this.overlayEl.querySelectorAll<HTMLButtonElement>("[data-tip-toggle]")) {
      tipBtn.addEventListener("click", () => {
        const tipId = tipBtn.dataset.tipToggle;
        const tipEl = tipId ? document.getElementById(tipId) : null;
        if (!tipEl) return;
        const nextHidden = !tipEl.hidden;
        tipEl.hidden = nextHidden;
        tipBtn.setAttribute("aria-expanded", String(!nextHidden));
      });
    }

    this.ramSliderEl.addEventListener("input", () => {
      const val = Number(this.ramSliderEl.value || 0);
      this.ramValueEl.textContent = `${val.toFixed(1)} GB`;
    });
    this.vramSliderEl.addEventListener("input", () => {
      const val = Number(this.vramSliderEl.value || 0);
      this.vramValueEl.textContent = `${val.toFixed(1)} GB`;
    });

    this.layersInputEl.addEventListener("input", () => this.onEngineSettingChanged());
    this.spilloverSelectEl?.addEventListener("change", () => this.onEngineSettingChanged());
    this.offloadSelectEl?.addEventListener("change", () => this.onEngineSettingChanged());
    this.wireQuantSelectEl?.addEventListener("change", () => this.onEngineSettingChanged());
    this.noLanDiscoveryEl?.addEventListener("change", () => this.onEngineSettingChanged());
    this.hfRevisionEl?.addEventListener("input", () => this.onEngineSettingChanged());
    this.moeSplitSelectEl?.addEventListener("change", () => this.onEngineSettingChanged());
    this.moeRepackSelectEl?.addEventListener("change", () => this.onEngineSettingChanged());
    this.moeReplicasInputEl?.addEventListener("input", () => this.onEngineSettingChanged());
    this.moeReplicasDecBtn?.addEventListener("click", () => {
      if (!this.moeReplicasInputEl) return;
      this.moeReplicasInputEl.value = String(Math.max(1, Number(this.moeReplicasInputEl.value || 2) - 1));
      this.onEngineSettingChanged();
    });
    this.moeReplicasIncBtn?.addEventListener("click", () => {
      if (!this.moeReplicasInputEl) return;
      this.moeReplicasInputEl.value = String(Math.min(16, Number(this.moeReplicasInputEl.value || 2) + 1));
      this.onEngineSettingChanged();
    });

    this.toggleCommandsBtn?.addEventListener("click", () => {
      this.commandsDrawerOpen = !this.commandsDrawerOpen;
      if (this.commandsDrawerEl) this.commandsDrawerEl.hidden = !this.commandsDrawerOpen;
      if (this.toggleCommandsBtn) {
        this.toggleCommandsBtn.textContent = this.commandsDrawerOpen ? "Hide Launch Commands" : "View Launch Commands";
      }
    });
    this.copyActiveCmdBtn?.addEventListener("click", () => {
      const text = this.cmdPreviewEl.textContent ?? "";
      if (text) copyText(text, this.statusEl, "launch command");
    });
    this.downloadLauncherBtn?.addEventListener("click", () => this.downloadLauncher());
    this.applySetupBtn.addEventListener("click", () => {
      void this.saveProfile(this.viewMode === "detailed");
    });
  }

  private onEngineSettingChanged(): void {
    this.engineSettings = {
      spilloverPolicy: (this.spilloverSelectEl?.value as SpilloverPolicy) ?? "gpu-preferred",
      wireQuant: (this.wireQuantSelectEl?.value as WireQuantMode) ?? "fp16",
      offloadMode: (this.offloadSelectEl?.value as OffloadMode) ?? "auto",
      noLanDiscovery: Boolean(this.noLanDiscoveryEl?.checked),
      hfRevision: this.hfRevisionEl?.value.trim() ?? "",
      moeSplitMode: (this.moeSplitSelectEl?.value as MoeSplitMode) ?? "auto",
      moeCpuRepack: (this.moeRepackSelectEl?.value as CpuRepackMode) ?? "auto",
      moeExpertReplicas: Math.max(
        1,
        Math.min(16, Math.floor(Number(this.moeReplicasInputEl?.value || 2))),
      ),
    };
    if (this.rec) {
      this.syncEngineBadgesAndWarnings(this.rec);
      this.renderHeroAndLayerMap(this.rec);
      this.renderGuidedSummary(this.rec);
      this.renderCommandsAndEndpoints(this.rec);
    }
  }

  private async refreshRecommendation(preferWorkloadTop = false): Promise<void> {
    this.statusEl.textContent = "Scanning cluster & ranking models...";
    try {
      const rec = await apiGetRecommendation({ workload: this.workload, preset: this.preset });
      this.applyRecommendation(rec, preferWorkloadTop);
      this.updateHeaderStatus();
    } catch (err) {
      this.statusEl.textContent = err instanceof Error ? err.message : "Failed to fetch recommendation";
    }
  }

  private async saveProfile(fromDetailed: boolean): Promise<void> {
    if (!this.rec) return;
    const model = this.selectedModel() ?? this.rec.recommended_models[0];
    if (!model) {
      this.statusEl.textContent = "No eligible model selected.";
      return;
    }

    const payload: SaveProfileRequest = fromDetailed
      ? {
          workload: this.workload,
          preset: this.preset,
          selected_model_id: model.model_id,
          contribute_ram_gb: Number(this.ramSliderEl.value || this.rec.contribute_ram_gb),
          contribute_vram_gb: Number(this.vramSliderEl.value || this.rec.contribute_vram_gb),
          rayon_num_threads: this.rec.rayon_num_threads,
          layers: this.layersInputEl.value.trim() || this.rec.suggested_layers,
          rag_max_context_tokens: Number(this.ragTokensEl.value || this.rec.rag_max_context_tokens),
          max_knowledge_gb: this.rec.max_knowledge_gb,
          trusted_providers: this.rec.active_profile?.trusted_providers ?? ["huggingface"],
        }
      : {
          workload: this.workload,
          preset: this.preset,
          selected_model_id: model.model_id,
          contribute_ram_gb: this.rec.contribute_ram_gb,
          contribute_vram_gb: this.rec.contribute_vram_gb,
          rayon_num_threads: this.rec.rayon_num_threads,
          layers: this.rec.suggested_layers === "none" ? "auto" : this.rec.suggested_layers,
          rag_max_context_tokens: this.rec.rag_max_context_tokens,
          max_knowledge_gb: this.rec.max_knowledge_gb,
          trusted_providers: this.rec.active_profile?.trusted_providers ?? ["huggingface"],
        };

    this.statusEl.textContent = "Saving node-profile.json...";
    try {
      const saved = await apiSaveProfile(payload);
      this.applyRecommendation(saved);
      this.statusEl.textContent = `Saved profile (${model.repo_id}) - restart workers to reload weights.`;
    } catch (err) {
      this.statusEl.textContent = err instanceof Error ? err.message : "Failed to save profile";
    }
  }

  private applyRecommendation(rec: SetupRecommendation, preferWorkloadTop = false): void {
    this.rec = rec;
    this.workload = rec.workload;
    this.preset = rec.preset;
    const matchesSavedWorkload =
      !preferWorkloadTop && rec.active_profile?.workload === rec.workload;
    const preferredId = matchesSavedWorkload ? rec.active_profile?.selected_model_id : undefined;
    const matchedPreferred = preferredId
      ? rec.recommended_models.find((m) => m.model_id === preferredId)?.model_id
      : undefined;
    const firstFitting = rec.recommended_models.find((m) => m.fits_cluster)?.model_id;
    this.selectedModelId = matchedPreferred ?? firstFitting ?? rec.recommended_models[0]?.model_id ?? "";
    this.activeCmdIndex = 0;

    this.syncWorkloadActive();
    this.syncPresetActive();
    this.syncSliders(rec);
    this.syncEngineBadgesAndWarnings(rec);
    this.updateHeaderStatus();
    this.renderHeroAndLayerMap(rec);
    this.renderGuidedSummary(rec);
    this.renderHardwareTable(rec);
    this.renderModelsTable(rec);
    this.renderCommandsAndEndpoints(rec);
  }

  private selectedModel(): ModelRecommendation | undefined {
    if (!this.rec) return undefined;
    return (
      this.rec.recommended_models.find((m) => m.model_id === this.selectedModelId) ??
      this.rec.recommended_models[0]
    );
  }

  private updateHeaderStatus(): void {
    if (!this.rec) return;
    const peers = this.liveStatus?.peers?.length
      ? this.liveStatus.peers
      : this.rec.scan.mesh.peers;
    const totalLayers =
      this.liveStatus?.total_layers ??
      this.selectedModel()?.total_layers ??
      this.rec.scan.mesh.active_total_layers ??
      28;
    const coveredLayers =
      this.liveStatus?.layer_coverage?.covered_layers ??
      analyzeLayerCoverage(
        peers.map((p, idx) => ({
          label: p.host_ip || `Peer ${idx + 1}`,
          start: p.layer_range.start,
          end: p.layer_range.end,
          isGpu: (p.available_vram_mb || 0) > 0,
        })),
        totalLayers,
      ).coveredCount;

    const isReady = this.readyzReady === true || (totalLayers > 0 && coveredLayers >= totalLayers);
    const stateWord = isReady ? "Ready" : "Warming up";
    const peerWord = `${peers.length} ${peers.length === 1 ? "peer" : "peers"}`;
    this.statusEl.textContent = `${stateWord} · ${peerWord} · ${coveredLayers}/${totalLayers} layers`;
  }

  private syncWorkloadActive(): void {
    for (const card of this.overlayEl.querySelectorAll<HTMLElement>("[data-workload]")) {
      const active = card.dataset.workload === this.workload;
      card.classList.toggle("active", active);
      card.setAttribute("aria-checked", String(active));
    }
  }

  private syncPresetActive(): void {
    for (const btn of this.overlayEl.querySelectorAll<HTMLElement>("[data-preset]")) {
      btn.classList.toggle("active", btn.dataset.preset === this.preset);
    }
  }

  private syncSliders(rec: SetupRecommendation): void {
    const maxRam = Math.max(0.5, Math.round((rec.scan.local_host.available_ram_mb / 1024) * 2) / 2);
    this.ramSliderEl.max = String(maxRam);
    this.ramSliderEl.value = String(rec.contribute_ram_gb);
    this.ramValueEl.textContent = `${rec.contribute_ram_gb.toFixed(1)} GB`;

    const usableVramMb = rec.scan.local_host.gpus
      .filter((g) => !g.unified_memory)
      .reduce((acc, g) => acc + g.usable_vram_mb, 0);
    const maxVram = Math.max(0, Math.round((usableVramMb / 1024) * 2) / 2);
    this.vramSliderEl.max = String(Math.max(maxVram, rec.contribute_vram_gb));
    this.vramSliderEl.value = String(rec.contribute_vram_gb);
    this.vramValueEl.textContent = `${rec.contribute_vram_gb.toFixed(1)} GB`;

    this.ragTokensEl.value = String(rec.rag_max_context_tokens);
    this.layersInputEl.value = rec.suggested_layers === "none" ? "auto" : rec.suggested_layers;
  }

  private syncEngineBadgesAndWarnings(rec: SetupRecommendation): void {
    const model = this.selectedModel() ?? rec.recommended_models[0];
    const totalLayers = model?.total_layers ?? 28;
    const layerCheck = parseLayerInput(this.layersInputEl.value, totalLayers);
    if (this.layersValidationEl) {
      this.layersValidationEl.textContent = layerCheck.message;
      this.layersValidationEl.className = layerCheck.valid
        ? "inline-validation"
        : "inline-validation error";
    }

    if (this.spilloverWarningEl) {
      if (this.engineSettings.spilloverPolicy === "gpu-only") {
        this.spilloverWarningEl.textContent =
          "gpu-only excludes CPU-only workers and forbids RAM overflow.";
        this.spilloverWarningEl.hidden = false;
      } else {
        this.spilloverWarningEl.hidden = true;
      }
    }

    const badges = getEngineStateBadges(model, this.engineSettings);
    if (this.offloadStateEl) {
      this.offloadStateEl.textContent = badges.offloadBadge;
      this.offloadStateEl.className = badges.offloadIsArmedNoOp
        ? "status-badge state-armed"
        : "status-badge state-active";
    }
    if (this.moeStateEl) {
      this.moeStateEl.textContent = badges.moeBadge;
      this.moeStateEl.className = badges.moeIsActive
        ? "status-badge state-active"
        : "status-badge state-armed";
    }
    if (this.moeDetailsEl) {
      this.moeDetailsEl.open = badges.moeIsActive;
    }
    if (this.revisionWarningEl) {
      const rev = this.engineSettings.hfRevision;
      if (!rev) {
        this.revisionWarningEl.textContent =
          "Unpinned revision (main). Pin a 40-char SHA for multi-node consistency.";
        this.revisionWarningEl.hidden = false;
      } else if (!isPinnedSha(rev)) {
        this.revisionWarningEl.textContent =
          "Revision is not a 40-character commit SHA; weight/tokenizer drift is possible.";
        this.revisionWarningEl.hidden = false;
      } else {
        this.revisionWarningEl.hidden = true;
      }
    }

    const restartCount = countRestartRequiredChanges(this.engineSettings);
    if (this.restartDiffEl) {
      if (restartCount > 0) {
        this.restartDiffEl.textContent = `${restartCount} restart-required ${restartCount === 1 ? "change" : "changes"} — download updated launcher or copy per-node commands to apply.`;
        this.restartDiffEl.hidden = false;
      } else {
        this.restartDiffEl.hidden = true;
      }
    }
  }

  private renderHeroAndLayerMap(rec: SetupRecommendation): void {
    const model = this.selectedModel() ?? rec.recommended_models[0];
    if (!model) {
      this.capacityBannerEl.textContent = rec.plain_english_summary;
      if (this.layerMapEl) this.layerMapEl.innerHTML = "";
      return;
    }

    const compute = deriveClusterComputeSummary(rec, this.liveStatus, model);
    const icon = compute.hasGpu ? GPU_ICON_SVG : CPU_ICON_SVG;
    const unpinnedBadge = !isPinnedSha(this.engineSettings.hfRevision)
      ? `<span class="inline-amber-badge">Unpinned revision (main)</span>`
      : "";

    this.capacityBannerEl.innerHTML = `
      <div class="hero-headline-row">
        <h3 class="hero-model-title">${escapeHtml(model.repo_id)} · ${escapeHtml(compute.acceleratorLabel)}</h3>
      </div>
      <div class="hero-meta-line">
        <span class="hero-accel-icon">${icon}</span>
        <span>${escapeHtml(compute.throughputLabel)}</span>
        <span aria-hidden="true">·</span>
        <span>${escapeHtml(model.spdx_license)}</span>
        <span aria-hidden="true">·</span>
        <span>${escapeHtml(model.provider_badge)}</span>
        <span aria-hidden="true">·</span>
        <span>${escapeHtml(model.replica_tier_label)}</span>
        ${unpinnedBadge}
      </div>
    `;
    this.renderLayerMap(rec, model, compute.hasGpu);
  }

  private renderLayerMap(
    rec: SetupRecommendation,
    model: ModelRecommendation,
    hasGpu: boolean,
  ): void {
    if (!this.layerMapEl) return;
    const peers = this.liveStatus?.peers?.length
      ? this.liveStatus.peers
      : rec.scan.mesh.peers;
    const totalLayers = this.liveStatus?.total_layers ?? model.total_layers ?? 28;
    const sliceInputs: LayerSliceInput[] = peers
      .filter((p) => p.layer_range.end > p.layer_range.start)
      .map((p, idx) => ({
        label: p.host_ip || p.peer_id.slice(0, 10) || `Node ${idx + 1}`,
        start: p.layer_range.start,
        end: p.layer_range.end,
        isGpu: (p.available_vram_mb || 0) > 0,
      }));

    if (sliceInputs.length === 0) {
      const parsed = parseLayerInput(this.layersInputEl.value, totalLayers);
      const start = parsed.valid && parsed.mode === "range" ? (parsed.start ?? 0) : 0;
      const end = parsed.valid && parsed.mode === "range" ? (parsed.end ?? totalLayers) : totalLayers;
      sliceInputs.push({
        label: hasGpu ? "Local GPU" : "Local CPU",
        start,
        end,
        isGpu: hasGpu,
      });
    }

    const report = analyzeLayerCoverage(sliceInputs, totalLayers);
    const segmentsHtml: string[] = [];
    for (let i = 0; i < report.totalLayers; i += 1) {
      const owners = report.slices
        .map((s, idx) => ({ s, idx }))
        .filter(({ s }) => i >= s.start && i < s.end);
      if (owners.length === 0) {
        segmentsHtml.push(`<span class="layer-cell gap" title="Layer ${i}: missing"></span>`);
      } else if (owners.length > 1) {
        segmentsHtml.push(
          `<span class="layer-cell overlap" title="Layer ${i}: overlap (${owners.length} nodes)"></span>`,
        );
      } else {
        const firstOwner = owners[0]!;
        const color = SLICE_PALETTE[firstOwner.idx % SLICE_PALETTE.length];
        segmentsHtml.push(
          `<span class="layer-cell" style="background:${color}" title="Layer ${i}: ${escapeHtml(firstOwner.s.label)}"></span>`,
        );
      }
    }

    const legendHtml = report.slices
      .map((s, idx) => {
        const color = SLICE_PALETTE[idx % SLICE_PALETTE.length];
        return `
          <div class="layer-slice-item">
            <span class="slice-swatch" style="background:${color}"></span>
            <span class="slice-node">${escapeHtml(s.label)}</span>
            <span class="slice-range">${escapeHtml(s.inclusiveLabel)}</span>
            <code class="slice-cli">${escapeHtml(s.cliFlag)}</code>
          </div>
        `;
      })
      .join("");

    const gapWarn = report.missingLayers.length
      ? `<div class="inline-validation error">Missing layers: ${report.missingLayers.join(", ")} — /readyz remains 503 warming_up</div>`
      : "";
    const overlapWarn = report.overlappingLayers.length
      ? `<div class="inline-validation warn">Overlapping layers: ${report.overlappingLayers.join(", ")}</div>`
      : "";

    this.layerMapEl.innerHTML = `
      <div class="layer-map-header">
        <span>Layer Allocation Map (0..${report.totalLayers - 1})</span>
        <span class="tabular-nums">${report.coveredCount}/${report.totalLayers} covered</span>
      </div>
      <div class="layer-bar" role="img" aria-label="Layer allocation map ${report.coveredCount} of ${report.totalLayers} layers covered">${segmentsHtml.join("")}</div>
      <div class="layer-slice-legend">${legendHtml}</div>
      ${gapWarn}
      ${overlapWarn}
    `;
  }

  private renderGuidedSummary(rec: SetupRecommendation): void {
    if (!this.guidedSummaryEl) return;
    const model = this.selectedModel() ?? rec.recommended_models[0];
    const badges = getEngineStateBadges(model, this.engineSettings);
    const revLabel = isPinnedSha(this.engineSettings.hfRevision)
      ? this.engineSettings.hfRevision.slice(0, 10)
      : "main (unpinned)";
    this.guidedSummaryEl.innerHTML = `
      <div class="guided-row">
        <span class="guided-label">Placement</span>
        <span class="guided-value">Layers: <code>${escapeHtml(this.layersInputEl.value.trim() || "auto")}</code> · Spillover: <code>${escapeHtml(this.engineSettings.spilloverPolicy)}</code> · Offload: <code>${escapeHtml(this.engineSettings.offloadMode)}</code></span>
      </div>
      <div class="guided-row">
        <span class="guided-label">Network</span>
        <span class="guided-value">Wire: <code>${escapeHtml(this.engineSettings.wireQuant === "int8" ? "aswt-int8" : this.engineSettings.wireQuant)}</code> · Revision: <code>${escapeHtml(revLabel)}</code></span>
      </div>
      <div class="guided-row">
        <span class="guided-label">MoE Engine</span>
        <span class="guided-value">${escapeHtml(badges.moeBadge)} (split: <code>${escapeHtml(this.engineSettings.moeSplitMode)}</code>, repack: <code>${escapeHtml(this.engineSettings.moeCpuRepack)}</code>, replicas: <code>${this.engineSettings.moeExpertReplicas}</code>)</span>
      </div>
    `;
  }

  private renderHardwareTable(rec: SetupRecommendation): void {
    const host = rec.scan.local_host;
    const gpuLines = host.gpus.length
      ? host.gpus
          .map(
            (g) =>
              `${escapeHtml(g.vendor)} ${escapeHtml(g.name)} (${g.usable_vram_mb} MB usable / ${g.display_reserve_mb} MB reserve)`,
          )
          .join("<br />")
      : "CPU / TurboQuant only";
    const gapText = rec.scan.mesh.uncovered_gaps.length
      ? rec.scan.mesh.uncovered_gaps.map((g) => `[${g.start}..${g.end})`).join(", ")
      : "None";
    const peerRows = rec.scan.mesh.peers
      .map(
        (p) => `
          <tr>
            <td>${escapeHtml(p.peer_id.slice(0, 12))}</td>
            <td>${escapeHtml(p.host_ip)}</td>
            <td>${p.rtt_ms !== null ? `${p.rtt_ms.toFixed(1)} ms` : "--"}</td>
            <td>${Math.round(p.available_ram_mb / 1024)} GB RAM / ${Math.round(p.available_vram_mb / 1024)} GB VRAM</td>
            <td>[${p.layer_range.start}..${p.layer_range.end})</td>
          </tr>
        `,
      )
      .join("");
    const physicalCores = resolvePhysicalCores(host);
    this.hardwareTableEl.innerHTML = `
      <div class="mono">
        Local: ${physicalCores}P/${host.logical_cores}L cores |
        ${Math.round(host.available_ram_mb / 1024)} GB free RAM |
        ${host.free_disk_gb.toFixed(1)} GB free disk |
        Gaps: ${escapeHtml(gapText)}
      </div>
      <div class="mono">GPU: ${gpuLines}</div>
      ${
        peerRows
          ? `<div class="wizard-table-wrap"><table><thead><tr><th>Peer</th><th>Host IP</th><th>RTT</th><th>Memory</th><th>Layers</th></tr></thead><tbody>${peerRows}</tbody></table></div>`
          : `<div class="mono">No remote mesh peers discovered yet (seed mode).</div>`
      }
    `;
  }

  private renderModelsTable(rec: SetupRecommendation): void {
    const rows = rec.recommended_models
      .map((m) => {
        const checked = m.model_id === this.selectedModelId ? "checked" : "";
        const execLabel = m.execution_mode === "native_slice" ? "Native Slice" : "Local Runtime";
        const authTag = m.requires_hf_token ? `<span class="wizard-badge warn">HF_TOKEN Required</span>` : "";
        const parenIdx = m.replica_tier_label.indexOf(" (");
        const replicaHead =
          parenIdx > 0 ? m.replica_tier_label.slice(0, parenIdx) : m.replica_tier_label;
        const replicaSub =
          parenIdx > 0 ? m.replica_tier_label.slice(parenIdx + 2).replace(/\)$/, "") : "";
        return `
          <tr data-model-row="${escapeHtml(m.model_id)}">
            <td><input type="radio" name="wizard-model-choice" value="${escapeHtml(m.model_id)}" ${checked} /></td>
            <td>
              <strong>${escapeHtml(m.display_name)}</strong>
              <div><a class="wizard-repo-link" href="${escapeHtml(m.repo_url)}" target="_blank" rel="noreferrer">${escapeHtml(m.repo_id)}</a></div>
            </td>
            <td>
              <div class="replica-status">
                <strong>${escapeHtml(replicaHead)}</strong>
                ${replicaSub ? `<span class="muted-subtext">${escapeHtml(replicaSub)}</span>` : ""}
              </div>
            </td>
            <td><div class="wizard-badge-stack"><span class="wizard-badge">${execLabel}</span>${authTag}</div></td>
            <td><span class="muted-subtext">${escapeHtml(m.estimated_tok_per_sec_band)}</span></td>
            <td><span class="wizard-badge">${escapeHtml(m.spdx_license)}</span></td>
          </tr>
        `;
      })
      .join("");
    this.modelsTableEl.innerHTML = `
      <table>
        <thead>
          <tr><th>Pick</th><th>Model</th><th>Replica Tier</th><th>Execution</th><th>Est. Speed</th><th>License</th></tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;
    for (const radio of this.modelsTableEl.querySelectorAll<HTMLInputElement>('input[name="wizard-model-choice"]')) {
      radio.addEventListener("change", () => {
        this.selectedModelId = radio.value;
        this.activeCmdIndex = 0;
        this.syncEngineBadgesAndWarnings(rec);
        this.renderHeroAndLayerMap(rec);
        this.renderGuidedSummary(rec);
        this.renderCommandsAndEndpoints(rec);
      });
    }
  }

  private renderCommandsAndEndpoints(rec: SetupRecommendation): void {
    const model = this.selectedModel();
    const commands = buildAugmentedCommands(
      rec,
      this.liveStatus,
      model,
      this.engineSettings,
      this.layersInputEl.value,
      formatCommandForShell,
      this.shellTarget,
    );
    if (this.activeCmdIndex >= commands.length) this.activeCmdIndex = 0;
    this.cmdTabsEl.innerHTML = commands
      .map(
        (cmd, idx) =>
          `<button type="button" class="mode-btn ${idx === this.activeCmdIndex ? "active" : ""}" data-cmd-index="${idx}">${escapeHtml(cmd.label)}</button>`,
      )
      .join("");
    const activeCommand = commands[this.activeCmdIndex]?.command ?? "";
    this.cmdPreviewEl.textContent = activeCommand;
    if (this.secretHintEl) {
      if (activeCommand.includes("--cluster-secret") || activeCommand.includes("0.0.0.0:") || activeCommand.includes("--join")) {
        const hint = buildClusterSecretHint(this.shellTarget);
        this.secretHintEl.textContent = `${hint.label} ${hint.snippet}`;
        this.secretHintEl.hidden = false;
      } else {
        this.secretHintEl.textContent = "";
        this.secretHintEl.hidden = true;
      }
    }

    for (const btn of this.cmdTabsEl.querySelectorAll<HTMLButtonElement>("[data-cmd-index]")) {
      btn.addEventListener("click", () => {
        this.activeCmdIndex = Number(btn.dataset.cmdIndex ?? 0);
        this.renderCommandsAndEndpoints(rec);
      });
    }

    const eps = resolveDynamicEndpoints(rec.endpoints, this.liveStatus);
    const pills: Array<[string, string]> = [
      ["OpenAI Chat", eps.chat_completions_url],
      ["RAG Docs", eps.rag_documents_url],
      ["A2A Tasks", eps.a2a_tasks_url],
      ["MCP Server", eps.mcp_stdio_command],
    ];
    this.endpointsListEl.innerHTML = pills
      .map(
        ([label, value], idx) =>
          `<button type="button" class="chip" data-copy-ep="${idx}">${escapeHtml(label)}: ${escapeHtml(value)}</button>`,
      )
      .join("");
    for (const btn of this.endpointsListEl.querySelectorAll<HTMLButtonElement>("[data-copy-ep]")) {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.copyEp ?? 0);
        const item = pills[idx];
        if (item) copyText(item[1], this.statusEl, item[0]);
      });
    }
  }

  private downloadLauncher(): void {
    if (!this.rec) return;
    const model = this.selectedModel() ?? this.rec.recommended_models[0];
    const commands = buildAugmentedCommands(
      this.rec,
      this.liveStatus,
      model,
      this.engineSettings,
      this.layersInputEl.value,
      formatCommandForShell,
      this.shellTarget,
    );
    const active = commands[this.activeCmdIndex] ?? commands[0];
    if (!active) return;

    const compute = deriveClusterComputeSummary(this.rec, this.liveStatus, model);
    const script = generateLauncherScript({
      shell: this.shellTarget,
      command: active.command,
      hasGpu: compute.hasGpu,
      modelRepoId: model?.repo_id,
    });
    triggerDownload(script.filename, script.content, script.mimeType);
    this.statusEl.textContent = `Downloaded ${script.filename}`;
  }
}
