import { apiGetRecommendation, apiSaveProfile, mustGetElementById } from "../shared/api-client.js";
import type {
  ModelRecommendation,
  ResourcePreset,
  SaveProfileRequest,
  SetupRecommendation,
  WizardViewMode,
  WorkloadKind,
} from "../shared/types.js";

const WIZARD_DISMISSED_KEY = "harmony.wizard.dismissed";

export type ShellTarget = "posix" | "windows";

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
      snippet: "$env:CLUSTER_SECRET = (openssl rand -hex 32)",
    };
  }
  return {
    label: "Non-loopback (0.0.0.0) admission requires the same --cluster-secret on all nodes:",
    snippet: "export CLUSTER_SECRET=$(openssl rand -hex 32)",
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
        statusEl.textContent = `Copied ${label}.`;
      })
      .catch(() => {
        statusEl.textContent = `${label}: ${text}`;
      });
  } else {
    statusEl.textContent = `${label}: ${text}`;
  }
}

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
  private readonly commandsOutputEl: HTMLElement;
  private readonly hardwareTableEl: HTMLElement;
  private readonly modelsTableEl: HTMLElement;
  private readonly ramSliderEl: HTMLInputElement;
  private readonly ramValueEl: HTMLElement;
  private readonly vramSliderEl: HTMLInputElement;
  private readonly vramValueEl: HTMLElement;
  private readonly ragTokensEl: HTMLInputElement;
  private readonly layersInputEl: HTMLInputElement;
  private readonly cmdTabsEl: HTMLElement;
  private readonly secretHintEl: HTMLElement | null;
  private readonly cmdPreviewEl: HTMLElement;
  private readonly endpointsListEl: HTMLElement;
  private readonly applySimpleBtn: HTMLButtonElement;
  private readonly applyDetailedBtn: HTMLButtonElement;

  private rec: SetupRecommendation | null = null;
  private viewMode: WizardViewMode = "simple";
  private shellTarget: ShellTarget = detectDefaultShellTarget();
  private workload: WorkloadKind = "all-rounder";
  private preset: ResourcePreset = "balanced";
  private selectedModelId = "";
  private activeCmdIndex = 0;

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
    this.commandsOutputEl = mustGetElementById("wizard-commands-output");
    this.hardwareTableEl = mustGetElementById("wizard-hardware-table");
    this.modelsTableEl = mustGetElementById("wizard-models-table");
    this.ramSliderEl = mustGetElementById<HTMLInputElement>("wizard-ram-slider");
    this.ramValueEl = mustGetElementById("wizard-ram-value");
    this.vramSliderEl = mustGetElementById<HTMLInputElement>("wizard-vram-slider");
    this.vramValueEl = mustGetElementById("wizard-vram-value");
    this.ragTokensEl = mustGetElementById<HTMLInputElement>("wizard-rag-tokens");
    this.layersInputEl = mustGetElementById<HTMLInputElement>("wizard-layers-input");
    this.cmdTabsEl = mustGetElementById("wizard-cmd-tabs");
    this.secretHintEl = document.getElementById("wizard-secret-hint");
    this.cmdPreviewEl = mustGetElementById("wizard-cmd-preview");
    this.endpointsListEl = mustGetElementById("wizard-endpoints-list");
    this.applySimpleBtn = mustGetElementById<HTMLButtonElement>("wizard-apply-simple");
    this.applyDetailedBtn = mustGetElementById<HTMLButtonElement>("wizard-apply-detailed");
    this.syncShellButtons();
    this.bindEvents();
  }

  public hasLoaded(): boolean {
    return this.rec !== null;
  }

  public async initOnBoot(): Promise<void> {
    try {
      const rec = await apiGetRecommendation();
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
  }

  private setShellTarget(target: ShellTarget): void {
    this.shellTarget = target;
    this.syncShellButtons();
    if (this.rec) {
      this.renderSimpleCommandsOutput(this.rec);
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

    for (const card of this.overlayEl.querySelectorAll<HTMLElement>("[data-workload]")) {
      card.addEventListener("click", () => {
        const w = card.dataset.workload as WorkloadKind | undefined;
        if (!w) return;
        this.workload = w;
        this.syncWorkloadActive();
        void this.refreshRecommendation(true);
      });
    }

    for (const btn of this.overlayEl.querySelectorAll<HTMLElement>("[data-preset]")) {
      btn.addEventListener("click", () => {
        const p = btn.dataset.preset as ResourcePreset | undefined;
        if (!p) return;
        this.preset = p;
        this.syncPresetActive();
        void this.refreshRecommendation(true);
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

    this.applySimpleBtn.addEventListener("click", () => {
      void this.saveProfile(false);
    });
    this.applyDetailedBtn.addEventListener("click", () => {
      void this.saveProfile(true);
    });
  }

  private async refreshRecommendation(preferWorkloadTop = false): Promise<void> {
    this.statusEl.textContent = "Scanning cluster & ranking models...";
    try {
      const rec = await apiGetRecommendation({ workload: this.workload, preset: this.preset });
      this.applyRecommendation(rec, preferWorkloadTop);
      this.statusEl.textContent = rec.is_configured ? "Active profile loaded" : "Ready";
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
      this.renderSimpleCommandsOutput(saved);
      this.statusEl.textContent = `Saved active profile (${model.repo_id}).`;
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
    this.renderSimpleBanner(rec);
    this.renderHardwareTable(rec);
    this.renderModelsTable(rec);
    this.renderCommandsAndEndpoints(rec);
    this.renderSimpleCommandsOutput(rec);
  }

  private selectedModel(): ModelRecommendation | undefined {
    if (!this.rec) return undefined;
    return (
      this.rec.recommended_models.find((m) => m.model_id === this.selectedModelId) ??
      this.rec.recommended_models[0]
    );
  }

  private syncWorkloadActive(): void {
    for (const card of this.overlayEl.querySelectorAll<HTMLElement>("[data-workload]")) {
      card.classList.toggle("active", card.dataset.workload === this.workload);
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

  private renderSimpleBanner(rec: SetupRecommendation): void {
    const top = rec.recommended_models[0];
    if (!top) {
      this.capacityBannerEl.textContent = rec.plain_english_summary;
      return;
    }
    const replicaText = top.replica_tier_label;
    this.capacityBannerEl.innerHTML = `
      <div><strong>${escapeHtml(rec.plain_english_summary)}</strong></div>
      <div class="wizard-pills">
        <span class="dash-badge ok">${escapeHtml(top.provider_badge)}</span>
        <span class="pill">${escapeHtml(top.spdx_license)}</span>
        <span class="pill">${escapeHtml(replicaText)}</span>
        <span class="pill">${escapeHtml(top.repo_id)}</span>
        <span class="pill">${escapeHtml(top.estimated_tok_per_sec_band)}</span>
      </div>
    `;
  }

  private renderSimpleCommandsOutput(rec: SetupRecommendation): void {
    const model = this.selectedModel() ?? rec.recommended_models[0];
    if (!model) {
      this.commandsOutputEl.hidden = true;
      return;
    }
    const formattedPrimary = model.node_commands.map((cmd) => ({
      ...cmd,
      command: formatCommandForShell(cmd.command, this.shellTarget),
    }));
    const formattedReplicas = (model.replica_node_commands ?? []).map((cmd) => ({
      ...cmd,
      command: formatCommandForShell(cmd.command, this.shellTarget),
    }));
    const needsSecretHint = [...formattedPrimary, ...formattedReplicas].some(
      (c) => c.command.includes("--cluster-secret") || c.command.includes("0.0.0.0:"),
    );
    const secretHint = needsSecretHint ? buildClusterSecretHint(this.shellTarget) : null;
    const secretHintHtml = secretHint
      ? `<div class="wizard-cmd-card">
          <div class="mono">${escapeHtml(secretHint.label)}</div>
          <pre>${escapeHtml(secretHint.snippet)}</pre>
        </div>`
      : "";
    const headingLabel =
      rec.is_configured && rec.active_profile?.selected_model_id === model.model_id
        ? "Active Model"
        : "Recommended Model Preview";
    const cmdHtml = formattedPrimary
      .map(
        (cmd, idx) => `
          <div class="wizard-cmd-card">
            <div class="mono">${escapeHtml(cmd.label)}</div>
            <pre>${escapeHtml(cmd.command)}</pre>
            <button type="button" class="btn copy-cmd-btn" data-copy-cmd="${idx}">Copy Command</button>
          </div>
        `,
      )
      .join("");
    const replicaHtml = formattedReplicas.length
      ? `<details class="wizard-replica-commands">
          <summary class="mono">Optional: Multi-Worker / HA Replica Commands (${formattedReplicas.length})</summary>
          ${formattedReplicas
            .map(
              (cmd, idx) => `
                <div class="wizard-cmd-card">
                  <div class="mono">${escapeHtml(cmd.label)}</div>
                  <pre>${escapeHtml(cmd.command)}</pre>
                  <button type="button" class="btn copy-cmd-btn" data-copy-replica="${idx}">Copy Command</button>
                </div>
              `,
            )
            .join("")}
        </details>`
      : "";
    const eps = rec.endpoints;
    this.commandsOutputEl.innerHTML = `
      <div class="mono">${headingLabel}: <strong>${escapeHtml(model.repo_id)}</strong></div>
      ${secretHintHtml}
      ${cmdHtml}
      ${replicaHtml}
      <div class="endpoint-pills">
        <span class="pill">${escapeHtml(eps.chat_completions_url)}</span>
        <span class="pill">${escapeHtml(eps.rag_documents_url)}</span>
        <span class="pill">${escapeHtml(eps.a2a_tasks_url)}</span>
        <span class="pill">${escapeHtml(eps.mcp_stdio_command)}</span>
      </div>
    `;
    this.commandsOutputEl.hidden = false;
    for (const btn of this.commandsOutputEl.querySelectorAll<HTMLButtonElement>("[data-copy-cmd]")) {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.copyCmd ?? 0);
        const target = formattedPrimary[idx];
        if (target) copyText(target.command, this.statusEl, target.label);
      });
    }
    for (const btn of this.commandsOutputEl.querySelectorAll<HTMLButtonElement>("[data-copy-replica]")) {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.copyReplica ?? 0);
        const target = formattedReplicas[idx];
        if (target) copyText(target.command, this.statusEl, target.label);
      });
    }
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
        this.renderCommandsAndEndpoints(rec);
        this.renderSimpleCommandsOutput(rec);
      });
    }
  }

  private renderCommandsAndEndpoints(rec: SetupRecommendation): void {
    const model = this.selectedModel();
    const commands = [
      ...(model?.node_commands ?? []),
      ...(model?.replica_node_commands ?? []).map((cmd) => ({
        ...cmd,
        label: `HA Replica: ${cmd.label}`,
      })),
    ].map((cmd) => ({
      ...cmd,
      command: formatCommandForShell(cmd.command, this.shellTarget),
    }));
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
      if (activeCommand.includes("--cluster-secret") || activeCommand.includes("0.0.0.0:")) {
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

    const eps = rec.endpoints;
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
}
