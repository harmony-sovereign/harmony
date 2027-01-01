import { beforeEach, describe, expect, it, vi } from "vitest";
import { SetupWizardController } from "../src/dashboard/setup-wizard.js";
import type { SetupRecommendation } from "../src/shared/types.js";

function mountWizardDom(): void {
  document.body.className = "dashboard-page dashboard-body";
  localStorage.clear();
  sessionStorage.clear();
  document.body.innerHTML = `
    <button class="btn" id="open-setup-wizard" type="button">Setup &amp; Models</button>
    <div class="overlay" id="setup-wizard-overlay" aria-hidden="true">
      <div class="modal-card wizard-card">
        <div class="wizard-header">
          <div class="wizard-title-group">
            <h2 id="wizard-title">Cluster Setup</h2>
            <div id="wizard-status" class="wizard-live-status">Warming up</div>
          </div>
          <div class="wizard-header-actions">
            <div class="mode-switch" role="group" aria-label="Target Shell">
              <button type="button" class="mode-btn active" id="wizard-os-posix" data-shell="posix">macOS / Linux</button>
              <button type="button" class="mode-btn" id="wizard-os-windows" data-shell="windows">Windows PowerShell</button>
            </div>
            <div class="mode-switch">
              <button type="button" class="mode-btn active" id="wizard-mode-simple">Guided</button>
              <button type="button" class="mode-btn" id="wizard-mode-detailed">Advanced</button>
            </div>
            <button type="button" class="btn" id="wizard-close" aria-label="Close">&times;</button>
          </div>
        </div>
        <div class="wizard-body">
          <div class="workload-grid">
            <button type="button" class="workload-card" data-workload="coding">Coding</button>
            <button type="button" class="workload-card" data-workload="security">Cyber Security</button>
            <button type="button" class="workload-card" data-workload="general">General</button>
            <button type="button" class="workload-card active" data-workload="all-rounder">All-Rounder</button>
          </div>
          <div id="wizard-capacity-banner" class="capacity-hero"></div>
          <div id="wizard-layer-map" class="layer-map-panel"></div>
          <section id="wizard-simple-view">
            <div id="wizard-guided-summary"></div>
          </section>
          <section id="wizard-detailed-view" hidden>
            <div id="wizard-hardware-table"></div>
            <div class="preset-switch">
              <button type="button" class="mode-btn" data-preset="light">Light</button>
              <button type="button" class="mode-btn active" data-preset="balanced">Balanced</button>
              <button type="button" class="mode-btn" data-preset="dedicated">Dedicated</button>
            </div>
            <div class="slider-row">
              <input id="wizard-ram-slider" type="range" min="0.5" max="64" step="0.5" value="8" />
              <span id="wizard-ram-value">8.0 GB</span>
            </div>
            <div class="slider-row">
              <input id="wizard-vram-slider" type="range" min="0" max="64" step="0.5" value="0" />
              <span id="wizard-vram-value">0.0 GB</span>
            </div>
            <input id="wizard-rag-tokens" type="number" min="128" max="32768" value="2048" />
            <input id="wizard-layers-input" type="text" value="auto" />
            <div id="wizard-layers-validation"></div>
            <select id="wizard-spillover-policy">
              <option value="gpu-preferred">gpu-preferred</option>
              <option value="allow-cpu-hot-path">allow-cpu-hot-path</option>
              <option value="gpu-only">gpu-only</option>
            </select>
            <div id="wizard-spillover-warning" hidden></div>
            <select id="wizard-offload-mode">
              <option value="auto">auto</option>
              <option value="always-cpu-ram">always-cpu-ram</option>
              <option value="always-gpu-prefetch">always-gpu-prefetch</option>
            </select>
            <span id="wizard-offload-state" class="status-badge">Active</span>
            <select id="wizard-wire-quant">
              <option value="fp16">fp16</option>
              <option value="int8">int8</option>
              <option value="auto">auto</option>
            </select>
            <input id="wizard-no-lan-discovery" type="checkbox" />
            <input id="wizard-hf-revision" type="text" value="" />
            <div id="wizard-revision-warning"></div>
            <details id="wizard-moe-details">
              <summary><span id="wizard-moe-state">Armed (no-op for dense model)</span></summary>
              <select id="wizard-moe-split-mode"><option value="auto">auto</option><option value="layer">layer</option><option value="role-aware">role-aware</option></select>
              <select id="wizard-moe-cpu-repack"><option value="auto">auto</option><option value="off">off</option><option value="force">force</option></select>
              <button type="button" id="wizard-moe-replicas-dec">-</button>
              <input id="wizard-moe-expert-replicas" type="number" min="1" max="16" value="2" />
              <button type="button" id="wizard-moe-replicas-inc">+</button>
            </details>
            <div id="wizard-models-table" class="wizard-table-wrap"></div>
          </section>
          <div id="wizard-restart-diff" hidden></div>
          <section id="wizard-commands-drawer" hidden>
            <div id="wizard-cmd-tabs" class="cmd-tabs"></div>
            <div id="wizard-secret-hint" hidden></div>
            <button type="button" id="wizard-copy-active-cmd">Copy</button>
            <pre id="wizard-cmd-preview"></pre>
          </section>
          <div id="wizard-endpoints-list" class="endpoint-pills"></div>
        </div>
        <div class="wizard-footer">
          <button type="button" id="wizard-toggle-commands">View Launch Commands</button>
          <button type="button" id="wizard-download-launcher">Download Launcher</button>
          <button type="button" class="btn-primary" id="wizard-apply-setup">Apply Live Settings</button>
        </div>
      </div>
    </div>
  `;
}

function makeRec(overrides: Partial<SetupRecommendation> = {}): SetupRecommendation {
  return {
    is_configured: false,
    active_profile: null,
    workload: "coding",
    preset: "balanced",
    scan: {
      local_host: {
        physical_cores: 8,
        logical_cores: 16,
        total_ram_mb: 32768,
        available_ram_mb: 24576,
        free_disk_gb: 120,
        data_dir: "/tmp/harmony",
        gpus: [
          {
            vendor: "NVIDIA",
            name: "RTX 4070",
            vram_total_mb: 12288,
            vram_free_mb: 11264,
            usable_vram_mb: 10914,
            display_reserve_mb: 350,
            unified_memory: false,
          },
        ],
        local_runtimes: [],
        colocated_swarm_processes: 0,
      },
      mesh: {
        peers: [
          {
            peer_id: "peer-abc-1234",
            listen_addr: "10.0.0.12:7777",
            host_ip: "10.0.0.12",
            available_ram_mb: 16384,
            available_vram_mb: 0,
            rtt_ms: 1.8,
            layer_range: { start: 0, end: 14 },
            total_layers: 28,
            advertised_models: ["Qwen/Qwen2.5-Coder-7B-Instruct"],
          },
        ],
        active_total_layers: 28,
        active_layer_mem_mb: 512,
        uncovered_gaps: [{ start: 14, end: 28 }],
        active_replicas: 1,
      },
    },
    contribute_ram_gb: 12.0,
    contribute_vram_gb: 9.0,
    rayon_num_threads: 8,
    recommended_role: "gap-worker",
    suggested_layers: "14-28",
    rag_max_context_tokens: 2560,
    max_knowledge_gb: 20.0,
    plain_english_summary:
      "Your 2-node cluster (28.0 GB pledged pool) can run 2 Replicas (HA + 2x Concurrency) of Qwen/Qwen2.5-Coder-7B-Instruct [Apache-2.0 | Hugging Face (Verified Official)] for Coding workloads.",
    recommended_models: [
      {
        model_id: "qwen2.5-coder-7b",
        display_name: "Qwen 2.5 Coder 7B",
        provider_id: "huggingface",
        provider_badge: "Hugging Face (Verified Official)",
        trust_tier: "verified_official",
        repo_id: "Qwen/Qwen2.5-Coder-7B-Instruct",
        repo_url: "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct",
        spdx_license: "Apache-2.0",
        architecture: "qwen2",
        execution_mode: "native_slice",
        total_layers: 28,
        weight_gb: 5.2,
        requires_hf_token: false,
        fits_cluster: true,
        nodes_per_replica: 1,
        available_replicas: 2,
        replica_tier_label: "2 Replicas (HA + 2x Concurrency)",
        estimated_tok_per_sec_band: "30-70 tok/s (GPU)",
        summary: "High-efficiency polyglot software engineering and refactoring model.",
        strengths: ["Strong multi-language coding"],
        node_commands: [
          {
            label: "Worker 1 (Seed + Gateway)",
            role: "seed-and-gateway",
            command: "RAYON_NUM_THREADS=8 harmony serve --hf-model Qwen/Qwen2.5-Coder-7B-Instruct --layers auto",
          },
          {
            label: "Worker 2 (Join / Gap)",
            role: "worker",
            command: "RAYON_NUM_THREADS=8 harmony contribute --bootstrap-peers peer-abc-1234@10.0.0.12:7777 --hf-model Qwen/Qwen2.5-Coder-7B-Instruct --layers 14-28",
          },
          {
            label: "HTTP Gateway Only",
            role: "gateway",
            command: "harmony serve --bootstrap-peers peer-abc-1234@10.0.0.12:7777",
          },
        ],
      },
      {
        model_id: "qwen2.5-coder-1.5b",
        display_name: "Qwen 2.5 Coder 1.5B",
        provider_id: "huggingface",
        provider_badge: "Hugging Face (Verified Official)",
        trust_tier: "verified_official",
        repo_id: "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        repo_url: "https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct",
        spdx_license: "Apache-2.0",
        architecture: "qwen2",
        execution_mode: "native_slice",
        total_layers: 28,
        weight_gb: 1.1,
        requires_hf_token: false,
        fits_cluster: true,
        nodes_per_replica: 1,
        available_replicas: 3,
        replica_tier_label: "3 Replicas (High Throughput + Dedicated RAG)",
        estimated_tok_per_sec_band: "30-70 tok/s (GPU)",
        summary: "Lightweight coding model.",
        strengths: ["Fast inference"],
        node_commands: [
          {
            label: "Worker 1 (Seed + Gateway)",
            role: "seed-and-gateway",
            command: "RAYON_NUM_THREADS=8 harmony serve --hf-model Qwen/Qwen2.5-Coder-1.5B-Instruct --layers auto",
          },
        ],
      },
    ],
    endpoints: {
      http_base_url: "http://127.0.0.1:8787",
      chat_completions_url: "http://127.0.0.1:8787/v1/chat/completions",
      models_url: "http://127.0.0.1:8787/v1/models",
      rag_documents_url: "http://127.0.0.1:8787/v1/rag/documents",
      rag_query_url: "http://127.0.0.1:8787/v1/rag/query",
      deep_research_url: "http://127.0.0.1:8787/v1/research/deep",
      a2a_tasks_url: "http://127.0.0.1:8787/v1/a2a/tasks",
      a2a_agent_card_url: "http://127.0.0.1:8787/.well-known/agent.json",
      dashboard_url: "http://127.0.0.1:8787/dashboard",
      mcp_stdio_command: "npx -y @harmony-sovereign/mcp-server",
    },
    ...overrides,
  };
}

describe("SetupWizardController (Phase 3 Red->Green)", () => {
  beforeEach(() => {
    document.body.classList.remove("modal-open");
    mountWizardDom();
    vi.restoreAllMocks();
  });

  it("auto-opens wizard in Simple mode when is_configured === false and toggles body.modal-open on open/Escape/backdrop/close", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(makeRec({ is_configured: false })), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    const controller = new SetupWizardController();
    await controller.initOnBoot();

    const overlay = document.getElementById("setup-wizard-overlay") as HTMLElement;
    const simpleView = document.getElementById("wizard-simple-view") as HTMLElement;
    const detailedView = document.getElementById("wizard-detailed-view") as HTMLElement;
    expect(overlay.classList.contains("show")).toBe(true);
    expect(overlay.getAttribute("aria-hidden")).toBe("false");
    expect(document.body.classList.contains("modal-open")).toBe(true);
    expect(simpleView.hidden).toBe(false);
    expect(detailedView.hidden).toBe(true);

    // Escape closes and unlocks background scroll
    document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    expect(overlay.classList.contains("show")).toBe(false);
    expect(document.body.classList.contains("modal-open")).toBe(false);

    // Reopen via header button -> backdrop click closes and unlocks
    (document.getElementById("open-setup-wizard") as HTMLElement).click();
    expect(document.body.classList.contains("modal-open")).toBe(true);
    overlay.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    expect(overlay.classList.contains("show")).toBe(false);
    expect(document.body.classList.contains("modal-open")).toBe(false);

    // Reopen -> close button unlocks
    (document.getElementById("open-setup-wizard") as HTMLElement).click();
    expect(document.body.classList.contains("modal-open")).toBe(true);
    (document.getElementById("wizard-close") as HTMLElement).click();
    expect(document.body.classList.contains("modal-open")).toBe(false);

    mountWizardDom();
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify(makeRec({ is_configured: true })), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      ),
    );
    const configuredController = new SetupWizardController();
    await configuredController.initOnBoot();
    const closedOverlay = document.getElementById("setup-wizard-overlay") as HTMLElement;
    expect(closedOverlay.classList.contains("show")).toBe(false);
    expect(closedOverlay.getAttribute("aria-hidden")).toBe("true");
    expect(document.body.classList.contains("modal-open")).toBe(false);
  });

  it("re-fetches /v1/swarm/recommend when clicking Coding vs Cyber Security workload cards and updates replica badge (1 Replica, 2 Replicas, 3 Replicas)", async () => {
    const codingRec = makeRec({
      workload: "coding",
      recommended_models: [
        {
          ...makeRec().recommended_models[0]!,
          available_replicas: 1,
          replica_tier_label: "1 Replica (Single Pipeline)",
        },
      ],
    });
    const secRec = makeRec({
      workload: "security",
      recommended_models: [
        {
          ...makeRec().recommended_models[0]!,
          model_id: "foundation-sec-8b",
          display_name: "Foundation-Sec 8B",
          repo_id: "fdtn-ai/Foundation-Sec-8B-Instruct",
          available_replicas: 3,
          replica_tier_label: "3 Replicas (High Throughput + Dedicated RAG)",
        },
      ],
    });

    const fetchMock = vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => {
      const url = String(input);
      if (url.includes("workload=security")) {
        return new Response(JSON.stringify(secRec), { status: 200 });
      }
      if (url.includes("workload=coding")) {
        return new Response(JSON.stringify(codingRec), { status: 200 });
      }
      return new Response(JSON.stringify(makeRec({ is_configured: false })), { status: 200 });
    });
    vi.stubGlobal("fetch", fetchMock);

    const controller = new SetupWizardController();
    await controller.initOnBoot();

    expect((document.getElementById("wizard-capacity-banner") as HTMLElement).textContent).toContain("2 Replicas");

    (document.querySelector('[data-workload="coding"]') as HTMLElement).click();
    await vi.waitFor(() => {
      expect((document.getElementById("wizard-capacity-banner") as HTMLElement).textContent).toContain("1 Replica");
    });

    (document.querySelector('[data-workload="security"]') as HTMLElement).click();
    await vi.waitFor(() => {
      expect((document.getElementById("wizard-capacity-banner") as HTMLElement).textContent).toContain("3 Replicas");
      expect((document.getElementById("wizard-capacity-banner") as HTMLElement).textContent).toContain(
        "fdtn-ai/Foundation-Sec-8B-Instruct",
      );
    });
  });

  it("toggles cleanly between Simple and Detailed views, updates RAM/VRAM sliders, and renders model comparison table + command tabs", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify(makeRec({ is_configured: false })), { status: 200 }),
      ),
    );

    const controller = new SetupWizardController();
    await controller.initOnBoot();

    (document.getElementById("wizard-mode-detailed") as HTMLButtonElement).click();
    expect((document.getElementById("wizard-simple-view") as HTMLElement).hidden).toBe(true);
    expect((document.getElementById("wizard-detailed-view") as HTMLElement).hidden).toBe(false);

    const ramSlider = document.getElementById("wizard-ram-slider") as HTMLInputElement;
    ramSlider.value = "16";
    ramSlider.dispatchEvent(new Event("input"));
    expect((document.getElementById("wizard-ram-value") as HTMLElement).textContent).toContain("16.0 GB");

    const vramSlider = document.getElementById("wizard-vram-slider") as HTMLInputElement;
    vramSlider.value = "8.5";
    vramSlider.dispatchEvent(new Event("input"));
    expect((document.getElementById("wizard-vram-value") as HTMLElement).textContent).toContain("8.5 GB");

    const hwTable = (document.getElementById("wizard-hardware-table") as HTMLElement).textContent ?? "";
    expect(hwTable).toContain("RTX 4070");
    expect(hwTable).toContain("350 MB");
    expect(hwTable).toContain("10.0.0.12");

    const modelsTable = (document.getElementById("wizard-models-table") as HTMLElement).textContent ?? "";
    expect(modelsTable).toContain("Qwen 2.5 Coder 7B");
    expect(modelsTable).toContain("Native Slice");
    expect(modelsTable).toContain("Apache-2.0");
    expect(document.querySelector("#wizard-models-table .wizard-repo-link")).not.toBeNull();
    expect(document.querySelector("#wizard-models-table .replica-status .muted-subtext")).not.toBeNull();
    expect(document.querySelector("#wizard-models-table .wizard-badge-stack .wizard-badge")).not.toBeNull();

    const tabButtons = document.querySelectorAll("#wizard-cmd-tabs button");
    expect(tabButtons.length).toBeGreaterThanOrEqual(2);
    (tabButtons[1] as HTMLButtonElement).click();
    expect((document.getElementById("wizard-cmd-preview") as HTMLElement).textContent).toContain("harmony contribute");

    (document.getElementById("wizard-mode-simple") as HTMLButtonElement).click();
    expect((document.getElementById("wizard-simple-view") as HTMLElement).hidden).toBe(false);
    expect((document.getElementById("wizard-detailed-view") as HTMLElement).hidden).toBe(true);
  });

  it("submits POST /v1/swarm/profile on Apply Recommended Setup and reveals copyable launch commands and OpenAI/RAG/A2A/MCP endpoints", async () => {
    const savedRec = makeRec({
      is_configured: true,
      active_profile: {
        schema_version: 1,
        updated_at_unix_ms: 1730000000000,
        workload: "coding",
        preset: "balanced",
        selected_model_id: "qwen2.5-coder-7b",
        provider_id: "huggingface",
        repo_id: "Qwen/Qwen2.5-Coder-7B-Instruct",
        contribute_ram_gb: 12.0,
        contribute_vram_gb: 9.0,
        rayon_num_threads: 8,
        layers: "14-28",
        rag_max_context_tokens: 2560,
        max_knowledge_gb: 20.0,
        trusted_providers: ["huggingface"],
      },
    });
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input) === "/v1/swarm/profile" && init?.method === "POST") {
        return new Response(JSON.stringify(savedRec), { status: 200 });
      }
      return new Response(JSON.stringify(makeRec({ is_configured: false })), { status: 200 });
    });
    vi.stubGlobal("fetch", fetchMock);

    const controller = new SetupWizardController();
    await controller.initOnBoot();

    (document.getElementById("wizard-apply-setup") as HTMLButtonElement).click();
    (document.getElementById("wizard-toggle-commands") as HTMLButtonElement).click();
    await vi.waitFor(() => {
      const drawer = document.getElementById("wizard-commands-drawer") as HTMLElement;
      expect(drawer.hidden).toBe(false);
      expect((document.getElementById("wizard-cmd-preview") as HTMLElement).textContent).toContain(
        "harmony serve --hf-model Qwen/Qwen2.5-Coder-7B-Instruct",
      );
      const endpoints = document.getElementById("wizard-endpoints-list") as HTMLElement;
      expect(endpoints.textContent).toContain("/v1/chat/completions");
      expect(endpoints.textContent).toContain("/v1/rag/documents");
      expect(endpoints.textContent).toContain("/v1/a2a/tasks");
      expect(endpoints.textContent).toContain("@harmony-sovereign/mcp-server");
    });

    const postCall = fetchMock.mock.calls.find(
      ([url, init]) => String(url) === "/v1/swarm/profile" && init?.method === "POST",
    );
    expect(postCall).toBeDefined();
    const sentBody = JSON.parse(String(postCall?.[1]?.body)) as Record<string, unknown>;
    expect(sentBody.selected_model_id).toBe("qwen2.5-coder-7b");
    expect(sentBody.workload).toBe("coding");
  });
});

  it("falls back to half logical cores in hardware table when physical_cores is 0 and renders optional replica_node_commands", async () => {
    const baseRec = makeRec({ is_configured: false });
    const recWithMissingPhysical = makeRec({
      is_configured: false,
      scan: {
        ...baseRec.scan,
        local_host: {
          ...baseRec.scan.local_host,
          physical_cores: 0,
          logical_cores: 16,
        },
      },
      recommended_models: [
        {
          ...baseRec.recommended_models[0]!,
          node_commands: baseRec.recommended_models[0]!.node_commands.slice(0, 2),
          replica_node_commands: [
            {
              label: "Worker 1 (Seed)",
              role: "seed",
              command: "RAYON_NUM_THREADS=4 harmony --layers auto contribute",
            },
            {
              label: "Worker 2 (Replica)",
              role: "worker",
              command: "RAYON_NUM_THREADS=4 harmony --layers auto contribute",
            },
          ],
        },
      ],
    });
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify(recWithMissingPhysical), { status: 200 }),
      ),
    );

    const controller = new SetupWizardController();
    await controller.initOnBoot();

    const hwTable = (document.getElementById("wizard-hardware-table") as HTMLElement).textContent ?? "";
    expect(hwTable).toContain("8P/16L cores");

    const { resolvePhysicalCores } = await import("../src/dashboard/setup-wizard.js");
    expect(resolvePhysicalCores({ physical_cores: 0, logical_cores: 16 })).toBe(8);
    expect(resolvePhysicalCores({ physical_cores: 16, logical_cores: 8 })).toBe(8);
  });

  it("renders optional HA replica commands in Simple output and Detailed command tabs", async () => {
    const baseRec = makeRec({ is_configured: false });
    const recWithReplicas = makeRec({
      is_configured: true,
      recommended_models: [
        {
          ...baseRec.recommended_models[0]!,
          node_commands: [
            {
              label: "Worker 1 (Seed)",
              role: "seed",
              command: "RAYON_NUM_THREADS=8 harmony --hf-model Qwen/Qwen2.5-Coder-7B-Instruct --layers auto contribute",
            },
            {
              label: "HTTP Gateway Only",
              role: "gateway",
              command: "harmony --hf-model Qwen/Qwen2.5-Coder-7B-Instruct serve --http-listen-addr 127.0.0.1:8787",
            },
          ],
          replica_node_commands: [
            {
              label: "Worker 1 (Seed)",
              role: "seed",
              command: "RAYON_NUM_THREADS=4 harmony --layers auto contribute",
            },
            {
              label: "Worker 2 (Replica)",
              role: "worker",
              command: "RAYON_NUM_THREADS=4 harmony --bootstrap-peers <WORKER_1_PEER_ID>@127.0.0.1:7777 --layers auto contribute",
            },
          ],
        },
      ],
    });
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response(JSON.stringify(recWithReplicas), { status: 200 })),
    );

    const controller = new SetupWizardController();
    await controller.initOnBoot();

    (document.getElementById("wizard-toggle-commands") as HTMLButtonElement).click();
    const drawer = document.getElementById("wizard-commands-drawer") as HTMLElement;
    expect(drawer.hidden).toBe(false);

    (document.getElementById("wizard-mode-detailed") as HTMLButtonElement).click();
    const tabs = Array.from(document.querySelectorAll("#wizard-cmd-tabs button")).map(
      (el) => el.textContent,
    );
    expect(tabs).toContain("HA Replica: Worker 2 (Replica)");
    expect(tabs).toContain("Add New Node (--join)");
  });

  it("syncs previewed CLI commands immediately when clicking use-case cards without calling POST /v1/swarm/profile, shows cluster-secret hint for 0.0.0.0, and formats Linux/macOS vs Windows PowerShell", async () => {
    const codingRec = makeRec({
      is_configured: true,
      workload: "coding",
      active_profile: {
        schema_version: 1,
        updated_at_unix_ms: 1730000000000,
        workload: "coding",
        preset: "balanced",
        selected_model_id: "qwen2.5-coder-7b",
        provider_id: "huggingface",
        repo_id: "Qwen/Qwen2.5-Coder-7B-Instruct",
        contribute_ram_gb: 12,
        contribute_vram_gb: 9,
        rayon_num_threads: 1,
        layers: "auto",
        rag_max_context_tokens: 2560,
        max_knowledge_gb: 20,
        trusted_providers: ["huggingface"],
      },
      recommended_models: [
        {
          ...makeRec().recommended_models[0]!,
          model_id: "qwen2.5-coder-7b",
          repo_id: "Qwen/Qwen2.5-Coder-7B-Instruct",
          node_commands: [
            {
              label: "Worker 1 (Seed)",
              role: "seed",
              command:
                "RAYON_NUM_THREADS=1 harmony --listen-addr 0.0.0.0:7777 --cluster-secret <CLUSTER_SECRET> --hf-model Qwen/Qwen2.5-Coder-7B-Instruct --layers auto contribute",
            },
            {
              label: "HTTP Gateway Only",
              role: "gateway",
              command:
                "harmony --listen-addr 0.0.0.0:7779 --bootstrap-peers <WORKER_1_PEER_ID>@127.0.0.1:7777 --cluster-secret <CLUSTER_SECRET> --hf-model Qwen/Qwen2.5-Coder-7B-Instruct serve --http-listen-addr 127.0.0.1:8787",
            },
          ],
          replica_node_commands: [
            {
              label: "Worker 1 (Seed)",
              role: "seed",
              command:
                "RAYON_NUM_THREADS=1 harmony --listen-addr 0.0.0.0:7777 --cluster-secret <CLUSTER_SECRET> --hf-model Qwen/Qwen2.5-Coder-7B-Instruct --layers auto contribute",
            },
            {
              label: "Worker 2 (Replica)",
              role: "worker",
              command:
                "RAYON_NUM_THREADS=1 harmony --listen-addr 0.0.0.0:7778 --bootstrap-peers <WORKER_1_PEER_ID>@127.0.0.1:7777 --cluster-secret <CLUSTER_SECRET> --hf-model Qwen/Qwen2.5-Coder-7B-Instruct --layers auto contribute",
            },
          ],
        },
      ],
    });
    const secRec = makeRec({
      is_configured: true,
      workload: "security",
      active_profile: codingRec.active_profile,
      recommended_models: [
        {
          ...makeRec().recommended_models[0]!,
          model_id: "foundation-sec-8b",
          display_name: "Foundation-Sec 8B",
          repo_id: "fdtn-ai/Foundation-Sec-8B-Instruct",
          node_commands: [
            {
              label: "Worker 1 (Seed)",
              role: "seed",
              command:
                "RAYON_NUM_THREADS=1 harmony --listen-addr 0.0.0.0:7777 --cluster-secret <CLUSTER_SECRET> --hf-model fdtn-ai/Foundation-Sec-8B-Instruct --layers auto contribute",
            },
          ],
          replica_node_commands: [],
        },
        ...codingRec.recommended_models,
      ],
    });

    const fetchMock = vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => {
      const url = String(input);
      if (url.includes("workload=security")) {
        return new Response(JSON.stringify(secRec), { status: 200 });
      }
      return new Response(JSON.stringify(codingRec), { status: 200 });
    });
    vi.stubGlobal("fetch", fetchMock);

    const controller = new SetupWizardController();
    await controller.initOnBoot();

    (document.getElementById("wizard-toggle-commands") as HTMLButtonElement).click();
    const drawer = document.getElementById("wizard-commands-drawer") as HTMLElement;
    const cmdPreview = document.getElementById("wizard-cmd-preview") as HTMLElement;
    const secretHint = document.getElementById("wizard-secret-hint") as HTMLElement;
    expect(drawer.hidden).toBe(false);
    expect(secretHint.textContent).toContain("export HARMONY_CLUSTER_SECRET=$(openssl rand -hex 32)");
    expect(cmdPreview.textContent).toContain("--cluster-secret <CLUSTER_SECRET>");
    expect(cmdPreview.textContent).toContain("RAYON_NUM_THREADS=1 harmony");

    // Clicking Cyber Security card updates CLI commands immediately WITHOUT POST /v1/swarm/profile
    (document.querySelector('[data-workload="security"]') as HTMLElement).click();
    await vi.waitFor(() => {
      expect(cmdPreview.textContent).toContain("--hf-model fdtn-ai/Foundation-Sec-8B-Instruct");
    });
    expect(fetchMock.mock.calls.some(([, init]) => init?.method === "POST")).toBe(false);

    // Toggle to Windows (PowerShell) -> renders $env:RAYON_NUM_THREADS="1"; harmony.exe ...
    (document.getElementById("wizard-os-windows") as HTMLButtonElement).click();
    expect(cmdPreview.textContent).toContain('$env:RAYON_NUM_THREADS="1"; harmony.exe');
    expect(secretHint.textContent).toContain("$env:HARMONY_CLUSTER_SECRET");

    // Toggle back to Linux / macOS
    (document.getElementById("wizard-os-posix") as HTMLButtonElement).click();
    expect(cmdPreview.textContent).toContain("RAYON_NUM_THREADS=1 harmony");

    const { detectDefaultShellTarget, formatCommandForShell } = await import("../src/dashboard/setup-wizard.js");
    expect(
      formatCommandForShell(
        '$env:RAYON_NUM_THREADS = "4"; .\\target\\release\\harmony.exe --layers auto contribute',
        "posix",
      ),
    ).toBe("RAYON_NUM_THREADS=4 harmony --layers auto contribute");
    expect(
      formatCommandForShell("RAYON_NUM_THREADS=1 harmony --layers auto contribute", "windows"),
    ).toBe('$env:RAYON_NUM_THREADS="1"; harmony.exe --layers auto contribute');

    vi.stubGlobal("navigator", { platform: "Win32", userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64)" });
    expect(detectDefaultShellTarget()).toBe("windows");
  });

describe("SetupWizardModel unit checks", () => {
  it("detects half-open layer coverage completeness, gaps, and overlaps", async () => {
    const { analyzeLayerCoverage } = await import("../src/dashboard/setup-wizard-model.js");

    const full = analyzeLayerCoverage(
      [
        { label: "GTX 1660", start: 0, end: 13, isGpu: true },
        { label: "GTX 1070", start: 13, end: 28, isGpu: true },
      ],
      28,
    );
    expect(full.coveredCount).toBe(28);
    expect(full.missingLayers).toEqual([]);
    expect(full.overlappingLayers).toEqual([]);
    expect(full.isComplete).toBe(true);
    expect(full.slices[0]?.inclusiveLabel).toBe("Layers 0-12 (13 layers)");
    expect(full.slices[0]?.cliFlag).toBe("--layers 0-13");

    const gapped = analyzeLayerCoverage(
      [
        { label: "GTX 1660", start: 0, end: 12, isGpu: true },
        { label: "GTX 1070", start: 13, end: 27, isGpu: true },
      ],
      28,
    );
    expect(gapped.coveredCount).toBe(26);
    expect(gapped.missingLayers).toEqual([12, 27]);
    expect(gapped.isComplete).toBe(false);

    const overlapped = analyzeLayerCoverage(
      [
        { label: "Node A", start: 0, end: 15, isGpu: true },
        { label: "Node B", start: 13, end: 28, isGpu: false },
      ],
      28,
    );
    expect(overlapped.overlappingLayers).toEqual([13, 14]);
    expect(overlapped.isComplete).toBe(false);
  });

  it("generates PowerShell and Bash launcher scripts with CUDA env vars and zero real secrets", async () => {
    const { generateLauncherScript } = await import("../src/dashboard/setup-wizard-model.js");

    const ps = generateLauncherScript({
      shell: "windows",
      command:
        '$env:RAYON_NUM_THREADS="8"; harmony.exe --listen-addr 0.0.0.0:7777 --cluster-secret <CLUSTER_SECRET> --hf-model Qwen/Qwen2.5-Coder-1.5B-Instruct contribute',
      hasGpu: true,
      gpuIndex: 0,
      modelRepoId: "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    });
    expect(ps.filename).toBe("start-harmony-worker.ps1");
    expect(ps.content).toContain('$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"');
    expect(ps.content).toContain('$env:CUDA_VISIBLE_DEVICES = "0"');
    expect(ps.content).toContain("$env:HARMONY_CLUSTER_SECRET");
    expect(ps.content).toContain("<CLUSTER_SECRET>");
    expect(ps.content).not.toMatch(/[0-9a-f]{64}/i);

    const sh = generateLauncherScript({
      shell: "posix",
      command:
        "RAYON_NUM_THREADS=4 harmony --listen-addr 0.0.0.0:7777 --cluster-secret <CLUSTER_SECRET> --hf-model Qwen/Qwen2.5-Coder-1.5B-Instruct contribute",
      hasGpu: true,
      modelRepoId: "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    });
    expect(sh.filename).toBe("start-harmony-worker.sh");
    expect(sh.content.startsWith("#!/usr/bin/env bash")).toBe(true);
    expect(sh.content).toContain('export CUDA_DEVICE_ORDER="PCI_BUS_ID"');
    expect(sh.content).toContain("${HARMONY_CLUSTER_SECRET}");
  });

  it("resolves dynamic base URLs from current origin instead of hardcoded 127.0.0.1:8787", async () => {
    const { resolveDynamicEndpoints } = await import("../src/dashboard/setup-wizard-model.js");
    const rec = makeRec();
    const resolved = resolveDynamicEndpoints(rec.endpoints, null, "https://192.168.1.42:8787");
    expect(resolved.http_base_url).toBe("https://192.168.1.42:8787");
    expect(resolved.chat_completions_url).toBe("https://192.168.1.42:8787/v1/chat/completions");
    expect(resolved.rag_documents_url).toBe("https://192.168.1.42:8787/v1/rag/documents");
  });

  it("computes Dense vs MoE and gpu-only Offload badge states accurately", async () => {
    const { DEFAULT_ENGINE_SETTINGS, getEngineStateBadges } = await import(
      "../src/dashboard/setup-wizard-model.js"
    );
    const denseModel = makeRec().recommended_models[0]!;
    const moeModel = {
      ...denseModel,
      model_id: "qwen3-30b-a3b",
      display_name: "Qwen3 30B A3B",
      repo_id: "Qwen/Qwen3-30B-A3B",
    };

    const denseBadges = getEngineStateBadges(denseModel, DEFAULT_ENGINE_SETTINGS);
    expect(denseBadges.moeIsActive).toBe(false);
    expect(denseBadges.moeBadge).toBe("Armed (no-op for dense model)");
    expect(denseBadges.offloadBadge).toBe("Active");

    const moeGpuOnlyBadges = getEngineStateBadges(moeModel, {
      ...DEFAULT_ENGINE_SETTINGS,
      spilloverPolicy: "gpu-only",
    });
    expect(moeGpuOnlyBadges.moeIsActive).toBe(true);
    expect(moeGpuOnlyBadges.moeBadge).toBe("Active");
    expect(moeGpuOnlyBadges.offloadIsArmedNoOp).toBe(true);
    expect(moeGpuOnlyBadges.offloadBadge).toBe("Armed (no-op with gpu-only)");
  });

  it("renders server-derived model/peer strings safely via textContent without XSS injection", async () => {
    mountWizardDom();
    vi.restoreAllMocks();
    const xssRec = makeRec({
      recommended_models: [
        {
          ...makeRec().recommended_models[0]!,
          display_name: '<img src=x onerror="alert(1)">',
          repo_id: 'org/<script>window.__xss=1</script>',
          repo_url: "javascript:alert(1)",
        },
      ],
    });
    xssRec.scan.mesh.peers = [
      {
        peer_id: "peer-xss-1234",
        listen_addr: "127.0.0.1:7777",
        host_ip: '<script>evil()</script>',
        available_ram_mb: 8192,
        available_vram_mb: 0,
        rtt_ms: 1.5,
        layer_range: { start: 0, end: 28 },
        total_layers: 28,
        advertised_models: [],
      },
    ];
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url.includes("/readyz")) {
          return Promise.resolve(new Response(JSON.stringify({ ready: true }), { status: 200 }));
        }
        return Promise.resolve(
          new Response(JSON.stringify(xssRec), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }),
    );

    const controller = new SetupWizardController();
    await controller.initOnBoot();

    expect(document.querySelectorAll("script, img[src='x']").length).toBe(0);
    const modelsTable = document.getElementById("wizard-models-table") as HTMLElement;
    expect(modelsTable.textContent).toContain('<img src=x onerror="alert(1)">');
    const link = modelsTable.querySelector("a.wizard-repo-link") as HTMLAnchorElement;
    expect(link.getAttribute("href")).toBe("#");
    const hwTable = document.getElementById("wizard-hardware-table") as HTMLElement;
    expect(hwTable.textContent).toContain("<script>evil()</script>");
  });

  it("handles 401 unauthorized by invoking onUnauthorized and prevents double-submit during save", async () => {
    mountWizardDom();
    vi.restoreAllMocks();
    const onUnauthorized = vi.fn();
    let resolveSave!: (res: Response) => void;
    let saveCalls = 0;

    const fetchMock = vi.fn().mockImplementation((url: string, init?: RequestInit) => {
      if (url.includes("/readyz")) {
        return Promise.resolve(new Response(JSON.stringify({ ready: true }), { status: 200 }));
      }
      if (url.includes("/v1/swarm/profile") && init?.method === "POST") {
        saveCalls += 1;
        return new Promise<Response>((resolve) => {
          resolveSave = resolve;
        });
      }
      return Promise.resolve(
        new Response(JSON.stringify(makeRec()), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    const controller = new SetupWizardController({ onUnauthorized });
    await controller.initOnBoot();

    const applyBtn = document.getElementById("wizard-apply-setup") as HTMLButtonElement;
    applyBtn.click();
    expect(applyBtn.disabled).toBe(true);
    applyBtn.click();
    expect(saveCalls).toBe(1);

    resolveSave(new Response(JSON.stringify({ error: { message: "unauthorized" } }), { status: 401 }));
    await new Promise((r) => setTimeout(r, 10));

    expect(applyBtn.disabled).toBe(false);
    expect(onUnauthorized).toHaveBeenCalledTimes(1);
    const statusEl = document.getElementById("wizard-status") as HTMLElement;
    expect(statusEl.textContent).toContain("401");
  });
});

