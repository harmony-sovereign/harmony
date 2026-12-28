import { afterEach, describe, expect, it, vi } from "vitest";
import { computeCoverage, renderPipelineTopology } from "../src/dashboard/pipeline-topology.js";
import { RawDataController } from "../src/dashboard/raw-data-view.js";
import { ApiError } from "../src/shared/api-client.js";
import { applyThemePreference, getStoredThemePreference, initThemeSwitcher } from "../src/shared/theme.js";
import type { PeerDetail, SwarmStatus } from "../src/shared/types.js";

function makePeer(peerId: string, start: number, end: number): PeerDetail {
  return {
    peer_id: peerId,
    listen_addr: "127.0.0.1:7777",
    host_ip: "127.0.0.1",
    role: "Worker",
    health_status: "HEALTHY",
    layer_range: { start, end },
    rtt_ms: 1.2,
    forward_steps: 0,
    forwarded_tokens: 0,
    verified_tokens: 0,
    active_sessions: 0,
    queue_depth: 0,
    cpu_load_pct: 5,
    ram_used_mb: 512,
    kv_quant_mode: "auto",
    kv_compression_ratio: 1,
    kv_saved_bytes: 0,
    audit_rate: 0.05,
    rag_documents: 0,
    rag_chunks: 0,
    layer_count: Math.max(0, end - start),
    execution_mode: "TensorSlice",
    token_input: false,
    quantization_capable: true,
    available_ram_mb: 8192,
    available_vram_mb: 8192,
    compute_score: 100,
    uptime_pct: 100,
    answers_subqueries: true,
    vocab_fingerprint: 1,
    total_layers: 28,
    advertised_models: ["qwen2.5"],
    specialization: "Balanced",
    advertised_adapters: [],
  };
}

function makeStatus(peers: PeerDetail[]): SwarmStatus {
  return {
    peer_id: "gw-1",
    known_peers: peers.length,
    mesh_peers: peers.length,
    model_count: 1,
    total_layers: 28,
    models: ["qwen2.5"],
    verified_tokens_total: 0,
    requests_total: 0,
    failovers_total: 0,
    active_kv_sessions: 0,
    tokens_per_second: 0,
    kv_quant_mode: "auto",
    kv_compression_ratio: 1,
    kv_saved_bytes: 0,
    cache_hit: "none",
    early_exit_layer: null,
    active_adapter: null,
    rag_route_peers: [],
    rag_silos: 0,
    indexed_documents: 0,
    indexed_chunks: 0,
    rag_route_top_peers: 3,
    rag_max_context_tokens: 1500,
    cluster_auth_enabled: false,
    api_auth_enabled: false,
    allowed_peers_count: 0,
    audit_rate: 0.05,
    queue_tier: "consumer",
    status_generated_unix_ms: Date.now(),
    layer_coverage: { covered_layers: 0, coverage_ratio: 0 },
    stages: [],
    local_model: null,
    peers,
  };
}

describe("Redesign features: half-open layer coverage, Raw Data view, and theme persistence", () => {
  afterEach(() => {
    document.body.innerHTML = "";
    localStorage.clear();
    document.documentElement.removeAttribute("data-theme");
    document.documentElement.removeAttribute("data-theme-pref");
    vi.restoreAllMocks();
  });

  it("detects half-open [start, end) overlaps, missing gaps, and clean 28/28 coverage", () => {
    const overlapStatus = makeStatus([makePeer("p1", 0, 8), makePeer("p2", 0, 13)]);
    const ov = computeCoverage(overlapStatus);
    expect(ov.overlaps).toEqual([{ start: 0, end: 8 }]);
    expect(ov.gaps).toEqual([{ start: 13, end: 28 }]);

    const gapStatus = makeStatus([makePeer("p1", 0, 12), makePeer("p2", 13, 28)]);
    const gp = computeCoverage(gapStatus);
    expect(gp.overlaps).toEqual([]);
    expect(gp.gaps).toEqual([{ start: 12, end: 13 }]);
    expect(gp.covered).toBe(27);

    const cleanStatus = makeStatus([makePeer("p1", 0, 13), makePeer("p2", 13, 28)]);
    const cl = computeCoverage(cleanStatus);
    expect(cl.overlaps).toEqual([]);
    expect(cl.gaps).toEqual([]);
    expect(cl.covered).toBe(28);
    expect(cl.ratio).toBe(1);

    document.body.innerHTML = `
      <div id="pipeline-meta"></div>
      <div id="pipeline-coverage"></div>
      <div id="pipeline-gaps"></div>
      <svg id="pipeline-svg"></svg>
      <div id="pipeline-machines"></div>
      <div id="node-inspector"></div>
    `;
    renderPipelineTopology(overlapStatus, ov, {
      peerCounters: new Map(),
      prevForwards: new Map(),
      selectedPeerId: null,
      onSelect: () => {},
    });
    expect(document.getElementById("pipeline-gaps")?.textContent).toContain("layers 0 to 7");
    expect(document.getElementById("pipeline-gaps")?.textContent).toContain("Missing layers 13 to 27");
  });

  it("renders authenticated Raw Data JSON/metrics and prompts for Access on 401", async () => {
    document.body.innerHTML = `
      <div id="view-telemetry"></div>
      <div id="view-raw" hidden>
        <button id="raw-source-json" class="active"></button>
        <button id="raw-source-prom"></button>
        <button id="raw-format-pretty" class="active"></button>
        <button id="raw-format-raw"></button>
        <button id="raw-refresh-btn"></button>
        <button id="raw-copy-btn"></button>
        <button id="raw-download-btn"></button>
        <div id="raw-auth-prompt" hidden><button id="raw-open-access-btn"></button></div>
        <pre id="raw-output"></pre>
      </div>
      <button id="nav-tab-telemetry" class="active"></button>
      <button id="nav-tab-raw"></button>
    `;

    let failAuth = false;
    const onOpenAccess = vi.fn();
    const ctrl = new RawDataController({
      fetchStatus: async () => {
        if (failAuth) throw new ApiError("Unauthorized", 401);
        return { known_peers: 2, total_layers: 28 };
      },
      fetchMetrics: async () => "# HELP harmony_total_layers Total\nharmony_total_layers 28\n",
      onOpenAccess,
    });

    ctrl.showView("raw");
    await vi.waitFor(() => {
      expect(document.getElementById("raw-output")?.textContent).toContain('"known_peers": 2');
    });
    expect(document.getElementById("raw-auth-prompt")?.hidden).toBe(true);

    document.getElementById("raw-source-prom")?.click();
    await vi.waitFor(() => {
      expect(document.getElementById("raw-output")?.textContent).toContain("harmony_total_layers 28");
    });

    failAuth = true;
    document.getElementById("raw-source-json")?.click();
    await vi.waitFor(() => {
      expect(document.getElementById("raw-auth-prompt")?.hidden).toBe(false);
    });
    document.getElementById("raw-open-access-btn")?.click();
    expect(onOpenAccess).toHaveBeenCalledTimes(1);
  });

  it("persists Dark / Light / System theme preference and honors prefers-color-scheme", () => {
    document.body.innerHTML = `
      <button data-theme-option="dark"></button>
      <button data-theme-option="light"></button>
      <button data-theme-option="system"></button>
    `;

    Object.defineProperty(window, "matchMedia", {
      writable: true,
      value: vi.fn().mockImplementation((query: string) => ({
        matches: query.includes("light"),
        media: query,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      })),
    });

    initThemeSwitcher(document);
    expect(getStoredThemePreference()).toBe("dark");
    expect(document.documentElement.getAttribute("data-theme")).toBe("dark");

    document.querySelector<HTMLButtonElement>('[data-theme-option="light"]')?.click();
    expect(localStorage.getItem("harmony.theme")).toBe("light");
    expect(document.documentElement.getAttribute("data-theme")).toBe("light");

    document.querySelector<HTMLButtonElement>('[data-theme-option="system"]')?.click();
    expect(localStorage.getItem("harmony.theme")).toBe("system");
    expect(document.documentElement.getAttribute("data-theme")).toBe("light");

    expect(applyThemePreference("dark")).toBe("dark");
  });
});
