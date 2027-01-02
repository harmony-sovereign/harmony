import { beforeEach, describe, expect, it, vi } from "vitest";
import { ExponentialBackoffPoller } from "../src/shared/api-client.js";
import type { PeerDetail, SwarmStatus } from "../src/shared/types.js";
import {
  computeRollingThroughputToks,
  type TelemetryHistoryPoint,
  updateRttChart,
  updateThroughputChart,
} from "../src/dashboard/charts.js";
import { updateKpis } from "../src/dashboard/kpi-grid.js";
import {
  computeCoverage,
  formatHostLabel,
  groupPeersByMachine,
  normalizeHostIp,
  renderPipelineTopology,
  resolveWirePrecision,
} from "../src/dashboard/pipeline-topology.js";

function mountDashboardTopologyDom(): void {
  document.body.className = "dashboard-page dashboard-body";
  document.body.innerHTML = `
    <span class="dash-badge ok" id="connection-badge">Live</span>
    <div id="pipeline-meta"></div>
    <div id="pipeline-coverage"></div>
    <div id="pipeline-gaps"></div>
    <svg id="pipeline-svg"></svg>
    <div id="pipeline-machines"></div>
    <div id="node-inspector"></div>
  `;
}

function makePeer(overrides: Partial<PeerDetail>): PeerDetail {
  return {
    peer_id: "peer-default",
    listen_addr: "10.0.0.10:7777",
    host_ip: "10.0.0.10",
    role: "ComputeWorker",
    health_status: "HEALTHY",
    layer_range: { start: 0, end: 14 },
    rtt_ms: 1.5,
    forward_steps: 10,
    forwarded_tokens: 100,
    verified_tokens: 100,
    active_sessions: 1,
    queue_depth: 0,
    cpu_load_pct: 25,
    ram_used_mb: 1024,
    kv_quant_mode: "turboquant",
    kv_compression_ratio: 4.8,
    kv_saved_bytes: 32768,
    audit_rate: 0.05,
    rag_documents: 0,
    rag_chunks: 0,
    layer_count: 14,
    execution_mode: "TensorSlice",
    token_input: false,
    quantization_capable: true,
    available_ram_mb: 16384,
    available_vram_mb: 0,
    compute_score: 80,
    uptime_pct: 100,
    answers_subqueries: false,
    vocab_fingerprint: 1,
    total_layers: 28,
    advertised_models: ["qwen2.5"],
    specialization: "Balanced",
    advertised_adapters: [],
    ...overrides,
  };
}

describe("Dashboard Topology & ExponentialBackoffPoller (Phase 8 Red->Green)", () => {
  beforeEach(() => {
    mountDashboardTopologyDom();
    vi.restoreAllMocks();
  });

  it("groups peers by machine, colors FP16/INT8/INT4 edges, animates SVG pulse, and updates inspector on click", () => {
    const p0 = makePeer({
      peer_id: "stage0-lan-fp16",
      listen_addr: "10.0.0.10:7777",
      host_ip: "10.0.0.10",
      layer_range: { start: 0, end: 14 },
      rtt_ms: 1.4,
      token_input: true,
      quantization_capable: false,
      available_vram_mb: 8192,
      specialization: "PrefillHeavy",
      advertised_adapters: ["sql-lora"],
    });
    const p1 = makePeer({
      peer_id: "stage1-wan-int4",
      listen_addr: "10.0.0.20:7777",
      host_ip: "10.0.0.20",
      health_status: "DEGRADED",
      layer_range: { start: 14, end: 28 },
      rtt_ms: 32.0,
      rag_documents: 2,
      rag_chunks: 6,
      specialization: "DecodeHeavy",
    });
    const p2 = makePeer({
      peer_id: "stage0-lan-standby",
      listen_addr: "10.0.0.10:7778",
      host_ip: "10.0.0.10",
      role: "Hybrid",
      layer_range: { start: 0, end: 14 },
      rtt_ms: 1.8,
      available_ram_mb: 8192,
    });
    const status: SwarmStatus = {
      peer_id: "gw-peer-0001",
      known_peers: 3,
      mesh_peers: 3,
      model_count: 1,
      total_layers: 28,
      models: ["qwen2.5"],
      verified_tokens_total: 120,
      requests_total: 4,
      failovers_total: 0,
      active_kv_sessions: 1,
      tokens_per_second: 24.5,
      kv_quant_mode: "turboquant",
      kv_compression_ratio: 4.82,
      kv_saved_bytes: 65536,
      cache_hit: "none",
      cache_hits_total: { exact: 0, semantic: 0, none: 4 },
      early_exit_layer: null,
      early_exits_total: 0,
      active_adapter: null,
      available_adapters: [],
      rag_route_peers: [],
      rag_silos: 1,
      indexed_documents: 2,
      indexed_chunks: 6,
      rag_route_top_peers: 3,
      rag_max_context_tokens: 1500,
      cluster_auth_enabled: true,
      api_auth_enabled: true,
      allowed_peers_count: 3,
      audit_rate: 0.05,
      queue_tier: "contributor",
      status_generated_unix_ms: 1730000000000,
      layer_coverage: { covered_layers: 28, coverage_ratio: 1 },
      stages: [
        { stage_index: 0, peer_id: p0.peer_id, layer_range: p0.layer_range, status: "HEALTHY", rtt_ms: p0.rtt_ms, forward_steps: 12 },
        { stage_index: 1, peer_id: p1.peer_id, layer_range: p1.layer_range, status: "DEGRADED", rtt_ms: p1.rtt_ms, forward_steps: 12 },
      ],
      local_model: null,
      peers: [p0, p1, p2],
    };

    const groups = groupPeersByMachine(status.peers);
    expect(groups).toHaveLength(2);
    expect(groups[0]?.hostIp).toBe("10.0.0.10");
    expect(groups[0]?.peers).toHaveLength(2);
    expect(groups[0]?.totalRamMb).toBe(24576);
    expect(groups[0]?.totalVramMb).toBe(8192);

    expect(resolveWirePrecision(p0).precision).toBe("FP16");
    expect(resolveWirePrecision(p1).precision).toBe("INT4");
    expect(resolveWirePrecision(p2).precision).toBe("INT8");

    let selected: string | null = null;
    const coverage = computeCoverage(status);
    renderPipelineTopology(status, coverage, {
      peerCounters: new Map(),
      prevForwards: new Map(),
      selectedPeerId: selected,
      onSelect: (pid) => {
        selected = pid;
      },
    });

    const svgHtml = (document.getElementById("pipeline-svg") as HTMLElement).innerHTML;
    expect(svgHtml).toContain("pulse-edge");
    expect(svgHtml).toContain("FP16");
    expect(svgHtml).toContain("INT4");

    (document.querySelector('[data-peer-id="stage1-wan-int4"].stage') as HTMLElement).click();
    expect(selected).toBe("stage1-wan-int4");
    expect((document.getElementById("node-inspector") as HTMLElement).textContent).toContain("stage1-wan-int4");
  });

  it("transitions Live -> Reconnecting with exponential backoff and never surfaces raw Failed to fetch", async () => {
    const badge = document.getElementById("connection-badge") as HTMLElement;
    let calls = 0;
    const poller = new ExponentialBackoffPoller(
      async () => {
        calls += 1;
        if (calls <= 2) {
          throw new TypeError("Failed to fetch");
        }
      },
      (live, detail) => {
        badge.className = live ? "dash-badge ok" : "dash-badge warn";
        badge.textContent = live ? "Live" : detail ? `Reconnecting (${detail})` : "Reconnecting";
      },
      undefined,
      1500,
      15000,
    );

    await poller.runOnce();
    expect(badge.textContent).toBe("Reconnecting (retry #1)");
    expect(poller.nextDelayMs()).toBe(1500);
    await poller.runOnce();
    expect(badge.textContent).toBe("Reconnecting (retry #2)");
    expect(poller.nextDelayMs()).toBe(3000);
    await poller.runOnce();
    expect(badge.textContent).toBe("Live");
    expect(poller.nextDelayMs()).toBe(1500);
    expect(document.body.textContent ?? "").not.toContain("Failed to fetch");
    poller.pause();
  });

  it("displays total active cluster nodes consistently in Healthy Mesh Peers KPI card", () => {
    const kpisEl = document.createElement("section");
    document.body.appendChild(kpisEl);

    const localNode = makePeer({
      peer_id: "gw-local-0",
      listen_addr: "0.0.0.0:7777",
      host_ip: "0.0.0.0",
      layer_range: { start: 0, end: 18 },
    });
    const remoteNode = makePeer({
      peer_id: "worker-remote-1",
      listen_addr: "127.0.0.1:7779",
      host_ip: "127.0.0.1",
      layer_range: { start: 18, end: 28 },
    });

    const baseStatus: SwarmStatus = {
      peer_id: "gw-local-0",
      known_peers: 2,
      mesh_peers: 1,
      model_count: 1,
      total_layers: 28,
      models: ["qwen2.5"],
      verified_tokens_total: 42,
      requests_total: 2,
      failovers_total: 0,
      active_kv_sessions: 1,
      tokens_per_second: 18.5,
      kv_quant_mode: "turboquant",
      kv_compression_ratio: 4.8,
      kv_saved_bytes: 16384,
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
      queue_tier: "contributor",
      status_generated_unix_ms: 1730000000000,
      layer_coverage: { covered_layers: 28, coverage_ratio: 1 },
      stages: [
        { stage_index: 0, peer_id: "gw-local-0", layer_range: { start: 0, end: 18 }, status: "HEALTHY", rtt_ms: 0.1, forward_steps: 4 },
        { stage_index: 1, peer_id: "worker-remote-1", layer_range: { start: 18, end: 28 }, status: "HEALTHY", rtt_ms: 0.8, forward_steps: 4 },
      ],
      local_model: null,
      peers: [localNode, remoteNode],
    };

    const emptyMetrics = { help: {}, type: {}, samples: [] };
    updateKpis(kpisEl, baseStatus, emptyMetrics, 18.5, computeCoverage(baseStatus));
    expect(kpisEl.textContent).toContain("2 / 2");
    expect(kpisEl.textContent).toContain("2 CPU");
    expect(kpisEl.textContent).not.toContain("1 mesh / 2 known");

    const singleStatus: SwarmStatus = {
      ...baseStatus,
      known_peers: 1,
      mesh_peers: 0,
      peers: [localNode],
      stages: [baseStatus.stages[0]!],
    };
    updateKpis(kpisEl, singleStatus, emptyMetrics, 0, computeCoverage(singleStatus));
    expect(kpisEl.textContent).toContain("1 / 1");
    expect(kpisEl.textContent).toContain("1 CPU");
    expect(kpisEl.textContent).not.toContain("NO MESH");

    const degradedStatus: SwarmStatus = {
      ...baseStatus,
      known_peers: 1,
      peers: [localNode, { ...remoteNode, health_status: "DEGRADED" }],
    };
    updateKpis(kpisEl, degradedStatus, emptyMetrics, 0, computeCoverage(degradedStatus));
    expect(kpisEl.textContent).toContain("1 / 2");

    const emptyStatus: SwarmStatus = {
      ...baseStatus,
      known_peers: 0,
      mesh_peers: 0,
      peers: [],
      stages: [],
    };
    updateKpis(kpisEl, emptyStatus, emptyMetrics, 0, computeCoverage(emptyStatus));
    expect(kpisEl.textContent).toContain("0 / 0");
    expect(kpisEl.textContent).toContain("No workers yet");
  });

  it("normalizes 0.0.0.0, 127.0.0.1, and ::1 into Local Host (127.0.0.1) while keeping LAN/WAN hosts separate", () => {
    expect(normalizeHostIp("0.0.0.0")).toBe("127.0.0.1");
    expect(normalizeHostIp("::1")).toBe("127.0.0.1");
    expect(normalizeHostIp("[::]")).toBe("127.0.0.1");
    expect(normalizeHostIp("localhost")).toBe("127.0.0.1");
    expect(normalizeHostIp("10.0.0.42")).toBe("10.0.0.42");
    expect(formatHostLabel("127.0.0.1")).toBe("Local host (127.0.0.1)");
    expect(formatHostLabel("10.0.0.42")).toBe("Host 10.0.0.42");

    const gw = makePeer({
      peer_id: "gw-wildcard",
      listen_addr: "0.0.0.0:7777",
      host_ip: "0.0.0.0",
      layer_range: { start: 0, end: 18 },
      available_ram_mb: 8192,
    });
    const localWorker = makePeer({
      peer_id: "worker-loopback",
      listen_addr: "127.0.0.1:7779",
      host_ip: "127.0.0.1",
      layer_range: { start: 18, end: 28 },
      available_ram_mb: 8192,
    });
    const localV6Worker = makePeer({
      peer_id: "worker-v6-loopback",
      listen_addr: "[::1]:7780",
      host_ip: "unknown",
      layer_range: { start: 0, end: 0 },
      available_ram_mb: 4096,
    });
    const lanWorker = makePeer({
      peer_id: "worker-lan",
      listen_addr: "192.168.1.44:7777",
      host_ip: "192.168.1.44",
      layer_range: { start: 18, end: 28 },
      available_ram_mb: 16384,
    });

    const groups = groupPeersByMachine([gw, localWorker, localV6Worker, lanWorker]);
    expect(groups).toHaveLength(2);
    expect(groups[0]?.hostIp).toBe("127.0.0.1");
    expect(groups[0]?.peers).toHaveLength(3);
    expect(groups[1]?.hostIp).toBe("192.168.1.44");
    expect(groups[1]?.peers).toHaveLength(1);

    const status: SwarmStatus = {
      peer_id: "gw-wildcard",
      known_peers: 4,
      mesh_peers: 3,
      model_count: 1,
      total_layers: 28,
      models: ["qwen2.5"],
      verified_tokens_total: 10,
      requests_total: 1,
      failovers_total: 0,
      active_kv_sessions: 1,
      tokens_per_second: 12,
      kv_quant_mode: "turboquant",
      kv_compression_ratio: 4.8,
      kv_saved_bytes: 1024,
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
      queue_tier: "contributor",
      status_generated_unix_ms: 1730000000000,
      layer_coverage: { covered_layers: 28, coverage_ratio: 1 },
      stages: [],
      local_model: null,
      peers: [gw, localWorker, localV6Worker, lanWorker],
    };

    renderPipelineTopology(status, computeCoverage(status), {
      peerCounters: new Map(),
      prevForwards: new Map(),
      selectedPeerId: null,
      onSelect: () => {},
    });

    const machinesHtml = (document.getElementById("pipeline-machines") as HTMLElement).innerHTML;
    expect(machinesHtml).toContain("Local host (127.0.0.1)");
    expect(machinesHtml).toContain("3 nodes");
    expect(machinesHtml).toContain("Host 192.168.1.44");
    expect(machinesHtml).not.toContain("Host 0.0.0.0");
  });

  it("excludes local in-process peer from QUIC RTT line chart and scales cleanly to remote RTTs", () => {
    const rttSvg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    rttSvg.id = "rtt-chart";
    const rttLegend = document.createElement("div");
    rttLegend.id = "rtt-legend";
    const kpisEl = document.createElement("section");
    document.body.append(rttSvg, rttLegend, kpisEl);

    const localPeer = makePeer({
      peer_id: "8d0f84de00001111",
      is_local: true,
      rtt_ms: null,
      layer_range: { start: 0, end: 18 },
    });
    const remotePeer = makePeer({
      peer_id: "7a20b9c300002222",
      is_local: false,
      rtt_ms: 0.42,
      layer_range: { start: 18, end: 28 },
    });
    const status: SwarmStatus = {
      peer_id: localPeer.peer_id,
      known_peers: 2,
      mesh_peers: 1,
      model_count: 1,
      total_layers: 28,
      models: ["qwen2.5"],
      verified_tokens_total: 40,
      requests_total: 1,
      failovers_total: 0,
      active_kv_sessions: 1,
      tokens_per_second: 12.0,
      kv_quant_mode: "turboquant",
      kv_compression_ratio: 4.8,
      kv_saved_bytes: 1024,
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
      queue_tier: "contributor",
      status_generated_unix_ms: 1730000000000,
      layer_coverage: { covered_layers: 28, coverage_ratio: 1 },
      stages: [],
      local_model: null,
      peers: [localPeer, remotePeer],
    };

    const history: TelemetryHistoryPoint[] = [
      { at: 1000, totalVerified: 10, tokPerSec: 10, kvSessions: 1, rttByPeer: { [remotePeer.peer_id]: 0.38 } },
      { at: 2500, totalVerified: 25, tokPerSec: 10, kvSessions: 1, rttByPeer: { [remotePeer.peer_id]: 0.42 } },
    ];

    updateRttChart(status, history, new Set());

    expect(rttSvg.querySelector(`[data-series="${localPeer.peer_id}"]`)).toBeNull();
    expect(rttSvg.querySelector(`[data-series="${remotePeer.peer_id}"]`)).not.toBeNull();
    expect(rttLegend.textContent).toContain("8d0f84de [0, 18) in-process");
    expect(rttLegend.textContent).toContain("7a20b9c3 [18, 28) 0.4 ms");
    expect(rttSvg.textContent).toContain("0.5");

    updateKpis(kpisEl, status, { help: {}, type: {}, samples: [] }, 12.0, computeCoverage(status));
    expect(kpisEl.textContent).toContain("0.4 ms");
  });

  it("renders dual-scale Y-axes on Throughput And KV Sessions so kv=1 is not pinned to the top border", () => {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.id = "throughput-chart";
    const legend = document.createElement("div");
    legend.id = "throughput-legend";
    document.body.append(svg, legend);

    const history: TelemetryHistoryPoint[] = [
      { at: 1000, totalVerified: 10, tokPerSec: 1.5, kvSessions: 1, rttByPeer: {} },
      { at: 2500, totalVerified: 25, tokPerSec: 10.0, kvSessions: 1, rttByPeer: {} },
    ];
    updateThroughputChart(history);

    expect(svg.textContent).toContain("12.0");
    const rightTicks = Array.from(svg.querySelectorAll('text[text-anchor="end"]')).map((t) => t.textContent);
    expect(rightTicks).toEqual(["4", "3", "2", "1", "0"]);

    const kvPath = svg.querySelector('path[data-series="kv"]')?.getAttribute("d") ?? "";
    expect(kvPath).toContain(",130");
    expect(legend.textContent).toContain("Throughput 10.0 tok/s");
    expect(legend.textContent).toContain("KV sessions 1");
  });

  it("smooths Live Token Throughput over a 5-second rolling window without snapping to 0.00 between polls", () => {
    const history: TelemetryHistoryPoint[] = [];
    const r0 = computeRollingThroughputToks(history, 0, 0, 0);
    expect(r0).toBe(0);
    history.push({ at: 0, totalVerified: 0, tokPerSec: r0, kvSessions: 0, rttByPeer: {} });

    const r1 = computeRollingThroughputToks(history, 1500, 30, 0);
    expect(r1).toBeCloseTo(20.0, 4);
    history.push({ at: 1500, totalVerified: 30, tokPerSec: r1, kvSessions: 1, rttByPeer: {} });

    const r2 = computeRollingThroughputToks(history, 3000, 30, 0);
    expect(r2).toBeCloseTo(10.0, 4);
    history.push({ at: 3000, totalVerified: 30, tokPerSec: r2, kvSessions: 1, rttByPeer: {} });

    const r3 = computeRollingThroughputToks(history, 4500, 30, 0);
    expect(r3).toBeCloseTo(30 / 4.5, 4);
    history.push({ at: 4500, totalVerified: 30, tokPerSec: r3, kvSessions: 1, rttByPeer: {} });

    const r4 = computeRollingThroughputToks(history, 6000, 30, 0);
    expect(r4).toBe(0);
  });

  it("displays steps/s alongside fwd for intermediate pipeline stages instead of verified=0 and 0.0 tok/s", () => {
    const intermediatePeer = makePeer({
      peer_id: "8d0f84de00001111",
      layer_range: { start: 0, end: 18 },
      forward_steps: 100,
      verified_tokens: 0,
      rtt_ms: null,
    });
    const exitPeer = makePeer({
      peer_id: "7a20b9c300002222",
      layer_range: { start: 18, end: 28 },
      forward_steps: 100,
      verified_tokens: 40,
      rtt_ms: 0.45,
    });

    const status: SwarmStatus = {
      peer_id: intermediatePeer.peer_id,
      known_peers: 2,
      mesh_peers: 1,
      model_count: 1,
      total_layers: 28,
      models: ["qwen2.5"],
      verified_tokens_total: 40,
      requests_total: 1,
      failovers_total: 0,
      active_kv_sessions: 1,
      tokens_per_second: 10,
      kv_quant_mode: "turboquant",
      kv_compression_ratio: 4.8,
      kv_saved_bytes: 1024,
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
      queue_tier: "contributor",
      status_generated_unix_ms: 1730000000000,
      layer_coverage: { covered_layers: 28, coverage_ratio: 1 },
      stages: [],
      local_model: null,
      peers: [intermediatePeer, exitPeer],
    };

    const now = Date.now();
    const peerCounters = new Map();
    peerCounters.set(intermediatePeer.peer_id, { tokens: 0, steps: 90, at: now - 1000 });
    peerCounters.set(exitPeer.peer_id, { tokens: 20, steps: 90, at: now - 1000 });

    renderPipelineTopology(status, computeCoverage(status), {
      peerCounters,
      prevForwards: new Map(),
      selectedPeerId: intermediatePeer.peer_id,
      onSelect: () => {},
    });

    const stage0El = document.querySelector(`[data-peer-id="${intermediatePeer.peer_id}"].stage`) as HTMLElement;
    const stage1El = document.querySelector(`[data-peer-id="${exitPeer.peer_id}"].stage`) as HTMLElement;
    expect(stage0El.textContent).toContain("fwd 100");
    expect(stage0El.textContent).toContain("steps/s");
    expect(stage0El.textContent).not.toContain("verified=0");
    expect(stage0El.textContent).not.toContain("tok/s");

    expect(stage1El.textContent).toContain("fwd 100");
    expect(stage1El.textContent).toContain("tok/s");

    const inspectorEl = document.getElementById("node-inspector") as HTMLElement;
    expect(inspectorEl.textContent).toContain("stage=intermediate");
    expect(inspectorEl.textContent).not.toContain("verified=0");
  });

  it("renders exact overlapping_layer_count (28), per-process RSS vs pledge, standby_reason_code, and per-hop wire codec labels", () => {
    const kpisEl = document.createElement("div");
    kpisEl.id = "kpis";
    const summaryEl = document.createElement("div");
    summaryEl.id = "cluster-summary-line";
    document.body.append(kpisEl, summaryEl);

    const stage0 = makePeer({
      peer_id: "9b9b336f-gpu",
      listen_addr: "192.168.0.180:7777",
      host_ip: "192.168.0.180",
      layer_range: { start: 0, end: 28 },
      token_input: true,
      quantization_capable: true,
      rtt_ms: 4.0,
      available_ram_mb: 8192,
      available_vram_mb: 7842,
      ram_used_mb: 30086,
      // Extended telemetry fields from H4 /v1/swarm/status
      ...({
        process_rss_mb: 3120,
        process_commit_mb: 4200,
        host_ram_used_mb: 30086,
        host_ram_total_mb: 32768,
        outbound_wire_dtype: "f16",
        inbound_wire_dtype: null,
      } as Partial<PeerDetail>),
    });
    const stage1 = makePeer({
      peer_id: "cf646c70-gpu",
      listen_addr: "192.168.0.180:7778",
      host_ip: "192.168.0.180",
      layer_range: { start: 28, end: 48 },
      token_input: false,
      quantization_capable: true,
      rtt_ms: 4.0,
      available_ram_mb: 8192,
      available_vram_mb: 7842,
      ram_used_mb: 30089,
      ...({
        process_rss_mb: 2950,
        process_commit_mb: 3800,
        host_ram_used_mb: 30089,
        host_ram_total_mb: 32768,
        outbound_wire_dtype: "int8_per_token",
        inbound_wire_dtype: "f16",
      } as Partial<PeerDetail>),
    });
    const standbyCpu = makePeer({
      peer_id: "7e2501be-cpu",
      listen_addr: "192.168.0.151:7777",
      host_ip: "192.168.0.151",
      layer_range: { start: 0, end: 28 },
      token_input: true,
      quantization_capable: true,
      rtt_ms: 0.9,
      available_ram_mb: 7364,
      available_vram_mb: 0,
      ram_used_mb: 8623,
      ...({
        process_rss_mb: 410,
        process_commit_mb: 512,
        host_ram_used_mb: 8623,
        host_ram_total_mb: 16384,
        standby_reason_code: "overlap_conflict",
      } as Partial<PeerDetail>),
    });

    const status: SwarmStatus = {
      peer_id: "gw-peer",
      known_peers: 3,
      mesh_peers: 3,
      model_count: 1,
      total_layers: 48,
      models: ["qwen3-30b-a3b"],
      verified_tokens_total: 50,
      requests_total: 1,
      failovers_total: 0,
      active_kv_sessions: 1,
      tokens_per_second: 14.0,
      kv_quant_mode: "turboquant",
      kv_compression_ratio: 4.9,
      kv_saved_bytes: 1024,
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
      allowed_peers_count: 3,
      audit_rate: 0.05,
      queue_tier: "contributor",
      status_generated_unix_ms: 1730000000000,
      layer_coverage: { covered_layers: 48, coverage_ratio: 1 },
      stages: [
        { stage_index: 0, peer_id: stage0.peer_id, layer_range: stage0.layer_range, status: "HEALTHY", rtt_ms: 4.0, forward_steps: 5 },
        { stage_index: 1, peer_id: stage1.peer_id, layer_range: stage1.layer_range, status: "HEALTHY", rtt_ms: 4.0, forward_steps: 5 },
      ],
      local_model: null,
      peers: [stage0, stage1, standbyCpu],
      ...({
        planner_objective: "latency",
        overlapping_layer_count: 28,
      } as Partial<SwarmStatus>),
    };

    const coverage = computeCoverage(status);
    updateKpis(kpisEl, status, { help: {}, type: {}, samples: [] }, 14.0, coverage);
    expect(kpisEl.textContent).toContain("Overlap on 28 layer(s)");
    expect(kpisEl.textContent).not.toContain("Overlap on 1 layer(s)");

    // groupPeersByMachine uses host_ram_total_mb instead of double-counting co-located workers.
    const groups = groupPeersByMachine(status.peers);
    const winGroup = groups.find((g) => g.hostIp === "192.168.0.180");
    expect(winGroup?.totalRamMb).toBe(32768);

    // resolveWirePrecision does not force FP16 solely due to token_input when quantization_capable=true.
    expect(resolveWirePrecision(makePeer({ token_input: true, quantization_capable: true, rtt_ms: 1.0 })).precision).toBe("INT8");
    expect(resolveWirePrecision(stage0, "outbound").precision).toBe("FP16");
    expect(resolveWirePrecision(stage1, "outbound").precision).toBe("INT8");

    renderPipelineTopology(status, coverage, {
      peerCounters: new Map(),
      prevForwards: new Map(),
      selectedPeerId: standbyCpu.peer_id,
      onSelect: () => {},
    });

    const stage0Card = document.querySelector(`[data-peer-id="${stage0.peer_id}"].stage`) as HTMLElement;
    expect(stage0Card.textContent).toContain("RAM 3120/8192 MB");
    expect(stage0Card.textContent).not.toContain("30086");

    const svgHtml = (document.getElementById("pipeline-svg") as HTMLElement).innerHTML;
    expect(svgHtml).toContain("FP16");
    expect(svgHtml).toContain("INT8");

    const inspectorEl = document.getElementById("node-inspector") as HTMLElement;
    expect(inspectorEl.textContent).toContain("standby=overlap_conflict");
    expect(inspectorEl.textContent).toContain("ram=410/7364 MB");
  });
});