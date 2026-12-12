import { normalizeHealthStatus } from "../shared/api-client.js";
import type { LayerRange, NodeHealthStatus, PeerDetail, SwarmStatus, WirePrecision } from "../shared/types.js";
import { escapeHtml } from "../chat/message-list.js";

export interface PeerCounterPoint {
  tokens: number;
  steps: number;
  at: number;
}

export interface PeerCounterSample {
  tokens: number;
  steps?: number;
  at: number;
  history?: PeerCounterPoint[];
}

const PEER_RATE_WINDOW_MS = 5000;

export interface TopologyRenderOptions {
  peerCounters: Map<string, PeerCounterSample>;
  prevForwards: Map<string, number>;
  selectedPeerId: string | null;
  onSelect: (peerId: string) => void;
}

export interface MachineGroup {
  hostIp: string;
  totalRamMb: number;
  totalVramMb: number;
  peers: PeerDetail[];
}

export interface CoverageSummary {
  covered: number;
  ratio: number;
  gaps: LayerRange[];
  spans: Array<{ start: number; end: number; peer: PeerDetail }>;
}

function shortPeer(id: string): string {
  return (id || "unknown").slice(0, 8);
}

export function normalizeHostIp(rawHost: string): string {
  const trimmed = String(rawHost || "").trim();
  const unwrapped =
    trimmed.startsWith("[") && trimmed.endsWith("]") ? trimmed.slice(1, -1) : trimmed;
  const lower = unwrapped.toLowerCase();
  if (
    lower === "0.0.0.0" ||
    lower === "::" ||
    lower === "::1" ||
    lower === "localhost" ||
    lower === "local / gateway" ||
    lower === "::ffff:0.0.0.0" ||
    /^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(lower) ||
    /^::ffff:127\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(lower)
  ) {
    return "127.0.0.1";
  }
  return unwrapped;
}

export function formatHostLabel(hostIp: string): string {
  if (hostIp === "127.0.0.1") {
    return "Local Host (127.0.0.1)";
  }
  if (hostIp === "quarantined") {
    return "Quarantined";
  }
  return `Host ${hostIp}`;
}

function parseHostFromAddr(addr: string): string {
  const trimmed = String(addr || "").trim();
  if (!trimmed) return "127.0.0.1";
  if (trimmed.startsWith("[")) {
    const close = trimmed.indexOf("]");
    if (close > 1) {
      return normalizeHostIp(trimmed.slice(1, close));
    }
  }
  const lastColon = trimmed.lastIndexOf(":");
  const firstColon = trimmed.indexOf(":");
  if (lastColon > 0 && firstColon === lastColon) {
    return normalizeHostIp(trimmed.slice(0, lastColon));
  }
  return normalizeHostIp(trimmed);
}

export function hostFromListenAddr(peer: Pick<PeerDetail, "host_ip" | "listen_addr">): string {
  if (peer.host_ip && peer.host_ip !== "unknown") {
    return normalizeHostIp(peer.host_ip);
  }
  return parseHostFromAddr(peer.listen_addr);
}

export function groupPeersByMachine(peers: readonly PeerDetail[]): MachineGroup[] {
  const byHost = new Map<string, PeerDetail[]>();
  for (const p of peers) {
    const host = hostFromListenAddr(p);
    const bucket = byHost.get(host);
    if (bucket) bucket.push(p);
    else byHost.set(host, [p]);
  }
  return Array.from(byHost.entries()).map(([hostIp, hostPeers]) => ({
    hostIp,
    totalRamMb: hostPeers.reduce((sum, p) => sum + Number(p.available_ram_mb || 0), 0),
    totalVramMb: hostPeers.reduce((sum, p) => sum + Number(p.available_vram_mb || 0), 0),
    peers: hostPeers,
  }));
}

export function resolveWirePrecision(peer: PeerDetail | undefined): {
  precision: WirePrecision;
  color: "#06b6d4" | "#10b981" | "#f59e0b";
} {
  const rtt = peer?.rtt_ms !== null && peer?.rtt_ms !== undefined ? Number(peer.rtt_ms) : Number.NaN;
  if (Number.isFinite(rtt) && rtt > 15) {
    return { precision: "INT4", color: "#f59e0b" };
  }
  if (peer?.quantization_capable === false || (peer?.token_input && (!Number.isFinite(rtt) || rtt <= 15))) {
    return { precision: "FP16", color: "#06b6d4" };
  }
  return { precision: "INT8", color: "#10b981" };
}

function classForRtt(rtt: number | null): string {
  if (rtt === null || Number.isNaN(rtt)) return "";
  if (rtt < 5) return "rtt-good";
  if (rtt <= 50) return "rtt-warn";
  return "rtt-bad";
}

function healthBadgeClass(status: NodeHealthStatus): "ok" | "warn" | "bad" {
  if (status === "QUARANTINED") return "bad";
  if (status === "DEGRADED") return "warn";
  return "ok";
}

export function computeCoverage(status: SwarmStatus): CoverageSummary {
  const totalLayers = Number(status.total_layers || 0);
  const peers = (status.peers || []).slice().sort((a, b) => (a.layer_range?.start || 0) - (b.layer_range?.start || 0));
  if (!totalLayers || totalLayers <= 0) return { covered: 0, ratio: 0, gaps: [], spans: [] };
  const marks = Array<boolean>(totalLayers).fill(false);
  const spans: Array<{ start: number; end: number; peer: PeerDetail }> = [];
  for (const peer of peers) {
    const start = Math.max(0, Math.min(totalLayers, Number(peer.layer_range?.start || 0)));
    const end = Math.max(start, Math.min(totalLayers, Number(peer.layer_range?.end || start)));
    if (peer.execution_mode === "TensorSlice") {
      for (let i = start; i < end; i++) marks[i] = true;
    }
    spans.push({ start, end, peer });
  }
  const gaps: LayerRange[] = [];
  let i = 0;
  while (i < totalLayers) {
    if (marks[i]) {
      i++;
      continue;
    }
    const start = i;
    while (i < totalLayers && !marks[i]) i++;
    gaps.push({ start, end: i });
  }
  const covered = marks.filter(Boolean).length;
  return { covered, ratio: covered / totalLayers, gaps, spans };
}

interface TopoSvgNode {
  id: string;
  label: string;
  sub: string;
  status: NodeHealthStatus;
  steps?: number;
  active: boolean;
}

function renderTopologySvg(
  svgEl: SVGElement,
  status: SwarmStatus,
  stages: SwarmStatus["stages"],
  prevForwards: Map<string, number>,
  selectedPeerId: string | null,
  onSelect: (peerId: string) => void,
): void {
  const w = 800;
  const h = 170;
  const tokRate = Number(status.tokens_per_second || 0);
  const nodes: TopoSvgNode[] = [
    {
      id: status.peer_id,
      label: "Gateway",
      sub: shortPeer(status.peer_id),
      status: "HEALTHY",
      active: tokRate > 0,
    },
    ...stages.map((s) => {
      const prev = prevForwards.get(s.peer_id) ?? s.forward_steps;
      const active = tokRate > 0 || Number(s.forward_steps || 0) > prev;
      return {
        id: s.peer_id,
        label: `Stage ${s.stage_index}`,
        sub: `[${s.layer_range.start}..${s.layer_range.end})`,
        status: normalizeHealthStatus(s.status),
        steps: s.forward_steps || 0,
        active,
      };
    }),
  ];
  if (stages.length > 0) {
    nodes.push({
      id: `${status.peer_id}#ret`,
      label: "Gateway",
      sub: "Verify/SSE",
      status: "HEALTHY",
      active: tokRate > 0,
    });
  }

  const count = Math.max(1, nodes.length);
  const padX = 72;
  const stepX = count > 1 ? (w - padX * 2) / (count - 1) : 0;
  const cy = 84;
  const strokeWidth = Math.max(2, Math.min(5, 2 + tokRate / 12));
  const peerById = new Map((status.peers || []).map((p) => [p.peer_id, p]));

  const edges: string[] = [];
  for (let i = 0; i < nodes.length - 1; i++) {
    const left = nodes[i];
    const right = nodes[i + 1];
    if (!left || !right) continue;
    const x1 = padX + i * stepX + 34;
    const x2 = padX + (i + 1) * stepX - 34;
    const p = peerById.get(right.id) ?? peerById.get(left.id);
    const { precision, color } = resolveWirePrecision(p);
    const pulsing = left.active || right.active;
    const dur = Math.max(0.45, Math.min(2.0, 14 / Math.max(tokRate, 6))).toFixed(2);
    const midX = (x1 + x2) / 2;
    edges.push(
      `<line x1="${x1}" y1="${cy}" x2="${x2}" y2="${cy}" stroke="${color}" stroke-width="${strokeWidth}" class="${
        pulsing ? "pulse-edge" : ""
      }" />`,
    );
    edges.push(
      `<text x="${midX}" y="${cy - 10}" text-anchor="middle" fill="${color}" font-size="9" font-family="var(--mono)">${precision}</text>`,
    );
    if (pulsing) {
      edges.push(
        `<circle r="4.5" fill="${color}"><animateMotion dur="${dur}s" repeatCount="indefinite" path="M${x1},${cy} L${x2},${cy}" /></circle>`,
      );
    }
  }

  const boxes = nodes.map((n, idx) => {
    const cx = count === 1 ? w / 2 : padX + idx * stepX;
    const baseId = n.id.replace("#ret", "");
    const stroke =
      baseId === selectedPeerId
        ? "#06b6d4"
        : n.status === "QUARANTINED"
          ? "#ef4444"
          : n.status === "DEGRADED"
            ? "#f59e0b"
            : "#1e293b";
    return `
      <g class="topo-node" data-peer-id="${escapeHtml(baseId)}" style="cursor:pointer">
        <rect x="${cx - 42}" y="${cy - 30}" width="84" height="60" rx="10" fill="#161d26" stroke="${stroke}" stroke-width="2" />
        <text x="${cx}" y="${cy - 8}" text-anchor="middle" fill="#06b6d4" font-size="11" font-family="var(--mono)">${escapeHtml(n.label)}</text>
        <text x="${cx}" y="${cy + 9}" text-anchor="middle" fill="#e2e8f0" font-size="10" font-family="var(--mono)">${escapeHtml(n.sub)}</text>
        <text x="${cx}" y="${cy + 23}" text-anchor="middle" fill="#94a3b8" font-size="9" font-family="var(--mono)">${
          n.steps !== undefined ? `fwd=${n.steps}` : escapeHtml(n.status)
        }</text>
      </g>
    `;
  });

  svgEl.innerHTML = `<rect x="0" y="0" width="${w}" height="${h}" fill="#0b0f14" />${edges.join("")}${boxes.join("")}`;
  for (const g of Array.from(svgEl.querySelectorAll<SVGGElement>(".topo-node"))) {
    g.addEventListener("click", () => {
      const pid = g.dataset.peerId;
      if (pid) onSelect(pid);
    });
  }
}

function isIntermediatePipelineStage(peer: Pick<PeerDetail, "layer_range">, totalLayers: number): boolean {
  const start = Number(peer.layer_range?.start || 0);
  const end = Number(peer.layer_range?.end || 0);
  const layerCount = Math.max(0, end - start);
  return totalLayers > 0 && layerCount > 0 && end < totalLayers;
}

function computePeerRates(
  peerCounters: Map<string, PeerCounterSample>,
  peerId: string,
  nowTokens: number,
  nowSteps: number,
  nowAt: number,
): { tokRate: number; stepRate: number } {
  const prev = peerCounters.get(peerId);
  const points: PeerCounterPoint[] = prev?.history
    ? prev.history.slice()
    : prev
      ? [{ tokens: prev.tokens, steps: prev.steps ?? 0, at: prev.at }]
      : [];
  const last = points[points.length - 1];
  const isDuplicateClickRender =
    last !== undefined &&
    nowAt - last.at < 200 &&
    nowTokens === last.tokens &&
    nowSteps === last.steps;
  if (!isDuplicateClickRender) {
    points.push({ tokens: nowTokens, steps: nowSteps, at: nowAt });
    while (points.length > 2 && points[0] && nowAt - points[0].at > PEER_RATE_WINDOW_MS) {
      points.shift();
    }
  }
  peerCounters.set(peerId, { tokens: nowTokens, steps: nowSteps, at: nowAt, history: points });
  const anchor = points[0];
  const latest = points[points.length - 1];
  if (!anchor || !latest || latest.at <= anchor.at) {
    return { tokRate: 0, stepRate: 0 };
  }
  const dtSec = (latest.at - anchor.at) / 1000;
  return {
    tokRate: Math.max(0, (latest.tokens - anchor.tokens) / dtSec),
    stepRate: Math.max(0, (latest.steps - anchor.steps) / dtSec),
  };
}

function renderInspector(inspectorEl: HTMLElement, peer: PeerDetail | null, totalLayers = 0): void {
  if (!peer) {
    inspectorEl.textContent = "Select a stage or node card to inspect hardware, KV, and audit telemetry.";
    return;
  }
  const adapters =
    Array.isArray(peer.advertised_adapters) && peer.advertised_adapters.length
      ? peer.advertised_adapters.join(", ")
      : "none";
  const intermediate = isIntermediatePipelineStage(peer, totalLayers);
  const stageMetricsLine = intermediate
    ? `slice=[${Number(peer.layer_range?.start || 0)}..${Number(peer.layer_range?.end || 0)}) · forward_steps=${Number(peer.forward_steps || 0)} · forwarded=${Number(peer.forwarded_tokens || 0)} · stage=intermediate (activation pass)`
    : `slice=[${Number(peer.layer_range?.start || 0)}..${Number(peer.layer_range?.end || 0)}) · forward_steps=${Number(peer.forward_steps || 0)} · verified=${Number(peer.verified_tokens || 0)} · forwarded=${Number(peer.forwarded_tokens || 0)}`;
  inspectorEl.innerHTML = `
    <div><strong>Node ${escapeHtml(peer.peer_id)}</strong> (${escapeHtml(peer.health_status || "HEALTHY")})</div>
    <div>addr=${escapeHtml(peer.listen_addr || "local")} · role=${escapeHtml(peer.role || "Worker")} · spec=${escapeHtml(peer.specialization || "Balanced")} · mode=${escapeHtml(peer.execution_mode)}</div>
    <div>${stageMetricsLine}</div>
    <div>kv=${escapeHtml(peer.kv_quant_mode || "auto")} (${Number(peer.kv_compression_ratio || 1).toFixed(2)}x, saved=${Number(peer.kv_saved_bytes || 0)} B) · sessions=${Number(peer.active_sessions || 0)} · queue=${Number(peer.queue_depth || 0)}</div>
    <div>cpu=${Number(peer.cpu_load_pct || 0).toFixed(1)}% · ram=${Number(peer.ram_used_mb || 0)}/${Number(peer.available_ram_mb || 0)} MB · vram=${Number(peer.available_vram_mb || 0)} MB · audit_rate=${(Number(peer.audit_rate ?? 1) * 100).toFixed(1)}% · rag=${Number(peer.rag_documents || 0)}docs/${Number(peer.rag_chunks || 0)}ch · adapters=${escapeHtml(adapters)}</div>
  `;
}

function renderMachineCard(
  group: MachineGroup,
  totalLayers: number,
  selectedPeerId: string | null,
  peerCounters: Map<string, PeerCounterSample>,
): string {
  const cards = group.peers
    .map((peer) => {
      const start = Number(peer.layer_range?.start || 0);
      const end = Number(peer.layer_range?.end || 0);
      const layerCount = Math.max(0, end - start);
      const pct = totalLayers > 0 ? (layerCount / totalLayers) * 100 : 0;
      const nowTokens = Number(peer.verified_tokens || 0);
      const nowSteps = Number(peer.forward_steps || 0);
      const nowAt = Date.now();
      const { tokRate, stepRate } = computePeerRates(peerCounters, peer.peer_id, nowTokens, nowSteps, nowAt);
      const intermediate = isIntermediatePipelineStage(peer, totalLayers);

      const hasGpu = Number(peer.available_vram_mb || 0) > 0;
      const computeBadge = hasGpu
        ? `GPU · ${(peer.available_vram_mb / 1024).toFixed(1)}G VRAM`
        : `CPU · ${(peer.available_ram_mb / 1024).toFixed(1)}G RAM`;
      const health = normalizeHealthStatus(peer.health_status);
      const sel = peer.peer_id === selectedPeerId ? "stage selected" : "stage";
      const stageLabel = layerCount > 0 ? `[${start}..${end})` : peer.role || "Edge";
      const rttLabel =
        peer.rtt_ms !== null && Number.isFinite(Number(peer.rtt_ms))
          ? `${Number(peer.rtt_ms).toFixed(2)} ms`
          : "rtt n/a";
      const telemetryLine = intermediate
        ? `fwd=${nowSteps} · q=${Number(peer.queue_depth || 0)} · ${stepRate.toFixed(1)} steps/s`
        : `fwd=${nowSteps} · verified=${Math.floor(nowTokens)} · q=${Number(peer.queue_depth || 0)} · ${tokRate.toFixed(1)} tok/s`;
      return `
        <div class="${sel}" data-peer-id="${escapeHtml(peer.peer_id)}">
          <div class="stage-head">
            <span class="stage-title">${escapeHtml(shortPeer(peer.peer_id))} · ${escapeHtml(stageLabel)}</span>
            <span class="dash-badge ${healthBadgeClass(health)}">${escapeHtml(health)}</span>
          </div>
          <div class="stage-head">
            <span class="pill">${escapeHtml(computeBadge)}</span>
            <span class="pill ${classForRtt(peer.rtt_ms)}">${rttLabel}</span>
          </div>
          <div class="stage-meter"><div class="stage-fill" style="width:${Math.max(4, Math.min(100, pct))}%"></div></div>
          <div class="mono">${telemetryLine}</div>
        </div>
      `;
    })
    .join("");
  return `
    <div class="machine-card">
      <div class="machine-head">
        <span>${escapeHtml(formatHostLabel(group.hostIp))}</span>
        <span class="pill">${group.peers.length} node(s) · ${(group.totalRamMb / 1024).toFixed(1)}G RAM${
          group.totalVramMb > 0 ? ` / ${(group.totalVramMb / 1024).toFixed(1)}G VRAM` : ""
        }</span>
      </div>
      <div class="stage-row">${cards}</div>
    </div>
  `;
}

export function renderPipelineTopology(
  status: SwarmStatus,
  coverage: CoverageSummary,
  opts: TopologyRenderOptions,
): void {
  const { peerCounters, prevForwards, selectedPeerId, onSelect } = opts;
  const pipelineMetaEl = document.getElementById("pipeline-meta");
  const coverageEl = document.getElementById("pipeline-coverage");
  const gapsEl = document.getElementById("pipeline-gaps");
  const svgEl = document.getElementById("pipeline-svg") as SVGElement | null;
  const machinesEl = document.getElementById("pipeline-machines");
  const inspectorEl = document.getElementById("node-inspector");
  if (!pipelineMetaEl || !coverageEl || !gapsEl || !svgEl || !machinesEl || !inspectorEl) return;

  const totalLayers = Number(status.total_layers || 0);
  const peers = (status.peers || []).slice().sort((a, b) => (a.layer_range?.start || 0) - (b.layer_range?.start || 0));
  const stages =
    Array.isArray(status.stages) && status.stages.length
      ? status.stages
      : peers
          .filter((p) => Number(p.layer_range?.end || 0) > Number(p.layer_range?.start || 0))
          .map((p, idx) => ({
            stage_index: idx,
            peer_id: p.peer_id,
            layer_range: p.layer_range,
            status: p.health_status || "HEALTHY",
            rtt_ms: p.rtt_ms,
            forward_steps: p.forward_steps || 0,
          }));

  pipelineMetaEl.textContent = `peer=${shortPeer(status.peer_id)} mode=${status.local_model?.execution_mode ?? "Gateway"} total_layers=${totalLayers || "unknown"}`;

  coverageEl.innerHTML =
    !totalLayers || totalLayers <= 0
      ? ""
      : coverage.spans
          .filter((s) => s.end > s.start)
          .map(
            (s) =>
              `<div class="coverage-span" style="left:${(s.start / totalLayers) * 100}%;width:${Math.max(
                1,
                ((s.end - s.start) / totalLayers) * 100,
              )}%"></div>`,
          )
          .join("");
  gapsEl.innerHTML = coverage.gaps.length
    ? coverage.gaps.map((g) => `<div class="gap">Layer gap detected: [${g.start}..${g.end})</div>`).join("")
    : "";

  const selectPeer = (pid: string): void => {
    onSelect(pid);
    renderPipelineTopology(status, coverage, { ...opts, selectedPeerId: pid });
  };
  renderTopologySvg(svgEl, status, stages, prevForwards, selectedPeerId, selectPeer);
  for (const s of stages) prevForwards.set(s.peer_id, Number(s.forward_steps || 0));

  if (!peers.length) {
    machinesEl.innerHTML = `<div class="gap">No registered peers available.</div>`;
    renderInspector(inspectorEl, null);
    return;
  }

  const machineGroups = groupPeersByMachine(peers);
  machinesEl.innerHTML = machineGroups
    .map((g) => renderMachineCard(g, totalLayers, selectedPeerId, peerCounters))
    .join("");

  for (const el of Array.from(machinesEl.querySelectorAll<HTMLElement>(".stage"))) {
    el.addEventListener("click", () => {
      const pid = el.dataset.peerId;
      if (pid) selectPeer(pid);
    });
  }
  const inspected = peers.find((p) => p.peer_id === selectedPeerId) ?? peers[0] ?? null;
  renderInspector(inspectorEl, inspected, totalLayers);
}



