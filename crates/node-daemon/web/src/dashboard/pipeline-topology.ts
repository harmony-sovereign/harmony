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
  overlaps: LayerRange[];
  spans: Array<{ start: number; end: number; peer: PeerDetail; overlaps: boolean }>;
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
    return "Local host (127.0.0.1)";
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

type PeerTelemetry = PeerDetail & {
  process_rss_mb?: number;
  process_commit_mb?: number;
  host_ram_used_mb?: number;
  host_ram_total_mb?: number | null;
  standby_reason_code?: string | null;
  outbound_wire_dtype?: string | null;
  inbound_wire_dtype?: string | null;
};

function peerProcessRamMb(peer: PeerTelemetry): number {
  if (peer.process_rss_mb !== undefined && Number(peer.process_rss_mb) > 0) {
    return Number(peer.process_rss_mb);
  }
  return Number(peer.ram_used_mb || 0);
}

export function groupPeersByMachine(peers: readonly PeerDetail[]): MachineGroup[] {
  const byHost = new Map<string, PeerDetail[]>();
  for (const p of peers) {
    const host = hostFromListenAddr(p);
    const bucket = byHost.get(host);
    if (bucket) bucket.push(p);
    else byHost.set(host, [p]);
  }
  return Array.from(byHost.entries()).map(([hostIp, hostPeers]) => {
    const hostTotals = hostPeers
      .map((p) => Number((p as PeerTelemetry).host_ram_total_mb || 0))
      .filter((v) => Number.isFinite(v) && v > 0);
    const totalRamMb =
      hostTotals.length > 0
        ? Math.max(...hostTotals)
        : hostPeers.reduce((sum, p) => sum + Number(p.available_ram_mb || 0), 0);
    return {
      hostIp,
      totalRamMb,
      totalVramMb: hostPeers.reduce((sum, p) => sum + Number(p.available_vram_mb || 0), 0),
      peers: hostPeers,
    };
  });
}

function precisionFromWireDtype(raw: string | null | undefined): {
  precision: WirePrecision;
  color: string;
} | null {
  const norm = String(raw || "").trim().toLowerCase();
  if (!norm) return null;
  if (norm === "int8_per_token" || norm === "int8") {
    return { precision: "INT8", color: "var(--accent)" };
  }
  if (norm === "f16" || norm === "fp16" || norm === "bf16" || norm === "f32" || norm === "fp32") {
    return { precision: "FP16", color: "var(--status-info)" };
  }
  if (norm === "int4" || norm === "hadamard_int4") {
    return { precision: "INT4", color: "var(--status-warn)" };
  }
  return null;
}

export function resolveWirePrecision(
  peer: PeerDetail | undefined,
  direction: "outbound" | "inbound" = "outbound",
): {
  precision: WirePrecision;
  color: string;
} {
  const telemetry = peer as PeerTelemetry | undefined;
  const rawDtype =
    direction === "inbound"
      ? (telemetry?.inbound_wire_dtype ?? telemetry?.outbound_wire_dtype)
      : (telemetry?.outbound_wire_dtype ?? telemetry?.inbound_wire_dtype);
  const fromTelemetry = precisionFromWireDtype(rawDtype);
  if (fromTelemetry) {
    return fromTelemetry;
  }
  const rtt = peer?.rtt_ms !== null && peer?.rtt_ms !== undefined ? Number(peer.rtt_ms) : Number.NaN;
  if (Number.isFinite(rtt) && rtt > 15) {
    return { precision: "INT4", color: "var(--status-warn)" };
  }
  if (peer?.quantization_capable === false) {
    return { precision: "FP16", color: "var(--status-info)" };
  }
  return { precision: "INT8", color: "var(--accent)" };
}

function healthBadgeClass(status: NodeHealthStatus): "ok" | "warn" | "bad" {
  if (status === "QUARANTINED") return "bad";
  if (status === "DEGRADED") return "warn";
  return "ok";
}

function groupContiguousRanges(flags: readonly boolean[]): LayerRange[] {
  const ranges: LayerRange[] = [];
  let i = 0;
  while (i < flags.length) {
    if (!flags[i]) {
      i += 1;
      continue;
    }
    const start = i;
    while (i < flags.length && flags[i]) i += 1;
    ranges.push({ start, end: i });
  }
  return ranges;
}

export function computeCoverage(status: SwarmStatus): CoverageSummary {
  const totalLayers = Number(status.total_layers || 0);
  const peers = (status.peers || []).slice().sort((a, b) => (a.layer_range?.start || 0) - (b.layer_range?.start || 0));
  if (!totalLayers || totalLayers <= 0) return { covered: 0, ratio: 0, gaps: [], overlaps: [], spans: [] };
  const counts = Array<number>(totalLayers).fill(0);
  const rawSpans: Array<{ start: number; end: number; peer: PeerDetail }> = [];
  for (const peer of peers) {
    const start = Math.max(0, Math.min(totalLayers, Number(peer.layer_range?.start || 0)));
    const end = Math.max(start, Math.min(totalLayers, Number(peer.layer_range?.end || start)));
    if (peer.execution_mode === "TensorSlice") {
      for (let i = start; i < end; i += 1) counts[i] = (counts[i] ?? 0) + 1;
    }
    rawSpans.push({ start, end, peer });
  }
  const gaps = groupContiguousRanges(counts.map((c) => c === 0));
  const overlaps = groupContiguousRanges(counts.map((c) => c > 1));
  const spans = rawSpans.map((s) => {
    let hasOverlap = false;
    for (let i = s.start; i < s.end; i += 1) {
      if ((counts[i] ?? 0) > 1) {
        hasOverlap = true;
        break;
      }
    }
    return { ...s, overlaps: hasOverlap };
  });
  const covered = counts.filter((c) => c > 0).length;
  return { covered, ratio: covered / totalLayers, gaps, overlaps, spans };
}

function formatLayerSpanText(range: LayerRange): string {
  const count = Math.max(0, range.end - range.start);
  if (count <= 1) return `layer ${range.start}`;
  return `layers ${range.start} to ${range.end - 1}`;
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
        sub: `[${s.layer_range.start}, ${s.layer_range.end})`,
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
      sub: "Output",
      status: "HEALTHY",
      active: tokRate > 0,
    });
  }

  const count = Math.max(1, nodes.length);
  const padX = 72;
  const stepX = count > 1 ? (w - padX * 2) / (count - 1) : 0;
  const cy = 84;
  const strokeWidth = Math.max(2, Math.min(4, 2 + tokRate / 12));
  const peerById = new Map((status.peers || []).map((p) => [p.peer_id, p]));

  const edges: string[] = [];
  for (let i = 0; i < nodes.length - 1; i += 1) {
    const left = nodes[i];
    const right = nodes[i + 1];
    if (!left || !right) continue;
    const x1 = padX + i * stepX + 42;
    const x2 = padX + (i + 1) * stepX - 42;
    const leftPeer = peerById.get(left.id) as PeerTelemetry | undefined;
    const rightPeer = peerById.get(right.id) as PeerTelemetry | undefined;
    const { precision, color } = leftPeer?.outbound_wire_dtype
      ? resolveWirePrecision(leftPeer, "outbound")
      : rightPeer?.inbound_wire_dtype
        ? resolveWirePrecision(rightPeer, "inbound")
        : resolveWirePrecision(rightPeer ?? leftPeer);
    const pulsing = left.active || right.active;
    const midX = (x1 + x2) / 2;
    edges.push(
      `<line x1="${x1}" y1="${cy}" x2="${x2}" y2="${cy}" stroke="${color}" stroke-width="${strokeWidth}" class="${
        pulsing ? "pulse-edge" : ""
      }" />`,
    );
    edges.push(
      `<text x="${midX}" y="${cy - 10}" text-anchor="middle" fill="${color}" font-size="10" font-family="var(--mono)">${precision}</text>`,
    );
  }

  const boxes = nodes.map((n, idx) => {
    const cx = count === 1 ? w / 2 : padX + idx * stepX;
    const baseId = n.id.replace("#ret", "");
    const stroke =
      baseId === selectedPeerId
        ? "var(--accent)"
        : n.status === "QUARANTINED"
          ? "var(--status-err)"
          : n.status === "DEGRADED"
            ? "var(--status-warn)"
            : "var(--stroke-strong)";
    return `
      <g class="topo-node" data-peer-id="${escapeHtml(baseId)}" style="cursor:pointer">
        <rect x="${cx - 44}" y="${cy - 30}" width="88" height="60" rx="8" fill="var(--elevated)" stroke="${stroke}" stroke-width="1.5" />
        <text x="${cx}" y="${cy - 9}" text-anchor="middle" fill="var(--accent)" font-size="11" font-weight="600" font-family="var(--sans)">${escapeHtml(n.label)}</text>
        <text x="${cx}" y="${cy + 8}" text-anchor="middle" fill="var(--ink)" font-size="10" font-family="var(--mono)">${escapeHtml(n.sub)}</text>
        <text x="${cx}" y="${cy + 23}" text-anchor="middle" fill="var(--muted)" font-size="9" font-family="var(--mono)">${
          n.steps !== undefined ? `fwd ${n.steps}` : escapeHtml(n.status.toLowerCase())
        }</text>
      </g>
    `;
  });

  svgEl.innerHTML = `<rect x="0" y="0" width="${w}" height="${h}" fill="var(--chart-bg)" />${edges.join("")}${boxes.join("")}`;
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
    inspectorEl.textContent = "Select a stage or node row to inspect hardware, KV, and audit telemetry.";
    return;
  }
  const adapters =
    Array.isArray(peer.advertised_adapters) && peer.advertised_adapters.length
      ? peer.advertised_adapters.join(", ")
      : "none";
  const intermediate = isIntermediatePipelineStage(peer, totalLayers);
  const stageMetricsLine = intermediate
    ? `slice=[${Number(peer.layer_range?.start || 0)}, ${Number(peer.layer_range?.end || 0)}) · forward_steps=${Number(peer.forward_steps || 0)} · forwarded=${Number(peer.forwarded_tokens || 0)} · stage=intermediate`
    : `slice=[${Number(peer.layer_range?.start || 0)}, ${Number(peer.layer_range?.end || 0)}) · forward_steps=${Number(peer.forward_steps || 0)} · verified=${Number(peer.verified_tokens || 0)} · forwarded=${Number(peer.forwarded_tokens || 0)}`;
  const procRamMb = peerProcessRamMb(peer as PeerTelemetry);
  const standbyCode = (peer as PeerTelemetry).standby_reason_code;
  const standbySuffix = standbyCode ? ` · standby=${escapeHtml(standbyCode)}` : "";
  inspectorEl.innerHTML = `
    <div><strong>Node ${escapeHtml(peer.peer_id)}</strong> (${escapeHtml(peer.health_status || "HEALTHY")})${standbySuffix}</div>
    <div>addr=${escapeHtml(peer.listen_addr || "local")} · role=${escapeHtml(peer.role || "Worker")} · mode=${escapeHtml(peer.execution_mode)}</div>
    <div>${stageMetricsLine}</div>
    <div>kv=${escapeHtml(peer.kv_quant_mode || "auto")} (${Number(peer.kv_compression_ratio || 1).toFixed(2)}x, saved=${Number(peer.kv_saved_bytes || 0)} B) · sessions=${Number(peer.active_sessions || 0)} · queue=${Number(peer.queue_depth || 0)}</div>
    <div>cpu=${Number(peer.cpu_load_pct || 0).toFixed(1)}% · ram=${procRamMb}/${Number(peer.available_ram_mb || 0)} MB · vram=${Number(peer.available_vram_mb || 0)} MB · audit=${(Number(peer.audit_rate ?? 1) * 100).toFixed(1)}% · adapters=${escapeHtml(adapters)}</div>
  `;
}

function renderMachineCard(
  group: MachineGroup,
  totalLayers: number,
  selectedPeerId: string | null,
  peerCounters: Map<string, PeerCounterSample>,
): string {
  const rows = group.peers
    .map((peer) => {
      const start = Number(peer.layer_range?.start || 0);
      const end = Number(peer.layer_range?.end || 0);
      const layerCount = Math.max(0, end - start);
      const nowTokens = Number(peer.verified_tokens || 0);
      const nowSteps = Number(peer.forward_steps || 0);
      const nowAt = Date.now();
      const { tokRate, stepRate } = computePeerRates(peerCounters, peer.peer_id, nowTokens, nowSteps, nowAt);
      const intermediate = isIntermediatePipelineStage(peer, totalLayers);

      const hasGpu = Number(peer.available_vram_mb || 0) > 0;
      const hwLabel = hasGpu
        ? `GPU · ${(peer.available_vram_mb / 1024).toFixed(1)} GB VRAM`
        : `CPU · ${(peer.available_ram_mb / 1024).toFixed(1)} GB RAM`;
      const health = normalizeHealthStatus(peer.health_status);
      const sel = peer.peer_id === selectedPeerId ? "stage selected" : "stage";
      const stageLabel =
        layerCount > 0
          ? `Layers ${start} to ${end - 1} · --layers ${start}-${end}`
          : peer.role || "Gateway";
      const rttLabel =
        peer.rtt_ms !== null && Number.isFinite(Number(peer.rtt_ms))
          ? `${Number(peer.rtt_ms).toFixed(1)} ms`
          : "local";
      const offloadMs = Number((peer as PeerDetail & { offload_h2d_ms?: number }).offload_h2d_ms || 0);
      const procRamMb = peerProcessRamMb(peer as PeerTelemetry);
      const telemetryLine = intermediate
        ? `CPU ${Number(peer.cpu_load_pct || 0).toFixed(0)}% · RAM ${procRamMb}/${Number(peer.available_ram_mb || 0)} MB · fwd ${nowSteps} · offload ${offloadMs.toFixed(1)} ms · ${stepRate.toFixed(1)} steps/s`
        : `CPU ${Number(peer.cpu_load_pct || 0).toFixed(0)}% · RAM ${procRamMb}/${Number(peer.available_ram_mb || 0)} MB · fwd ${nowSteps} · offload ${offloadMs.toFixed(1)} ms · ${tokRate.toFixed(1)} tok/s`;
      return `
        <div class="${sel}" data-peer-id="${escapeHtml(peer.peer_id)}">
          <div>
            <div class="stage-title">${escapeHtml(shortPeer(peer.peer_id))} · ${escapeHtml(stageLabel)}</div>
            <div class="stage-meta-line">${escapeHtml(hwLabel)} · ${escapeHtml(telemetryLine)}</div>
          </div>
          <div class="stage-right">
            <span class="mono">${escapeHtml(rttLabel)}</span>
            <span class="status-cell ${healthBadgeClass(health)}">${escapeHtml(health)}</span>
          </div>
        </div>
      `;
    })
    .join("");
  return `
    <div class="machine-group">
      <div class="machine-head">
        <span>${escapeHtml(formatHostLabel(group.hostIp))}</span>
        <span class="mono tabular-nums">${group.peers.length} ${group.peers.length === 1 ? "node" : "nodes"} · ${(group.totalRamMb / 1024).toFixed(1)} GB RAM${
          group.totalVramMb > 0 ? ` · ${(group.totalVramMb / 1024).toFixed(1)} GB VRAM` : ""
        }</span>
      </div>
      <div class="stage-row">${rows}</div>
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

  pipelineMetaEl.textContent = `Gateway ${shortPeer(status.peer_id)} · ${status.local_model?.execution_mode ?? "TensorSlice"} · ${totalLayers || "--"} layers`;

  coverageEl.innerHTML =
    !totalLayers || totalLayers <= 0
      ? ""
      : coverage.spans
          .filter((s) => s.end > s.start)
          .map(
            (s) =>
              `<div class="coverage-span${s.overlaps ? " overlap" : ""}" style="left:${(s.start / totalLayers) * 100}%;width:${Math.max(
                1,
                ((s.end - s.start) / totalLayers) * 100,
              )}%"></div>`,
          )
          .join("");

  const alerts: string[] = [];
  for (const ov of coverage.overlaps || []) {
    alerts.push(
      `<div class="overlap-alert">Overlap detected: ${escapeHtml(formatLayerSpanText(ov))} hosted on multiple nodes. Adjust --layers to eliminate duplicate work.</div>`,
    );
  }
  for (const g of coverage.gaps) {
    alerts.push(
      `<div class="gap-alert">Missing ${escapeHtml(formatLayerSpanText(g))} ([${g.start}, ${g.end})). Assign a worker to complete the pipeline.</div>`,
    );
  }
  gapsEl.innerHTML = alerts.join("");

  const selectPeer = (pid: string): void => {
    onSelect(pid);
    renderPipelineTopology(status, coverage, { ...opts, selectedPeerId: pid });
  };
  renderTopologySvg(svgEl, status, stages, prevForwards, selectedPeerId, selectPeer);
  for (const s of stages) prevForwards.set(s.peer_id, Number(s.forward_steps || 0));

  if (!peers.length) {
    machinesEl.innerHTML = `<div class="gap-alert">No registered peers available.</div>`;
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
