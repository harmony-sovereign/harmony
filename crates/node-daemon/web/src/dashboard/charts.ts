import { escapeHtml } from "../chat/message-list.js";
import type { PeerDetail, SwarmStatus } from "../shared/types.js";
import type { ParsedPrometheus } from "./kpi-grid.js";

export const THROUGHPUT_ROLLING_WINDOW_MS = 5000;

export type MetricCategory = "all" | "peers" | "tokens" | "governance";

export interface TelemetryHistoryPoint {
  at: number;
  totalVerified: number;
  tokPerSec: number;
  kvSessions: number;
  rttByPeer: Record<string, number>;
}

const PALETTE = ["#3b82f6", "#22b573", "#eab308", "#0ea5e9", "#f97316", "#ec4899", "#14b8a6", "#6366f1"];

function shortPeer(peerId: string): string {
  return (peerId || "unknown").slice(0, 8);
}

function colorForPeer(peerId: string): string {
  let hash = 0;
  for (let i = 0; i < peerId.length; i++) hash = ((hash << 5) - hash + peerId.charCodeAt(i)) | 0;
  return PALETTE[Math.abs(hash) % PALETTE.length] ?? "#3b82f6";
}

function statusCell(kind: "ok" | "warn" | "bad", label: string): string {
  return `<span class="status-cell ${kind}">${escapeHtml(label)}</span>`;
}

export function isLocalInProcessPeer(
  peer: Pick<PeerDetail, "peer_id" | "is_local">,
  status: Pick<SwarmStatus, "peer_id">,
): boolean {
  if (peer.is_local === true) return true;
  return Boolean(status.peer_id) && peer.peer_id === status.peer_id;
}

export function computeRollingThroughputToks(
  history: readonly TelemetryHistoryPoint[],
  nowMs: number,
  totalVerified: number,
  backendTokPerSec: number,
  windowMs = THROUGHPUT_ROLLING_WINDOW_MS,
): number {
  const safeBackend = Number.isFinite(backendTokPerSec) && backendTokPerSec > 0 ? backendTokPerSec : 0;
  if (!history.length) {
    return safeBackend;
  }
  const cutoff = nowMs - windowMs;
  const anchor = history.find((point) => point.at >= cutoff) ?? history[history.length - 1];
  if (!anchor || nowMs <= anchor.at) {
    return safeBackend;
  }
  const dtSec = (nowMs - anchor.at) / 1000;
  const deltaTokens = Math.max(0, totalVerified - anchor.totalVerified);
  const windowedRate = dtSec > 0 ? deltaTokens / dtSec : 0;
  return windowedRate > 0 ? windowedRate : safeBackend;
}

function attachChartCrosshair(
  svg: SVGElement,
  tooltipEl: HTMLElement | null,
  pointCount: number,
  padL: number,
  innerW: number,
  padT: number,
  innerH: number,
  formatTooltip: (idx: number) => string,
): void {
  if (!tooltipEl || pointCount <= 0) {
    if (tooltipEl) tooltipEl.hidden = true;
    return;
  }
  let crosshair = svg.querySelector<SVGLineElement>(".chart-crosshair");
  if (!crosshair) {
    crosshair = document.createElementNS("http://www.w3.org/2000/svg", "line");
    crosshair.setAttribute("class", "chart-crosshair");
    crosshair.setAttribute("y1", String(padT));
    crosshair.setAttribute("y2", String(padT + innerH));
    crosshair.setAttribute("stroke", "var(--stroke-strong)");
    crosshair.setAttribute("stroke-width", "1");
    crosshair.setAttribute("stroke-dasharray", "3 3");
    crosshair.style.display = "none";
    svg.appendChild(crosshair);
  }
  svg.onmousemove = (ev: MouseEvent) => {
    const rect = svg.getBoundingClientRect();
    if (!rect.width) return;
    const relX = ((ev.clientX - rect.left) / rect.width) * 800;
    const ratio = Math.max(0, Math.min(1, (relX - padL) / Math.max(1, innerW)));
    const idx = pointCount <= 1 ? 0 : Math.round(ratio * (pointCount - 1));
    const snapX = padL + (pointCount <= 1 ? 0 : (idx / (pointCount - 1)) * innerW);
    crosshair?.setAttribute("x1", String(snapX));
    crosshair?.setAttribute("x2", String(snapX));
    if (crosshair) crosshair.style.display = "block";
    tooltipEl.textContent = formatTooltip(idx);
    tooltipEl.hidden = false;
  };
  svg.onmouseleave = () => {
    if (crosshair) crosshair.style.display = "none";
    tooltipEl.hidden = true;
  };
}

function drawLineChart(
  svg: SVGElement,
  seriesByName: Record<string, Array<{ y: number | null }>>,
  options: {
    colors?: Record<string, string>;
    minY?: number;
    minMaxY?: number;
    emptyMaxY?: number;
    emptyLabel?: string;
    tooltipEl?: HTMLElement | null;
    history?: readonly TelemetryHistoryPoint[];
  },
): void {
  const width = 800;
  const height = 190;
  const padL = 48;
  const padR = 12;
  const padT = 12;
  const padB = 20;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;
  const allValues: number[] = [];
  for (const series of Object.values(seriesByName)) {
    for (const point of series) {
      if (point.y !== null && Number.isFinite(point.y)) {
        allValues.push(point.y);
      }
    }
  }
  const minY = allValues.length > 0 ? Math.min(options.minY ?? 0, ...allValues) : (options.minY ?? 0);
  const maxY =
    allValues.length > 0
      ? Math.max(Math.max(...allValues) * 1.2, options.minMaxY ?? 0.1, minY + 1e-3)
      : Math.max(options.emptyMaxY ?? 1, minY + 1e-3);
  const spanY = Math.max(1e-6, maxY - minY);
  const grid: string[] = [];
  for (let i = 0; i <= 4; i++) {
    const y = padT + (innerH * i) / 4;
    const value = maxY - ((maxY - minY) * i) / 4;
    grid.push(`<line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="var(--chart-grid)" stroke-width="1" />`);
    grid.push(`<text x="6" y="${y + 4}" fill="var(--muted)" font-size="10" font-family="var(--mono)">${value.toFixed(1)}</text>`);
  }
  const lines: string[] = [];
  const xScale = (idx: number, len: number): number => padL + (len <= 1 ? 0 : (idx / (len - 1)) * innerW);
  const yScale = (value: number): number => padT + ((maxY - value) / spanY) * innerH;
  for (const [name, series] of Object.entries(seriesByName)) {
    if (!series.length) continue;
    const color = options.colors?.[name] ?? "var(--accent)";
    const segments: string[] = [];
    let currentPts: Array<{ x: number; y: number }> = [];
    const flushSegment = (): void => {
      if (currentPts.length >= 2) {
        const d = currentPts.map((pt, i) => `${i === 0 ? "M" : "L"}${pt.x},${pt.y}`).join(" ");
        segments.push(`<path data-series="${escapeHtml(name)}" d="${d}" fill="none" stroke="${color}" stroke-width="2" />`);
      } else if (currentPts.length === 1 && currentPts[0]) {
        segments.push(`<circle data-series="${escapeHtml(name)}" cx="${currentPts[0].x}" cy="${currentPts[0].y}" r="3" fill="${color}" />`);
      }
      currentPts = [];
    };
    series.forEach((p, idx) => {
      if (p.y === null || !Number.isFinite(p.y)) {
        flushSegment();
        return;
      }
      currentPts.push({ x: xScale(idx, series.length), y: yScale(p.y) });
    });
    flushSegment();
    lines.push(...segments);
  }
  const emptyOverlay =
    allValues.length === 0 && options.emptyLabel
      ? `<text x="${padL + innerW / 2}" y="${padT + innerH / 2 + 4}" text-anchor="middle" fill="var(--muted)" font-size="12" font-family="var(--sans)">${escapeHtml(options.emptyLabel)}</text>`
      : "";
  svg.innerHTML = `<rect x="0" y="0" width="${width}" height="${height}" fill="var(--chart-bg)" />${grid.join("")}${lines.join("")}${emptyOverlay}`;

  const hist = options.history ?? [];
  attachChartCrosshair(
    svg,
    options.tooltipEl ?? null,
    hist.length,
    padL,
    innerW,
    padT,
    innerH,
    (idx) => {
      const pt = hist[idx];
      if (!pt) return "";
      const time = new Date(pt.at).toLocaleTimeString();
      const vals = Object.entries(seriesByName)
        .map(([peerId, s]) => {
          const val = s[idx]?.y;
          return val !== null && val !== undefined ? `${shortPeer(peerId)}: ${val.toFixed(1)} ms` : null;
        })
        .filter(Boolean)
        .join(" · ");
      return vals ? `${time} · ${vals}` : time;
    },
  );
}

export function updateRttChart(
  status: SwarmStatus,
  history: readonly TelemetryHistoryPoint[],
  hiddenRttPeers: Set<string>,
): void {
  const svg = document.getElementById("rtt-chart") as SVGElement | null;
  const legend = document.getElementById("rtt-legend");
  const tooltipEl = document.getElementById("rtt-tooltip");
  if (!svg || !legend) return;
  const peers = (status.peers || []).slice().sort((a, b) => (a.layer_range?.start || 0) - (b.layer_range?.start || 0));
  const colors: Record<string, string> = {};
  const seriesByPeer: Record<string, Array<{ y: number | null }>> = {};
  for (const peer of peers) {
    if (isLocalInProcessPeer(peer, status) || hiddenRttPeers.has(peer.peer_id)) continue;
    const series = history.map((h) => {
      const raw = h.rttByPeer[peer.peer_id];
      return { y: raw !== null && raw !== undefined && Number.isFinite(Number(raw)) ? Number(raw) : null };
    });
    if (!series.some((pt) => pt.y !== null)) continue;
    colors[peer.peer_id] = colorForPeer(peer.peer_id);
    seriesByPeer[peer.peer_id] = series;
  }
  drawLineChart(svg, seriesByPeer, {
    colors,
    minY: 0,
    minMaxY: 0.1,
    emptyMaxY: 1,
    emptyLabel: "No remote QUIC RTT samples yet",
    tooltipEl,
    history,
  });
  legend.innerHTML = peers
    .map((peer) => {
      const color = colorForPeer(peer.peer_id);
      const rangeText = `[${Number(peer.layer_range?.start || 0)}, ${Number(peer.layer_range?.end || 0)})`;
      if (isLocalInProcessPeer(peer, status)) {
        return `<span class="legend-item off" data-local-peer="${escapeHtml(peer.peer_id)}"><span class="legend-dot" style="background:var(--muted)"></span>${escapeHtml(shortPeer(peer.peer_id))} ${rangeText} in-process</span>`;
      }
      const cls = hiddenRttPeers.has(peer.peer_id) ? "legend-item off" : "legend-item";
      const hasRtt = peer.rtt_ms !== null && peer.rtt_ms !== undefined && Number.isFinite(Number(peer.rtt_ms));
      const label = `${escapeHtml(shortPeer(peer.peer_id))} ${rangeText} ${hasRtt ? `${Number(peer.rtt_ms).toFixed(1)} ms` : "n/a"}`;
      return `<button class="${cls}" data-peer="${escapeHtml(peer.peer_id)}" type="button"><span class="legend-dot" style="background:${color}"></span>${label}</button>`;
    })
    .join("");
  for (const btn of Array.from(legend.querySelectorAll<HTMLButtonElement>("button[data-peer]"))) {
    btn.addEventListener("click", () => {
      const peer = btn.getAttribute("data-peer");
      if (!peer) return;
      if (hiddenRttPeers.has(peer)) hiddenRttPeers.delete(peer);
      else hiddenRttPeers.add(peer);
      updateRttChart(status, history, hiddenRttPeers);
    });
  }
}

export function updateThroughputChart(history: readonly TelemetryHistoryPoint[]): void {
  const svg = document.getElementById("throughput-chart") as SVGElement | null;
  const legend = document.getElementById("throughput-legend");
  const tooltipEl = document.getElementById("throughput-tooltip");
  if (!svg || !legend) return;

  const width = 800;
  const height = 190;
  const padL = 48;
  const padR = 42;
  const padT = 12;
  const padB = 20;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const tokValues = history.map((h) => Math.max(0, Number(h.tokPerSec || 0)));
  const kvValues = history.map((h) => Math.max(0, Math.round(Number(h.kvSessions || 0))));
  const peakTok = tokValues.length ? Math.max(...tokValues) : 0;
  const peakKv = kvValues.length ? Math.max(...kvValues) : 0;
  const maxTok = Math.max(2.0, peakTok * 1.2);
  const kvStep = Math.max(1, Math.ceil(Math.max(1, peakKv * 1.25) / 4));
  const maxKv = kvStep * 4;

  const grid: string[] = [];
  for (let i = 0; i <= 4; i++) {
    const y = padT + (innerH * i) / 4;
    const tokTick = maxTok - (maxTok * i) / 4;
    const kvTick = maxKv - kvStep * i;
    grid.push(`<line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="var(--chart-grid)" stroke-width="1" />`);
    grid.push(`<text x="6" y="${y + 4}" fill="var(--accent)" font-size="10" font-family="var(--mono)">${tokTick.toFixed(1)}</text>`);
    grid.push(`<text x="${width - 6}" y="${y + 4}" text-anchor="end" fill="var(--status-info)" font-size="10" font-family="var(--mono)">${kvTick}</text>`);
  }

  const xScale = (idx: number, len: number): number => padL + (len <= 1 ? 0 : (idx / (len - 1)) * innerW);
  const yTok = (val: number): number => padT + ((maxTok - val) / maxTok) * innerH;
  const yKv = (val: number): number => padT + ((maxKv - val) / maxKv) * innerH;

  const shapes: string[] = [];
  if (history.length >= 2) {
    const tokPath = tokValues.map((v, i) => `${i === 0 ? "M" : "L"}${xScale(i, tokValues.length)},${yTok(v)}`).join(" ");
    const kvPath = kvValues.map((v, i) => `${i === 0 ? "M" : "L"}${xScale(i, kvValues.length)},${yKv(v)}`).join(" ");
    shapes.push(`<path data-series="throughput" d="${tokPath}" fill="none" stroke="var(--accent)" stroke-width="2" />`);
    shapes.push(`<path data-series="kv" d="${kvPath}" fill="none" stroke="var(--status-info)" stroke-width="2" />`);
  } else if (history.length === 1) {
    shapes.push(`<circle data-series="throughput" cx="${xScale(0, 1)}" cy="${yTok(tokValues[0] ?? 0)}" r="3" fill="var(--accent)" />`);
    shapes.push(`<circle data-series="kv" cx="${xScale(0, 1)}" cy="${yKv(kvValues[0] ?? 0)}" r="3" fill="var(--status-info)" />`);
  }

  const emptyHint =
    peakTok === 0 && peakKv === 0
      ? `<text x="${padL + innerW / 2}" y="${padT + innerH / 2 + 4}" text-anchor="middle" fill="var(--muted)" font-size="12" font-family="var(--sans)">Send a chat prompt to start live throughput samples</text>`
      : "";

  svg.innerHTML = `<rect x="0" y="0" width="${width}" height="${height}" fill="var(--chart-bg)" />${grid.join("")}${shapes.join("")}${emptyHint}`;

  attachChartCrosshair(svg, tooltipEl, history.length, padL, innerW, padT, innerH, (idx) => {
    const pt = history[idx];
    if (!pt) return "";
    return `${new Date(pt.at).toLocaleTimeString()} · ${pt.tokPerSec.toFixed(1)} tok/s · ${Math.round(pt.kvSessions)} KV`;
  });

  const latest = history[history.length - 1] ?? { tokPerSec: 0, kvSessions: 0 };
  legend.innerHTML = `<span class="legend-item"><span class="legend-dot" style="background:var(--accent)"></span>Throughput ${Number(latest.tokPerSec || 0).toFixed(1)} tok/s (left)</span><span class="legend-item"><span class="legend-dot" style="background:var(--status-info)"></span>KV sessions ${Math.round(Number(latest.kvSessions || 0))} (right)</span>`;
}

function labelsToText(labels: Record<string, string>, peerMap: Map<string, PeerDetail>): string {
  const parts: string[] = [];
  for (const [k, v] of Object.entries(labels || {})) {
    if (k === "peer_id") {
      const peer = peerMap.get(v);
      if (peer) {
        parts.push(`${k}=${shortPeer(v)} [${Number(peer.layer_range?.start || 0)}, ${Number(peer.layer_range?.end || 0)})`);
        continue;
      }
      parts.push(`${k}=${shortPeer(v)}`);
      continue;
    }
    parts.push(`${k}=${v}`);
  }
  return parts.join(", ");
}

function metricStatus(name: string, value: number): string {
  if (name === "harmony_failovers_total") {
    return value === 0 ? statusCell("ok", "0 failovers") : value <= 2 ? statusCell("warn", "recovering") : statusCell("bad", "frequent");
  }
  if (name === "harmony_peer_rtt_ms") {
    return value < 10 ? statusCell("ok", "low RTT") : value <= 50 ? statusCell("warn", "medium RTT") : statusCell("bad", "high RTT");
  }
  if (name === "harmony_active_peers") return value > 0 ? statusCell("ok", "online") : statusCell("bad", "no peers");
  if (name === "harmony_tokens_per_second") return value > 0 ? statusCell("ok", "decoding") : statusCell("warn", "idle");
  return statusCell("ok", "ok");
}

function matchesCategory(name: string, category: MetricCategory): boolean {
  if (category === "all") return true;
  if (category === "peers") {
    return /peer|rtt|loss|retransmit|mtu|stage|layer/.test(name);
  }
  if (category === "tokens") {
    return /token|kv|cache|early_exit|aswt|throughput/.test(name);
  }
  if (category === "governance") {
    return /audit|queue|rag|adapter|model|failover|request/.test(name);
  }
  return true;
}

export function renderMetricsTable(
  metricsBodyEl: HTMLElement,
  metrics: ParsedPrometheus,
  peerMap: Map<string, PeerDetail>,
  filter?: { query?: string; category?: MetricCategory },
): void {
  const query = (filter?.query ?? "").trim().toLowerCase();
  const category = filter?.category ?? "all";
  const rows = metrics.samples
    .filter((sample) => {
      if (!matchesCategory(sample.name, category)) return false;
      if (!query) return true;
      const help = (metrics.help[sample.name] ?? "").toLowerCase();
      return sample.name.toLowerCase().includes(query) || help.includes(query);
    })
    .map((sample) => {
      const help = metrics.help[sample.name] ?? "";
      const type = metrics.type[sample.name] ?? "";
      const labels = labelsToText(sample.labels, peerMap);
      return `
      <tr>
        <td class="mono">${escapeHtml(sample.name)}</td>
        <td class="mono">${escapeHtml(labels || "-")}</td>
        <td class="tabular-nums">${Number(sample.value).toLocaleString(undefined, { maximumFractionDigits: 6 })}</td>
        <td>${escapeHtml(type || "-")}</td>
        <td>${escapeHtml(help || "-")}</td>
        <td>${metricStatus(sample.name, Number(sample.value))}</td>
      </tr>
    `;
    })
    .join("");
  metricsBodyEl.innerHTML = rows || `<tr><td colspan="6">No matching metrics found</td></tr>`;
}
