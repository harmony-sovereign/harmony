import { normalizeHealthStatus } from "../shared/api-client.js";
import type { PeerDetail, SwarmStatus } from "../shared/types.js";
import { escapeHtml } from "../chat/message-list.js";
import type { CoverageSummary } from "./pipeline-topology.js";

export interface PromSample {
  name: string;
  labels: Record<string, string>;
  value: number;
}

export interface ParsedPrometheus {
  help: Record<string, string>;
  type: Record<string, string>;
  samples: PromSample[];
}

function mean(values: number[]): number {
  if (!values.length) return Number.NaN;
  return values.reduce((a, b) => a + b, 0) / values.length;
}

export function metricValue(metrics: ParsedPrometheus, name: string): number {
  const sample = metrics.samples.find((s) => s.name === name);
  return sample ? sample.value : 0;
}

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${Math.round(bytes)} B`;
}

function infoPopover(
  label: string,
  what: string,
  target: string,
  metricName: string,
  alignRight = false,
): string {
  return `
    <div class="info-popover-wrap${alignRight ? " align-right" : ""}">
      <button type="button" class="info-trigger" aria-label="About ${escapeHtml(label)}" aria-expanded="false">?</button>
      <div class="info-popover" role="tooltip">
        <strong>What it is</strong>
        <p>${escapeHtml(what)}</p>
        <strong>Healthy target</strong>
        <p>${escapeHtml(target)}</p>
        <div class="info-metric-name">${escapeHtml(metricName)}</div>
      </div>
    </div>
  `;
}

export function updateKpis(
  kpisEl: HTMLElement,
  status: SwarmStatus,
  metrics: ParsedPrometheus,
  throughputToks: number,
  coverage: CoverageSummary,
): void {
  const knownPeers = Number(status.known_peers || 0);
  const meshPeers = Number(status.mesh_peers || 0);
  const peers = Array.isArray(status.peers) ? status.peers : [];
  const totalNodes = peers.length > 0 ? peers.length : Math.max(knownPeers, meshPeers);
  const healthyNodes =
    peers.length > 0
      ? peers.filter((p) => normalizeHealthStatus(p.health_status) === "HEALTHY").length
      : knownPeers;

  const gpuNodes = peers.filter((p) => Number(p.available_vram_mb || 0) > 0).length;
  const cpuNodes = Math.max(0, totalNodes - gpuNodes);
  const hwSummaryParts: string[] = [];
  if (gpuNodes > 0) hwSummaryParts.push(`${gpuNodes} GPU`);
  if (cpuNodes > 0) hwSummaryParts.push(`${cpuNodes} CPU`);
  const hwSummary = hwSummaryParts.length > 0 ? hwSummaryParts.join(" · ") : "No workers yet";

  const totalLayers = Number(status.total_layers || 0);
  const verifiedTotal = Number(
    metricValue(metrics, "harmony_verified_tokens_total") || status.verified_tokens_total || 0,
  );
  const meanRtt = mean(
    peers
      .filter(
        (p: PeerDetail) =>
          p.is_local !== true &&
          (!status.peer_id || p.peer_id !== status.peer_id) &&
          p.rtt_ms !== null &&
          p.rtt_ms !== undefined,
      )
      .map((p: PeerDetail) => Number(p.rtt_ms))
      .filter((v) => Number.isFinite(v)),
  );

  const covPct = totalLayers > 0 ? Math.min(100, Math.round((coverage.covered / totalLayers) * 100)) : 0;
  const computedOverlapLayers = (coverage.overlaps ?? []).reduce(
    (sum, r) => sum + Math.max(0, r.end - r.start),
    0,
  );
  const statusOverlapCount = Number(
    (status as SwarmStatus & { overlapping_layer_count?: number }).overlapping_layer_count ?? 0,
  );
  const overlappingLayerCount =
    Number.isFinite(statusOverlapCount) && statusOverlapCount > 0
      ? statusOverlapCount
      : computedOverlapLayers;
  const hasOverlap = overlappingLayerCount > 0;
  const hasGap = coverage.gaps.length > 0;
  const covSub =
    coverage.covered === 0
      ? "Waiting for layer assignments"
      : hasOverlap && hasGap
        ? `${coverage.gaps.length} gap(s) and ${overlappingLayerCount} overlapping layer(s) detected`
        : hasOverlap
          ? `Overlap on ${overlappingLayerCount} layer(s)`
          : totalLayers > 0 && coverage.covered >= totalLayers
            ? "Every transformer layer is assigned"
            : `${coverage.gaps.length} uncovered gap(s) · /readyz warming up`;
  const covBarClass =
    coverage.covered === 0 ? "bad" : hasGap || hasOverlap ? "warn" : "";

  const rttDisplay = Number.isFinite(meanRtt) ? `${meanRtt.toFixed(1)} ms` : "Local only";
  const rttSub = !Number.isFinite(meanRtt)
    ? "In-process execution"
    : meanRtt < 10
      ? "Target < 10 ms LAN"
      : meanRtt <= 50
        ? "Elevated RTT · check Wi-Fi or link"
        : "High RTT · > 50 ms";

  const throughputState = throughputToks > 0 ? "Active" : "Idle";
  const throughputSub = `${throughputState} · ${Math.floor(verifiedTotal).toLocaleString()} verified tokens`;

  kpisEl.innerHTML = `
    <div class="metric-block">
      <div class="metric-label-row">
        <span class="metric-label">Layer coverage</span>
        ${infoPopover(
          "Layer coverage",
          "Half-open [start, end) layer slices assigned across workers. Gaps or overlaps prevent clean pipeline routing.",
          "100% coverage holds /readyz in ready state; < 100% holds /readyz in warming_up.",
          "harmony_total_layers",
        )}
      </div>
      <div class="metric-value tabular-nums">${coverage.covered} / ${totalLayers || "--"}</div>
      <div class="metric-bar"><div class="metric-bar-fill ${covBarClass}" style="width:${covPct}%"></div></div>
      <div class="metric-sub">${escapeHtml(covSub)}</div>
    </div>

    <div class="metric-block">
      <div class="metric-label-row">
        <span class="metric-label">Healthy nodes</span>
        ${infoPopover(
          "Healthy nodes",
          "Gateway and compute workers passing heartbeat health checks, split by GPU (VRAM > 0) vs CPU.",
          "All registered peers healthy with 0 quarantined nodes.",
          "harmony_active_peers",
        )}
      </div>
      <div class="metric-value tabular-nums">${healthyNodes} / ${totalNodes}</div>
      <div class="metric-sub">${escapeHtml(hwSummary)}</div>
    </div>

    <div class="metric-block">
      <div class="metric-label-row">
        <span class="metric-label">Throughput</span>
        ${infoPopover(
          "Throughput",
          "Rolling verified token generation rate across the pipeline.",
          "Steady decode speed matching GPU/CPU tier; 0.0 tok/s when idle.",
          "harmony_tokens_per_second",
        )}
      </div>
      <div class="metric-value tabular-nums">${throughputToks.toFixed(1)} tok/s</div>
      <div class="metric-sub">${escapeHtml(throughputSub)}</div>
    </div>

    <div class="metric-block">
      <div class="metric-label-row">
        <span class="metric-label">Inter-stage RTT</span>
        ${infoPopover(
          "Inter-stage RTT",
          "Mean QUIC round-trip latency between pipeline hops. Spikes come from Wi-Fi jitter, CPU stalls, or firewall hairpinning.",
          "Target < 10 ms on wired LAN.",
          "harmony_peer_rtt_ms",
          true,
        )}
      </div>
      <div class="metric-value tabular-nums">${escapeHtml(rttDisplay)}</div>
      <div class="metric-sub">${escapeHtml(rttSub)}</div>
    </div>
  `;

  const capEl = document.getElementById("capabilities-row");
  if (capEl) {
    const kvSessions = Number(
      metricValue(metrics, "harmony_active_kv_sessions") || status.active_kv_sessions || 0,
    );
    const requests = Number(metricValue(metrics, "harmony_requests_total") || status.requests_total || 0);
    const failovers = Number(metricValue(metrics, "harmony_failovers_total") || status.failovers_total || 0);
    const kvCompression = Number(
      metricValue(metrics, "harmony_kv_compression_ratio") || status.kv_compression_ratio || 1.0,
    );
    const kvSavedBytes = Number(metricValue(metrics, "harmony_kv_saved_bytes") || status.kv_saved_bytes || 0);
    const kvQuantMode = status.kv_quant_mode || "auto";

    const exactHits = status.cache_hits_total?.exact ?? 0;
    const semanticHits = status.cache_hits_total?.semantic ?? 0;
    const cacheText =
      exactHits + semanticHits === 0
        ? "No cache hits yet"
        : `${exactHits} exact · ${semanticHits} semantic`;
    const earlyExitLayer = status.early_exit_layer ?? null;
    const earlyExitsTotal = Number(
      status.early_exits_total ?? metricValue(metrics, "harmony_early_exits_total") ?? 0,
    );
    const exitText =
      earlyExitLayer !== null ? `Early exit L${earlyExitLayer} (${earlyExitsTotal})` : "Early exit off";
    const activeAdapter = status.active_adapter || (status.available_adapters?.length ? status.available_adapters.join(", ") : "No LoRA");

    const ragSilos = Number(
      status.rag_silos ?? (Array.isArray(status.rag_route_peers) ? status.rag_route_peers.length : 0),
    );
    const indexedDocs = Number(status.indexed_documents || 0);
    const indexedChunks = Number(status.indexed_chunks || 0);
    const auditRate = Number(status.audit_rate ?? 0.05);
    const queueTier = status.queue_tier || "consumer";

    capEl.innerHTML = `
      <div class="cap-item">
        <div class="cap-title-row">
          <span class="cap-title">KV sessions &amp; failovers</span>
          ${infoPopover(
            "KV sessions and failovers",
            "Active KV cache sessions, total served requests, and automatic route failovers triggered by peer timeouts or faults.",
            "0 failovers indicates stable pipeline routing.",
            "harmony_active_kv_sessions · harmony_failovers_total",
          )}
        </div>
        <div class="cap-detail">${kvSessions} active · ${Math.floor(requests)} req · ${Math.floor(failovers)} failovers</div>
      </div>

      <div class="cap-item">
        <div class="cap-title-row">
          <span class="cap-title">KV compression (TurboQuant)</span>
          ${infoPopover(
            "KV compression",
            "TurboQuant shrinks KV cache memory on RAM-constrained workers while keeping GPU attention in FP16 where supported.",
            "Higher ratio saves RAM for longer context windows.",
            "harmony_kv_compression_ratio · harmony_kv_saved_bytes",
          )}
        </div>
        <div class="cap-detail">${kvCompression.toFixed(2)}x · ${formatBytes(kvSavedBytes)} saved · ${escapeHtml(kvQuantMode)}</div>
      </div>

      <div class="cap-item">
        <div class="cap-title-row">
          <span class="cap-title">Cache, early exit &amp; LoRA</span>
          ${infoPopover(
            "Cache, early exit and LoRA",
            "Exact and semantic prompt cache hits, confidence-gated early-exit layer count, and active hot-swappable LoRA adapter.",
            "Cache hits and early exits reduce latency without sacrificing quality.",
            "harmony_cache_hits_total · harmony_early_exits_total",
          )}
        </div>
        <div class="cap-detail">${escapeHtml(cacheText)} · ${escapeHtml(exitText)} · ${escapeHtml(activeAdapter)}</div>
      </div>

      <div class="cap-item">
        <div class="cap-title-row">
          <span class="cap-title">Retrieval &amp; governance</span>
          ${infoPopover(
            "Retrieval and governance",
            "Federated RAG silos, indexed documents/chunks, risk-adaptive audit sampling rate, and queue tier (consumer = standard single-user/small-team scheduling).",
            "Contributors earn priority scheduling; audit rate decays to 5% on healthy peers.",
            "harmony_rag_silos · harmony_queue_requests_total",
            true,
          )}
        </div>
        <div class="cap-detail">${ragSilos} silos · ${indexedDocs} docs (${indexedChunks} ch) · ${(auditRate * 100).toFixed(0)}% audit · ${escapeHtml(queueTier)}</div>
      </div>
    `;
  }

  const summaryEl = document.getElementById("cluster-summary-line");
  if (summaryEl) {
    const modelName = status.models?.[0] ?? "swarm-auto";
    summaryEl.textContent = `${modelName} · ${totalNodes} ${totalNodes === 1 ? "node" : "nodes"} · ${coverage.covered}/${totalLayers || "--"} layers`;
  }
}
