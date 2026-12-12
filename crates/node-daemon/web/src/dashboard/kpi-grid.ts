import { normalizeHealthStatus } from "../shared/api-client.js";
import type { PeerDetail, SwarmStatus } from "../shared/types.js";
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

function badge(kind: "ok" | "warn" | "bad", label: string): string {
  return `<span class="dash-badge ${kind}">${label}</span>`;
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
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${(bytes / 1024).toFixed(1)} KB`;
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
  const localNodes =
    peers.length > 0
      ? status.peer_id
        ? peers.filter((p) => p.peer_id === status.peer_id).length
        : Math.max(0, totalNodes - meshPeers)
      : Math.max(0, totalNodes - meshPeers);
  const remoteNodes =
    peers.length > 0 ? Math.max(0, totalNodes - localNodes) : meshPeers;
  const totalLayers = Number(status.total_layers || 0);
  const modelCount = Number(status.model_count || 0);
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
  const kvSessions = Number(
    metricValue(metrics, "harmony_active_kv_sessions") || status.active_kv_sessions || 0,
  );
  const requests = Number(metricValue(metrics, "harmony_requests_total") || status.requests_total || 0);
  const failovers = Number(
    metricValue(metrics, "harmony_failovers_total") || status.failovers_total || 0,
  );

  const coverageBadge =
    coverage.covered === 0
      ? badge("bad", "NO WORKERS")
      : totalLayers > 0 && coverage.covered >= totalLayers
        ? badge("ok", "100% READY")
        : badge("warn", "PARTIAL");

  const meshBadge =
    totalNodes === 0
      ? badge("bad", "NO NODES")
      : healthyNodes >= totalNodes
        ? badge("ok", "HEALTHY")
        : healthyNodes > 0
          ? badge("warn", "DEGRADED")
          : badge("bad", "UNHEALTHY");
  const rttBadge = !Number.isFinite(meanRtt)
    ? badge("bad", "NO RTT")
    : meanRtt < 5
      ? badge("ok", "LAN")
      : meanRtt <= 50
        ? badge("warn", "WAN")
        : badge("bad", "HIGH RTT");
  const failoverBadge =
    failovers === 0 ? badge("ok", "STABLE") : failovers <= 2 ? badge("warn", "DEGRADED") : badge("bad", "UNSTABLE");

  const kvCompression = Number(
    metricValue(metrics, "harmony_kv_compression_ratio") || status.kv_compression_ratio || 1.0,
  );
  const kvSavedBytes = Number(metricValue(metrics, "harmony_kv_saved_bytes") || status.kv_saved_bytes || 0);
  const kvQuantMode = status.kv_quant_mode || "auto";
  const cacheHit = status.cache_hit || "none";
  const exactHits = status.cache_hits_total?.exact ?? 0;
  const semanticHits = status.cache_hits_total?.semantic ?? 0;
  const earlyExitLayer = status.early_exit_layer ?? null;
  const earlyExitsTotal = Number(
    status.early_exits_total ?? metricValue(metrics, "harmony_early_exits_total") ?? 0,
  );
  const activeAdapter = status.active_adapter || (status.available_adapters?.join(",") || "none");

  const ragSilos = Number(
    status.rag_silos ?? (Array.isArray(status.rag_route_peers) ? status.rag_route_peers.length : 0),
  );
  const indexedDocs = Number(status.indexed_documents || 0);
  const indexedChunks = Number(status.indexed_chunks || 0);
  const ragTopPeers = Number(status.rag_route_top_peers || 3);
  const clusterAuth = Boolean(status.cluster_auth_enabled);
  const apiAuth = Boolean(status.api_auth_enabled);
  const allowedPeers = Number(status.allowed_peers_count || 0);
  const auditRate = Number(status.audit_rate ?? 0.05);
  const queueTier = status.queue_tier || "consumer";

  const cards: Array<{ title: string; value: string; sublabel?: string; badge: string }> = [
    {
      title: "Pipeline Layer Coverage",
      value: `${coverage.covered} / ${totalLayers || "unknown"}   models=${modelCount}`,
      badge: coverageBadge,
    },
    {
      title: "Healthy Mesh Peers",
      value: `${healthyNodes} / ${totalNodes} ${totalNodes === 1 ? "node" : "nodes"}`,
      sublabel: `${localNodes} local · ${remoteNodes} remote ${remoteNodes === 1 ? "peer" : "peers"}`,
      badge: meshBadge,
    },
    {
      title: "Live Token Throughput",
      value: `${throughputToks.toFixed(2)} tok/s   verified=${Math.floor(verifiedTotal)}`,
      badge: throughputToks > 0 ? badge("ok", "ACTIVE") : badge("warn", "IDLE"),
    },
    {
      title: "Mean Inter-Stage QUIC RTT",
      value: Number.isFinite(meanRtt) ? `${meanRtt.toFixed(2)} ms` : "n/a",
      badge: rttBadge,
    },
    {
      title: "KV Sessions And Failovers",
      value: `kv=${kvSessions}   req=${Math.floor(requests)}   failovers=${Math.floor(failovers)}`,
      badge: failoverBadge,
    },
    {
      title: "TurboQuant KV Compression",
      value: `${kvCompression.toFixed(2)}x   saved=${formatBytes(kvSavedBytes)} (${kvQuantMode})`,
      badge: kvCompression >= 2.0 ? badge("ok", "TURBOQUANT") : badge("warn", kvQuantMode.toUpperCase()),
    },
    {
      title: "Cache, Early Exit & LoRA",
      value: `cache=${cacheHit} (ex=${exactHits}/sem=${semanticHits})   exit=${earlyExitLayer ?? "none"} (${earlyExitsTotal})   lora=${activeAdapter}`,
      badge: badge("ok", queueTier.toUpperCase()),
    },
    {
      title: "RAGRoute & Governance Tier",
      value: `silos=${ragSilos} (top=${ragTopPeers}) · docs=${indexedDocs}/${indexedChunks}ch · auth=${clusterAuth || apiAuth ? "on" : "open"} · allow=${allowedPeers} · audit=${(auditRate * 100).toFixed(0)}%`,
      badge: queueTier === "contributor" ? badge("ok", "CONTRIBUTOR") : badge("warn", "CONSUMER"),
    },
  ];

  kpisEl.innerHTML = cards
    .map(
      (c) => `
    <div class="kpi">
      <h3>${c.title}</h3>
      <div class="value">${c.value}</div>
      ${c.sublabel ? `<div class="mono">${c.sublabel}</div>` : ""}
      ${c.badge}
    </div>
  `,
    )
    .join("");
}
