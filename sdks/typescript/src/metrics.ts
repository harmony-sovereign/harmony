import type { CacheHitKind, QueueTier, SwarmMetrics } from "./types.js";

function unescapePromLabel(raw: string): string {
  return raw
    .replace(/\\n/g, "\n")
    .replace(/\\"/g, '"')
    .replace(/\\\\/g, "\\");
}

/**
 * Parse Prometheus text exposition from `/metrics?format=prom` into a strongly typed object.
 */
export function parsePrometheusMetrics(text: string): SwarmMetrics {
  let activePeers = 0;
  let verifiedTokensTotal = 0;
  let activeKvSessions = 0;
  let tokensPerSecond = 0;
  let requestsTotal = 0;
  let failoversTotal = 0;
  let totalLayers = 0;
  let kvCompressionRatio = 1;
  let kvSavedBytes = 0;
  const cacheHitsTotal: Record<CacheHitKind, number> = { exact: 0, semantic: 0, none: 0 };
  let earlyExitsTotal = 0;
  let lastEarlyExitLayer: number | null = null;
  const adapters: string[] = [];
  let ragRoutePeersCount = 0;
  const queueRequestsTotal: Record<QueueTier, number> = { contributor: 0, consumer: 0 };
  const stageForwardStepsTotal: Record<string, number> = {};
  let ragSilos = 0;
  let ragIndexedDocuments = 0;
  let ragIndexedChunks = 0;
  const peerRttMs: Record<string, number> = {};
  const models: string[] = [];

  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (line.length === 0 || line.startsWith("#")) {
      continue;
    }

    const rttMatch = /^harmony_peer_rtt_ms\{peer_id="((?:\\.|[^"\\])*)"\}\s+([+-]?\d+(?:\.\d+)?)$/.exec(
      line,
    );
    if (rttMatch?.[1] !== undefined && rttMatch[2] !== undefined) {
      peerRttMs[unescapePromLabel(rttMatch[1])] = Number.parseFloat(rttMatch[2]);
      continue;
    }

    const modelMatch = /^harmony_model_info\{model_id="((?:\\.|[^"\\])*)"\}\s+\d+/.exec(line);
    if (modelMatch?.[1] !== undefined) {
      models.push(unescapePromLabel(modelMatch[1]));
      continue;
    }

    const cacheMatch =
      /^harmony_cache_hits_total\{tier="(exact|semantic|none)"\}\s+([+-]?\d+(?:\.\d+)?)$/.exec(
        line,
      );
    if (cacheMatch?.[1] !== undefined && cacheMatch[2] !== undefined) {
      const tier = cacheMatch[1] as CacheHitKind;
      cacheHitsTotal[tier] = Number.parseFloat(cacheMatch[2]);
      continue;
    }

    const adapterMatch =
      /^harmony_adapter_info\{adapter_id="((?:\\.|[^"\\])*)"\}\s+\d+/.exec(line);
    if (adapterMatch?.[1] !== undefined) {
      adapters.push(unescapePromLabel(adapterMatch[1]));
      continue;
    }

    const queueMatch =
      /^harmony_queue_requests_total\{queue_tier="(contributor|consumer)"\}\s+([+-]?\d+(?:\.\d+)?)$/.exec(
        line,
      );
    if (queueMatch?.[1] !== undefined && queueMatch[2] !== undefined) {
      const tier = queueMatch[1] as QueueTier;
      queueRequestsTotal[tier] = Number.parseFloat(queueMatch[2]);
      continue;
    }

    const stageMatch =
      /^harmony_stage_forward_steps_total\{peer_id="((?:\\.|[^"\\])*)"[^}]*\}\s+([+-]?\d+(?:\.\d+)?)$/.exec(
        line,
      );
    if (stageMatch?.[1] !== undefined && stageMatch[2] !== undefined) {
      stageForwardStepsTotal[unescapePromLabel(stageMatch[1])] = Number.parseFloat(stageMatch[2]);
      continue;
    }

    const spaceIdx = line.indexOf(" ");
    if (spaceIdx === -1) {
      continue;
    }
    const name = line.slice(0, spaceIdx).trim();
    const num = Number.parseFloat(line.slice(spaceIdx + 1).trim());
    if (Number.isNaN(num)) {
      continue;
    }

    switch (name) {
      case "harmony_active_peers":
        activePeers = num;
        break;
      case "harmony_verified_tokens_total":
        verifiedTokensTotal = num;
        break;
      case "harmony_active_kv_sessions":
        activeKvSessions = num;
        break;
      case "harmony_tokens_per_second":
        tokensPerSecond = num;
        break;
      case "harmony_requests_total":
        requestsTotal = num;
        break;
      case "harmony_failovers_total":
        failoversTotal = num;
        break;
      case "harmony_total_layers":
        totalLayers = num;
        break;
      case "harmony_kv_compression_ratio":
        kvCompressionRatio = num;
        break;
      case "harmony_kv_saved_bytes":
        kvSavedBytes = num;
        break;
      case "harmony_early_exits_total":
        earlyExitsTotal = num;
        break;
      case "harmony_last_early_exit_layer":
        lastEarlyExitLayer = num > 0 ? num : null;
        break;
      case "harmony_rag_route_peers_count":
        ragRoutePeersCount = num;
        break;
      case "harmony_rag_silos":
        ragSilos = num;
        break;
      case "harmony_rag_indexed_documents":
        ragIndexedDocuments = num;
        break;
      case "harmony_rag_indexed_chunks":
        ragIndexedChunks = num;
        break;
      default:
        break;
    }
  }

  return {
    activePeers,
    verifiedTokensTotal,
    activeKvSessions,
    tokensPerSecond,
    requestsTotal,
    failoversTotal,
    totalLayers,
    kvCompressionRatio,
    kvSavedBytes,
    cacheHitsTotal,
    earlyExitsTotal,
    lastEarlyExitLayer,
    adapters,
    ragRoutePeersCount,
    queueRequestsTotal,
    stageForwardStepsTotal,
    ragSilos,
    ragIndexedDocuments,
    ragIndexedChunks,
    peerRttMs,
    models,
  };
}
