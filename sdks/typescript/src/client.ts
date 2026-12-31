import { GatewayUnavailableError, HarmonySovereignError } from "./errors.js";
import { HttpTransport } from "./http.js";
import { parsePrometheusMetrics } from "./metrics.js";
import { ReceiptsResource } from "./receipts.js";
import { parseSseDataStream } from "./sse.js";
import type {
  CacheHitKind,
  DeepResearchParams,
  DeepResearchResponse,
  HarmonySovereignClientOptions,
  QueueTier,
  RagChunk,
  RagDeleteResponse,
  RagDocumentSummary,
  RagIngestParams,
  RagIngestResponse,
  RagQueryParams,
  RagQueryResponse,
  ResearchEvent,
  SignedInferenceReceipt,
  SwarmMetrics,
  SwarmStageStatus,
  SwarmStatus,
  WaitUntilReadyOptions,
} from "./types.js";

function encodeBase64(bytes: Uint8Array): string {
  const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  let out = "";
  for (let i = 0; i < bytes.length; i += 3) {
    const b0 = bytes[i] ?? 0;
    const b1 = bytes[i + 1] ?? 0;
    const b2 = bytes[i + 2] ?? 0;
    out += alphabet[b0 >> 2] ?? "";
    out += alphabet[((b0 & 0x03) << 4) | (b1 >> 4)] ?? "";
    out += i + 1 < bytes.length ? (alphabet[((b1 & 0x0f) << 2) | (b2 >> 6)] ?? "") : "=";
    out += i + 2 < bytes.length ? (alphabet[b2 & 0x3f] ?? "") : "=";
  }
  return out;
}

function parseCacheHitKind(raw: unknown): CacheHitKind {
  return raw === "exact" || raw === "semantic" || raw === "none" ? raw : "none";
}

function parseQueueTier(raw: unknown): QueueTier {
  return raw === "contributor" || raw === "consumer" ? raw : "consumer";
}

function parseOptionalNumber(raw: unknown): number | null {
  return typeof raw === "number" && Number.isFinite(raw) ? raw : null;
}

function parseOptionalString(raw: unknown): string | null {
  return typeof raw === "string" && raw.length > 0 ? raw : null;
}

function parseStringArray(raw: unknown): string[] {
  return Array.isArray(raw) ? raw.map(String) : [];
}

function parseOptionalInferenceReceipt(raw: unknown): SignedInferenceReceipt | undefined {
  if (raw === null || raw === undefined || typeof raw !== "object" || Array.isArray(raw)) {
    return undefined;
  }
  const obj = raw as Record<string, unknown>;
  if (
    typeof obj["receipt"] !== "object" ||
    obj["receipt"] === null ||
    typeof obj["jws"] !== "object" ||
    obj["jws"] === null
  ) {
    return undefined;
  }
  return raw as SignedInferenceReceipt;
}

function mapRagChunk(raw: Record<string, unknown>): RagChunk {
  return {
    peerId: String(raw["peer_id"] ?? ""),
    sourceId: String(raw["source_id"] ?? ""),
    text: String(raw["text"] ?? ""),
    score: Number(raw["score"] ?? 0),
    hammingDistance: Number(raw["hamming_distance"] ?? 0),
  };
}

function mapResearchEvent(raw: Record<string, unknown>): ResearchEvent {
  const kind = raw["type"];
  switch (kind) {
    case "progress":
      return {
        type: "progress",
        message: String(raw["message"] ?? ""),
      };
    case "iteration_start":
      return {
        type: "iteration_start",
        iteration: Number(raw["iteration"] ?? 0),
        maxIterations: Number(raw["max_iterations"] ?? 0),
        subQueriesPlanned: Number(raw["sub_queries_planned"] ?? 0),
        planTicks: Number(raw["plan_ticks"] ?? 0),
      };
    case "sub_query_dispatched":
      return {
        type: "sub_query_dispatched",
        iteration: Number(raw["iteration"] ?? 0),
        subQueryId: Number(raw["sub_query_id"] ?? 0),
        question: String(raw["question"] ?? ""),
        chunkPreview: String(raw["chunk_preview"] ?? ""),
      };
    case "sub_query_completed":
      return {
        type: "sub_query_completed",
        iteration: Number(raw["iteration"] ?? 0),
        subQueryId: Number(raw["sub_query_id"] ?? 0),
        answer: String(raw["answer"] ?? ""),
        tokensUsed: Number(raw["tokens_used"] ?? 0),
        servedBy: String(raw["served_by"] ?? ""),
        latencyMs: Number(raw["latency_ms"] ?? 0),
      };
    case "final_answer": {
      const planTimeMs = Number(raw["plan_time_ms"] ?? 0);
      const fanOutWallMs = Number(raw["fan_out_wall_ms"] ?? 0);
      const peersUsed = Number(raw["peers_used"] ?? 0);
      return {
        type: "final_answer",
        answer: String(raw["answer"] ?? ""),
        aggregate: String(raw["aggregate"] ?? ""),
        iterationsExecuted: Number(raw["iterations_executed"] ?? 0),
        subQueriesExecuted: Number(raw["sub_queries_executed"] ?? 0),
        peersUsed,
        planTicks: Number(raw["plan_ticks"] ?? 0),
        planTimeMs,
        fanOutWallMs,
        totalLatencyMs:
          typeof raw["total_latency_ms"] === "number" ? raw["total_latency_ms"] : fanOutWallMs,
        ttftMs: typeof raw["ttft_ms"] === "number" ? raw["ttft_ms"] : planTimeMs,
        tokensPerSecond: Number(raw["tokens_per_second"] ?? 0),
        stageHops: typeof raw["stage_hops"] === "number" ? raw["stage_hops"] : peersUsed,
        kvQuantMode: typeof raw["kv_quant_mode"] === "string" ? raw["kv_quant_mode"] : null,
        cacheHit: parseCacheHitKind(raw["cache_hit"]),
        earlyExitLayer: parseOptionalNumber(raw["early_exit_layer"]),
        activeAdapter: parseOptionalString(raw["active_adapter"]),
        ragRoutePeers: parseStringArray(raw["rag_route_peers"]),
        queueTier: parseQueueTier(raw["queue_tier"]),
        parametricFallback: Boolean(raw["parametric_fallback"]),
        timelineNotice: parseOptionalString(raw["timeline_notice"]),
        ...(parseOptionalInferenceReceipt(raw["inference_receipt"])
          ? { inferenceReceipt: parseOptionalInferenceReceipt(raw["inference_receipt"]) }
          : {}),
      };
    }
    case "error": {
      const errObj = raw["error"] as { message?: unknown } | undefined;
      throw new HarmonySovereignError(String(errObj?.message ?? "Deep research stream failed"));
    }
    default:
      throw new HarmonySovereignError(`Unknown research stream event type: ${String(kind)}`);
  }
}

export class RagResource {
  constructor(private readonly transport: HttpTransport) {}

  public async query(params: RagQueryParams): Promise<RagQueryResponse> {
    const body: Record<string, unknown> = {
      query: params.query,
      top_k: params.topK,
      max_tokens: params.maxTokens,
    };
    if (params.documentIds && params.documentIds.length > 0) {
      body["document_ids"] = params.documentIds;
    }
    const response = await this.transport.request("/v1/rag/query", {
      method: "POST",
      body,
      signal: params.signal,
    });
    const raw = (await response.json()) as Record<string, unknown>;
    const rawChunks = Array.isArray(raw["chunks"])
      ? (raw["chunks"] as Array<Record<string, unknown>>)
      : [];
    const queriedPeers = Number(raw["queried_peers"] ?? 0);
    const latencyMs = Number(raw["latency_ms"] ?? 0);
    return {
      query: String(raw["query"] ?? params.query),
      embedderId: String(raw["embedder_id"] ?? ""),
      queryLshSignature: String(raw["query_lsh_signature"] ?? ""),
      topK: Number(raw["top_k"] ?? params.topK ?? 5),
      queriedPeers,
      latencyMs,
      totalLatencyMs:
        typeof raw["total_latency_ms"] === "number" ? raw["total_latency_ms"] : latencyMs,
      ttftMs: typeof raw["ttft_ms"] === "number" ? raw["ttft_ms"] : null,
      tokensPerSecond:
        typeof raw["tokens_per_second"] === "number" ? raw["tokens_per_second"] : null,
      stageHops: typeof raw["stage_hops"] === "number" ? raw["stage_hops"] : queriedPeers,
      kvQuantMode: typeof raw["kv_quant_mode"] === "string" ? raw["kv_quant_mode"] : null,
      cacheHit: parseCacheHitKind(raw["cache_hit"]),
      earlyExitLayer: parseOptionalNumber(raw["early_exit_layer"]),
      activeAdapter: parseOptionalString(raw["active_adapter"]),
      ragRoutePeers: parseStringArray(raw["rag_route_peers"]),
      queueTier: parseQueueTier(raw["queue_tier"]),
      chunks: rawChunks.map(mapRagChunk),
      answer: typeof raw["answer"] === "string" ? raw["answer"] : null,
      ...(parseOptionalInferenceReceipt(raw["inference_receipt"])
        ? { inferenceReceipt: parseOptionalInferenceReceipt(raw["inference_receipt"]) }
        : {}),
    };
  }

  public async ingestDocument(params: RagIngestParams): Promise<RagIngestResponse> {
    const payload: Record<string, unknown> = {
      filename: params.filename,
      tags: params.tags ?? [],
    };
    if (params.bytes !== undefined) {
      payload["content_base64"] = encodeBase64(params.bytes);
    } else if (params.contentBase64 !== undefined) {
      payload["content_base64"] = params.contentBase64;
    } else if (params.content !== undefined) {
      payload["content"] = params.content;
    } else {
      throw new HarmonySovereignError("ingestDocument requires content, contentBase64, or bytes");
    }
    const response = await this.transport.request("/v1/rag/documents", {
      method: "POST",
      body: payload,
      signal: params.signal,
    });
    const raw = (await response.json()) as Record<string, unknown>;
    return {
      documentId: String(raw["document_id"] ?? ""),
      blake3: String(raw["blake3"] ?? ""),
      deduplicated: Boolean(raw["deduplicated"]),
      filename: String(raw["filename"] ?? params.filename),
      chunksIndexed: Number(raw["chunks_indexed"] ?? 0),
      totalDocuments: Number(raw["total_documents"] ?? 0),
    };
  }

  public async listDocuments(options?: {
    tag?: string;
    signal?: AbortSignal;
  }): Promise<{ documents: RagDocumentSummary[]; totalDocuments: number }> {
    const qs =
      options?.tag && options.tag.trim().length > 0
        ? `?tag=${encodeURIComponent(options.tag.trim())}`
        : "";
    const response = await this.transport.request(`/v1/rag/documents${qs}`, {
      method: "GET",
      signal: options?.signal,
    });
    const raw = (await response.json()) as Record<string, unknown>;
    const rawDocs = Array.isArray(raw["documents"])
      ? (raw["documents"] as Array<Record<string, unknown>>)
      : [];
    const documents: RagDocumentSummary[] = rawDocs.map((d) => ({
      documentId: String(d["document_id"] ?? ""),
      blake3: String(d["blake3"] ?? ""),
      filename: String(d["filename"] ?? ""),
      chunks: Number(d["chunks"] ?? 0),
      compressedBytes: Number(d["compressed_bytes"] ?? 0),
      sourcePeer: String(d["source_peer"] ?? ""),
      timestamp: Number(d["timestamp"] ?? 0),
      tags: parseStringArray(d["tags"]),
      vectorsReady: d["vectors_ready"] === undefined ? true : Boolean(d["vectors_ready"]),
    }));
    return {
      documents,
      totalDocuments:
        typeof raw["total_documents"] === "number" ? raw["total_documents"] : documents.length,
    };
  }

  public async deleteDocument(
    documentId: string,
    options?: { tag?: string; signal?: AbortSignal },
  ): Promise<RagDeleteResponse> {
    const qs =
      options?.tag && options.tag.trim().length > 0
        ? `?tag=${encodeURIComponent(options.tag.trim())}`
        : "";
    const response = await this.transport.request(
      `/v1/rag/documents/${encodeURIComponent(documentId)}${qs}`,
      {
        method: "DELETE",
        signal: options?.signal,
      },
    );
    const raw = (await response.json()) as Record<string, unknown>;
    return {
      documentId: String(raw["document_id"] ?? documentId),
      deleted: Boolean(raw["deleted"]),
      tagDetachedOnly: Boolean(raw["tag_detached_only"]),
      chunksRemoved: Number(raw["chunks_removed"] ?? 0),
      totalDocuments: Number(raw["total_documents"] ?? 0),
    };
  }
}

export class ResearchResource {
  constructor(private readonly transport: HttpTransport) {}

  public async deep(params: DeepResearchParams): Promise<DeepResearchResponse> {
    const body: Record<string, unknown> = {
      query: params.query,
      max_iterations: params.maxIterations,
      context_threshold_chars: params.contextThresholdChars,
      top_k: params.topK,
      stream: false,
    };
    if (params.documentIds && params.documentIds.length > 0) {
      body["document_ids"] = params.documentIds;
    }
    const response = await this.transport.request("/v1/research/deep", {
      method: "POST",
      body,
      signal: params.signal,
    });
    const raw = (await response.json()) as Record<string, unknown>;
    const rawChunks = Array.isArray(raw["chunks"])
      ? (raw["chunks"] as Array<Record<string, unknown>>)
      : [];
    const rawIterations = Array.isArray(raw["iterations"])
      ? (raw["iterations"] as Array<Record<string, unknown>>)
      : [];
    const rawSubAnswers = Array.isArray(raw["sub_answers"])
      ? (raw["sub_answers"] as Array<Record<string, unknown>>)
      : [];

    const peersUsed = Number(raw["peers_used"] ?? 0);
    const planTimeMs = Number(raw["plan_time_ms"] ?? 0);
    const fanOutWallMs = Number(raw["fan_out_wall_ms"] ?? 0);

    return {
      query: String(raw["query"] ?? params.query),
      answer: String(raw["answer"] ?? ""),
      aggregate: String(raw["aggregate"] ?? ""),
      contextChars: Number(raw["context_chars"] ?? 0),
      contextThresholdChars: Number(raw["context_threshold_chars"] ?? 16_000),
      chunks: rawChunks.map(mapRagChunk),
      iterations: rawIterations.map((it) => ({
        iteration: Number(it["iteration"] ?? 0),
        subQueries: Number(it["sub_queries"] ?? 0),
        planTicks: Number(it["plan_ticks"] ?? 0),
        planTimeMs: Number(it["plan_time_ms"] ?? 0),
        fanOutWallMs: Number(it["fan_out_wall_ms"] ?? 0),
      })),
      subAnswers: rawSubAnswers.map((sa) => ({
        id: Number(sa["id"] ?? 0),
        iteration: Number(sa["iteration"] ?? 0),
        answer: String(sa["answer"] ?? ""),
        tokensUsed: Number(sa["tokens_used"] ?? 0),
        servedBy: String(sa["served_by"] ?? ""),
        latencyMs: Number(sa["latency_ms"] ?? 0),
      })),
      peersUsed,
      planTicks: Number(raw["plan_ticks"] ?? 0),
      planTimeMs,
      fanOutWallMs,
      fanOutBusyMs: Number(raw["fan_out_busy_ms"] ?? 0),
      totalLatencyMs:
        typeof raw["total_latency_ms"] === "number" ? raw["total_latency_ms"] : fanOutWallMs,
      ttftMs: typeof raw["ttft_ms"] === "number" ? raw["ttft_ms"] : planTimeMs,
      tokensPerSecond: Number(raw["tokens_per_second"] ?? 0),
      stageHops: typeof raw["stage_hops"] === "number" ? raw["stage_hops"] : peersUsed,
      kvQuantMode: typeof raw["kv_quant_mode"] === "string" ? raw["kv_quant_mode"] : null,
      cacheHit: parseCacheHitKind(raw["cache_hit"]),
      earlyExitLayer: parseOptionalNumber(raw["early_exit_layer"]),
      activeAdapter: parseOptionalString(raw["active_adapter"]),
      ragRoutePeers: parseStringArray(raw["rag_route_peers"]),
      queueTier: parseQueueTier(raw["queue_tier"]),
      parametricFallback: Boolean(raw["parametric_fallback"]),
      timelineNotice: parseOptionalString(raw["timeline_notice"]),
      ...(parseOptionalInferenceReceipt(raw["inference_receipt"])
        ? { inferenceReceipt: parseOptionalInferenceReceipt(raw["inference_receipt"]) }
        : {}),
    };
  }

  public async *deepStream(params: DeepResearchParams): AsyncIterable<ResearchEvent> {
    const body: Record<string, unknown> = {
      query: params.query,
      max_iterations: params.maxIterations,
      context_threshold_chars: params.contextThresholdChars,
      top_k: params.topK,
      stream: true,
    };
    if (params.documentIds && params.documentIds.length > 0) {
      body["document_ids"] = params.documentIds;
    }
    const response = await this.transport.request("/v1/research/deep", {
      method: "POST",
      accept: "text/event-stream",
      body,
      signal: params.signal,
      stream: true,
    });
    if (!response.body) {
      throw new GatewayUnavailableError("Gateway returned an empty SSE stream body");
    }
    for await (const data of parseSseDataStream(response.body, params.signal)) {
      const parsed = JSON.parse(data) as Record<string, unknown>;
      yield mapResearchEvent(parsed);
    }
  }
}

export class ClusterResource {
  constructor(private readonly transport: HttpTransport) {}

  public async status(options?: { signal?: AbortSignal }): Promise<SwarmStatus> {
    const response = await this.transport.request("/v1/swarm/status?format=json", {
      method: "GET",
      signal: options?.signal,
    });
    const raw = (await response.json()) as Record<string, unknown>;
    const coverage = (raw["layer_coverage"] ?? {}) as Record<string, unknown>;
    const localModelRaw = raw["local_model"] as Record<string, unknown> | null | undefined;
    const rawPeers = Array.isArray(raw["peers"])
      ? (raw["peers"] as Array<Record<string, unknown>>)
      : [];
    const rawStages = Array.isArray(raw["stages"])
      ? (raw["stages"] as Array<Record<string, unknown>>)
      : [];
    const rawCacheHits = (raw["cache_hits_total"] ?? {}) as Record<string, unknown>;

    const stages: SwarmStageStatus[] = rawStages.map((s) => {
      const range = (s["layer_range"] ?? {}) as Record<string, unknown>;
      return {
        stageIndex: Number(s["stage_index"] ?? 0),
        peerId: String(s["peer_id"] ?? ""),
        listenAddr: String(s["listen_addr"] ?? ""),
        layerRange: { start: Number(range["start"] ?? 0), end: Number(range["end"] ?? 0) },
        status: String(s["status"] ?? "HEALTHY"),
        rttMs: typeof s["rtt_ms"] === "number" ? s["rtt_ms"] : null,
        forwardSteps: Number(s["forward_steps"] ?? 0),
        verifiedTokens: Number(s["verified_tokens"] ?? 0),
        forwardedTokens: Number(s["forwarded_tokens"] ?? 0),
        activeSessions: Number(s["active_sessions"] ?? 0),
        queueDepth: Number(s["queue_depth"] ?? 0),
      };
    });

    return {
      peerId: String(raw["peer_id"] ?? ""),
      knownPeers: Number(raw["known_peers"] ?? 0),
      meshPeers: Number(raw["mesh_peers"] ?? 0),
      modelCount: Number(raw["model_count"] ?? 0),
      totalLayers: typeof raw["total_layers"] === "number" ? raw["total_layers"] : null,
      models: Array.isArray(raw["models"]) ? raw["models"].map(String) : [],
      verifiedTokensTotal: Number(raw["verified_tokens_total"] ?? 0),
      requestsTotal: Number(raw["requests_total"] ?? 0),
      failoversTotal: Number(raw["failovers_total"] ?? 0),
      activeKvSessions: Number(raw["active_kv_sessions"] ?? 0),
      tokensPerSecond: Number(raw["tokens_per_second"] ?? 0),
      kvQuantMode: typeof raw["kv_quant_mode"] === "string" ? raw["kv_quant_mode"] : "auto",
      kvCompressionRatio:
        typeof raw["kv_compression_ratio"] === "number" ? raw["kv_compression_ratio"] : 1,
      kvSavedBytes: typeof raw["kv_saved_bytes"] === "number" ? raw["kv_saved_bytes"] : 0,
      cacheHit: parseCacheHitKind(raw["cache_hit"]),
      cacheHitsTotal: {
        exact: Number(rawCacheHits["exact"] ?? 0),
        semantic: Number(rawCacheHits["semantic"] ?? 0),
        none: Number(rawCacheHits["none"] ?? 0),
      },
      earlyExitLayer: parseOptionalNumber(raw["early_exit_layer"]),
      earlyExitsTotal: Number(raw["early_exits_total"] ?? 0),
      activeAdapter: parseOptionalString(raw["active_adapter"]),
      availableAdapters: parseStringArray(raw["available_adapters"]),
      ragRoutePeers: parseStringArray(raw["rag_route_peers"]),
      ragSilos: Number(raw["rag_silos"] ?? 0),
      indexedDocuments: Number(raw["indexed_documents"] ?? 0),
      indexedChunks: Number(raw["indexed_chunks"] ?? 0),
      ragRouteTopPeers: Number(raw["rag_route_top_peers"] ?? 3),
      ragMaxContextTokens: Number(raw["rag_max_context_tokens"] ?? 1500),
      clusterAuthEnabled: Boolean(raw["cluster_auth_enabled"]),
      apiAuthEnabled: Boolean(raw["api_auth_enabled"]),
      allowedPeersCount: Number(raw["allowed_peers_count"] ?? 0),
      auditRate: typeof raw["audit_rate"] === "number" ? raw["audit_rate"] : 0.05,
      queueTier: parseQueueTier(raw["queue_tier"]),
      statusGeneratedUnixMs: Number(raw["status_generated_unix_ms"] ?? 0),
      layerCoverage: {
        coveredLayers: Number(coverage["covered_layers"] ?? 0),
        coverageRatio: Number(coverage["coverage_ratio"] ?? 0),
      },
      stages,
      localModel: localModelRaw
        ? {
            executionMode: String(localModelRaw["execution_mode"] ?? ""),
            advertisedModels: Array.isArray(localModelRaw["advertised_models"])
              ? localModelRaw["advertised_models"].map(String)
              : [],
            totalLayers:
              typeof localModelRaw["total_layers"] === "number"
                ? localModelRaw["total_layers"]
                : null,
            vocabFingerprint: Number(localModelRaw["vocab_fingerprint"] ?? 0),
            tokenInput: Boolean(localModelRaw["token_input"]),
          }
        : null,
      peers: rawPeers.map((p) => {
        const range = (p["layer_range"] ?? {}) as Record<string, unknown>;
        return {
          peerId: String(p["peer_id"] ?? ""),
          listenAddr: String(p["listen_addr"] ?? ""),
          hostIp: String(p["host_ip"] ?? ""),
          role: String(p["role"] ?? ""),
          healthStatus: String(p["health_status"] ?? "HEALTHY"),
          layerRange: {
            start: Number(range["start"] ?? 0),
            end: Number(range["end"] ?? 0),
          },
          rttMs: typeof p["rtt_ms"] === "number" ? p["rtt_ms"] : null,
          forwardSteps: Number(p["forward_steps"] ?? 0),
          forwardedTokens: Number(p["forwarded_tokens"] ?? 0),
          verifiedTokens: Number(p["verified_tokens"] ?? 0),
          activeSessions: Number(p["active_sessions"] ?? 0),
          queueDepth: Number(p["queue_depth"] ?? 0),
          cpuLoadPct: Number(p["cpu_load_pct"] ?? 0),
          ramUsedMb: Number(p["ram_used_mb"] ?? 0),
          kvQuantMode: String(p["kv_quant_mode"] ?? "auto"),
          kvCompressionRatio: Number(p["kv_compression_ratio"] ?? 1),
          kvSavedBytes: Number(p["kv_saved_bytes"] ?? 0),
          auditRate: typeof p["audit_rate"] === "number" ? p["audit_rate"] : 1,
          ragDocuments: Number(p["rag_documents"] ?? 0),
          ragChunks: Number(p["rag_chunks"] ?? 0),
          layerCount: Number(p["layer_count"] ?? 0),
          executionMode: String(p["execution_mode"] ?? ""),
          tokenInput: Boolean(p["token_input"]),
          quantizationCapable: Boolean(p["quantization_capable"]),
          availableRamMb: Number(p["available_ram_mb"] ?? 0),
          availableVramMb: Number(p["available_vram_mb"] ?? 0),
          computeScore: Number(p["compute_score"] ?? 0),
          uptimePct: Number(p["uptime_pct"] ?? 0),
          answersSubqueries: Boolean(p["answers_subqueries"]),
          vocabFingerprint: Number(p["vocab_fingerprint"] ?? 0),
          totalLayers: typeof p["total_layers"] === "number" ? p["total_layers"] : null,
          advertisedModels: Array.isArray(p["advertised_models"])
            ? p["advertised_models"].map(String)
            : [],
          specialization: String(p["specialization"] ?? "Balanced"),
          advertisedAdapters: parseStringArray(p["advertised_adapters"]),
        };
      }),
    };
  }

  public async metrics(options?: { signal?: AbortSignal }): Promise<SwarmMetrics> {
    const response = await this.transport.request("/metrics?format=prom", {
      method: "GET",
      accept: "text/plain",
      signal: options?.signal,
    });
    const text = await response.text();
    return parsePrometheusMetrics(text);
  }

  public async waitUntilReady(options?: WaitUntilReadyOptions): Promise<SwarmStatus> {
    const minRatio = Math.min(Math.max(options?.minLayerCoveragePct ?? 100, 0), 100) / 100;
    const timeoutMs = options?.timeoutMs ?? 30_000;
    const pollIntervalMs = options?.pollIntervalMs ?? 500;
    const deadline = Date.now() + timeoutMs;

    let lastError: unknown;
    while (Date.now() <= deadline) {
      if (options?.signal?.aborted) {
        throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
      }
      try {
        const current = await this.status({ signal: options?.signal });
        if (
          (minRatio === 0 || (current.totalLayers ?? 0) > 0) &&
          current.layerCoverage.coverageRatio >= minRatio
        ) {
          return current;
        }
      } catch (err) {
        if (options?.signal?.aborted) {
          throw err;
        }
        lastError = err;
      }

      if (Date.now() + pollIntervalMs > deadline) {
        break;
      }
      await new Promise<void>((resolve) => setTimeout(resolve, pollIntervalMs));
    }

    throw new GatewayUnavailableError(
      `Harmony Sovereign cluster did not reach ${(minRatio * 100).toFixed(1)}% layer coverage within ${timeoutMs}ms`,
      { cause: lastError },
    );
  }
}

/**
 * Official TypeScript client for Harmony Sovereign federated RAG, Starlark deep research,
 * cluster health/metrics, and cryptographic Ed25519 `WorkReceipt` verification.
 */
export class HarmonySovereignClient {
  public readonly baseUrl: string;
  public readonly rag: RagResource;
  public readonly research: ResearchResource;
  public readonly receipts: ReceiptsResource;
  public readonly cluster: ClusterResource;

  constructor(options: HarmonySovereignClientOptions = {}) {
    const transport = new HttpTransport(options);
    this.baseUrl = transport.baseUrl;
    this.rag = new RagResource(transport);
    this.research = new ResearchResource(transport);
    this.receipts = new ReceiptsResource();
    this.cluster = new ClusterResource(transport);
  }
}
