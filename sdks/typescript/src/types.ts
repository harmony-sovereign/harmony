export type CacheHitKind = "exact" | "semantic" | "none";

export type QueueTier = "contributor" | "consumer";

export interface HarmonySovereignClientOptions {
  /** Base URL of the Harmony Sovereign gateway (defaults to `HARMONY_URL`, root `~/.harmony/config.toml`, or `"http://127.0.0.1:8787"`). */
  baseUrl?: string;
  /** Optional Bearer API key sent in `Authorization: Bearer <apiKey>` (defaults to `HARMONY_API_KEY` or root `~/.harmony/{config.toml,node-profile.json}`). */
  apiKey?: string;
  /** Optional root Harmony Sovereign data directory overriding `~/.harmony` for `config.toml` and `node-profile.json` discovery. */
  dataDir?: string;
  /** Allow sending `Authorization: Bearer` over cleartext `http://` to non-loopback hosts (default: `false`, or `HARMONY_ALLOW_INSECURE_HTTP=1`). */
  allowInsecureHttp?: boolean;
  /** Default request timeout in milliseconds (default: `30000`). */
  timeoutMs?: number;
  /** Maximum automatic retries on transient HTTP 429/502/503/504 responses (default: `2`). */
  maxRetries?: number;
  /** Initial exponential backoff delay in milliseconds (default: `200`). */
  retryBaseDelayMs?: number;
  /** Enable HTTP keep-alive connection reuse on eligible requests (default: `true`). */
  keepAlive?: boolean;
  /** Optional custom `fetch` implementation for testing or custom runtimes. */
  fetch?: typeof globalThis.fetch;
}

export interface RagQueryParams {
  query: string;
  topK?: number;
  maxTokens?: number;
  documentIds?: string[];
  signal?: AbortSignal;
}

export interface RagIngestParams {
  filename: string;
  content?: string;
  contentBase64?: string;
  bytes?: Uint8Array;
  tags?: string[];
  signal?: AbortSignal;
}

export interface RagIngestResponse {
  documentId: string;
  blake3: string;
  deduplicated: boolean;
  filename: string;
  chunksIndexed: number;
  totalDocuments: number;
}

export interface RagDocumentSummary {
  documentId: string;
  blake3: string;
  filename: string;
  chunks: number;
  compressedBytes: number;
  sourcePeer: string;
  timestamp: number;
  tags: string[];
  vectorsReady: boolean;
}

export interface RagDeleteResponse {
  documentId: string;
  deleted: boolean;
  tagDetachedOnly: boolean;
  chunksRemoved: number;
  totalDocuments: number;
}

export interface RagChunk {
  peerId: string;
  sourceId: string;
  text: string;
  score: number;
  hammingDistance: number;
}

export interface DetachedJws {
  protected: string;
  signature: string;
  header?: Record<string, unknown>;
}

export interface LayerRange {
  start: number;
  end: number;
}

export interface EuAiActProvenance {
  article: string;
  ai_generated: boolean;
  provider: string;
  disclosure_version: string;
}

export interface InferenceReceipt {
  schema_version: string;
  model_ref: string;
  weight_manifest_hash: string;
  peer_ids: string[];
  layer_ranges: LayerRange[];
  quant_mode: string;
  speculative: boolean;
  rag_chunk_blake3: string[];
  caller_tenant?: string | null;
  task_id: string;
  parent_task_id?: string | null;
  timestamp: number;
  output_sha256: string;
  eu_ai_act_art50?: EuAiActProvenance | null;
}

export interface SignedInferenceReceipt {
  receipt: InferenceReceipt;
  jws: DetachedJws;
}

export interface RagQueryResponse {
  query: string;
  embedderId: string;
  queryLshSignature: string;
  topK: number;
  queriedPeers: number;
  latencyMs: number;
  totalLatencyMs: number;
  ttftMs: number | null;
  tokensPerSecond: number | null;
  stageHops: number;
  kvQuantMode: string | null;
  cacheHit: CacheHitKind;
  earlyExitLayer: number | null;
  activeAdapter: string | null;
  ragRoutePeers: string[];
  queueTier: QueueTier;
  chunks: RagChunk[];
  answer: string | null;
  inferenceReceipt?: SignedInferenceReceipt | null;
}

export interface DeepResearchParams {
  query: string;
  maxIterations?: number;
  contextThresholdChars?: number;
  topK?: number;
  documentIds?: string[];
  signal?: AbortSignal;
}

export interface ResearchIterationSummary {
  iteration: number;
  subQueries: number;
  planTicks: number;
  planTimeMs: number;
  fanOutWallMs: number;
}

export interface ResearchSubAnswer {
  id: number;
  iteration: number;
  answer: string;
  tokensUsed: number;
  servedBy: string;
  latencyMs: number;
}

export interface DeepResearchResponse {
  query: string;
  answer: string;
  aggregate: string;
  contextChars: number;
  contextThresholdChars: number;
  chunks: RagChunk[];
  iterations: ResearchIterationSummary[];
  subAnswers: ResearchSubAnswer[];
  peersUsed: number;
  planTicks: number;
  planTimeMs: number;
  fanOutWallMs: number;
  fanOutBusyMs: number;
  totalLatencyMs: number;
  ttftMs: number;
  tokensPerSecond: number;
  stageHops: number;
  kvQuantMode: string | null;
  cacheHit: CacheHitKind;
  earlyExitLayer: number | null;
  activeAdapter: string | null;
  ragRoutePeers: string[];
  queueTier: QueueTier;
  parametricFallback: boolean;
  timelineNotice: string | null;
  inferenceReceipt?: SignedInferenceReceipt | null;
}

export type ResearchEvent =
  | {
      type: "progress";
      message: string;
    }
  | {
      type: "iteration_start";
      iteration: number;
      maxIterations: number;
      subQueriesPlanned: number;
      planTicks: number;
    }
  | {
      type: "sub_query_dispatched";
      iteration: number;
      subQueryId: number;
      question: string;
      chunkPreview: string;
    }
  | {
      type: "sub_query_completed";
      iteration: number;
      subQueryId: number;
      answer: string;
      tokensUsed: number;
      servedBy: string;
      latencyMs: number;
    }
  | {
      type: "final_answer";
      answer: string;
      aggregate: string;
      iterationsExecuted: number;
      subQueriesExecuted: number;
      peersUsed: number;
      planTicks: number;
      planTimeMs: number;
      fanOutWallMs: number;
      totalLatencyMs: number;
      ttftMs: number;
      tokensPerSecond: number;
      stageHops: number;
      kvQuantMode: string | null;
      cacheHit: CacheHitKind;
      earlyExitLayer: number | null;
      activeAdapter: string | null;
      ragRoutePeers: string[];
      queueTier: QueueTier;
      parametricFallback: boolean;
      timelineNotice: string | null;
      inferenceReceipt?: SignedInferenceReceipt | null;
    };

export interface VerifiedWorkReceipt {
  peerId: string;
  sessionId: bigint;
  layerStart: number;
  layerEnd: number;
  verifiedTokens: number;
  timestampMs: bigint;
  signatureHex: string;
  verifyingKeyHex: string;
}

export interface ReceiptStreamSummary {
  receipts: VerifiedWorkReceipt[];
  totalVerifiedTokens: number;
  tokensByPeer: Record<string, number>;
  receiptCountByPeer: Record<string, number>;
}

export interface SwarmStageStatus {
  stageIndex: number;
  peerId: string;
  listenAddr: string;
  layerRange: { start: number; end: number };
  status: string;
  rttMs: number | null;
  forwardSteps: number;
  verifiedTokens: number;
  forwardedTokens: number;
  activeSessions: number;
  queueDepth: number;
}

export interface SwarmPeerStatus {
  peerId: string;
  listenAddr: string;
  hostIp: string;
  role: string;
  healthStatus: string;
  layerRange: { start: number; end: number };
  rttMs: number | null;
  forwardSteps: number;
  forwardedTokens: number;
  verifiedTokens: number;
  activeSessions: number;
  queueDepth: number;
  cpuLoadPct: number;
  ramUsedMb: number;
  kvQuantMode: string;
  kvCompressionRatio: number;
  kvSavedBytes: number;
  auditRate: number;
  ragDocuments: number;
  ragChunks: number;
  layerCount: number;
  executionMode: "TensorSlice" | "WholeModelToken" | string;
  tokenInput: boolean;
  quantizationCapable: boolean;
  availableRamMb: number;
  availableVramMb: number;
  computeScore: number;
  uptimePct: number;
  answersSubqueries: boolean;
  vocabFingerprint: number;
  totalLayers: number | null;
  advertisedModels: string[];
  specialization: string;
  advertisedAdapters: string[];
}

export interface SwarmStatus {
  peerId: string;
  knownPeers: number;
  meshPeers: number;
  modelCount: number;
  totalLayers: number | null;
  models: string[];
  verifiedTokensTotal: number;
  requestsTotal: number;
  failoversTotal: number;
  activeKvSessions: number;
  tokensPerSecond: number;
  kvQuantMode: string;
  kvCompressionRatio: number;
  kvSavedBytes: number;
  cacheHit: CacheHitKind;
  cacheHitsTotal: Record<CacheHitKind, number>;
  earlyExitLayer: number | null;
  earlyExitsTotal: number;
  activeAdapter: string | null;
  availableAdapters: string[];
  ragRoutePeers: string[];
  ragSilos: number;
  indexedDocuments: number;
  indexedChunks: number;
  ragRouteTopPeers: number;
  ragMaxContextTokens: number;
  clusterAuthEnabled: boolean;
  apiAuthEnabled: boolean;
  allowedPeersCount: number;
  auditRate: number;
  queueTier: QueueTier;
  statusGeneratedUnixMs: number;
  layerCoverage: {
    coveredLayers: number;
    coverageRatio: number;
  };
  stages: SwarmStageStatus[];
  localModel: {
    executionMode: string;
    advertisedModels: string[];
    totalLayers: number | null;
    vocabFingerprint: number;
    tokenInput: boolean;
  } | null;
  peers: SwarmPeerStatus[];
}

export interface SwarmMetrics {
  activePeers: number;
  verifiedTokensTotal: number;
  activeKvSessions: number;
  tokensPerSecond: number;
  requestsTotal: number;
  failoversTotal: number;
  totalLayers: number;
  kvCompressionRatio: number;
  kvSavedBytes: number;
  cacheHitsTotal: Record<CacheHitKind, number>;
  earlyExitsTotal: number;
  lastEarlyExitLayer: number | null;
  adapters: string[];
  ragRoutePeersCount: number;
  queueRequestsTotal: Record<QueueTier, number>;
  stageForwardStepsTotal: Record<string, number>;
  ragSilos: number;
  ragIndexedDocuments: number;
  ragIndexedChunks: number;
  peerRttMs: Record<string, number>;
  models: string[];
}

export interface WaitUntilReadyOptions {
  /** Minimum layer coverage percentage in `[0, 100]` (default: `100`). */
  minLayerCoveragePct?: number;
  /** Maximum wait duration in milliseconds (default: `30000`). */
  timeoutMs?: number;
  /** Poll cadence in milliseconds (default: `500`). */
  pollIntervalMs?: number;
  signal?: AbortSignal;
}
