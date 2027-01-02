export {
  ClusterResource,
  HarmonySovereignClient,
  RagResource,
  ResearchResource,
} from "./client.js";
export {
  discoverGatewayFromConfig,
  isLoopbackHost,
  normalizeGatewayUrl,
  parseNodeProfileApiToken,
  parseSwarmConfigToml,
  type DiscoveredGatewayConfig,
} from "./config.js";
export {
  AuthenticationError,
  GatewayUnavailableError,
  HarmonySovereignError,
  RateLimitError,
  ReceiptVerificationError,
} from "./errors.js";
export { parsePrometheusMetrics } from "./metrics.js";
export { buildWorkReceiptSigningPayload, ReceiptsResource } from "./receipts.js";
export type {
  CacheHitKind,
  DeepResearchParams,
  DeepResearchResponse,
  DetachedJws,
  EuAiActProvenance,
  HarmonySovereignClientOptions,
  InferenceReceipt,
  LayerRange,
  QueueTier,
  RagChunk,
  RagDeleteResponse,
  RagDocumentSummary,
  RagIngestParams,
  RagIngestResponse,
  RagQueryParams,
  RagQueryResponse,
  ReceiptStreamSummary,
  ResearchEvent,
  ResearchIterationSummary,
  ResearchSubAnswer,
  SignedInferenceReceipt,
  SwarmMetrics,
  SwarmPeerStatus,
  SwarmStageStatus,
  SwarmStatus,
  VerifiedWorkReceipt,
  WaitUntilReadyOptions,
} from "./types.js";
