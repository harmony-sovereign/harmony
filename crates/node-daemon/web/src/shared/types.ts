export type QueryMode = "chat" | "rag" | "research";
export type CacheHitKind = "exact" | "semantic" | "none";
export type QueueTier = "contributor" | "consumer";
export type NodeHealthStatus = "HEALTHY" | "DEGRADED" | "QUARANTINED";
export type WirePrecision = "FP16" | "INT8" | "INT4";

export interface LayerRange {
  start: number;
  end: number;
}

export interface StageInfo {
  stage_index: number;
  peer_id: string;
  listen_addr?: string;
  layer_range: LayerRange;
  status: NodeHealthStatus | "Healthy" | "Degraded" | "Quarantined";
  rtt_ms: number | null;
  forward_steps: number;
  verified_tokens?: number;
  forwarded_tokens?: number;
  active_sessions?: number;
  queue_depth?: number;
}

export interface PeerDetail {
  peer_id: string;
  is_local?: boolean;
  listen_addr: string;
  host_ip: string;
  role: string;
  health_status: NodeHealthStatus;
  layer_range: LayerRange;
  rtt_ms: number | null;
  forward_steps: number;
  forwarded_tokens: number;
  verified_tokens: number;
  active_sessions: number;
  queue_depth: number;
  cpu_load_pct: number;
  ram_used_mb: number;
  kv_quant_mode: string;
  kv_compression_ratio: number;
  kv_saved_bytes: number;
  audit_rate: number;
  rag_documents: number;
  rag_chunks: number;
  layer_count: number;
  execution_mode: "TensorSlice" | "WholeModelToken" | string;
  token_input: boolean;
  quantization_capable: boolean;
  available_ram_mb: number;
  available_vram_mb: number;
  compute_score: number;
  uptime_pct: number;
  answers_subqueries: boolean;
  vocab_fingerprint: number;
  total_layers: number | null;
  advertised_models: string[];
  specialization: string;
  advertised_adapters: string[];
}

export interface CredentialsMetadata {
  api_auth_enabled: boolean;
  masked_token: string | null;
  token_last4: string | null;
  masked_cluster_secret?: string | null;
  cluster_secret_last4?: string | null;
  credentials_revealed: boolean;
  pending_ui_reveal: boolean;
  peer_id: string;
  join_host: string | null;
  has_cluster_secret: boolean;
  gateway_url: string;
}

export interface RevealedCredentialsResponse {
  api_key: string;
  masked_token: string;
  token_last4: string;
  cluster_secret?: string | null;
  join_uri: string | null;
  peer_id: string;
  gateway_url: string;
  pending_ui_reveal: boolean;
  credentials_revealed?: boolean;
}

export interface CredentialsAckResponse {
  acknowledged: boolean;
  credentials_revealed: boolean;
  pending_ui_reveal: boolean;
}

export interface SwarmStatus {
  peer_id: string;
  known_peers: number;
  mesh_peers: number;
  model_count: number;
  total_layers: number | null;
  models: string[];
  verified_tokens_total: number;
  requests_total: number;
  failovers_total: number;
  active_kv_sessions: number;
  tokens_per_second: number;
  kv_quant_mode: string;
  kv_compression_ratio: number;
  kv_saved_bytes: number;
  cache_hit: CacheHitKind;
  cache_hits_total?: Record<CacheHitKind, number>;
  early_exit_layer: number | null;
  early_exits_total?: number;
  active_adapter: string | null;
  available_adapters?: string[];
  rag_route_peers: string[];
  rag_silos: number;
  indexed_documents: number;
  indexed_chunks: number;
  rag_route_top_peers: number;
  rag_max_context_tokens: number;
  cluster_auth_enabled: boolean;
  api_auth_enabled: boolean;
  credentials?: CredentialsMetadata;
  allowed_peers_count: number;
  audit_rate: number;
  queue_tier: QueueTier;
  status_generated_unix_ms: number;
  layer_coverage: {
    covered_layers: number;
    coverage_ratio: number;
  };
  stages: StageInfo[];
  local_model: {
    execution_mode: string;
    advertised_models: string[];
    total_layers: number | null;
    vocab_fingerprint: number;
    token_input: boolean;
  } | null;
  peers: PeerDetail[];
}

export interface ModelListResponse {
  object: string;
  data: Array<{ id: string; object: string; owned_by?: string }>;
}

export interface IndexedDocument {
  document_id: string;
  blake3: string;
  filename: string;
  chunks: number;
  compressed_bytes: number;
  source_peer: string;
  timestamp: number;
  tags: string[];
  vectors_ready: boolean;
}

export interface DocumentListResponse {
  documents: IndexedDocument[];
  total_documents: number;
}

export interface DocumentIngestResponse {
  document_id: string;
  blake3: string;
  deduplicated: boolean;
  filename: string;
  chunks_indexed: number;
  total_documents: number;
}

export interface DocumentDeleteResponse {
  document_id: string;
  deleted: boolean;
  tag_detached_only: boolean;
  chunks_removed: number;
  total_documents: number;
}

export interface RagChunkItem {
  peer_id: string;
  source_id: string;
  text: string;
  score: number;
  hamming_distance: number;
}

export interface RagQueryRequest {
  query: string;
  top_k?: number;
  max_tokens?: number;
  document_ids?: string[];
}

export interface RagQueryResponse {
  query: string;
  embedder_id: string;
  query_lsh_signature: string;
  top_k: number;
  queried_peers: number;
  latency_ms: number;
  total_latency_ms: number;
  ttft_ms: number | null;
  tokens_per_second: number | null;
  stage_hops: number;
  kv_quant_mode: string;
  cache_hit: CacheHitKind;
  early_exit_layer: number | null;
  active_adapter: string | null;
  rag_route_peers: string[];
  queue_tier: QueueTier;
  chunks: RagChunkItem[];
  answer: string | null;
}

export interface DeepResearchRequest {
  query: string;
  max_iterations?: number;
  top_k?: number;
  stream?: boolean;
  document_ids?: string[];
}

export type DeepResearchEvent =
  | { type: "progress"; message: string }
  | {
      type: "iteration_start";
      iteration: number;
      max_iterations: number;
      sub_queries_planned: number;
      plan_ticks: number;
    }
  | {
      type: "sub_query_dispatched";
      iteration: number;
      sub_query_id: number;
      question: string;
      chunk_preview: string;
    }
  | {
      type: "sub_query_completed";
      iteration: number;
      sub_query_id: number;
      answer: string;
      tokens_used: number;
      served_by: string;
      latency_ms: number;
      prefill_ms?: number;
      decode_ms?: number;
    }
  | {
      type: "final_answer";
      answer: string;
      aggregate: string;
      iterations_executed: number;
      sub_queries_executed: number;
      peers_used: number;
      plan_ticks: number;
      plan_time_ms: number;
      fan_out_wall_ms: number;
      total_latency_ms: number;
      ttft_ms: number;
      tokens_per_second: number;
      stage_hops: number;
      kv_quant_mode: string;
      cache_hit: CacheHitKind;
      early_exit_layer: number | null;
      active_adapter: string | null;
      rag_route_peers: string[];
      queue_tier: QueueTier;
      parametric_fallback?: boolean;
      timeline_notice?: string | null;
    }
  | { type: "error"; error: { message: string; type?: string } };

export interface ChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export interface AttachedFileRef {
  documentId: string;
  filename: string;
  chunks?: number;
  compressedBytes?: number;
  sizeBytes?: number;
}

export interface CitationRef {
  sourceId: string;
  peerId?: string;
}

export interface ChatSession {
  id: string;
  title: string;
  mode: QueryMode;
  messages: ChatMessage[];
  attachedFiles: AttachedFileRef[];
  ragDocumentIds: string[];
  citations?: CitationRef[];
  compactedSummary: string;
  compactedTurns: number;
  createdAt: number;
  updatedAt: number;
}

export interface PersistedSessionsState {
  version: 1;
  activeSessionId: string;
  sidebarCollapsed?: boolean;
  sessions: ChatSession[];
}

export interface ChatCompletionStreamEvent {
  choices?: Array<{ delta?: { content?: string } }>;
  error?: { message?: string };
  swarm_telemetry?: TelemetryMeta;
}

export interface TelemetryMeta {
  rag_chunks_label?: string;
  ttft_ms?: number | null;
  tokens_per_second?: number | null;
  acceptance_rate?: number | null;
  kv_quant_mode?: string;
  kv_compression_ratio?: number;
  stage_hops?: number;
  cacheHit?: CacheHitKind;
  cache_hit?: CacheHitKind;
  earlyExitLayer?: number | null;
  early_exit_layer?: number | null;
  activeAdapter?: string | null;
  active_adapter?: string | null;
  ragRoutePeers?: string[];
  rag_route_peers?: string[];
  queueTier?: QueueTier;
  queue_tier?: QueueTier;
}

export type WorkloadKind = "coding" | "security" | "general" | "all-rounder";
export type ResourcePreset = "light" | "balanced" | "dedicated";
export type WizardViewMode = "simple" | "detailed";
export type TrustTier =
  | "verified_official"
  | "enterprise_curated"
  | "community_runtime"
  | "local_filesystem";

export interface ScannedGpu {
  vendor: string;
  name: string;
  vram_total_mb: number;
  vram_free_mb: number;
  usable_vram_mb: number;
  display_reserve_mb: number;
  unified_memory: boolean;
}

export interface ScannedRuntime {
  kind: string;
  base_url: string;
  models: string[];
  supports_token_ids: boolean;
}

export interface LocalHostScan {
  physical_cores: number;
  logical_cores: number;
  total_ram_mb: number;
  available_ram_mb: number;
  free_disk_gb: number;
  data_dir: string;
  gpus: ScannedGpu[];
  local_runtimes: ScannedRuntime[];
  colocated_swarm_processes: number;
}

export interface ScannedPeer {
  peer_id: string;
  listen_addr: string;
  host_ip: string;
  available_ram_mb: number;
  available_vram_mb: number;
  rtt_ms: number | null;
  layer_range: LayerRange;
  total_layers: number | null;
  advertised_models: string[];
}

export interface MeshScan {
  peers: ScannedPeer[];
  active_total_layers: number | null;
  active_layer_mem_mb: number | null;
  uncovered_gaps: LayerRange[];
  active_replicas: number;
}

export interface EnvironmentScan {
  local_host: LocalHostScan;
  mesh: MeshScan;
}

export interface NodeCommandSpec {
  label: string;
  role: string;
  command: string;
}

export interface EndpointDirectory {
  http_base_url: string;
  chat_completions_url: string;
  models_url: string;
  rag_documents_url: string;
  rag_query_url: string;
  deep_research_url: string;
  a2a_tasks_url: string;
  a2a_agent_card_url: string;
  dashboard_url: string;
  mcp_stdio_command: string;
}

export interface ModelRecommendation {
  model_id: string;
  display_name: string;
  provider_id: string;
  provider_badge: string;
  trust_tier: TrustTier;
  repo_id: string;
  repo_url: string;
  spdx_license: string;
  architecture: "qwen2" | "llama" | "mistral";
  execution_mode: "native_slice" | "local_runtime";
  total_layers: number;
  weight_gb: number;
  requires_hf_token: boolean;
  fits_cluster: boolean;
  nodes_per_replica: number;
  available_replicas: number;
  replica_tier_label: string;
  estimated_tok_per_sec_band: string;
  summary: string;
  strengths: string[];
  node_commands: NodeCommandSpec[];
  replica_node_commands?: NodeCommandSpec[];
}

export interface NodeProfile {
  schema_version: number;
  updated_at_unix_ms: number;
  workload: WorkloadKind;
  preset: ResourcePreset;
  selected_model_id: string;
  provider_id: string;
  repo_id: string;
  contribute_ram_gb: number;
  contribute_vram_gb: number;
  rayon_num_threads: number;
  layers: string | null;
  rag_max_context_tokens: number;
  max_knowledge_gb: number;
  trusted_providers: string[];
}

export interface SetupRecommendation {
  is_configured: boolean;
  active_profile: NodeProfile | null;
  workload: WorkloadKind;
  preset: ResourcePreset;
  scan: EnvironmentScan;
  contribute_ram_gb: number;
  contribute_vram_gb: number;
  rayon_num_threads: number;
  recommended_role: string;
  suggested_layers: string;
  rag_max_context_tokens: number;
  max_knowledge_gb: number;
  plain_english_summary: string;
  recommended_models: ModelRecommendation[];
  endpoints: EndpointDirectory;
}

export interface SaveProfileRequest {
  workload: WorkloadKind;
  preset: ResourcePreset;
  selected_model_id: string;
  contribute_ram_gb: number;
  contribute_vram_gb: number;
  rayon_num_threads?: number;
  layers?: string | null;
  rag_max_context_tokens: number;
  max_knowledge_gb?: number;
  trusted_providers?: string[];
}

export interface A2aAgentCard {
  name: string;
  description?: string;
  url?: string;
  version?: string;
  capabilities?: Record<string, unknown>;
}

export interface A2aTaskRequest {
  id?: string;
  message: string;
  document_ids?: string[];
  max_iterations?: number;
}

export interface A2aTaskResponse {
  id: string;
  status: {
    state: "submitted" | "working" | "completed" | "failed";
    timestamp_ms: number;
    message?: string;
  };
  artifacts?: Array<{
    name: string;
    index: number;
    parts: Array<Record<string, unknown>>;
    metadata?: Record<string, unknown>;
  }>;
}



