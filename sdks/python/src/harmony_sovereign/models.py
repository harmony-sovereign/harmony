from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias

from .errors import HarmonySovereignError

CacheHitKind: TypeAlias = Literal["exact", "semantic", "none"]
QueueTier: TypeAlias = Literal["contributor", "consumer"]


@dataclass(frozen=True)
class RagChunk:
    peer_id: str
    source_id: str
    text: str
    score: float
    hamming_distance: int


@dataclass(frozen=True)
class RagIngestResponse:
    document_id: str
    blake3: str
    deduplicated: bool
    filename: str
    chunks_indexed: int
    total_documents: int


@dataclass(frozen=True)
class RagDocumentSummary:
    document_id: str
    blake3: str
    filename: str
    chunks: int
    compressed_bytes: int
    source_peer: str
    timestamp: int
    tags: list[str] = field(default_factory=list)
    vectors_ready: bool = True


@dataclass(frozen=True)
class RagDocumentListResponse:
    documents: list[RagDocumentSummary]
    total_documents: int


@dataclass(frozen=True)
class RagDeleteResponse:
    document_id: str
    deleted: bool
    tag_detached_only: bool
    chunks_removed: int
    total_documents: int


@dataclass(frozen=True)
class RagQueryResponse:
    query: str
    embedder_id: str
    query_lsh_signature: str
    top_k: int
    queried_peers: int
    latency_ms: float
    chunks: list[RagChunk]
    answer: str | None
    total_latency_ms: float = 0.0
    ttft_ms: float | None = None
    tokens_per_second: float | None = None
    stage_hops: int = 0
    kv_quant_mode: str | None = None
    cache_hit: CacheHitKind = "none"
    early_exit_layer: int | None = None
    active_adapter: str | None = None
    rag_route_peers: list[str] = field(default_factory=list)
    queue_tier: QueueTier = "consumer"


@dataclass(frozen=True)
class ResearchIterationSummary:
    iteration: int
    sub_queries: int
    plan_ticks: int
    plan_time_ms: float
    fan_out_wall_ms: float


@dataclass(frozen=True)
class ResearchSubAnswer:
    id: int
    iteration: int
    answer: str
    tokens_used: int
    served_by: str
    latency_ms: float


@dataclass(frozen=True)
class DeepResearchResponse:
    query: str
    answer: str
    aggregate: str
    context_chars: int
    context_threshold_chars: int
    chunks: list[RagChunk]
    iterations: list[ResearchIterationSummary]
    sub_answers: list[ResearchSubAnswer]
    peers_used: int
    plan_ticks: int
    plan_time_ms: float
    fan_out_wall_ms: float
    fan_out_busy_ms: float
    total_latency_ms: float = 0.0
    ttft_ms: float = 0.0
    tokens_per_second: float = 0.0
    stage_hops: int = 0
    kv_quant_mode: str | None = None
    cache_hit: CacheHitKind = "none"
    early_exit_layer: int | None = None
    active_adapter: str | None = None
    rag_route_peers: list[str] = field(default_factory=list)
    queue_tier: QueueTier = "consumer"
    parametric_fallback: bool = False
    timeline_notice: str | None = None


@dataclass(frozen=True)
class ProgressEvent:
    type: Literal["progress"]
    message: str


@dataclass(frozen=True)
class IterationStartEvent:
    type: Literal["iteration_start"]
    iteration: int
    max_iterations: int
    sub_queries_planned: int
    plan_ticks: int


@dataclass(frozen=True)
class SubQueryDispatchedEvent:
    type: Literal["sub_query_dispatched"]
    iteration: int
    sub_query_id: int
    question: str
    chunk_preview: str


@dataclass(frozen=True)
class SubQueryCompletedEvent:
    type: Literal["sub_query_completed"]
    iteration: int
    sub_query_id: int
    answer: str
    tokens_used: int
    served_by: str
    latency_ms: float


@dataclass(frozen=True)
class FinalAnswerEvent:
    type: Literal["final_answer"]
    answer: str
    aggregate: str
    iterations_executed: int
    sub_queries_executed: int
    peers_used: int
    plan_ticks: int
    plan_time_ms: float
    fan_out_wall_ms: float
    total_latency_ms: float = 0.0
    ttft_ms: float = 0.0
    tokens_per_second: float = 0.0
    stage_hops: int = 0
    kv_quant_mode: str | None = None
    cache_hit: CacheHitKind = "none"
    early_exit_layer: int | None = None
    active_adapter: str | None = None
    rag_route_peers: list[str] = field(default_factory=list)
    queue_tier: QueueTier = "consumer"
    parametric_fallback: bool = False
    timeline_notice: str | None = None


ResearchEvent: TypeAlias = (
    ProgressEvent
    | IterationStartEvent
    | SubQueryDispatchedEvent
    | SubQueryCompletedEvent
    | FinalAnswerEvent
)


@dataclass(frozen=True)
class VerifiedWorkReceipt:
    peer_id: str
    session_id: int
    layer_start: int
    layer_end: int
    verified_tokens: int
    timestamp_ms: int
    signature_hex: str
    verifying_key_hex: str


@dataclass(frozen=True)
class ReceiptVerificationSummary:
    receipts: list[VerifiedWorkReceipt]
    total_verified_tokens: int
    tokens_by_peer: dict[str, int]
    receipt_count_by_peer: dict[str, int]


@dataclass(frozen=True)
class LayerCoverage:
    covered_layers: int
    coverage_ratio: float


@dataclass(frozen=True)
class LocalModelInfo:
    execution_mode: str
    advertised_models: list[str]
    total_layers: int | None
    vocab_fingerprint: int
    token_input: bool


@dataclass(frozen=True)
class SwarmStageStatus:
    stage_index: int
    peer_id: str
    listen_addr: str
    layer_start: int
    layer_end: int
    status: str
    rtt_ms: float | None
    forward_steps: int
    verified_tokens: int = 0
    forwarded_tokens: int = 0
    active_sessions: int = 0
    queue_depth: int = 0


@dataclass(frozen=True)
class SwarmPeerStatus:
    peer_id: str
    layer_start: int
    layer_end: int
    rtt_ms: float | None
    verified_tokens: int
    layer_count: int
    execution_mode: str
    token_input: bool
    quantization_capable: bool
    available_ram_mb: int
    available_vram_mb: int
    compute_score: float
    uptime_pct: float
    answers_subqueries: bool
    vocab_fingerprint: int
    total_layers: int | None
    advertised_models: list[str]
    listen_addr: str = ""
    host_ip: str = ""
    role: str = ""
    health_status: str = "HEALTHY"
    forward_steps: int = 0
    forwarded_tokens: int = 0
    active_sessions: int = 0
    queue_depth: int = 0
    cpu_load_pct: float = 0.0
    ram_used_mb: int = 0
    kv_quant_mode: str = "auto"
    kv_compression_ratio: float = 1.0
    kv_saved_bytes: int = 0
    audit_rate: float = 1.0
    rag_documents: int = 0
    rag_chunks: int = 0
    specialization: str = "Balanced"
    advertised_adapters: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SwarmStatus:
    peer_id: str
    known_peers: int
    mesh_peers: int
    model_count: int
    total_layers: int | None
    models: list[str]
    verified_tokens_total: int
    requests_total: int
    failovers_total: int
    active_kv_sessions: int
    tokens_per_second: float
    status_generated_unix_ms: int
    layer_coverage: LayerCoverage
    local_model: LocalModelInfo | None
    peers: list[SwarmPeerStatus]
    kv_quant_mode: str = "auto"
    kv_compression_ratio: float = 1.0
    kv_saved_bytes: int = 0
    cache_hit: CacheHitKind = "none"
    cache_hits_total: dict[str, int] = field(
        default_factory=lambda: {"exact": 0, "semantic": 0, "none": 0}
    )
    early_exit_layer: int | None = None
    early_exits_total: int = 0
    active_adapter: str | None = None
    available_adapters: list[str] = field(default_factory=list)
    rag_route_peers: list[str] = field(default_factory=list)
    rag_silos: int = 0
    indexed_documents: int = 0
    indexed_chunks: int = 0
    rag_route_top_peers: int = 3
    rag_max_context_tokens: int = 1500
    cluster_auth_enabled: bool = False
    api_auth_enabled: bool = False
    allowed_peers_count: int = 0
    audit_rate: float = 0.05
    queue_tier: QueueTier = "consumer"
    stages: list[SwarmStageStatus] = field(default_factory=list)


@dataclass(frozen=True)
class SwarmMetrics:
    active_peers: int
    verified_tokens_total: int
    active_kv_sessions: int
    tokens_per_second: float
    requests_total: int
    failovers_total: int
    total_layers: int
    peer_rtt_ms: dict[str, float]
    models: list[str]
    kv_compression_ratio: float = 1.0
    kv_saved_bytes: int = 0
    cache_hits_total: dict[str, int] = field(
        default_factory=lambda: {"exact": 0, "semantic": 0, "none": 0}
    )
    early_exits_total: int = 0
    last_early_exit_layer: int | None = None
    adapters: list[str] = field(default_factory=list)
    rag_route_peers_count: int = 0
    queue_requests_total: dict[str, int] = field(
        default_factory=lambda: {"contributor": 0, "consumer": 0}
    )
    stage_forward_steps_total: dict[str, int] = field(default_factory=dict)
    rag_silos: int = 0
    rag_indexed_documents: int = 0
    rag_indexed_chunks: int = 0


def parse_rag_chunk(raw: dict[str, Any]) -> RagChunk:
    return RagChunk(
        peer_id=str(raw.get("peer_id", "")),
        source_id=str(raw.get("source_id", "")),
        text=str(raw.get("text", "")),
        score=float(raw.get("score", 0.0)),
        hamming_distance=int(raw.get("hamming_distance", 0)),
    )


def _optional_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _optional_str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _optional_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _parse_cache_hit(value: Any) -> CacheHitKind:
    if value == "exact":
        return "exact"
    if value == "semantic":
        return "semantic"
    return "none"


def _parse_queue_tier(value: Any) -> QueueTier:
    if value == "contributor":
        return "contributor"
    return "consumer"


def _parse_str_list(value: Any) -> list[str]:
    return [str(v) for v in value] if isinstance(value, list) else []


def parse_rag_response(
    raw: dict[str, Any], default_query: str, default_top_k: int
) -> RagQueryResponse:
    raw_chunks = raw.get("chunks")
    chunks = [parse_rag_chunk(c) for c in raw_chunks] if isinstance(raw_chunks, list) else []
    answer_val = raw.get("answer")
    queried_peers = int(raw.get("queried_peers", 0))
    latency_ms = float(raw.get("latency_ms", 0.0))
    total_latency_val = _optional_float(raw.get("total_latency_ms"))
    stage_hops_val = raw.get("stage_hops")
    return RagQueryResponse(
        query=str(raw.get("query", default_query)),
        embedder_id=str(raw.get("embedder_id", "")),
        query_lsh_signature=str(raw.get("query_lsh_signature", "")),
        top_k=int(raw.get("top_k", default_top_k)),
        queried_peers=queried_peers,
        latency_ms=latency_ms,
        chunks=chunks,
        answer=str(answer_val) if isinstance(answer_val, str) else None,
        total_latency_ms=total_latency_val if total_latency_val is not None else latency_ms,
        ttft_ms=_optional_float(raw.get("ttft_ms")),
        tokens_per_second=_optional_float(raw.get("tokens_per_second")),
        stage_hops=int(stage_hops_val) if isinstance(stage_hops_val, int) else queried_peers,
        kv_quant_mode=_optional_str(raw.get("kv_quant_mode")),
        cache_hit=_parse_cache_hit(raw.get("cache_hit")),
        early_exit_layer=_optional_int(raw.get("early_exit_layer")),
        active_adapter=_optional_str(raw.get("active_adapter")),
        rag_route_peers=_parse_str_list(raw.get("rag_route_peers")),
        queue_tier=_parse_queue_tier(raw.get("queue_tier")),
    )


def parse_deep_research_response(raw: dict[str, Any], default_query: str) -> DeepResearchResponse:
    raw_chunks = raw.get("chunks")
    raw_iters = raw.get("iterations")
    raw_subs = raw.get("sub_answers")
    peers_used = int(raw.get("peers_used", 0))
    plan_time_ms = float(raw.get("plan_time_ms", 0.0))
    fan_out_wall_ms = float(raw.get("fan_out_wall_ms", 0.0))
    total_latency_val = _optional_float(raw.get("total_latency_ms"))
    ttft_val = _optional_float(raw.get("ttft_ms"))
    tps_val = _optional_float(raw.get("tokens_per_second"))
    stage_hops_val = raw.get("stage_hops")
    return DeepResearchResponse(
        query=str(raw.get("query", default_query)),
        answer=str(raw.get("answer", "")),
        aggregate=str(raw.get("aggregate", "")),
        context_chars=int(raw.get("context_chars", 0)),
        context_threshold_chars=int(raw.get("context_threshold_chars", 16_000)),
        chunks=[parse_rag_chunk(c) for c in raw_chunks] if isinstance(raw_chunks, list) else [],
        iterations=[
            ResearchIterationSummary(
                iteration=int(it.get("iteration", 0)),
                sub_queries=int(it.get("sub_queries", 0)),
                plan_ticks=int(it.get("plan_ticks", 0)),
                plan_time_ms=float(it.get("plan_time_ms", 0.0)),
                fan_out_wall_ms=float(it.get("fan_out_wall_ms", 0.0)),
            )
            for it in (raw_iters if isinstance(raw_iters, list) else [])
        ],
        sub_answers=[
            ResearchSubAnswer(
                id=int(sa.get("id", 0)),
                iteration=int(sa.get("iteration", 0)),
                answer=str(sa.get("answer", "")),
                tokens_used=int(sa.get("tokens_used", 0)),
                served_by=str(sa.get("served_by", "")),
                latency_ms=float(sa.get("latency_ms", 0.0)),
            )
            for sa in (raw_subs if isinstance(raw_subs, list) else [])
        ],
        peers_used=peers_used,
        plan_ticks=int(raw.get("plan_ticks", 0)),
        plan_time_ms=plan_time_ms,
        fan_out_wall_ms=fan_out_wall_ms,
        fan_out_busy_ms=float(raw.get("fan_out_busy_ms", 0.0)),
        total_latency_ms=(
            total_latency_val if total_latency_val is not None else fan_out_wall_ms
        ),
        ttft_ms=ttft_val if ttft_val is not None else plan_time_ms,
        tokens_per_second=tps_val if tps_val is not None else 0.0,
        stage_hops=int(stage_hops_val) if isinstance(stage_hops_val, int) else peers_used,
        kv_quant_mode=_optional_str(raw.get("kv_quant_mode")),
        cache_hit=_parse_cache_hit(raw.get("cache_hit")),
        early_exit_layer=_optional_int(raw.get("early_exit_layer")),
        active_adapter=_optional_str(raw.get("active_adapter")),
        rag_route_peers=_parse_str_list(raw.get("rag_route_peers")),
        queue_tier=_parse_queue_tier(raw.get("queue_tier")),
        parametric_fallback=bool(raw.get("parametric_fallback", False)),
        timeline_notice=_optional_str(raw.get("timeline_notice")),
    )


def parse_research_event(raw: dict[str, Any]) -> ResearchEvent:
    kind = raw.get("type")
    if kind == "progress":
        return ProgressEvent(type="progress", message=str(raw.get("message", "")))
    if kind == "iteration_start":
        return IterationStartEvent(
            type="iteration_start",
            iteration=int(raw.get("iteration", 0)),
            max_iterations=int(raw.get("max_iterations", 0)),
            sub_queries_planned=int(raw.get("sub_queries_planned", 0)),
            plan_ticks=int(raw.get("plan_ticks", 0)),
        )
    if kind == "sub_query_dispatched":
        return SubQueryDispatchedEvent(
            type="sub_query_dispatched",
            iteration=int(raw.get("iteration", 0)),
            sub_query_id=int(raw.get("sub_query_id", 0)),
            question=str(raw.get("question", "")),
            chunk_preview=str(raw.get("chunk_preview", "")),
        )
    if kind == "sub_query_completed":
        return SubQueryCompletedEvent(
            type="sub_query_completed",
            iteration=int(raw.get("iteration", 0)),
            sub_query_id=int(raw.get("sub_query_id", 0)),
            answer=str(raw.get("answer", "")),
            tokens_used=int(raw.get("tokens_used", 0)),
            served_by=str(raw.get("served_by", "")),
            latency_ms=float(raw.get("latency_ms", 0.0)),
        )
    if kind == "final_answer":
        peers_used = int(raw.get("peers_used", 0))
        plan_time_ms = float(raw.get("plan_time_ms", 0.0))
        fan_out_wall_ms = float(raw.get("fan_out_wall_ms", 0.0))
        total_latency_val = _optional_float(raw.get("total_latency_ms"))
        ttft_val = _optional_float(raw.get("ttft_ms"))
        tps_val = _optional_float(raw.get("tokens_per_second"))
        stage_hops_val = raw.get("stage_hops")
        return FinalAnswerEvent(
            type="final_answer",
            answer=str(raw.get("answer", "")),
            aggregate=str(raw.get("aggregate", "")),
            iterations_executed=int(raw.get("iterations_executed", 0)),
            sub_queries_executed=int(raw.get("sub_queries_executed", 0)),
            peers_used=peers_used,
            plan_ticks=int(raw.get("plan_ticks", 0)),
            plan_time_ms=plan_time_ms,
            fan_out_wall_ms=fan_out_wall_ms,
            total_latency_ms=(
                total_latency_val if total_latency_val is not None else fan_out_wall_ms
            ),
            ttft_ms=ttft_val if ttft_val is not None else plan_time_ms,
            tokens_per_second=tps_val if tps_val is not None else 0.0,
            stage_hops=int(stage_hops_val) if isinstance(stage_hops_val, int) else peers_used,
            kv_quant_mode=_optional_str(raw.get("kv_quant_mode")),
            cache_hit=_parse_cache_hit(raw.get("cache_hit")),
            early_exit_layer=_optional_int(raw.get("early_exit_layer")),
            active_adapter=_optional_str(raw.get("active_adapter")),
            rag_route_peers=_parse_str_list(raw.get("rag_route_peers")),
            queue_tier=_parse_queue_tier(raw.get("queue_tier")),
            parametric_fallback=bool(raw.get("parametric_fallback", False)),
            timeline_notice=_optional_str(raw.get("timeline_notice")),
        )
    if kind == "error":
        err = raw.get("error")
        msg = err.get("message") if isinstance(err, dict) else "Deep research stream error"
        raise HarmonySovereignError(str(msg))
    raise HarmonySovereignError(f"Unknown research stream event type: {kind!r}")


def parse_swarm_status(raw: dict[str, Any]) -> SwarmStatus:
    cov = raw.get("layer_coverage")
    cov_dict = cov if isinstance(cov, dict) else {}
    lm = raw.get("local_model")
    local_model = (
        LocalModelInfo(
            execution_mode=str(lm.get("execution_mode", "")),
            advertised_models=[str(m) for m in lm.get("advertised_models", [])],
            total_layers=(
                int(lm["total_layers"]) if isinstance(lm.get("total_layers"), int) else None
            ),
            vocab_fingerprint=int(lm.get("vocab_fingerprint", 0)),
            token_input=bool(lm.get("token_input", False)),
        )
        if isinstance(lm, dict)
        else None
    )
    raw_peers = raw.get("peers")
    peers: list[SwarmPeerStatus] = []
    if isinstance(raw_peers, list):
        for p in raw_peers:
            if not isinstance(p, dict):
                continue
            lr = p.get("layer_range")
            lr_dict = lr if isinstance(lr, dict) else {}
            peers.append(
                SwarmPeerStatus(
                    peer_id=str(p.get("peer_id", "")),
                    layer_start=int(lr_dict.get("start", 0)),
                    layer_end=int(lr_dict.get("end", 0)),
                    rtt_ms=(
                        float(p["rtt_ms"]) if isinstance(p.get("rtt_ms"), (int, float)) else None
                    ),
                    verified_tokens=int(p.get("verified_tokens", 0)),
                    layer_count=int(p.get("layer_count", 0)),
                    execution_mode=str(p.get("execution_mode", "")),
                    token_input=bool(p.get("token_input", False)),
                    quantization_capable=bool(p.get("quantization_capable", False)),
                    available_ram_mb=int(p.get("available_ram_mb", 0)),
                    available_vram_mb=int(p.get("available_vram_mb", 0)),
                    compute_score=float(p.get("compute_score", 0.0)),
                    uptime_pct=float(p.get("uptime_pct", 0.0)),
                    answers_subqueries=bool(p.get("answers_subqueries", False)),
                    vocab_fingerprint=int(p.get("vocab_fingerprint", 0)),
                    total_layers=(
                        int(p["total_layers"]) if isinstance(p.get("total_layers"), int) else None
                    ),
                    advertised_models=[str(m) for m in p.get("advertised_models", [])],
                    listen_addr=str(p.get("listen_addr", "")),
                    host_ip=str(p.get("host_ip", "")),
                    role=str(p.get("role", "")),
                    health_status=str(p.get("health_status", "HEALTHY")),
                    forward_steps=int(p.get("forward_steps", 0)),
                    forwarded_tokens=int(p.get("forwarded_tokens", 0)),
                    active_sessions=int(p.get("active_sessions", 0)),
                    queue_depth=int(p.get("queue_depth", 0)),
                    cpu_load_pct=float(p.get("cpu_load_pct", 0.0)),
                    ram_used_mb=int(p.get("ram_used_mb", 0)),
                    kv_quant_mode=str(p.get("kv_quant_mode", "auto")),
                    kv_compression_ratio=float(p.get("kv_compression_ratio", 1.0)),
                    kv_saved_bytes=int(p.get("kv_saved_bytes", 0)),
                    audit_rate=float(p.get("audit_rate", 1.0)),
                    rag_documents=int(p.get("rag_documents", 0)),
                    rag_chunks=int(p.get("rag_chunks", 0)),
                    specialization=str(p.get("specialization", "Balanced")),
                    advertised_adapters=_parse_str_list(p.get("advertised_adapters")),
                )
            )

    raw_stages = raw.get("stages")
    stages: list[SwarmStageStatus] = []
    if isinstance(raw_stages, list):
        for s in raw_stages:
            if not isinstance(s, dict):
                continue
            lr = s.get("layer_range")
            lr_dict = lr if isinstance(lr, dict) else {}
            stages.append(
                SwarmStageStatus(
                    stage_index=int(s.get("stage_index", 0)),
                    peer_id=str(s.get("peer_id", "")),
                    listen_addr=str(s.get("listen_addr", "")),
                    layer_start=int(lr_dict.get("start", 0)),
                    layer_end=int(lr_dict.get("end", 0)),
                    status=str(s.get("status", "HEALTHY")),
                    rtt_ms=(
                        float(s["rtt_ms"]) if isinstance(s.get("rtt_ms"), (int, float)) else None
                    ),
                    forward_steps=int(s.get("forward_steps", 0)),
                    verified_tokens=int(s.get("verified_tokens", 0)),
                    forwarded_tokens=int(s.get("forwarded_tokens", 0)),
                    active_sessions=int(s.get("active_sessions", 0)),
                    queue_depth=int(s.get("queue_depth", 0)),
                )
            )

    raw_cache_hits = raw.get("cache_hits_total")
    cache_hits_dict = raw_cache_hits if isinstance(raw_cache_hits, dict) else {}

    total_layers_val = raw.get("total_layers")
    kv_ratio_val = _optional_float(raw.get("kv_compression_ratio"))
    kv_saved_val = raw.get("kv_saved_bytes")
    return SwarmStatus(
        peer_id=str(raw.get("peer_id", "")),
        known_peers=int(raw.get("known_peers", 0)),
        mesh_peers=int(raw.get("mesh_peers", 0)),
        model_count=int(raw.get("model_count", 0)),
        total_layers=int(total_layers_val) if isinstance(total_layers_val, int) else None,
        models=[str(m) for m in raw.get("models", [])],
        verified_tokens_total=int(raw.get("verified_tokens_total", 0)),
        requests_total=int(raw.get("requests_total", 0)),
        failovers_total=int(raw.get("failovers_total", 0)),
        active_kv_sessions=int(raw.get("active_kv_sessions", 0)),
        tokens_per_second=float(raw.get("tokens_per_second", 0.0)),
        status_generated_unix_ms=int(raw.get("status_generated_unix_ms", 0)),
        layer_coverage=LayerCoverage(
            covered_layers=int(cov_dict.get("covered_layers", 0)),
            coverage_ratio=float(cov_dict.get("coverage_ratio", 0.0)),
        ),
        local_model=local_model,
        peers=peers,
        kv_quant_mode=_optional_str(raw.get("kv_quant_mode")) or "auto",
        kv_compression_ratio=kv_ratio_val if kv_ratio_val is not None else 1.0,
        kv_saved_bytes=int(kv_saved_val) if isinstance(kv_saved_val, int) else 0,
        cache_hit=_parse_cache_hit(raw.get("cache_hit")),
        cache_hits_total={
            "exact": int(cache_hits_dict.get("exact", 0)),
            "semantic": int(cache_hits_dict.get("semantic", 0)),
            "none": int(cache_hits_dict.get("none", 0)),
        },
        early_exit_layer=_optional_int(raw.get("early_exit_layer")),
        early_exits_total=int(raw.get("early_exits_total", 0)),
        active_adapter=_optional_str(raw.get("active_adapter")),
        available_adapters=_parse_str_list(raw.get("available_adapters")),
        rag_route_peers=_parse_str_list(raw.get("rag_route_peers")),
        rag_silos=int(raw.get("rag_silos", 0)),
        indexed_documents=int(raw.get("indexed_documents", 0)),
        indexed_chunks=int(raw.get("indexed_chunks", 0)),
        rag_route_top_peers=int(raw.get("rag_route_top_peers", 3)),
        rag_max_context_tokens=int(raw.get("rag_max_context_tokens", 1500)),
        cluster_auth_enabled=bool(raw.get("cluster_auth_enabled", False)),
        api_auth_enabled=bool(raw.get("api_auth_enabled", False)),
        allowed_peers_count=int(raw.get("allowed_peers_count", 0)),
        audit_rate=float(raw.get("audit_rate", 0.05)),
        queue_tier=_parse_queue_tier(raw.get("queue_tier")),
        stages=stages,
    )


def parse_rag_ingest_response(raw: dict[str, Any], default_filename: str) -> RagIngestResponse:
    return RagIngestResponse(
        document_id=str(raw.get("document_id", "")),
        blake3=str(raw.get("blake3", "")),
        deduplicated=bool(raw.get("deduplicated", False)),
        filename=str(raw.get("filename", default_filename)),
        chunks_indexed=int(raw.get("chunks_indexed", 0)),
        total_documents=int(raw.get("total_documents", 0)),
    )


def parse_rag_document_list(raw: dict[str, Any]) -> RagDocumentListResponse:
    raw_docs = raw.get("documents")
    docs: list[RagDocumentSummary] = []
    if isinstance(raw_docs, list):
        for d in raw_docs:
            if not isinstance(d, dict):
                continue
            docs.append(
                RagDocumentSummary(
                    document_id=str(d.get("document_id", "")),
                    blake3=str(d.get("blake3", "")),
                    filename=str(d.get("filename", "")),
                    chunks=int(d.get("chunks", 0)),
                    compressed_bytes=int(d.get("compressed_bytes", 0)),
                    source_peer=str(d.get("source_peer", "")),
                    timestamp=int(d.get("timestamp", 0)),
                    tags=_parse_str_list(d.get("tags")),
                    vectors_ready=bool(d.get("vectors_ready", True)),
                )
            )
    total_val = raw.get("total_documents")
    return RagDocumentListResponse(
        documents=docs,
        total_documents=int(total_val) if isinstance(total_val, int) else len(docs),
    )


def parse_rag_delete_response(raw: dict[str, Any], default_id: str) -> RagDeleteResponse:
    return RagDeleteResponse(
        document_id=str(raw.get("document_id", default_id)),
        deleted=bool(raw.get("deleted", False)),
        tag_detached_only=bool(raw.get("tag_detached_only", False)),
        chunks_removed=int(raw.get("chunks_removed", 0)),
        total_documents=int(raw.get("total_documents", 0)),
    )
