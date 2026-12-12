from __future__ import annotations

import re

from .models import SwarmMetrics

_RTT_RE = re.compile(
    r'^harmony_peer_rtt_ms\{peer_id="((?:\\.|[^"\\])*)"\}\s+([+-]?\d+(?:\.\d+)?)$'
)
_MODEL_RE = re.compile(r'^harmony_model_info\{model_id="((?:\\.|[^"\\])*)"\}\s+\d+')
_CACHE_HIT_RE = re.compile(
    r'^harmony_cache_hits_total\{tier="(exact|semantic|none)"\}\s+([+-]?\d+(?:\.\d+)?)$'
)
_ADAPTER_RE = re.compile(r'^harmony_adapter_info\{adapter_id="((?:\\.|[^"\\])*)"\}\s+\d+')
_QUEUE_TIER_RE = re.compile(
    r'^harmony_queue_requests_total\{queue_tier="(contributor|consumer)"\}\s+([+-]?\d+(?:\.\d+)?)$'
)
_STAGE_FWD_RE = re.compile(
    r'^harmony_stage_forward_steps_total\{peer_id="((?:\\.|[^"\\])*)"[^}]*\}\s+([+-]?\d+(?:\.\d+)?)$'
)


def _unescape_label(raw: str) -> str:
    return raw.replace("\\n", "\n").replace('\\"', '"').replace("\\\\", "\\")


def parse_prometheus_metrics(text: str) -> SwarmMetrics:
    active_peers = 0
    verified_tokens_total = 0
    active_kv_sessions = 0
    tokens_per_second = 0.0
    requests_total = 0
    failovers_total = 0
    total_layers = 0
    kv_compression_ratio = 1.0
    kv_saved_bytes = 0
    cache_hits_total: dict[str, int] = {"exact": 0, "semantic": 0, "none": 0}
    early_exits_total = 0
    last_early_exit_layer: int | None = None
    adapters: list[str] = []
    rag_route_peers_count = 0
    queue_requests_total: dict[str, int] = {"contributor": 0, "consumer": 0}
    stage_forward_steps_total: dict[str, int] = {}
    rag_silos = 0
    rag_indexed_documents = 0
    rag_indexed_chunks = 0
    peer_rtt_ms: dict[str, float] = {}
    models: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        rtt_match = _RTT_RE.match(line)
        if rtt_match:
            peer_rtt_ms[_unescape_label(rtt_match.group(1))] = float(rtt_match.group(2))
            continue

        model_match = _MODEL_RE.match(line)
        if model_match:
            models.append(_unescape_label(model_match.group(1)))
            continue

        cache_match = _CACHE_HIT_RE.match(line)
        if cache_match:
            cache_hits_total[cache_match.group(1)] = int(float(cache_match.group(2)))
            continue

        adapter_match = _ADAPTER_RE.match(line)
        if adapter_match:
            adapters.append(_unescape_label(adapter_match.group(1)))
            continue

        queue_match = _QUEUE_TIER_RE.match(line)
        if queue_match:
            queue_requests_total[queue_match.group(1)] = int(float(queue_match.group(2)))
            continue

        stage_match = _STAGE_FWD_RE.match(line)
        if stage_match:
            stage_forward_steps_total[_unescape_label(stage_match.group(1))] = int(
                float(stage_match.group(2))
            )
            continue

        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        name, raw_val = parts
        try:
            num = float(raw_val)
        except ValueError:
            continue

        if name == "harmony_active_peers":
            active_peers = int(num)
        elif name == "harmony_verified_tokens_total":
            verified_tokens_total = int(num)
        elif name == "harmony_active_kv_sessions":
            active_kv_sessions = int(num)
        elif name == "harmony_tokens_per_second":
            tokens_per_second = num
        elif name == "harmony_requests_total":
            requests_total = int(num)
        elif name == "harmony_failovers_total":
            failovers_total = int(num)
        elif name == "harmony_total_layers":
            total_layers = int(num)
        elif name == "harmony_kv_compression_ratio":
            kv_compression_ratio = num
        elif name == "harmony_kv_saved_bytes":
            kv_saved_bytes = int(num)
        elif name == "harmony_early_exits_total":
            early_exits_total = int(num)
        elif name == "harmony_last_early_exit_layer":
            layer_val = int(num)
            last_early_exit_layer = layer_val if layer_val > 0 else None
        elif name == "harmony_rag_route_peers_count":
            rag_route_peers_count = int(num)
        elif name == "harmony_rag_silos":
            rag_silos = int(num)
        elif name == "harmony_rag_indexed_documents":
            rag_indexed_documents = int(num)
        elif name == "harmony_rag_indexed_chunks":
            rag_indexed_chunks = int(num)

    return SwarmMetrics(
        active_peers=active_peers,
        verified_tokens_total=verified_tokens_total,
        active_kv_sessions=active_kv_sessions,
        tokens_per_second=tokens_per_second,
        requests_total=requests_total,
        failovers_total=failovers_total,
        total_layers=total_layers,
        peer_rtt_ms=peer_rtt_ms,
        models=models,
        kv_compression_ratio=kv_compression_ratio,
        kv_saved_bytes=kv_saved_bytes,
        cache_hits_total=cache_hits_total,
        early_exits_total=early_exits_total,
        last_early_exit_layer=last_early_exit_layer,
        adapters=adapters,
        rag_route_peers_count=rag_route_peers_count,
        queue_requests_total=queue_requests_total,
        stage_forward_steps_total=stage_forward_steps_total,
        rag_silos=rag_silos,
        rag_indexed_documents=rag_indexed_documents,
        rag_indexed_chunks=rag_indexed_chunks,
    )
