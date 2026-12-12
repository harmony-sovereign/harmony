from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from harmony_sovereign import (
    AsyncHarmonySovereignClient,
    AuthenticationError,
    GatewayUnavailableError,
    HarmonySovereignClient,
    HarmonySovereignError,
    RateLimitError,
    ReceiptVerificationError,
    discover_gateway_from_config,
    is_loopback_host,
)

VECTORS_PATH = Path(__file__).resolve().parents[2] / "test-vectors" / "work_receipt_vectors.json"
VECTORS: dict[str, Any] = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def _isolate_harmony_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_name in (
        "HARMONY_URL",
        "HARMONY_GATEWAY_URL",
        "HARMONY_API_KEY",
        "HARMONY_DATA_DIR",
        "HARMONY_ALLOW_INSECURE_HTTP",
    ):
        monkeypatch.delenv(env_name, raising=False)


def test_work_receipt_golden_vectors_and_file_aggregation(tmp_path: Path) -> None:
    with HarmonySovereignClient(base_url="http://127.0.0.1:8000") as client:
        for entry in VECTORS["valid_receipts"]:
            verified_hex = client.receipts.verify_line(
                entry["jsonl"], VECTORS["signer_public_key_hex"]
            )
            assert verified_hex.peer_id == entry["peer_id"]
            assert verified_hex.verified_tokens == entry["verified_tokens"]
            assert verified_hex.layer_start == entry["layer_start"]
            assert verified_hex.layer_end == entry["layer_end"]

            verified_b64 = client.receipts.verify_line(
                entry["jsonl"], VECTORS["signer_public_key_base64"]
            )
            assert verified_b64.verified_tokens == entry["verified_tokens"]

        with pytest.raises(ReceiptVerificationError):
            client.receipts.verify_line(
                VECTORS["tampered_field_receipt"]["jsonl"],
                VECTORS["signer_public_key_hex"],
            )

        with pytest.raises(ReceiptVerificationError):
            client.receipts.verify_line(
                VECTORS["wrong_public_key_receipt"]["jsonl"],
                VECTORS["wrong_public_key_receipt"]["public_key_hex"],
            )

        for bad in VECTORS["malformed_signature_cases"]:
            with pytest.raises(ReceiptVerificationError):
                client.receipts.verify_line(bad["jsonl"], VECTORS["signer_public_key_hex"])

        receipts_file = tmp_path / "work_receipts.jsonl"
        receipts_file.write_text(
            "\n".join(item["jsonl"] for item in VECTORS["valid_receipts"]) + "\n\n",
            encoding="utf-8",
        )
        summary = client.receipts.verify_file(
            receipts_file, VECTORS["signer_public_key_hex"]
        )
        assert summary.total_verified_tokens == VECTORS["expected_totals"]["total_verified_tokens"]
        assert summary.tokens_by_peer == VECTORS["expected_totals"]["by_peer"]
        assert len(summary.receipts) == len(VECTORS["valid_receipts"])


@respx.mock
def test_sync_client_rag_retries_errors_and_cluster_telemetry() -> None:
    base_url = "https://gateway.test:8000"

    rag_route = respx.post(f"{base_url}/v1/rag/query").mock(
        side_effect=[
            httpx.Response(429, json={"error": {"message": "Rate limited"}}),
            httpx.Response(503, json={"error": {"message": "Stage warming up"}}),
            httpx.Response(
                200,
                json={
                    "query": "QUIC failover",
                    "embedder_id": "hash-v1-256",
                    "query_lsh_signature": "0123456789abcdef",
                    "top_k": 4,
                    "queried_peers": 2,
                    "latency_ms": 3.75,
                    "chunks": [
                        {
                            "peer_id": "peer-1",
                            "source_id": "notes.md#0",
                            "text": "QUIC mTLS failover recovers KV state.",
                            "score": 0.92,
                            "hamming_distance": 4,
                        }
                    ],
                    "answer": None,
                },
            ),
        ]
    )

    status_route = respx.get(f"{base_url}/v1/swarm/status").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "peer_id": "gw",
                    "known_peers": 1,
                    "mesh_peers": 1,
                    "model_count": 1,
                    "total_layers": 28,
                    "models": ["swarm-auto"],
                    "verified_tokens_total": 50,
                    "requests_total": 2,
                    "failovers_total": 0,
                    "active_kv_sessions": 1,
                    "tokens_per_second": 25.0,
                    "status_generated_unix_ms": 1730000000000,
                    "layer_coverage": {"covered_layers": 14, "coverage_ratio": 0.5},
                    "local_model": None,
                    "peers": [],
                },
            ),
            httpx.Response(
                200,
                json={
                    "peer_id": "gw",
                    "known_peers": 2,
                    "mesh_peers": 2,
                    "model_count": 1,
                    "total_layers": 28,
                    "models": ["swarm-auto"],
                    "verified_tokens_total": 100,
                    "requests_total": 3,
                    "failovers_total": 0,
                    "active_kv_sessions": 1,
                    "tokens_per_second": 42.0,
                    "status_generated_unix_ms": 1730000001000,
                    "layer_coverage": {"covered_layers": 28, "coverage_ratio": 1.0},
                    "local_model": None,
                    "peers": [],
                },
            ),
        ]
    )

    respx.get(f"{base_url}/metrics").mock(
        return_value=httpx.Response(
            200,
            text=(
                "harmony_active_peers 2\n"
                "harmony_verified_tokens_total 100\n"
                "harmony_active_kv_sessions 1\n"
                "harmony_tokens_per_second 42.0\n"
                'harmony_peer_rtt_ms{peer_id="worker-1"} 1.5\n'
                "harmony_requests_total 3\n"
                "harmony_failovers_total 0\n"
                "harmony_total_layers 28\n"
                'harmony_model_info{model_id="swarm-auto"} 1\n'
            ),
        )
    )

    with HarmonySovereignClient(
        base_url=base_url,
        api_key="test-key",
        max_retries=2,
        retry_base_delay_s=0.005,
    ) as client:
        rag = client.rag.query("QUIC failover", top_k=4)
        assert rag_route.call_count == 3
        assert rag_route.calls[0].request.headers["Authorization"] == "Bearer test-key"
        assert len(rag.chunks) == 1
        assert rag.chunks[0].peer_id == "peer-1"
        assert rag.chunks[0].hamming_distance == 4

        ready = client.cluster.wait_until_ready(
            min_layer_coverage_pct=100.0, timeout_s=2.0, poll_interval_s=0.01
        )
        assert ready.layer_coverage.coverage_ratio == 1.0
        assert status_route.call_count == 2

        metrics = client.cluster.metrics()
        assert metrics.active_peers == 2
        assert metrics.verified_tokens_total == 100
        assert metrics.peer_rtt_ms["worker-1"] == pytest.approx(1.5)


@respx.mock
def test_error_mapping_hierarchy() -> None:
    base_url = "http://errors.test:8000"
    respx.post(f"{base_url}/v1/rag/query").mock(
        side_effect=[
            httpx.Response(401, json={"error": {"message": "Bad key"}}),
            httpx.Response(429, json={"error": {"message": "Quota hit"}}),
            httpx.Response(502, json={"error": {"message": "Upstream down"}}),
        ]
    )

    with HarmonySovereignClient(base_url=base_url, max_retries=0) as client:
        with pytest.raises(AuthenticationError):
            client.rag.query("q1")
        with pytest.raises(RateLimitError):
            client.rag.query("q2")
        with pytest.raises(GatewayUnavailableError) as exc_info:
            client.rag.query("q3")
        assert isinstance(exc_info.value, HarmonySovereignError)


@respx.mock
async def test_async_client_deep_research_and_sse_stream() -> None:
    base_url = "https://async-gateway.test:8000"

    sse_payload = (
        'data: {"type":"iteration_start","iteration":0,"max_iterations":2,'
        '"sub_queries_planned":1,"plan_ticks":15}\n\n'
        'data: {"type":"sub_query_dispatched","iteration":0,"sub_query_id":0,'
        '"question":"How?","chunk_preview":"QUIC..."}\n\n'
        'data: {"type":"sub_query_completed","iteration":0,"sub_query_id":0,'
        '"answer":"Replay cache.","tokens_used":9,"served_by":"peer-1","latency_ms":5.2}\n\n'
        'data: {"type":"final_answer","answer":"KV cache replays in <1.5s.",'
        '"aggregate":"Replay cache.","iterations_executed":1,"sub_queries_executed":1,'
        '"peers_used":1,"plan_ticks":15,"plan_time_ms":0.2,"fan_out_wall_ms":5.3}\n\n'
        "data: [DONE]\n\n"
    )

    respx.post(f"{base_url}/v1/research/deep").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "query": "Explain failover",
                    "answer": "KV cache replays in <1.5s.",
                    "aggregate": "Replay cache.",
                    "context_chars": 240,
                    "context_threshold_chars": 16000,
                    "chunks": [],
                    "iterations": [
                        {
                            "iteration": 0,
                            "sub_queries": 1,
                            "plan_ticks": 15,
                            "plan_time_ms": 0.2,
                            "fan_out_wall_ms": 5.3,
                        }
                    ],
                    "sub_answers": [
                        {
                            "id": 0,
                            "iteration": 0,
                            "answer": "Replay cache.",
                            "tokens_used": 9,
                            "served_by": "peer-1",
                            "latency_ms": 5.2,
                        }
                    ],
                    "peers_used": 1,
                    "plan_ticks": 15,
                    "plan_time_ms": 0.2,
                    "fan_out_wall_ms": 5.3,
                    "fan_out_busy_ms": 5.2,
                },
            ),
            httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=sse_payload,
            ),
        ]
    )

    async with AsyncHarmonySovereignClient(base_url=base_url, api_key="async-secret") as client:
        deep = await client.research.deep("Explain failover", max_iterations=2)
        assert deep.answer == "KV cache replays in <1.5s."
        assert deep.peers_used == 1

        event_types: list[str] = []
        async for ev in client.research.deep_stream("Explain failover", max_iterations=2):
            event_types.append(ev.type)
        assert event_types == [
            "iteration_start",
            "sub_query_dispatched",
            "sub_query_completed",
            "final_answer",
        ]


@respx.mock
async def test_sdk_telemetry_metadata_and_httpx_keepalive_pooling() -> None:
    base_url = "http://telemetry.test:8787"
    respx.post(f"{base_url}/v1/rag/query").mock(
        return_value=httpx.Response(
            200,
            json={
                "query": "tq",
                "embedder_id": "hash-v1-256",
                "query_lsh_signature": "0000000000000001",
                "top_k": 2,
                "queried_peers": 2,
                "latency_ms": 11.4,
                "total_latency_ms": 11.4,
                "ttft_ms": 4.2,
                "tokens_per_second": 58.1,
                "stage_hops": 2,
                "kv_quant_mode": "turboquant",
                "chunks": [],
                "answer": "Compressed",
            },
        )
    )
    respx.post(f"{base_url}/v1/research/deep").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "query": "deep",
                    "answer": "Done",
                    "aggregate": "Agg",
                    "context_chars": 100,
                    "context_threshold_chars": 16000,
                    "chunks": [],
                    "iterations": [],
                    "sub_answers": [],
                    "peers_used": 3,
                    "plan_ticks": 12,
                    "plan_time_ms": 1.1,
                    "fan_out_wall_ms": 8.0,
                    "fan_out_busy_ms": 14.0,
                    "total_latency_ms": 16.5,
                    "ttft_ms": 1.1,
                    "tokens_per_second": 48.0,
                    "stage_hops": 3,
                    "kv_quant_mode": "turboquant",
                },
            ),
            httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=(
                    'data: {"type":"final_answer","answer":"Done","aggregate":"Agg",'
                    '"iterations_executed":1,"sub_queries_executed":1,"peers_used":3,'
                    '"plan_ticks":12,"plan_time_ms":1.1,"fan_out_wall_ms":8.0,'
                    '"total_latency_ms":16.5,"ttft_ms":1.1,"tokens_per_second":48.0,'
                    '"stage_hops":3,"kv_quant_mode":"turboquant"}\n\n'
                    "data: [DONE]\n\n"
                ),
            ),
        ]
    )
    respx.get(f"{base_url}/v1/swarm/status").mock(
        return_value=httpx.Response(
            200,
            json={
                "peer_id": "gw",
                "known_peers": 2,
                "mesh_peers": 2,
                "model_count": 1,
                "total_layers": 28,
                "models": ["swarm-auto"],
                "verified_tokens_total": 10,
                "requests_total": 1,
                "failovers_total": 0,
                "active_kv_sessions": 1,
                "tokens_per_second": 50.0,
                "kv_quant_mode": "turboquant",
                "kv_compression_ratio": 4.85,
                "kv_saved_bytes": 131072,
                "status_generated_unix_ms": 1730000000000,
                "layer_coverage": {"covered_layers": 28, "coverage_ratio": 1.0},
                "local_model": None,
                "peers": [],
            },
        )
    )
    respx.get(f"{base_url}/metrics").mock(
        return_value=httpx.Response(
            200,
            text=(
                "harmony_active_peers 2\n"
                "harmony_kv_compression_ratio 4.8500\n"
                "harmony_kv_saved_bytes 131072\n"
            ),
        )
    )

    with HarmonySovereignClient(
        base_url=base_url,
        max_keepalive_connections=16,
        keepalive_expiry_s=45.0,
    ) as sync_client:
        transport = sync_client._transport._client._transport  # noqa: SLF001
        assert isinstance(transport, httpx.HTTPTransport)
        assert transport._pool._max_keepalive_connections == 16  # noqa: SLF001
        rag = sync_client.rag.query("tq", top_k=2, max_tokens=16)
        assert rag.ttft_ms == pytest.approx(4.2)
        assert rag.total_latency_ms == pytest.approx(11.4)
        assert rag.tokens_per_second == pytest.approx(58.1)
        assert rag.stage_hops == 2
        assert rag.kv_quant_mode == "turboquant"
        status = sync_client.cluster.status()
        assert status.kv_quant_mode == "turboquant"
        assert status.kv_compression_ratio == pytest.approx(4.85)
        assert status.kv_saved_bytes == 131072
        metrics = sync_client.cluster.metrics()
        assert metrics.kv_compression_ratio == pytest.approx(4.85)
        assert metrics.kv_saved_bytes == 131072

    async with AsyncHarmonySovereignClient(
        base_url=base_url,
        max_keepalive_connections=12,
        keepalive_expiry_s=45.0,
    ) as async_client:
        atransport = async_client._transport._client._transport  # noqa: SLF001
        assert isinstance(atransport, httpx.AsyncHTTPTransport)
        assert atransport._pool._max_keepalive_connections == 12  # noqa: SLF001
        deep = await async_client.research.deep("deep")
        assert deep.ttft_ms == pytest.approx(1.1)
        assert deep.total_latency_ms == pytest.approx(16.5)
        assert deep.tokens_per_second == pytest.approx(48.0)
        assert deep.stage_hops == 3
        assert deep.kv_quant_mode == "turboquant"

        streamed = [ev async for ev in async_client.research.deep_stream("deep")]
        assert len(streamed) == 1
        final_ev = streamed[0]
        assert final_ev.type == "final_answer"
        assert final_ev.ttft_ms == pytest.approx(1.1)
        assert final_ev.total_latency_ms == pytest.approx(16.5)
        assert final_ev.tokens_per_second == pytest.approx(48.0)
        assert final_ev.stage_hops == 3
        assert final_ev.kv_quant_mode == "turboquant"


@respx.mock
async def test_phase6_governance_cache_early_exit_adapter_and_rag_route_telemetry() -> None:
    base_url = "http://phase6.test:8787"
    respx.post(f"{base_url}/v1/rag/query").mock(
        return_value=httpx.Response(
            200,
            json={
                "query": "p6",
                "embedder_id": "hash-v1-256",
                "query_lsh_signature": "0000000000000001",
                "top_k": 2,
                "queried_peers": 2,
                "latency_ms": 9.0,
                "cache_hit": "semantic",
                "early_exit_layer": 16,
                "active_adapter": "sql-lora",
                "rag_route_peers": ["peer-a", "peer-b"],
                "queue_tier": "contributor",
                "chunks": [],
                "answer": "ok",
            },
        )
    )
    respx.post(f"{base_url}/v1/research/deep").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "query": "deep",
                    "answer": "Done",
                    "aggregate": "Agg",
                    "context_chars": 100,
                    "context_threshold_chars": 16000,
                    "chunks": [],
                    "iterations": [],
                    "sub_answers": [],
                    "peers_used": 2,
                    "plan_ticks": 10,
                    "plan_time_ms": 1.0,
                    "fan_out_wall_ms": 8.0,
                    "fan_out_busy_ms": 12.0,
                    "cache_hit": "exact",
                    "early_exit_layer": None,
                    "active_adapter": "code-lora",
                    "rag_route_peers": ["peer-b"],
                    "queue_tier": "consumer",
                },
            ),
            httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=(
                    'data: {"type":"final_answer","answer":"Done","aggregate":"Agg",'
                    '"iterations_executed":1,"sub_queries_executed":1,"peers_used":2,'
                    '"plan_ticks":10,"plan_time_ms":1.0,"fan_out_wall_ms":8.0,'
                    '"cache_hit":"none","early_exit_layer":18,"active_adapter":"sql-lora",'
                    '"rag_route_peers":["peer-a"],"queue_tier":"contributor"}\n\n'
                    "data: [DONE]\n\n"
                ),
            ),
        ]
    )
    respx.get(f"{base_url}/v1/swarm/status").mock(
        return_value=httpx.Response(
            200,
            json={
                "peer_id": "gw",
                "known_peers": 2,
                "mesh_peers": 2,
                "model_count": 1,
                "total_layers": 28,
                "models": ["swarm-auto"],
                "verified_tokens_total": 100,
                "requests_total": 5,
                "failovers_total": 0,
                "active_kv_sessions": 1,
                "tokens_per_second": 50.0,
                "status_generated_unix_ms": 1730000000000,
                "layer_coverage": {"covered_layers": 28, "coverage_ratio": 1.0},
                "local_model": None,
                "peers": [],
                "cache_hit": "exact",
                "early_exit_layer": 16,
                "active_adapter": "sql-lora",
                "rag_route_peers": ["peer-a", "peer-b"],
                "queue_tier": "contributor",
            },
        )
    )
    respx.get(f"{base_url}/metrics").mock(
        return_value=httpx.Response(
            200,
            text=(
                "harmony_active_peers 2\n"
                'harmony_cache_hits_total{tier="exact"} 3\n'
                'harmony_cache_hits_total{tier="semantic"} 1\n'
                'harmony_cache_hits_total{tier="none"} 4\n'
                "harmony_early_exits_total 2\n"
                "harmony_last_early_exit_layer 16\n"
                'harmony_adapter_info{adapter_id="sql-lora"} 1\n'
                "harmony_rag_route_peers_count 2\n"
                'harmony_queue_requests_total{queue_tier="contributor"} 7\n'
                'harmony_queue_requests_total{queue_tier="consumer"} 2\n'
            ),
        )
    )

    async with AsyncHarmonySovereignClient(base_url=base_url) as client:
        rag = await client.rag.query("p6")
        assert rag.cache_hit == "semantic"
        assert rag.early_exit_layer == 16
        assert rag.active_adapter == "sql-lora"
        assert rag.rag_route_peers == ["peer-a", "peer-b"]
        assert rag.queue_tier == "contributor"

        deep = await client.research.deep("deep")
        assert deep.cache_hit == "exact"
        assert deep.early_exit_layer is None
        assert deep.active_adapter == "code-lora"
        assert deep.rag_route_peers == ["peer-b"]
        assert deep.queue_tier == "consumer"

        streamed = [ev async for ev in client.research.deep_stream("deep")]
        final_ev = streamed[0]
        assert final_ev.type == "final_answer"
        assert final_ev.cache_hit == "none"
        assert final_ev.early_exit_layer == 18
        assert final_ev.active_adapter == "sql-lora"
        assert final_ev.rag_route_peers == ["peer-a"]
        assert final_ev.queue_tier == "contributor"

        status = await client.cluster.status()
        assert status.cache_hit == "exact"
        assert status.early_exit_layer == 16
        assert status.active_adapter == "sql-lora"
        assert status.rag_route_peers == ["peer-a", "peer-b"]
        assert status.queue_tier == "contributor"

        metrics = await client.cluster.metrics()
        assert metrics.cache_hits_total == {"exact": 3, "semantic": 1, "none": 4}
        assert metrics.early_exits_total == 2
        assert metrics.last_early_exit_layer == 16
        assert metrics.adapters == ["sql-lora"]
        assert metrics.rag_route_peers_count == 2
        assert metrics.queue_requests_total == {"contributor": 7, "consumer": 2}


@respx.mock
async def test_sync_and_async_rag_document_crud_document_ids_progress_sse_and_cluster_telemetry() -> None:  # noqa: E501
    base_url = "http://phase9.test:8787"
    seen_bodies: list[dict[str, Any]] = []

    def handle_ingest(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        return httpx.Response(200, json={
            "document_id": "deadbeef01020304", "blake3": "a" * 64, "deduplicated": False,
            "filename": body["filename"], "chunks_indexed": 2, "total_documents": 1,
        })

    respx.post(f"{base_url}/v1/rag/documents").mock(side_effect=handle_ingest)
    respx.get(f"{base_url}/v1/rag/documents").mock(return_value=httpx.Response(200, json={
        "documents": [{"document_id": "deadbeef01020304", "blake3": "a" * 64, "filename": "doc.pdf",
                       "chunks": 2, "compressed_bytes": 256, "source_peer": "peer-1",
                       "timestamp": 1730000000000, "tags": ["ops"], "vectors_ready": True}],
        "total_documents": 1,
    }))
    respx.delete(f"{base_url}/v1/rag/documents/deadbeef01020304").mock(
        return_value=httpx.Response(
            200,
            json={
                "document_id": "deadbeef01020304",
                "deleted": True,
                "tag_detached_only": False,
                "chunks_removed": 2,
                "total_documents": 0,
            },
        )
    )
    respx.post(f"{base_url}/v1/rag/query").mock(
        return_value=httpx.Response(
            200,
            json={
                "query": "overview",
                "embedder_id": "hash-v1-256",
                "query_lsh_signature": "01",
                "top_k": 5,
                "queried_peers": 1,
                "latency_ms": 2.5,
                "chunks": [],
                "answer": None,
            },
        )
    )
    sse_payload = (
        'data: {"type":"progress",'
        '"message":"0 matching knowledge chunks — running parametric synthesis"}\n\n'
        'data: {"type":"final_answer","answer":"Parametric answer.","aggregate":"",'
        '"iterations_executed":1,"sub_queries_executed":1,"peers_used":0,'
        '"plan_ticks":10,"plan_time_ms":0.3,"fan_out_wall_ms":2.0,'
        '"parametric_fallback":true,'
        '"timeline_notice":"0 matching knowledge chunks — running parametric synthesis"}\n\n'
        "data: [DONE]\n\n"
    )
    respx.post(f"{base_url}/v1/research/deep").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse_payload,
        )
    )
    respx.get(f"{base_url}/v1/swarm/status").mock(
        return_value=httpx.Response(
            200,
            json={
                "peer_id": "gw",
                "known_peers": 1,
                "mesh_peers": 1,
                "model_count": 1,
                "total_layers": 28,
                "models": ["swarm-auto"],
                "verified_tokens_total": 10,
                "requests_total": 1,
                "failovers_total": 0,
                "active_kv_sessions": 1,
                "tokens_per_second": 20.0,
                "rag_silos": 1,
                "indexed_documents": 1,
                "indexed_chunks": 2,
                "rag_route_top_peers": 3,
                "rag_max_context_tokens": 1500,
                "cluster_auth_enabled": True,
                "api_auth_enabled": False,
                "allowed_peers_count": 1,
                "audit_rate": 0.05,
                "status_generated_unix_ms": 1730000000000,
                "layer_coverage": {"covered_layers": 28, "coverage_ratio": 1.0},
                "stages": [
                    {
                        "stage_index": 0,
                        "peer_id": "w0",
                        "listen_addr": "10.0.0.1:7777",
                        "layer_range": {"start": 0, "end": 28},
                        "status": "HEALTHY",
                        "rtt_ms": 1.2,
                        "forward_steps": 6,
                    }
                ],
                "local_model": None,
                "peers": [],
            },
        )
    )
    respx.get(f"{base_url}/metrics").mock(return_value=httpx.Response(200, text=(
        "harmony_active_peers 1\n"
        'harmony_stage_forward_steps_total{peer_id="w0",layer_range="[0..28)"} 6\n'
        "harmony_rag_silos 1\nharmony_rag_indexed_documents 1\nharmony_rag_indexed_chunks 2\n"
    )))

    with HarmonySovereignClient(base_url=base_url) as sync_client:
        up = sync_client.rag.ingest_document("doc.pdf", b"%PDF", tags=["ops"])
        assert up.document_id == "deadbeef01020304"
        assert seen_bodies[0]["content_base64"] == "JVBERg=="
        listed = sync_client.rag.list_documents(tag="ops")
        assert listed.total_documents == 1 and listed.documents[0].vectors_ready is True
        sync_client.rag.query("overview", document_ids=["deadbeef01020304"])
        status = sync_client.cluster.status()
        assert status.rag_silos == 1 and status.stages[0].forward_steps == 6
        metrics = sync_client.cluster.metrics()
        assert metrics.stage_forward_steps_total["w0"] == 6 and metrics.rag_indexed_documents == 1
        assert sync_client.rag.delete_document("deadbeef01020304", tag="ops").deleted is True

    async with AsyncHarmonySovereignClient(base_url=base_url) as async_client:
        up2 = await async_client.rag.ingest_document("notes.md", "hello", tags=["ops"])
        assert up2.document_id == "deadbeef01020304"
        events = [
            ev
            async for ev in async_client.research.deep_stream(
                "q", document_ids=["deadbeef01020304"]
            )
        ]
        assert [ev.type for ev in events] == ["progress", "final_answer"]
        assert events[1].type == "final_answer" and events[1].parametric_fallback is True


@respx.mock
async def test_python_sdk_config_discovery_and_non_loopback_http_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for env_name in (
        "HARMONY_URL",
        "HARMONY_GATEWAY_URL",
        "HARMONY_API_KEY",
        "HARMONY_DATA_DIR",
        "HARMONY_ALLOW_INSECURE_HTTP",
    ):
        monkeypatch.delenv(env_name, raising=False)

    # 1. Placeholder api_token in node-profile.json is ignored.
    (tmp_path / "node-profile.json").write_text(
        json.dumps({"schema_version": 1, "api_token": "your_api_key_here"}),
        encoding="utf-8",
    )
    cfg = discover_gateway_from_config(tmp_path)
    assert cfg.gateway_url is None and cfg.api_key is None

    # 2. Valid api_token in node-profile.json without config.toml is discovered.
    (tmp_path / "node-profile.json").write_text(
        json.dumps({"schema_version": 1, "api_token": "py-profile-token"}),
        encoding="utf-8",
    )
    cfg = discover_gateway_from_config(tmp_path)
    assert cfg.gateway_url is None and cfg.api_key == "py-profile-token"

    # 3. config.toml (without api_key) + node-profile.json resolves URL + api_token.
    (tmp_path / "config.toml").write_text(
        'role = "gateway_worker"\nhttp_listen_addr = "0.0.0.0:8899"\n',
        encoding="utf-8",
    )
    cfg = discover_gateway_from_config(tmp_path)
    assert cfg.gateway_url == "http://127.0.0.1:8899"
    assert cfg.api_key == "py-profile-token"

    seen_auth: list[str] = []

    def handle_rag(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization", ""))
        return httpx.Response(
            200,
            json={
                "query": "cfg",
                "embedder_id": "hash-v1-256",
                "query_lsh_signature": "01",
                "top_k": 5,
                "queried_peers": 1,
                "latency_ms": 1.0,
                "chunks": [],
                "answer": None,
            },
        )

    respx.post("http://127.0.0.1:8899/v1/rag/query").mock(side_effect=handle_rag)

    with HarmonySovereignClient(data_dir=tmp_path) as sync_client:
        assert sync_client.base_url == "http://127.0.0.1:8899"
        sync_client.rag.query("cfg")

    async with AsyncHarmonySovereignClient(data_dir=tmp_path) as async_client:
        assert async_client.base_url == "http://127.0.0.1:8899"
        await async_client.rag.query("cfg")

    assert seen_auth == ["Bearer py-profile-token", "Bearer py-profile-token"]

    # 4. HARMONY_URL and HARMONY_API_KEY take precedence over config files.
    monkeypatch.setenv("HARMONY_URL", "https://override.example:8443")
    monkeypatch.setenv("HARMONY_API_KEY", "env-override-token")
    with HarmonySovereignClient(data_dir=tmp_path) as env_client:
        assert env_client.base_url == "https://override.example:8443"
    monkeypatch.delenv("HARMONY_URL")
    monkeypatch.delenv("HARMONY_API_KEY")

    # 5. worker_only config.toml ignores node-profile.json api_token.
    (tmp_path / "config.toml").write_text(
        'role = "worker_only"\nhttp_listen_addr = "127.0.0.1:8899"\n',
        encoding="utf-8",
    )
    cfg = discover_gateway_from_config(tmp_path)
    assert cfg.gateway_url is None and cfg.api_key is None

    # 6. Loopback vs non-loopback http:// Bearer guard (sync + async).
    assert is_loopback_host("127.0.0.1") is True
    assert is_loopback_host("127.0.1.1") is True
    assert is_loopback_host("localhost") is True
    assert is_loopback_host("[::1]") is True
    assert is_loopback_host("192.168.1.50") is False
    assert is_loopback_host("gateway.example.com") is False

    for bad_url in ("http://gateway.example.com:8787", "http://192.168.1.50:8787"):
        with pytest.raises(HarmonySovereignError) as sync_exc:
            HarmonySovereignClient(base_url=bad_url, api_key="secret")
        assert sync_exc.value.code == "insecure_http_bearer"

        with pytest.raises(HarmonySovereignError) as async_exc:
            AsyncHarmonySovereignClient(base_url=bad_url, api_key="secret")
        assert async_exc.value.code == "insecure_http_bearer"

    # Loopback http:// + api_key, https:// + api_key, and unauthenticated http:// succeed.
    with HarmonySovereignClient(base_url="http://localhost:8787", api_key="secret"):
        pass
    with HarmonySovereignClient(base_url="http://[::1]:8787", api_key="secret"):
        pass
    with HarmonySovereignClient(base_url="https://gateway.example.com:8787", api_key="secret"):
        pass
    with HarmonySovereignClient(base_url="http://gateway.example.com:8787"):
        pass

    # allow_insecure_http=True and HARMONY_ALLOW_INSECURE_HTTP=1 permit override with warning.
    with pytest.warns(UserWarning, match="cleartext http://"):
        with HarmonySovereignClient(
            base_url="http://gateway.example.com:8787",
            api_key="secret",
            allow_insecure_http=True,
        ):
            pass

    monkeypatch.setenv("HARMONY_ALLOW_INSECURE_HTTP", "1")
    with pytest.warns(UserWarning, match="cleartext http://"):
        async with AsyncHarmonySovereignClient(
            base_url="http://gateway.example.com:8787",
            api_key="secret",
        ):
            pass

    # Explicit allow_insecure_http=False overrides HARMONY_ALLOW_INSECURE_HTTP=1.
    with pytest.raises(HarmonySovereignError) as override_exc:
        HarmonySovereignClient(
            base_url="http://gateway.example.com:8787",
            api_key="secret",
            allow_insecure_http=False,
        )
    assert override_exc.value.code == "insecure_http_bearer"



