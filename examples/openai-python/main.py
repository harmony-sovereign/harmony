"""Drop-in OpenAI Python SDK + Harmony Sovereign Federated RAG side-by-side example."""

from __future__ import annotations

import os

from harmony_sovereign import HarmonySovereignClient
from openai import OpenAI


def main() -> None:
    gateway_base = os.environ.get("HARMONY_GATEWAY_URL", "http://localhost:8000")
    api_key = os.environ.get("HARMONY_API_KEY", "not-required-in-dev")

    # 1. Swarm-native federated LSH RAG query via `harmony-sovereign` SDK
    with HarmonySovereignClient(
        base_url=gateway_base,
        api_key=os.environ.get("HARMONY_API_KEY"),
    ) as swarm:
        status = swarm.cluster.wait_until_ready(min_layer_coverage_pct=100.0)
        print(
            f"[swarm] Ready: {status.known_peers} peers covering "
            f"{status.layer_coverage.covered_layers}/{status.total_layers} layers"
        )

        rag = swarm.rag.query(
            "How does Harmony Sovereign recover KV cache state on failover?",
            top_k=3,
        )
        print(f"[rag] Retrieved {len(rag.chunks)} chunk(s) in {rag.latency_ms:.2f}ms:")
        for chunk in rag.chunks:
            print(
                f"  - {chunk.source_id} (peer={chunk.peer_id}, "
                f"score={chunk.score:.3f}, hamming={chunk.hamming_distance})"
            )

    # 2. Standard OpenAI Python client pointed at http://localhost:8000/v1
    openai_client = OpenAI(
        base_url="http://localhost:8000/v1"
        if gateway_base == "http://localhost:8000"
        else f"{gateway_base.rstrip('/')}/v1",
        api_key=api_key,
    )

    context_block = "\n\n".join(c.text for c in rag.chunks)
    prompt = (
        f"Context:\n{context_block}\n\n"
        "Summarize how failover keeps distributed inference sessions alive."
        if context_block
        else "Summarize how speculative decoding hides WAN latency."
    )

    print("\n[openai] Streaming completion from Harmony Sovereign gateway:")
    stream = openai_client.chat.completions.create(
        model="swarm-auto",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=64,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            print(delta, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
