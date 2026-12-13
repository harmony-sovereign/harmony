# `harmony-sovereign` Python SDK

Official sync (`HarmonySovereignClient`) and async (`AsyncHarmonySovereignClient`) Python SDK for **Harmony Sovereign** (**Apache-2.0**), covering federated LSH RAG, recursive Starlark deep research, cluster health & Prometheus metrics, and Ed25519 `WorkReceipt` signature auditing.

## Installation

```bash
pip install harmony-sovereign
```

## Quickstart

```python
from harmony_sovereign import HarmonySovereignClient

with HarmonySovereignClient(base_url="http://127.0.0.1:8000") as client:
    client.cluster.wait_until_ready(min_layer_coverage_pct=100)
    rag = client.rag.query("QUIC mTLS failover", top_k=5)
    for event in client.research.deep_stream("Explain KV recovery", max_iterations=3):
        print(event.type, event)

    summary = client.receipts.verify_file("./data/receipts/work_receipts.jsonl", signer_pubkey_hex)
    print(summary.total_verified_tokens, summary.tokens_by_peer)
```

## API Surface (Sync & Async Parity)

| Resource | Methods |
| --- | --- |
| `client.rag` | `query(query, *, top_k=5, max_tokens=None)` |
| `client.research` | `deep(query, *, max_iterations=3, context_threshold_chars=None, top_k=None)`, `deep_stream(...)` |
| `client.receipts` | `verify_line(jsonl_line, public_key)`, `verify_lines(lines, public_key)`, `verify_file(path, public_key)` |
| `client.cluster` | `status()`, `metrics()`, `wait_until_ready(*, min_layer_coverage_pct=100.0, timeout_s=30.0, poll_interval_s=0.5)` |

Typed exception hierarchy: `HarmonySovereignError`, `AuthenticationError`, `RateLimitError`, `GatewayUnavailableError`, and `ReceiptVerificationError`.

Licensed under **Apache-2.0** (see [`../LICENSE-APACHE`](../LICENSE-APACHE)).
