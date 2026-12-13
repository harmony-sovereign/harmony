# `@harmony-sovereign/sdk`

Zero-dependency TypeScript SDK for **Harmony Sovereign** (**Apache-2.0**) covering federated LSH RAG, recursive Starlark deep research, cluster health & Prometheus metrics, and Web Crypto Ed25519 `WorkReceipt` verification. Runs identically in Node.js 20+, Bun, Deno, and browsers.

## Quickstart

```ts
import { HarmonySovereignClient } from "@harmony-sovereign/sdk";

const swarm = new HarmonySovereignClient({
  baseUrl: "http://127.0.0.1:8000",
  apiKey: process.env.HARMONY_API_KEY,
});

await swarm.cluster.waitUntilReady({ minLayerCoveragePct: 100 });
const rag = await swarm.rag.query({ query: "QUIC mTLS failover", topK: 5 });

for await (const event of swarm.research.deepStream({ query: "Explain KV recovery", maxIterations: 3 })) {
  console.log(event.type, event);
}
```

## API Surface

| Resource | Methods |
| --- | --- |
| `client.rag` | `query({ query, topK, maxTokens, signal })` |
| `client.research` | `deep({ query, maxIterations, contextThresholdChars, topK, signal })`, `deepStream(...)` |
| `client.receipts` | `verifyLine(jsonlLine, publicKey)`, `verifyStream(asyncIterable, publicKey)` |
| `client.cluster` | `status()`, `metrics()`, `waitUntilReady({ minLayerCoveragePct, timeoutMs, pollIntervalMs, signal })` |

Typed error hierarchy: `HarmonySovereignError`, `AuthenticationError`, `RateLimitError`, `GatewayUnavailableError`, and `ReceiptVerificationError`.

Licensed under **Apache-2.0** (see [`../LICENSE-APACHE`](../LICENSE-APACHE)).
