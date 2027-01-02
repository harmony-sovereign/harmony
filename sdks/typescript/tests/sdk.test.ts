import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  AuthenticationError,
  GatewayUnavailableError,
  HarmonySovereignClient,
  HarmonySovereignError,
  RateLimitError,
  ReceiptVerificationError,
  discoverGatewayFromConfig,
  isLoopbackHost,
  type ResearchEvent,
} from "../src/index.js";

interface TestVectors {
  schema_version: number;
  signer_public_key_hex: string;
  signer_public_key_base64: string;
  wrong_public_key_hex: string;
  wrong_public_key_base64: string;
  expected_totals: {
    total_verified_tokens: number;
    by_peer: Record<string, number>;
  };
  valid_receipts: Array<{
    jsonl: string;
    signing_payload_hex: string;
    peer_id: string;
    session_id: number;
    layer_start: number;
    layer_end: number;
    verified_tokens: number;
    timestamp_ms: number;
  }>;
  tampered_field_receipt: {
    description: string;
    jsonl: string;
  };
  wrong_public_key_receipt: {
    description: string;
    jsonl: string;
    public_key_hex: string;
    public_key_base64: string;
  };
  malformed_signature_cases: Array<{
    name: string;
    jsonl: string;
  }>;
}

const vectorsPath = resolve(__dirname, "../../test-vectors/work_receipt_vectors.json");
const vectors: TestVectors = JSON.parse(readFileSync(vectorsPath, "utf-8"));

const activeServers: Array<() => Promise<void>> = [];
const HARMONY_ENV_KEYS = [
  "HARMONY_URL",
  "HARMONY_GATEWAY_URL",
  "HARMONY_API_KEY",
  "HARMONY_DATA_DIR",
  "HARMONY_ALLOW_INSECURE_HTTP",
] as const;
let savedEnvSnapshot: Record<string, string | undefined> = {};

async function startMockServer(
  handler: (req: IncomingMessage, res: ServerResponse) => void,
): Promise<string> {
  const server = createServer(handler);
  await new Promise<void>((resolveListen) => {
    server.listen(0, "127.0.0.1", () => resolveListen());
  });
  activeServers.push(
    () =>
      new Promise<void>((resolveClose) => {
        server.close(() => resolveClose());
      }),
  );
  const addr = server.address();
  if (!addr || typeof addr === "string") {
    throw new Error("Expected numeric port");
  }
  return `http://127.0.0.1:${addr.port}`;
}

beforeEach(() => {
  savedEnvSnapshot = {};
  for (const key of HARMONY_ENV_KEYS) {
    savedEnvSnapshot[key] = process.env[key];
    delete process.env[key];
  }
});

afterEach(async () => {
  for (const key of HARMONY_ENV_KEYS) {
    const prev = savedEnvSnapshot[key];
    if (prev !== undefined) {
      process.env[key] = prev;
    } else {
      delete process.env[key];
    }
  }
  while (activeServers.length > 0) {
    const close = activeServers.pop();
    if (close) {
      await close();
    }
  }
});

describe("@harmony-sovereign/sdk cryptographic WorkReceipt verifier", () => {
  const client = new HarmonySovereignClient({ baseUrl: "http://127.0.0.1:8000" });

  it("verifies all valid golden receipts with both hex and base64 public keys", async () => {
    for (const entry of vectors.valid_receipts) {
      const verifiedHex = await client.receipts.verifyLine(
        entry.jsonl,
        vectors.signer_public_key_hex,
      );
      expect(verifiedHex.peerId).toBe(entry.peer_id);
      expect(verifiedHex.verifiedTokens).toBe(entry.verified_tokens);
      expect(verifiedHex.layerStart).toBe(entry.layer_start);
      expect(verifiedHex.layerEnd).toBe(entry.layer_end);

      const verifiedB64 = await client.receipts.verifyLine(
        entry.jsonl,
        vectors.signer_public_key_base64,
      );
      expect(verifiedB64.verifiedTokens).toBe(entry.verified_tokens);
    }
  });

  it("rejects tampered receipt fields with ReceiptVerificationError", async () => {
    await expect(
      client.receipts.verifyLine(
        vectors.tampered_field_receipt.jsonl,
        vectors.signer_public_key_hex,
      ),
    ).rejects.toBeInstanceOf(ReceiptVerificationError);
  });

  it("rejects wrong public key with ReceiptVerificationError", async () => {
    await expect(
      client.receipts.verifyLine(
        vectors.wrong_public_key_receipt.jsonl,
        vectors.wrong_public_key_receipt.public_key_hex,
      ),
    ).rejects.toBeInstanceOf(ReceiptVerificationError);
  });

  it("rejects malformed signature and JSON cases cleanly with ReceiptVerificationError", async () => {
    for (const bad of vectors.malformed_signature_cases) {
      await expect(
        client.receipts.verifyLine(bad.jsonl, vectors.signer_public_key_hex),
      ).rejects.toBeInstanceOf(ReceiptVerificationError);
    }
  });

  it("aggregates verified token totals per peer over an AsyncIterable stream", async () => {
    async function* receiptLines(): AsyncGenerator<string> {
      for (const item of vectors.valid_receipts) {
        yield item.jsonl;
      }
      yield "   ";
    }

    const summary = await client.receipts.verifyStream(
      receiptLines(),
      vectors.signer_public_key_hex,
    );
    expect(summary.totalVerifiedTokens).toBe(vectors.expected_totals.total_verified_tokens);
    expect(summary.tokensByPeer).toEqual(vectors.expected_totals.by_peer);
    expect(summary.receipts).toHaveLength(vectors.valid_receipts.length);
  });
});

describe("@harmony-sovereign/sdk gateway HTTP, retries, SSE, and cluster telemetry", () => {
  it("sends Bearer auth header and parses federated RAG chunks + Hamming distance", async () => {
    let seenAuth = "";
    const baseUrl = await startMockServer((req, res) => {
      seenAuth = req.headers.authorization ?? "";
      if (req.url === "/v1/rag/query" && req.method === "POST") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            query: "QUIC failover",
            embedder_id: "hash-v1-256",
            query_lsh_signature: "0123456789abcdef",
            top_k: 3,
            queried_peers: 2,
            latency_ms: 4.5,
            chunks: [
              {
                peer_id: "peer-a",
                source_id: "arch.md#0",
                text: "QUIC failover recovers KV state.",
                score: 0.94,
                hamming_distance: 5,
              },
            ],
            answer: null,
          }),
        );
        return;
      }
      res.writeHead(404).end();
    });

    const client = new HarmonySovereignClient({ baseUrl, apiKey: "secret-token" });
    const rag = await client.rag.query({ query: "QUIC failover", topK: 3 });
    expect(seenAuth).toBe("Bearer secret-token");
    expect(rag.chunks).toHaveLength(1);
    expect(rag.chunks[0]?.peerId).toBe("peer-a");
    expect(rag.chunks[0]?.hammingDistance).toBe(5);
    expect(rag.latencyMs).toBeCloseTo(4.5);
  });

  it("maps 401 to AuthenticationError and retries transient 429/503 before succeeding", async () => {
    let attempts = 0;
    const baseUrl = await startMockServer((req, res) => {
      attempts += 1;
      if (req.headers.authorization !== "Bearer valid-key") {
        res.writeHead(401, { "content-type": "application/json" });
        res.end(JSON.stringify({ error: { message: "Invalid API key" } }));
        return;
      }
      if (attempts === 2) {
        res.writeHead(429, { "content-type": "application/json" });
        res.end(JSON.stringify({ error: { message: "Rate limit" } }));
        return;
      }
      if (attempts === 3) {
        res.writeHead(503, { "content-type": "application/json" });
        res.end(JSON.stringify({ error: { message: "Temporarily unavailable" } }));
        return;
      }
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          query: "retry test",
          embedder_id: "hash-v1-256",
          query_lsh_signature: "0000000000000001",
          top_k: 1,
          queried_peers: 1,
          latency_ms: 1.2,
          chunks: [],
          answer: null,
        }),
      );
    });

    const badClient = new HarmonySovereignClient({ baseUrl, apiKey: "wrong", maxRetries: 0 });
    await expect(badClient.rag.query({ query: "x" })).rejects.toBeInstanceOf(AuthenticationError);

    const retryClient = new HarmonySovereignClient({
      baseUrl,
      apiKey: "valid-key",
      maxRetries: 3,
      retryBaseDelayMs: 10,
    });
    const ok = await retryClient.rag.query({ query: "retry test" });
    expect(ok.query).toBe("retry test");
    expect(attempts).toBe(4);
  });

  it("raises RateLimitError and GatewayUnavailableError when retries are exhausted", async () => {
    const rateUrl = await startMockServer((_req, res) => {
      res.writeHead(429, { "content-type": "application/json" });
      res.end(JSON.stringify({ error: { message: "Too many requests" } }));
    });
    const client429 = new HarmonySovereignClient({ baseUrl: rateUrl, maxRetries: 1, retryBaseDelayMs: 5 });
    await expect(client429.rag.query({ query: "q" })).rejects.toBeInstanceOf(RateLimitError);

    const downClient = new HarmonySovereignClient({
      baseUrl: "http://127.0.0.1:1",
      maxRetries: 0,
      timeoutMs: 300,
    });
    const err = await downClient.rag.query({ query: "q" }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(HarmonySovereignError);
    expect(err).toBeInstanceOf(GatewayUnavailableError);
  });

  it("streams ResearchEvent items via SSE and supports AbortSignal cancellation", async () => {
    const baseUrl = await startMockServer((req, res) => {
      if (req.url === "/v1/research/deep" && req.method === "POST") {
        res.writeHead(200, {
          "content-type": "text/event-stream",
          "cache-control": "no-cache",
          connection: "keep-alive",
        });
        res.write(
          `data: ${JSON.stringify({
            type: "iteration_start",
            iteration: 0,
            max_iterations: 2,
            sub_queries_planned: 1,
            plan_ticks: 18,
          })}\n\n`,
        );
        res.write(
          `data: ${JSON.stringify({
            type: "sub_query_dispatched",
            iteration: 0,
            sub_query_id: 0,
            question: "How does failover work?",
            chunk_preview: "QUIC failover...",
          })}\n\n`,
        );
        res.write(
          `data: ${JSON.stringify({
            type: "sub_query_completed",
            iteration: 0,
            sub_query_id: 0,
            answer: "Warm standby replays activations.",
            tokens_used: 14,
            served_by: "peer-1",
            latency_ms: 8.4,
          })}\n\n`,
        );
        res.write(
          `data: ${JSON.stringify({
            type: "final_answer",
            answer: "Failover reconstructs KV state in <1.5s.",
            aggregate: "Warm standby replays activations.",
            iterations_executed: 1,
            sub_queries_executed: 1,
            peers_used: 1,
            plan_ticks: 18,
            plan_time_ms: 0.4,
            fan_out_wall_ms: 8.5,
          })}\n\n`,
        );
        res.end("data: [DONE]\n\n");
        return;
      }
      res.writeHead(404).end();
    });

    const client = new HarmonySovereignClient({ baseUrl });
    const events: ResearchEvent[] = [];
    for await (const ev of client.research.deepStream({ query: "Explain failover", maxIterations: 2 })) {
      events.push(ev);
    }
    expect(events.map((e) => e.type)).toEqual([
      "iteration_start",
      "sub_query_dispatched",
      "sub_query_completed",
      "final_answer",
    ]);

    // Cancellation test via AbortController
    const hangUrl = await startMockServer((_req, res) => {
      res.writeHead(200, { "content-type": "text/event-stream" });
      res.write(
        `data: ${JSON.stringify({
          type: "iteration_start",
          iteration: 0,
          max_iterations: 3,
          sub_queries_planned: 2,
          plan_ticks: 10,
        })}\n\n`,
      );
      // Intentionally leave stream open until client aborts
    });
    const hangClient = new HarmonySovereignClient({ baseUrl: hangUrl });
    const ac = new AbortController();
    const seenBeforeAbort: ResearchEvent[] = [];
    await expect(
      (async () => {
        for await (const ev of hangClient.research.deepStream({
          query: "abort me",
          signal: ac.signal,
        })) {
          seenBeforeAbort.push(ev);
          ac.abort();
        }
      })(),
    ).rejects.toThrow();
    expect(seenBeforeAbort).toHaveLength(1);
  });

  it("parses /v1/swarm/status, /metrics Prometheus text, and waitUntilReady()", async () => {
    let statusCalls = 0;
    const baseUrl = await startMockServer((req, res) => {
      if (req.url?.startsWith("/v1/swarm/status")) {
        statusCalls += 1;
        const ready = statusCalls >= 2;
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            peer_id: "gateway-peer",
            known_peers: 2,
            mesh_peers: 2,
            model_count: 1,
            total_layers: 28,
            models: ["swarm-auto"],
            verified_tokens_total: 120,
            requests_total: 5,
            failovers_total: 0,
            active_kv_sessions: 1,
            tokens_per_second: 34.5,
            status_generated_unix_ms: 1730000000000,
            layer_coverage: {
              covered_layers: ready ? 28 : 14,
              coverage_ratio: ready ? 1.0 : 0.5,
            },
            local_model: null,
            peers: [
              {
                peer_id: "worker-1",
                layer_range: { start: 0, end: 14 },
                rtt_ms: 1.25,
                verified_tokens: 60,
                layer_count: 14,
                execution_mode: "TensorSlice",
                token_input: true,
                quantization_capable: true,
                available_ram_mb: 8192,
                available_vram_mb: 0,
                compute_score: 12.0,
                uptime_pct: 100.0,
                answers_subqueries: false,
                vocab_fingerprint: 42,
                total_layers: 28,
                advertised_models: ["swarm-auto"],
              },
            ],
          }),
        );
        return;
      }
      if (req.url?.startsWith("/metrics")) {
        res.writeHead(200, { "content-type": "text/plain; version=0.0.4" });
        res.end(
          [
            "# HELP harmony_active_peers Number of healthy registered peers.",
            "# TYPE harmony_active_peers gauge",
            "harmony_active_peers 2",
            "harmony_verified_tokens_total 120",
            "harmony_active_kv_sessions 1",
            "harmony_tokens_per_second 34.500000",
            'harmony_peer_rtt_ms{peer_id="worker-1"} 1.250',
            'harmony_peer_rtt_ms{peer_id="worker-2"} 2.500',
            "harmony_requests_total 5",
            "harmony_failovers_total 0",
            "harmony_total_layers 28",
            'harmony_model_info{model_id="swarm-auto"} 1',
          ].join("\n") + "\n",
        );
        return;
      }
      res.writeHead(404).end();
    });

    const client = new HarmonySovereignClient({ baseUrl });
    const readyStatus = await client.cluster.waitUntilReady({
      minLayerCoveragePct: 100,
      timeoutMs: 2000,
      pollIntervalMs: 20,
    });
    expect(readyStatus.layerCoverage.coverageRatio).toBe(1.0);
    expect(statusCalls).toBeGreaterThanOrEqual(2);

    const metrics = await client.cluster.metrics();
    expect(metrics.activePeers).toBe(2);
    expect(metrics.verifiedTokensTotal).toBe(120);
    expect(metrics.peerRttMs["worker-1"]).toBeCloseTo(1.25);
    expect(metrics.peerRttMs["worker-2"]).toBeCloseTo(2.5);
    expect(metrics.models).toEqual(["swarm-auto"]);
  });

  it("exposes timing/compression telemetry and configures keepalive fetch pooling", async () => {
    const seenKeepalive: Array<boolean | undefined> = [];
    const mockFetch: typeof globalThis.fetch = async (input, init) => {
      seenKeepalive.push(init?.keepalive);
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/v1/rag/query")) {
        return new Response(
          JSON.stringify({
            query: "tq",
            embedder_id: "hash-v1-256",
            query_lsh_signature: "0000000000000001",
            top_k: 2,
            queried_peers: 2,
            latency_ms: 14.2,
            total_latency_ms: 14.2,
            ttft_ms: 6.5,
            tokens_per_second: 52.4,
            stage_hops: 2,
            kv_quant_mode: "turboquant",
            chunks: [],
            answer: "TurboQuant reduces KV RAM by ~5x.",
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (url.endsWith("/v1/research/deep")) {
        const parsedBody =
          typeof init?.body === "string" ? (JSON.parse(init.body) as { stream?: boolean }) : {};
        if (parsedBody.stream) {
          const sse = [
            `data: ${JSON.stringify({
              type: "final_answer",
              answer: "Done stream",
              aggregate: "Agg",
              iterations_executed: 1,
              sub_queries_executed: 1,
              peers_used: 2,
              plan_ticks: 10,
              plan_time_ms: 1.5,
              fan_out_wall_ms: 12.0,
              total_latency_ms: 21.0,
              ttft_ms: 1.5,
              tokens_per_second: 41.2,
              stage_hops: 2,
              kv_quant_mode: "turboquant",
            })}`,
            "",
            "data: [DONE]",
            "",
          ].join("\n\n");
          return new Response(sse, {
            status: 200,
            headers: { "content-type": "text/event-stream" },
          });
        }
        return new Response(
          JSON.stringify({
            query: "deep tq",
            answer: "Done",
            aggregate: "Agg",
            context_chars: 100,
            context_threshold_chars: 16000,
            chunks: [],
            iterations: [],
            sub_answers: [],
            peers_used: 2,
            plan_ticks: 10,
            plan_time_ms: 1.5,
            fan_out_wall_ms: 12.0,
            fan_out_busy_ms: 18.0,
            total_latency_ms: 21.0,
            ttft_ms: 1.5,
            tokens_per_second: 41.2,
            stage_hops: 2,
            kv_quant_mode: "turboquant",
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (url.includes("/v1/swarm/status")) {
        return new Response(
          JSON.stringify({
            peer_id: "gw",
            known_peers: 2,
            mesh_peers: 2,
            model_count: 1,
            total_layers: 28,
            models: ["swarm-auto"],
            verified_tokens_total: 10,
            requests_total: 1,
            failovers_total: 0,
            active_kv_sessions: 1,
            tokens_per_second: 40.0,
            kv_quant_mode: "turboquant",
            kv_compression_ratio: 4.82,
            kv_saved_bytes: 65536,
            status_generated_unix_ms: 1730000000000,
            layer_coverage: { covered_layers: 28, coverage_ratio: 1.0 },
            local_model: null,
            peers: [],
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      return new Response(
        [
          "harmony_active_peers 2",
          "harmony_kv_compression_ratio 4.8200",
          "harmony_kv_saved_bytes 65536",
        ].join("\n"),
        { status: 200, headers: { "content-type": "text/plain" } },
      );
    };

    const client = new HarmonySovereignClient({ baseUrl: "http://mock.local:8787", fetch: mockFetch });
    const rag = await client.rag.query({ query: "tq", topK: 2, maxTokens: 32 });
    expect(rag.ttftMs).toBeCloseTo(6.5);
    expect(rag.totalLatencyMs).toBeCloseTo(14.2);
    expect(rag.tokensPerSecond).toBeCloseTo(52.4);
    expect(rag.stageHops).toBe(2);
    expect(rag.kvQuantMode).toBe("turboquant");

    const deep = await client.research.deep({ query: "deep tq" });
    expect(deep.ttftMs).toBeCloseTo(1.5);
    expect(deep.totalLatencyMs).toBeCloseTo(21.0);
    expect(deep.tokensPerSecond).toBeCloseTo(41.2);
    expect(deep.stageHops).toBe(2);
    expect(deep.kvQuantMode).toBe("turboquant");

    const streamedEvents: ResearchEvent[] = [];
    for await (const ev of client.research.deepStream({ query: "deep tq" })) {
      streamedEvents.push(ev);
    }
    expect(streamedEvents).toHaveLength(1);
    const finalEv = streamedEvents[0];
    expect(finalEv?.type).toBe("final_answer");
    if (finalEv?.type === "final_answer") {
      expect(finalEv.ttftMs).toBeCloseTo(1.5);
      expect(finalEv.totalLatencyMs).toBeCloseTo(21.0);
      expect(finalEv.tokensPerSecond).toBeCloseTo(41.2);
      expect(finalEv.stageHops).toBe(2);
      expect(finalEv.kvQuantMode).toBe("turboquant");
    }

    const status = await client.cluster.status();
    expect(status.kvQuantMode).toBe("turboquant");
    expect(status.kvCompressionRatio).toBeCloseTo(4.82);
    expect(status.kvSavedBytes).toBe(65536);

    const metrics = await client.cluster.metrics();
    expect(metrics.kvCompressionRatio).toBeCloseTo(4.82);
    expect(metrics.kvSavedBytes).toBe(65536);

    // Non-streaming requests within 64 KiB use keepalive=true; streaming uses keepalive=false
    expect(seenKeepalive).toEqual([true, true, false, true, true]);

    // Large bodies (>64 KiB) and keepAlive: false disable fetch keepalive
    await client.rag.query({ query: "x".repeat(65 * 1024) });
    const noKeepAliveClient = new HarmonySovereignClient({
      baseUrl: "http://mock.local:8787",
      keepAlive: false,
      fetch: mockFetch,
    });
    await noKeepAliveClient.rag.query({ query: "small" });
    expect(seenKeepalive.slice(-2)).toEqual([false, false]);
  });

  it("parses Phase 6 governance, cache, early-exit, adapter, and rag-route telemetry", async () => {
    const mockFetch: typeof globalThis.fetch = async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/v1/rag/query")) {
        return new Response(
          JSON.stringify({
            query: "p6", embedder_id: "hash-v1-256", query_lsh_signature: "01",
            top_k: 2, queried_peers: 2, latency_ms: 9.0, cache_hit: "semantic",
            early_exit_layer: 16, active_adapter: "sql-lora",
            rag_route_peers: ["peer-a", "peer-b"], queue_tier: "contributor",
            chunks: [], answer: "ok",
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (url.endsWith("/v1/research/deep")) {
        const body = typeof init?.body === "string" ? (JSON.parse(init.body) as { stream?: boolean }) : {};
        if (body.stream) {
          const sse = [
            `data: ${JSON.stringify({
              type: "final_answer", answer: "Done", aggregate: "Agg",
              iterations_executed: 1, sub_queries_executed: 1, peers_used: 2,
              plan_ticks: 10, plan_time_ms: 1.0, fan_out_wall_ms: 8.0,
              cache_hit: "none", early_exit_layer: 18, active_adapter: "sql-lora",
              rag_route_peers: ["peer-a"], queue_tier: "contributor",
            })}`,
            "", "data: [DONE]", "",
          ].join("\n\n");
          return new Response(sse, { status: 200, headers: { "content-type": "text/event-stream" } });
        }
        return new Response(
          JSON.stringify({
            query: "deep", answer: "Done", aggregate: "Agg", context_chars: 100,
            context_threshold_chars: 16000, chunks: [], iterations: [], sub_answers: [],
            peers_used: 2, plan_ticks: 10, plan_time_ms: 1.0, fan_out_wall_ms: 8.0,
            fan_out_busy_ms: 12.0, cache_hit: "exact", early_exit_layer: null,
            active_adapter: "code-lora", rag_route_peers: ["peer-b"], queue_tier: "consumer",
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (url.includes("/v1/swarm/status")) {
        return new Response(
          JSON.stringify({
            peer_id: "gw", known_peers: 2, mesh_peers: 2, model_count: 1,
            total_layers: 28, models: ["swarm-auto"], verified_tokens_total: 100,
            requests_total: 5, failovers_total: 0, active_kv_sessions: 1,
            tokens_per_second: 50.0, status_generated_unix_ms: 1730000000000,
            layer_coverage: { covered_layers: 28, coverage_ratio: 1.0 },
            local_model: null, peers: [], cache_hit: "exact", early_exit_layer: 16,
            active_adapter: "sql-lora", rag_route_peers: ["peer-a", "peer-b"],
            queue_tier: "contributor",
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      return new Response(
        [
          "harmony_active_peers 2",
          'harmony_cache_hits_total{tier="exact"} 3',
          'harmony_cache_hits_total{tier="semantic"} 1',
          'harmony_cache_hits_total{tier="none"} 4',
          "harmony_early_exits_total 2",
          "harmony_last_early_exit_layer 16",
          'harmony_adapter_info{adapter_id="sql-lora"} 1',
          "harmony_rag_route_peers_count 2",
          'harmony_queue_requests_total{queue_tier="contributor"} 7',
          'harmony_queue_requests_total{queue_tier="consumer"} 2',
        ].join("\n"),
        { status: 200, headers: { "content-type": "text/plain" } },
      );
    };

    const client = new HarmonySovereignClient({ baseUrl: "http://mock.local:8787", fetch: mockFetch });
    const rag = await client.rag.query({ query: "p6" });
    expect(rag.cacheHit).toBe("semantic");
    expect(rag.earlyExitLayer).toBe(16);
    expect(rag.activeAdapter).toBe("sql-lora");
    expect(rag.ragRoutePeers).toEqual(["peer-a", "peer-b"]);
    expect(rag.queueTier).toBe("contributor");

    const deep = await client.research.deep({ query: "deep" });
    expect(deep.cacheHit).toBe("exact");
    expect(deep.earlyExitLayer).toBeNull();
    expect(deep.activeAdapter).toBe("code-lora");
    expect(deep.ragRoutePeers).toEqual(["peer-b"]);
    expect(deep.queueTier).toBe("consumer");

    const streamed: ResearchEvent[] = [];
    for await (const ev of client.research.deepStream({ query: "deep" })) streamed.push(ev);
    const finalEv = streamed[0];
    expect(finalEv?.type).toBe("final_answer");
    if (finalEv?.type === "final_answer") {
      expect(finalEv.cacheHit).toBe("none");
      expect(finalEv.earlyExitLayer).toBe(18);
      expect(finalEv.activeAdapter).toBe("sql-lora");
      expect(finalEv.ragRoutePeers).toEqual(["peer-a"]);
      expect(finalEv.queueTier).toBe("contributor");
    }

    const status = await client.cluster.status();
    expect(status.cacheHit).toBe("exact");
    expect(status.earlyExitLayer).toBe(16);
    expect(status.activeAdapter).toBe("sql-lora");
    expect(status.ragRoutePeers).toEqual(["peer-a", "peer-b"]);
    expect(status.queueTier).toBe("contributor");

    const metrics = await client.cluster.metrics();
    expect(metrics.cacheHitsTotal).toEqual({ exact: 3, semantic: 1, none: 4 });
    expect(metrics.earlyExitsTotal).toBe(2);
    expect(metrics.lastEarlyExitLayer).toBe(16);
    expect(metrics.adapters).toEqual(["sql-lora"]);
    expect(metrics.ragRoutePeersCount).toBe(2);
    expect(metrics.queueRequestsTotal).toEqual({ contributor: 7, consumer: 2 });
  });

  it("supports document_ids filtering, binary ingestDocument, progress SSE events, and cluster/stage telemetry", async () => {
    const seenPayloads: Array<{ url: string; body: Record<string, unknown> }> = [];
    const mockFetch: typeof globalThis.fetch = async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      const body = typeof init?.body === "string" ? (JSON.parse(init.body) as Record<string, unknown>) : {};
      if (init?.method === "POST") seenPayloads.push({ url, body });
      if (url.endsWith("/v1/rag/documents") && init?.method === "POST") {
        return new Response(JSON.stringify({ document_id: "doc-bin-01", blake3: "c".repeat(64), deduplicated: false, filename: body["filename"], chunks_indexed: 2, total_documents: 1 }), { status: 200 });
      }
      if (url.includes("/v1/rag/documents") && init?.method === "GET") {
        return new Response(JSON.stringify({ documents: [{ document_id: "doc-bin-01", blake3: "c".repeat(64), filename: "scan.pdf", chunks: 2, compressed_bytes: 384, source_peer: "peer-1", timestamp: 1730000000000, tags: ["ops"], vectors_ready: true }], total_documents: 1 }), { status: 200 });
      }
      if (url.endsWith("/v1/rag/query")) {
        return new Response(JSON.stringify({ query: body["query"], embedder_id: "hash-v1-256", query_lsh_signature: "01", top_k: 5, queried_peers: 1, latency_ms: 4.1, chunks: [], answer: null }), { status: 200 });
      }
      if (url.endsWith("/v1/research/deep")) {
        const sse = [
          `data: ${JSON.stringify({ type: "progress", message: "0 matching knowledge chunks — running parametric synthesis" })}`,
          `data: ${JSON.stringify({ type: "final_answer", answer: "Parametric synthesis answer.", aggregate: "", iterations_executed: 1, sub_queries_executed: 1, peers_used: 0, plan_ticks: 10, plan_time_ms: 0.5, fan_out_wall_ms: 4.0, parametric_fallback: true, timeline_notice: "0 matching knowledge chunks — running parametric synthesis" })}`,
          "data: [DONE]",
          "",
        ].join("\n\n");
        return new Response(sse, { status: 200, headers: { "content-type": "text/event-stream" } });
      }
      if (url.includes("/v1/swarm/status")) {
        return new Response(JSON.stringify({
          peer_id: "gw", known_peers: 1, mesh_peers: 1, model_count: 1, total_layers: 28, models: ["swarm-auto"],
          verified_tokens_total: 10, requests_total: 1, failovers_total: 0, active_kv_sessions: 1, tokens_per_second: 30,
          rag_silos: 1, indexed_documents: 1, indexed_chunks: 2, rag_route_top_peers: 3, rag_max_context_tokens: 1500,
          cluster_auth_enabled: true, api_auth_enabled: true, allowed_peers_count: 2, audit_rate: 0.05,
          status_generated_unix_ms: 1730000000000, layer_coverage: { covered_layers: 28, coverage_ratio: 1 },
          stages: [{ stage_index: 0, peer_id: "w0", listen_addr: "10.0.0.1:7777", layer_range: { start: 0, end: 28 }, status: "HEALTHY", rtt_ms: 1.2, forward_steps: 9, verified_tokens: 10, forwarded_tokens: 10, active_sessions: 1, queue_depth: 0 }],
          local_model: null, peers: [],
        }), { status: 200 });
      }
      return new Response([
        "harmony_active_peers 1",
        'harmony_stage_forward_steps_total{peer_id="w0",layer_range="[0..28)"} 9',
        "harmony_rag_silos 1",
        "harmony_rag_indexed_documents 1",
        "harmony_rag_indexed_chunks 2",
      ].join("\n"), { status: 200 });
    };

    const client = new HarmonySovereignClient({ baseUrl: "http://mock.local:8787", fetch: mockFetch });
    const ingested = await client.rag.ingestDocument({ filename: "scan.pdf", bytes: new Uint8Array([37, 80, 68, 70]), tags: ["ops"] });
    expect(ingested.documentId).toBe("doc-bin-01");
    expect(seenPayloads[0]?.body["content_base64"]).toBe("JVBERg==");

    const list = await client.rag.listDocuments({ tag: "ops" });
    expect(list.documents[0]?.vectorsReady).toBe(true);

    await client.rag.query({ query: "summary", documentIds: ["doc-bin-01"] });
    expect(seenPayloads.find((p) => p.url.endsWith("/v1/rag/query"))?.body["document_ids"]).toEqual(["doc-bin-01"]);

    const events: ResearchEvent[] = [];
    for await (const ev of client.research.deepStream({ query: "deep", documentIds: ["doc-bin-01"] })) events.push(ev);
    expect(events.map((e) => e.type)).toEqual(["progress", "final_answer"]);
    const finalEv = events[1];
    if (finalEv?.type === "final_answer") {
      expect(finalEv.parametricFallback).toBe(true);
      expect(finalEv.timelineNotice).toContain("parametric synthesis");
    }

    const status = await client.cluster.status();
    expect(status.ragSilos).toBe(1);
    expect(status.indexedDocuments).toBe(1);
    expect(status.stages[0]?.forwardSteps).toBe(9);

    const metrics = await client.cluster.metrics();
    expect(metrics.stageForwardStepsTotal["w0"]).toBe(9);
    expect(metrics.ragSilos).toBe(1);
    expect(metrics.ragIndexedDocuments).toBe(1);
    expect(metrics.ragIndexedChunks).toBe(2);
  });

  it("auto-discovers gateway from HARMONY_URL or root config.toml while ignoring nodes/port-*/", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "harmony-sdk-cfg-"));
    activeServers.push(async () => {
      rmSync(tempDir, { recursive: true, force: true });
    });

    const prevHarmonyUrl = process.env["HARMONY_URL"];
    const prevHarmonyGwUrl = process.env["HARMONY_GATEWAY_URL"];
    const prevHarmonyKey = process.env["HARMONY_API_KEY"];
    delete process.env["HARMONY_URL"];
    delete process.env["HARMONY_GATEWAY_URL"];
    delete process.env["HARMONY_API_KEY"];
    activeServers.push(async () => {
      if (prevHarmonyUrl !== undefined) process.env["HARMONY_URL"] = prevHarmonyUrl;
      else delete process.env["HARMONY_URL"];
      if (prevHarmonyGwUrl !== undefined) process.env["HARMONY_GATEWAY_URL"] = prevHarmonyGwUrl;
      else delete process.env["HARMONY_GATEWAY_URL"];
      if (prevHarmonyKey !== undefined) process.env["HARMONY_API_KEY"] = prevHarmonyKey;
      else delete process.env["HARMONY_API_KEY"];
    });

    let seenAuth = "";
    const gatewayUrl = await startMockServer((req, res) => {
      seenAuth = req.headers.authorization ?? "";
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          query: "ok",
          embedder_id: "hash-v1-256",
          query_lsh_signature: "01",
          top_k: 5,
          queried_peers: 1,
          latency_ms: 1.0,
          chunks: [],
          answer: null,
        }),
      );
    });
    const gatewayPort = new URL(gatewayUrl).port;

    mkdirSync(join(tempDir, "nodes", "port-7778"), { recursive: true });
    writeFileSync(
      join(tempDir, "nodes", "port-7778", "config.toml"),
      `role = "worker_only"\nhttp_listen_addr = "127.0.0.1:9999"\napi_key = "worker-ignored"\n`,
      "utf8",
    );

    const fallbackClient = new HarmonySovereignClient({ dataDir: tempDir });
    expect(fallbackClient.baseUrl).toBe("http://127.0.0.1:8787");

    writeFileSync(
      join(tempDir, "config.toml"),
      `role = "gateway_worker"\nhttp_listen_addr = "0.0.0.0:${gatewayPort}"\napi_key = "sdk-toml-key"\n`,
      "utf8",
    );

    const discoveredClient = new HarmonySovereignClient({ dataDir: tempDir });
    expect(discoveredClient.baseUrl).toBe(`http://127.0.0.1:${gatewayPort}`);
    await discoveredClient.rag.query({ query: "ok" });
    expect(seenAuth).toBe("Bearer sdk-toml-key");

    process.env["HARMONY_URL"] = "http://127.0.0.1:9444";
    const envClient = new HarmonySovereignClient({ dataDir: tempDir });
    expect(envClient.baseUrl).toBe("http://127.0.0.1:9444");

    const explicitClient = new HarmonySovereignClient({ baseUrl: "http://127.0.0.1:9555", dataDir: tempDir });
    expect(explicitClient.baseUrl).toBe("http://127.0.0.1:9555");
  });

  it("discovers api_token from node-profile.json and guards non-loopback http:// Bearer auth (HARM-SEC-022)", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "harmony-sdk-sec022-"));
    activeServers.push(async () => {
      rmSync(tempDir, { recursive: true, force: true });
    });

    const prevEnv = {
      HARMONY_URL: process.env["HARMONY_URL"],
      HARMONY_GATEWAY_URL: process.env["HARMONY_GATEWAY_URL"],
      HARMONY_API_KEY: process.env["HARMONY_API_KEY"],
      HARMONY_ALLOW_INSECURE_HTTP: process.env["HARMONY_ALLOW_INSECURE_HTTP"],
    };
    delete process.env["HARMONY_URL"];
    delete process.env["HARMONY_GATEWAY_URL"];
    delete process.env["HARMONY_API_KEY"];
    delete process.env["HARMONY_ALLOW_INSECURE_HTTP"];
    activeServers.push(async () => {
      for (const [k, v] of Object.entries(prevEnv)) {
        if (v !== undefined) process.env[k] = v;
        else delete process.env[k];
      }
    });

    let seenAuth = "";
    const gatewayUrl = await startMockServer((req, res) => {
      seenAuth = req.headers.authorization ?? "";
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          query: "sec022",
          embedder_id: "hash-v1-256",
          query_lsh_signature: "01",
          top_k: 5,
          queried_peers: 1,
          latency_ms: 1.0,
          chunks: [],
          answer: null,
        }),
      );
    });
    const gatewayPort = new URL(gatewayUrl).port;

    // 1. Placeholder api_token in node-profile.json is ignored.
    writeFileSync(
      join(tempDir, "node-profile.json"),
      JSON.stringify({ schema_version: 1, api_token: "your_api_key_here" }),
      "utf8",
    );
    expect(discoverGatewayFromConfig(tempDir)).toEqual({});

    // 2. Real api_token in node-profile.json without config.toml is discovered.
    writeFileSync(
      join(tempDir, "node-profile.json"),
      JSON.stringify({ schema_version: 1, api_token: "profile-secret-token" }),
      "utf8",
    );
    expect(discoverGatewayFromConfig(tempDir)).toEqual({ apiKey: "profile-secret-token" });

    // 3. config.toml (without api_key, matching SavedSwarmConfig) + node-profile.json resolves URL + api_token.
    writeFileSync(
      join(tempDir, "config.toml"),
      `role = "gateway_worker"\nhttp_listen_addr = "0.0.0.0:${gatewayPort}"\n`,
      "utf8",
    );
    expect(discoverGatewayFromConfig(tempDir)).toEqual({
      gatewayUrl: `http://127.0.0.1:${gatewayPort}`,
      apiKey: "profile-secret-token",
    });
    const profileClient = new HarmonySovereignClient({ dataDir: tempDir });
    await profileClient.rag.query({ query: "sec022" });
    expect(seenAuth).toBe("Bearer profile-secret-token");

    // 4. worker_only config.toml ignores node-profile.json api_token.
    writeFileSync(
      join(tempDir, "config.toml"),
      `role = "worker_only"\nhttp_listen_addr = "127.0.0.1:${gatewayPort}"\n`,
      "utf8",
    );
    expect(discoverGatewayFromConfig(tempDir)).toEqual({});

    // 5. Loopback vs non-loopback http:// Bearer guard.
    expect(isLoopbackHost("127.0.0.1")).toBe(true);
    expect(isLoopbackHost("127.0.1.1")).toBe(true);
    expect(isLoopbackHost("localhost")).toBe(true);
    expect(isLoopbackHost("[::1]")).toBe(true);
    expect(isLoopbackHost("::1")).toBe(true);
    expect(isLoopbackHost("192.168.1.25")).toBe(false);
    expect(isLoopbackHost("gateway.example.com")).toBe(false);

    expect(
      () => new HarmonySovereignClient({ baseUrl: "http://gateway.example.com:8787", apiKey: "tok" }),
    ).toThrowError(HarmonySovereignError);
    expect(
      () => new HarmonySovereignClient({ baseUrl: "http://192.168.1.25:8787", apiKey: "tok" }),
    ).toThrowError(/insecure_http_bearer|allowInsecureHttp/);

    // Loopback http:// + apiKey, https:// + apiKey, and non-loopback http:// without apiKey are allowed.
    expect(
      () => new HarmonySovereignClient({ baseUrl: "http://localhost:8787", apiKey: "tok" }),
    ).not.toThrow();
    expect(
      () => new HarmonySovereignClient({ baseUrl: "http://[::1]:8787", apiKey: "tok" }),
    ).not.toThrow();
    expect(
      () => new HarmonySovereignClient({ baseUrl: "https://gateway.example.com:8787", apiKey: "tok" }),
    ).not.toThrow();
    expect(
      () => new HarmonySovereignClient({ baseUrl: "http://gateway.example.com:8787" }),
    ).not.toThrow();

    // allowInsecureHttp: true and HARMONY_ALLOW_INSECURE_HTTP=1 permit override with warning.
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    try {
      expect(
        () =>
          new HarmonySovereignClient({
            baseUrl: "http://gateway.example.com:8787",
            apiKey: "tok",
            allowInsecureHttp: true,
          }),
      ).not.toThrow();
      expect(warnSpy).toHaveBeenCalledTimes(1);

      process.env["HARMONY_ALLOW_INSECURE_HTTP"] = "1";
      expect(
        () =>
          new HarmonySovereignClient({
            baseUrl: "http://gateway.example.com:8787",
            apiKey: "tok",
          }),
      ).not.toThrow();
      expect(warnSpy).toHaveBeenCalledTimes(2);

      // Explicit allowInsecureHttp: false overrides HARMONY_ALLOW_INSECURE_HTTP=1.
      expect(
        () =>
          new HarmonySovereignClient({
            baseUrl: "http://gateway.example.com:8787",
            apiKey: "tok",
            allowInsecureHttp: false,
          }),
      ).toThrowError(HarmonySovereignError);
    } finally {
      warnSpy.mockRestore();
    }
  });

  it("surfaces optional inferenceReceipt in RagQueryResponse, DeepResearchResponse, and ResearchEvent final_answer", async () => {
    const sampleReceipt = {
      receipt: {
        schema_version: "harmony.receipt.v1",
        model_ref: "Qwen/Qwen2.5-7B@deadbeef",
        weight_manifest_hash: "a".repeat(64),
        peer_ids: ["0".repeat(64), "1".repeat(64)],
        layer_ranges: [
          { start: 0, end: 16 },
          { start: 16, end: 32 },
        ],
        quant_mode: "wire:fp16,kv:q8",
        speculative: false,
        rag_chunk_blake3: ["b".repeat(64)],
        task_id: "task-123",
        timestamp: 1735600000000,
        output_sha256: "c".repeat(64),
        eu_ai_act_art50: {
          article: "EU-AI-Act-Art-50",
          ai_generated: true,
          provider: "harmony-sovereign",
          disclosure_version: "1.0",
        },
      },
      jws: {
        protected: "eyJhbGciOiJFZERTQSIsImtpZCI6Imhhcm1vbnk6ZWQyNTUxOTowMDAwIiwidHlwIjoiSk9TRSJ9",
        signature: "dGVzdC1zaWduYXR1cmU",
      },
    };

    const client = new HarmonySovereignClient({
      baseUrl: "http://127.0.0.1:8787",
      fetch: async (input) => {
        const url = String(input);
        if (url.endsWith("/v1/rag/query")) {
          return new Response(
            JSON.stringify({
              query: "provenance",
              embedder_id: "hash-v1-256",
              query_lsh_signature: "0011",
              top_k: 1,
              queried_peers: 2,
              latency_ms: 4.5,
              chunks: [],
              answer: "grounded answer",
              inference_receipt: sampleReceipt,
            }),
            { status: 200, headers: { "content-type": "application/json" } },
          );
        }
        return new Response(
          JSON.stringify({
            query: "deep provenance",
            answer: "deep grounded answer",
            aggregate: "agg",
            context_chars: 100,
            context_threshold_chars: 16000,
            chunks: [],
            iterations: [],
            sub_answers: [],
            peers_used: 2,
            plan_ticks: 10,
            plan_time_ms: 1.0,
            fan_out_wall_ms: 5.0,
            fan_out_busy_ms: 5.0,
            inference_receipt: sampleReceipt,
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      },
    });

    const ragRes = await client.rag.query({ query: "provenance" });
    expect(ragRes.inferenceReceipt).toEqual(sampleReceipt);

    const deepRes = await client.research.deep({ query: "deep provenance" });
    expect(deepRes.inferenceReceipt).toEqual(sampleReceipt);

    const streamClient = new HarmonySovereignClient({
      baseUrl: "http://127.0.0.1:8787",
      fetch: async () => {
        const sse =
          `data: ${JSON.stringify({
            type: "final_answer",
            answer: "streamed",
            aggregate: "agg",
            iterations_executed: 1,
            sub_queries_executed: 1,
            peers_used: 2,
            plan_ticks: 10,
            plan_time_ms: 1.0,
            fan_out_wall_ms: 5.0,
            inference_receipt: sampleReceipt,
          })}\n\n`;
        return new Response(sse, {
          status: 200,
          headers: { "content-type": "text/event-stream" },
        });
      },
    });
    const events = [];
    for await (const ev of streamClient.research.deepStream({ query: "deep provenance" })) {
      events.push(ev);
    }
    expect(events).toHaveLength(1);
    expect(events[0]?.type).toBe("final_answer");
    if (events[0]?.type === "final_answer") {
      expect(events[0].inferenceReceipt).toEqual(sampleReceipt);
    }
  });
});
