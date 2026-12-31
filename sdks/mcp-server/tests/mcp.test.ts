import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Client, InMemoryTransport, StreamableHTTPClientTransport } from "@modelcontextprotocol/client";
import { afterEach, describe, expect, it } from "vitest";
import {
  createSwarmMcpServer,
  discoverGatewayFromConfig,
  resolveSwarmClient,
  startStreamableHttpMcpServer,
} from "../src/index.js";

const cleanupCallbacks: Array<() => Promise<void>> = [];

async function startMockGateway(
  handler: (req: IncomingMessage, res: ServerResponse) => void,
): Promise<string> {
  const server = createServer(handler);
  await new Promise<void>((resolve) => {
    server.listen(0, "127.0.0.1", () => resolve());
  });
  cleanupCallbacks.push(
    () =>
      new Promise<void>((resolve) => {
        server.close(() => resolve());
      }),
  );
  const addr = server.address();
  if (!addr || typeof addr === "string") {
    throw new Error("Expected TCP address");
  }
  return `http://127.0.0.1:${addr.port}`;
}

afterEach(async () => {
  while (cleanupCallbacks.length > 0) {
    const fn = cleanupCallbacks.pop();
    if (fn) {
      await fn();
    }
  }
});

describe("@harmony-sovereign/mcp-server", () => {
  it("exposes swarm_search_knowledge and swarm_deep_research tools and validates schemas", async () => {
    const mcpServer = createSwarmMcpServer({
      gatewayUrl: "http://127.0.0.1:8000",
    });
    const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
    const client = new Client({ name: "test-mcp-client", version: "1.0.0" });

    await Promise.all([mcpServer.connect(serverTransport), client.connect(clientTransport)]);
    cleanupCallbacks.push(async () => {
      await client.close();
      await mcpServer.close();
    });

    const { tools } = await client.listTools();
    const names = tools.map((t) => t.name).sort();
    expect(names).toEqual([
      "rag_delete_document",
      "rag_ingest_document",
      "rag_list_documents",
      "swarm_deep_research",
      "swarm_search_knowledge",
    ]);

    const searchTool = tools.find((t) => t.name === "swarm_search_knowledge");
    expect(searchTool?.inputSchema.properties).toHaveProperty("query");
    expect(searchTool?.inputSchema.properties).toHaveProperty("top_k");

    // Schema validation: missing required `query` returns tool validation error
    const badCall = await client.callTool({
      name: "swarm_search_knowledge",
      arguments: {},
    });
    expect(badCall.isError).toBe(true);
  });

  it("executes swarm_search_knowledge and swarm_deep_research against gateway", async () => {
    let seenAuth = "";
    const gatewayUrl = await startMockGateway((req, res) => {
      seenAuth = req.headers.authorization ?? "";
      if (req.url === "/v1/rag/query" && req.method === "POST") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            query: "QUIC mTLS",
            embedder_id: "hash-v1-256",
            query_lsh_signature: "0011223344556677",
            top_k: 2,
            queried_peers: 3,
            latency_ms: 6.2,
            chunks: [
              {
                peer_id: "peer-node-01",
                source_id: "security.md#1",
                text: "Every peer authenticates via mutual TLS certificate SHA-256 pinning.",
                score: 0.96,
                hamming_distance: 2,
              },
            ],
            answer: null,
          }),
        );
        return;
      }
      if (req.url === "/v1/research/deep" && req.method === "POST") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            query: "How does speculative decoding hide WAN latency?",
            answer: "Drafts K tokens locally and verifies them in one fused pipeline hop.",
            aggregate: "Sub-answer notes.",
            context_chars: 512,
            context_threshold_chars: 16000,
            chunks: [],
            iterations: [
              {
                iteration: 0,
                sub_queries: 2,
                plan_ticks: 30,
                plan_time_ms: 0.5,
                fan_out_wall_ms: 14.2,
              },
            ],
            sub_answers: [
              {
                id: 0,
                iteration: 0,
                answer: "Local draft model proposes K tokens.",
                tokens_used: 18,
                served_by: "peer-node-01",
                latency_ms: 12.1,
              },
              {
                id: 1,
                iteration: 0,
                answer: "Terminal stage verifies in-line.",
                tokens_used: 16,
                served_by: "peer-node-02",
                latency_ms: 14.0,
              },
            ],
            peers_used: 2,
            plan_ticks: 30,
            plan_time_ms: 0.5,
            fan_out_wall_ms: 14.2,
            fan_out_busy_ms: 26.1,
          }),
        );
        return;
      }
      res.writeHead(404).end();
    });

    // Test over real Streamable HTTP (/mcp) transport!
    const httpMcp = await startStreamableHttpMcpServer({
      host: "127.0.0.1",
      port: 0,
      gatewayUrl,
      apiKey: "mcp-gateway-secret",
    });
    cleanupCallbacks.push(() => httpMcp.close());

    const transport = new StreamableHTTPClientTransport(new URL(httpMcp.mcpUrl));
    const client = new Client({ name: "http-mcp-client", version: "1.0.0" });
    await client.connect(transport);
    cleanupCallbacks.push(() => client.close());

    const ragResult = await client.callTool({
      name: "swarm_search_knowledge",
      arguments: { query: "QUIC mTLS", top_k: 2 },
    });
    expect(seenAuth).toBe("Bearer mcp-gateway-secret");
    expect(ragResult.isError).not.toBe(true);
    const ragText = JSON.stringify(ragResult.content);
    expect(ragText).toContain("peer-node-01");
    expect(ragText).toContain("security.md#1");
    expect(ragText).toContain("mutual TLS");

    const researchResult = await client.callTool({
      name: "swarm_deep_research",
      arguments: {
        question: "How does speculative decoding hide WAN latency?",
        max_iterations: 2,
      },
    });
    expect(researchResult.isError).not.toBe(true);
    const researchText = JSON.stringify(researchResult.content);
    expect(researchText).toContain("Drafts K tokens locally");
    expect(researchText).toContain("Sub-queries executed: 2");
  });

  it("returns { isError: true } cleanly when the Harmony Sovereign gateway is unreachable", async () => {
    const mcpServer = createSwarmMcpServer({
      gatewayUrl: "http://127.0.0.1:1",
      maxRetries: 0,
      timeoutMs: 250,
    });
    const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
    const client = new Client({ name: "offline-mcp-client", version: "1.0.0" });

    await Promise.all([mcpServer.connect(serverTransport), client.connect(clientTransport)]);
    cleanupCallbacks.push(async () => {
      await client.close();
      await mcpServer.close();
    });

    const ragErr = await client.callTool({
      name: "swarm_search_knowledge",
      arguments: { query: "anything" },
    });
    expect(ragErr.isError).toBe(true);
    expect(JSON.stringify(ragErr.content)).toContain("Harmony Sovereign gateway");

    const deepErr = await client.callTool({
      name: "swarm_deep_research",
      arguments: { question: "anything" },
    });
    expect(deepErr.isError).toBe(true);
  });

  it("test_mcp_exposes_and_executes_rag_ingest_list_and_delete_over_stdio_and_streamable_http", async () => {
    const docs = new Map<
      string,
      {
        document_id: string;
        blake3: string;
        filename: string;
        chunks: number;
        compressed_bytes: number;
        source_peer: string;
        timestamp: number;
        tags: string[];
      }
    >();

    const gatewayUrl = await startMockGateway(async (req, res) => {
      if (req.url === "/v1/rag/documents" && req.method === "POST") {
        const chunks: Buffer[] = [];
        for await (const chunk of req) {
          chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : (chunk as Buffer));
        }
        const body = JSON.parse(Buffer.concat(chunks).toString("utf8")) as {
          filename: string;
          content: string;
          tags?: string[];
        };
        const docId = "deadbeef01020304";
        docs.set(docId, {
          document_id: docId,
          blake3: "0".repeat(64),
          filename: body.filename,
          chunks: 2,
          compressed_bytes: 128,
          source_peer: "peer-local",
          timestamp: 1730000000000,
          tags: body.tags ?? [],
        });
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            document_id: docId,
            blake3: "0".repeat(64),
            deduplicated: false,
            filename: body.filename,
            chunks_indexed: 2,
            total_documents: docs.size,
          }),
        );
        return;
      }
      if (req.url?.startsWith("/v1/rag/documents") && req.method === "GET") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            documents: Array.from(docs.values()),
            total_documents: docs.size,
          }),
        );
        return;
      }
      if (req.url?.startsWith("/v1/rag/documents/") && req.method === "DELETE") {
        const docId = decodeURIComponent(req.url.slice("/v1/rag/documents/".length).split("?")[0] ?? "");
        const existed = docs.delete(docId);
        res.writeHead(existed ? 200 : 404, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            document_id: docId,
            deleted: existed,
            tag_detached_only: false,
            chunks_removed: existed ? 2 : 0,
            total_documents: docs.size,
          }),
        );
        return;
      }
      res.writeHead(404).end();
    });

    const httpMcp = await startStreamableHttpMcpServer({
      host: "127.0.0.1",
      port: 0,
      gatewayUrl,
    });
    cleanupCallbacks.push(() => httpMcp.close());

    const transport = new StreamableHTTPClientTransport(new URL(httpMcp.mcpUrl));
    const client = new Client({ name: "rag-docs-http-client", version: "1.0.0" });
    await client.connect(transport);
    cleanupCallbacks.push(() => client.close());

    const { tools } = await client.listTools();
    expect(tools.map((t) => t.name).sort()).toEqual([
      "rag_delete_document",
      "rag_ingest_document",
      "rag_list_documents",
      "swarm_deep_research",
      "swarm_search_knowledge",
    ]);

    const ingestRes = await client.callTool({
      name: "rag_ingest_document",
      arguments: {
        filename: "runbook.md",
        content: "QUIC failover runbook details",
        tags: ["ops"],
      },
    });
    expect(ingestRes.isError).not.toBe(true);
    expect(JSON.stringify(ingestRes.content)).toContain("deadbeef01020304");

    const listRes = await client.callTool({
      name: "rag_list_documents",
      arguments: {},
    });
    expect(listRes.isError).not.toBe(true);
    expect(JSON.stringify(listRes.content)).toContain("runbook.md");

    const deleteRes = await client.callTool({
      name: "rag_delete_document",
      arguments: { document_id: "deadbeef01020304" },
    });
    expect(deleteRes.isError).not.toBe(true);
    expect(JSON.stringify(deleteRes.content)).toContain("deleted");

    // Verify unreachable gateway yields { isError: true }
    const offlineServer = createSwarmMcpServer({
      gatewayUrl: "http://127.0.0.1:1",
      maxRetries: 0,
      timeoutMs: 250,
    });
    const [offlineClientT, offlineServerT] = InMemoryTransport.createLinkedPair();
    const offlineClient = new Client({ name: "offline-rag-client", version: "1.0.0" });
    await Promise.all([
      offlineServer.connect(offlineServerT),
      offlineClient.connect(offlineClientT),
    ]);
    cleanupCallbacks.push(async () => {
      await offlineClient.close();
      await offlineServer.close();
    });
    const offlineIngest = await offlineClient.callTool({
      name: "rag_ingest_document",
      arguments: { filename: "x.txt", content: "hello" },
    });
    expect(offlineIngest.isError).toBe(true);
  });

  it("forwards document_ids in swarm_search_knowledge and swarm_deep_research over Streamable HTTP", async () => {
    const seenBodies: Array<{ url: string; body: Record<string, unknown> }> = [];
    const gatewayUrl = await startMockGateway(async (req, res) => {
      const chunks: Buffer[] = [];
      for await (const chunk of req) {
        chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : (chunk as Buffer));
      }
      const body = chunks.length > 0 ? (JSON.parse(Buffer.concat(chunks).toString("utf8")) as Record<string, unknown>) : {};
      seenBodies.push({ url: req.url ?? "", body });
      if (req.url === "/v1/rag/query") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            query: body["query"],
            embedder_id: "hash-v1-256",
            query_lsh_signature: "01",
            top_k: 5,
            queried_peers: 1,
            latency_ms: 2.0,
            chunks: [],
            answer: null,
          }),
        );
        return;
      }
      if (req.url === "/v1/research/deep") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            query: body["query"],
            answer: "Parametric answer.",
            aggregate: "",
            context_chars: 0,
            context_threshold_chars: 16000,
            chunks: [],
            iterations: [],
            sub_answers: [],
            peers_used: 0,
            plan_ticks: 10,
            plan_time_ms: 0.2,
            fan_out_wall_ms: 1.0,
            fan_out_busy_ms: 1.0,
            parametric_fallback: true,
            timeline_notice: "0 matching knowledge chunks — running parametric synthesis",
          }),
        );
        return;
      }
      res.writeHead(404).end();
    });

    const httpMcp = await startStreamableHttpMcpServer({ host: "127.0.0.1", port: 0, gatewayUrl });
    cleanupCallbacks.push(() => httpMcp.close());
    const transport = new StreamableHTTPClientTransport(new URL(httpMcp.mcpUrl));
    const client = new Client({ name: "doc-ids-mcp-client", version: "1.0.0" });
    await client.connect(transport);
    cleanupCallbacks.push(() => client.close());

    await client.callTool({
      name: "swarm_search_knowledge",
      arguments: { query: "find", document_ids: ["doc-1"] },
    });
    await client.callTool({
      name: "swarm_deep_research",
      arguments: { question: "analyze", document_ids: ["doc-1"] },
    });

    expect(seenBodies.find((b) => b.url === "/v1/rag/query")?.body["document_ids"]).toEqual(["doc-1"]);
    expect(seenBodies.find((b) => b.url === "/v1/research/deep")?.body["document_ids"]).toEqual(["doc-1"]);

    const invalidIngest = await client.callTool({
      name: "rag_ingest_document",
      arguments: { filename: "empty.txt" },
    });
    expect(invalidIngest.isError).toBe(true);
  });

  it("auto-discovers gateway from root config.toml while ignoring nodes/port-*/ and honors HARMONY_URL precedence", async () => {
    const tempDir = mkdtempSync(join(tmpdir(), "harmony-mcp-cfg-"));
    cleanupCallbacks.push(async () => {
      rmSync(tempDir, { recursive: true, force: true });
    });

    let seenAuth = "";
    const gatewayUrl = await startMockGateway((req, res) => {
      seenAuth = req.headers.authorization ?? "";
      if (req.url === "/v1/rag/query" && req.method === "POST") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            query: "cfg",
            embedder_id: "hash-v1-256",
            query_lsh_signature: "01",
            top_k: 5,
            queried_peers: 1,
            latency_ms: 1.0,
            chunks: [],
            answer: null,
          }),
        );
        return;
      }
      res.writeHead(404).end();
    });
    const gatewayPort = new URL(gatewayUrl).port;

    // Isolated secondary worker directory must be ignored completely.
    const workerDir = join(tempDir, "nodes", "port-7778");
    mkdirSync(workerDir, { recursive: true });
    writeFileSync(
      join(workerDir, "config.toml"),
      `role = "worker_only"\nhttp_listen_addr = "127.0.0.1:9999"\napi_key = "wrong-worker-key"\n`,
      "utf8",
    );

    // Without root config.toml, discovery ignores nodes/port-7778 and falls back to 8787.
    expect(discoverGatewayFromConfig(tempDir)).toEqual({});
    const prevHarmonyUrl = process.env["HARMONY_URL"];
    const prevHarmonyGwUrl = process.env["HARMONY_GATEWAY_URL"];
    const prevHarmonyKey = process.env["HARMONY_API_KEY"];
    delete process.env["HARMONY_URL"];
    delete process.env["HARMONY_GATEWAY_URL"];
    delete process.env["HARMONY_API_KEY"];
    cleanupCallbacks.push(async () => {
      if (prevHarmonyUrl !== undefined) process.env["HARMONY_URL"] = prevHarmonyUrl;
      else delete process.env["HARMONY_URL"];
      if (prevHarmonyGwUrl !== undefined) process.env["HARMONY_GATEWAY_URL"] = prevHarmonyGwUrl;
      else delete process.env["HARMONY_GATEWAY_URL"];
      if (prevHarmonyKey !== undefined) process.env["HARMONY_API_KEY"] = prevHarmonyKey;
      else delete process.env["HARMONY_API_KEY"];
    });

    const fallbackClient = resolveSwarmClient({ dataDir: tempDir });
    expect(fallbackClient.baseUrl).toBe("http://127.0.0.1:8787");

    // Root ~/.harmony/config.toml (without api_key) + node-profile.json (api_token) resolves endpoint + token.
    writeFileSync(
      join(tempDir, "config.toml"),
      `schema_version = 1\nrole = "gateway_worker"\nhttp_listen_addr = "0.0.0.0:${gatewayPort}"\n\n[model_source]\nkind = "hugging_face"\nrepo_id = "Qwen/Qwen2.5-1.5B-Instruct"\n`,
      "utf8",
    );
    writeFileSync(
      join(tempDir, "node-profile.json"),
      JSON.stringify({ schema_version: 1, api_token: "root-profile-token" }),
      "utf8",
    );
    expect(discoverGatewayFromConfig(tempDir)).toEqual({
      gatewayUrl: `http://127.0.0.1:${gatewayPort}`,
      apiKey: "root-profile-token",
    });

    // Root config.toml api_key overrides node-profile.json when present.
    writeFileSync(
      join(tempDir, "config.toml"),
      `schema_version = 1\nrole = "gateway_worker"\nhttp_listen_addr = "0.0.0.0:${gatewayPort}"\napi_key = "root-cfg-token"\n\n[model_source]\nkind = "hugging_face"\nrepo_id = "Qwen/Qwen2.5-1.5B-Instruct"\n`,
      "utf8",
    );
    expect(discoverGatewayFromConfig(tempDir)).toEqual({
      gatewayUrl: `http://127.0.0.1:${gatewayPort}`,
      apiKey: "root-cfg-token",
    });

    const mcpServer = createSwarmMcpServer({ dataDir: tempDir });
    const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
    const client = new Client({ name: "cfg-discovery-mcp", version: "1.0.0" });
    await Promise.all([mcpServer.connect(serverTransport), client.connect(clientTransport)]);
    cleanupCallbacks.push(async () => {
      await client.close();
      await mcpServer.close();
    });

    const res = await client.callTool({
      name: "swarm_search_knowledge",
      arguments: { query: "cfg" },
    });
    expect(res.isError).not.toBe(true);
    expect(seenAuth).toBe("Bearer root-cfg-token");

    // HARMONY_URL overrides root config.toml.
    process.env["HARMONY_URL"] = "http://127.0.0.1:9123";
    expect(resolveSwarmClient({ dataDir: tempDir }).baseUrl).toBe("http://127.0.0.1:9123");

    // Root config with worker_only role is also ignored as a gateway.
    delete process.env["HARMONY_URL"];
    writeFileSync(
      join(tempDir, "config.toml"),
      `role = "worker_only"\nhttp_listen_addr = "127.0.0.1:${gatewayPort}"\n`,
      "utf8",
    );
    expect(discoverGatewayFromConfig(tempDir)).toEqual({});
  });

  it("forwards optional _meta.inference_receipt in swarm_search_knowledge and swarm_deep_research", async () => {
    const sampleReceipt = {
      receipt: {
        schema_version: "harmony.receipt.v1",
        model_ref: "Qwen/Qwen2.5-7B@deadbeef",
        weight_manifest_hash: "a".repeat(64),
        peer_ids: ["0".repeat(64)],
        layer_ranges: [{ start: 0, end: 32 }],
        quant_mode: "wire:fp16,kv:q8",
        speculative: false,
        rag_chunk_blake3: ["b".repeat(64)],
        task_id: "task-mcp-1",
        timestamp: 1735600000000,
        output_sha256: "c".repeat(64),
      },
      jws: {
        protected: "eyJhbGciOiJFZERTQSIsImtpZCI6Imhhcm1vbnk6ZWQyNTUxOTowMDAwIn0",
        signature: "dGVzdC1zaWduYXR1cmU",
      },
    };

    const gatewayUrl = await startMockGateway((req, res) => {
      if (req.url === "/v1/rag/query" && req.method === "POST") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            query: "receipt test",
            embedder_id: "hash-v1-256",
            query_lsh_signature: "0011",
            top_k: 1,
            queried_peers: 1,
            latency_ms: 2.5,
            chunks: [
              {
                peer_id: "peer-1",
                source_id: "doc.md#0",
                text: "chunk text",
                score: 0.9,
                hamming_distance: 1,
              },
            ],
            answer: "rag answer",
            inference_receipt: sampleReceipt,
          }),
        );
        return;
      }
      if (req.url === "/v1/research/deep" && req.method === "POST") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            query: "deep receipt test",
            answer: "deep answer",
            aggregate: "agg",
            context_chars: 64,
            context_threshold_chars: 16000,
            chunks: [],
            iterations: [],
            sub_answers: [],
            peers_used: 1,
            plan_ticks: 5,
            plan_time_ms: 0.5,
            fan_out_wall_ms: 2.0,
            fan_out_busy_ms: 2.0,
            inference_receipt: sampleReceipt,
          }),
        );
        return;
      }
      res.writeHead(404).end();
    });

    const mcpServer = createSwarmMcpServer({ gatewayUrl });
    const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
    const client = new Client({ name: "receipt-mcp-client", version: "1.0.0" });
    await Promise.all([mcpServer.connect(serverTransport), client.connect(clientTransport)]);
    cleanupCallbacks.push(async () => {
      await client.close();
      await mcpServer.close();
    });

    const ragCall = await client.callTool({
      name: "swarm_search_knowledge",
      arguments: { query: "receipt test" },
    });
    expect(ragCall.isError).not.toBe(true);
    expect(ragCall._meta).toEqual({ inference_receipt: sampleReceipt });

    const deepCall = await client.callTool({
      name: "swarm_deep_research",
      arguments: { question: "deep receipt test" },
    });
    expect(deepCall.isError).not.toBe(true);
    expect(deepCall._meta).toEqual({ inference_receipt: sampleReceipt });
  });
});
