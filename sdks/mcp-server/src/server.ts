import { HarmonySovereignClient, HarmonySovereignError } from "@harmony-sovereign/sdk";
import { McpServer } from "@modelcontextprotocol/server";
import * as z from "zod/v4";
import { discoverGatewayFromConfig } from "./config.js";

export interface SwarmMcpServerOptions {
  /** Base URL of the Harmony Sovereign gateway (defaults to `HARMONY_URL`, `HARMONY_GATEWAY_URL`, root `~/.harmony/config.toml`, or `http://127.0.0.1:8787`). */
  gatewayUrl?: string;
  /** Optional Bearer API key (defaults to `HARMONY_API_KEY` or root `~/.harmony/{config.toml,node-profile.json}`). */
  apiKey?: string;
  /** Optional root Harmony Sovereign data directory overriding `~/.harmony` for `config.toml` and `node-profile.json` discovery. */
  dataDir?: string;
  /** Allow sending Bearer `apiKey` over cleartext `http://` to non-loopback hosts (default: `false`, or `HARMONY_ALLOW_INSECURE_HTTP=1`). */
  allowInsecureHttp?: boolean;
  /** Optional SDK request timeout in milliseconds. */
  timeoutMs?: number;
  /** Optional retry count on transient 429/503 gateway errors. */
  maxRetries?: number;
  /** Optional pre-configured `HarmonySovereignClient` instance. */
  client?: HarmonySovereignClient;
}

export function resolveSwarmClient(options: SwarmMcpServerOptions = {}): HarmonySovereignClient {
  if (options.client) {
    return options.client;
  }
  const explicitUrl = options.gatewayUrl?.trim();
  const envUrl =
    process.env["HARMONY_URL"]?.trim() ||
    process.env["HARMONY_GATEWAY_URL"]?.trim();
  const discovered =
    !explicitUrl && !envUrl ? discoverGatewayFromConfig(options.dataDir) : {};
  const gatewayUrl =
    explicitUrl || envUrl || discovered.gatewayUrl || "http://127.0.0.1:8787";
  const apiKey =
    options.apiKey?.trim() ||
    process.env["HARMONY_API_KEY"]?.trim() ||
    discovered.apiKey;
  return new HarmonySovereignClient({
    baseUrl: gatewayUrl,
    apiKey,
    dataDir: options.dataDir,
    allowInsecureHttp: options.allowInsecureHttp,
    timeoutMs: options.timeoutMs,
    maxRetries: options.maxRetries,
  });
}

function formatToolError(toolName: string, err: unknown): {
  isError: true;
  content: [{ type: "text"; text: string }];
} {
  const detail =
    err instanceof Error
      ? err instanceof HarmonySovereignError
        ? `${err.name}: ${err.message}`
        : err.message
      : String(err);
  return {
    isError: true,
    content: [
      {
        type: "text",
        text: `[${toolName}] Recoverable Harmony Sovereign gateway error: ${detail}`,
      },
    ],
  };
}

/**
 * Create a transport-agnostic MCP v2 server exposing `swarm_search_knowledge`
 * and `swarm_deep_research` backed by `@harmony-sovereign/sdk`.
 */
export function createSwarmMcpServer(options: SwarmMcpServerOptions = {}): McpServer {
  const sdk = resolveSwarmClient(options);
  const server = new McpServer({
    name: "@harmony-sovereign/mcp-server",
    version: "0.1.0",
  });

  server.registerTool(
    "swarm_search_knowledge",
    {
      title: "Search Harmony Sovereign Federated Knowledge",
      description:
        "Query the peer-to-peer LSH federated RAG mesh across Harmony Sovereign nodes and return top-k chunks with source peer attributions.",
      inputSchema: z.object({
        query: z.string().min(1).describe("Natural-language search query"),
        top_k: z
          .number()
          .int()
          .min(1)
          .max(32)
          .default(5)
          .describe("Maximum retrieved chunks to return (default: 5)"),
        document_ids: z
          .array(z.string().min(1))
          .optional()
          .describe("Optional list of document IDs to scope retrieval"),
      }),
    },
    async ({ query, top_k, document_ids }) => {
      try {
        const res = await sdk.rag.query({ query, topK: top_k, documentIds: document_ids });
        const meta = res.inferenceReceipt
          ? { _meta: { inference_receipt: res.inferenceReceipt } }
          : {};
        if (res.chunks.length === 0) {
          return {
            content: [
              {
                type: "text" as const,
                text: `No matching chunks found across ${res.queriedPeers} peer(s) for query "${res.query}".`,
              },
            ],
            ...meta,
          };
        }

        const formattedChunks = res.chunks
          .map(
            (c: (typeof res.chunks)[number], idx: number) =>
              `[${idx + 1}] source=${c.sourceId} | peer=${c.peerId} | score=${c.score.toFixed(4)} | hamming=${c.hammingDistance}\n${c.text}`,
          )
          .join("\n\n---\n\n");

        return {
          content: [
            {
              type: "text" as const,
              text:
                `Retrieved ${res.chunks.length} chunk(s) across ${res.queriedPeers} peer(s) ` +
                `in ${res.latencyMs.toFixed(2)}ms (embedder=${res.embedderId}):\n\n${formattedChunks}`,
            },
          ],
          ...meta,
        };
      } catch (err) {
        return formatToolError("swarm_search_knowledge", err);
      }
    },
  );

  server.registerTool(
    "swarm_deep_research",
    {
      title: "Run Harmony Sovereign Recursive Deep Research",
      description:
        "Trigger the distributed Starlark recursive planner across Harmony Sovereign workers to decompose complex questions into parallel sub-queries and synthesize findings.",
      inputSchema: z.object({
        question: z.string().min(1).describe("Complex research question to investigate"),
        max_iterations: z
          .number()
          .int()
          .min(1)
          .max(5)
          .default(3)
          .describe("Maximum recursive Starlark planning iterations (default: 3)"),
        document_ids: z
          .array(z.string().min(1))
          .optional()
          .describe("Optional list of document IDs to scope deep research"),
      }),
    },
    async ({ question, max_iterations, document_ids }) => {
      try {
        const report = await sdk.research.deep({
          query: question,
          maxIterations: max_iterations,
          documentIds: document_ids,
        });
        const subSummary = report.subAnswers
          .map(
            (sa: {
              iteration: number;
              id: number;
              servedBy: string;
              tokensUsed: number;
              latencyMs: number;
              answer: string;
            }) =>
              `- [iter ${sa.iteration} #${sa.id}] served_by=${sa.servedBy} (${sa.tokensUsed} tok, ${sa.latencyMs.toFixed(1)}ms): ${sa.answer}`,
          )
          .join("\n");

        const summaryBlock = [
          `### Answer`,
          report.answer,
          ``,
          `### Execution Summary`,
          `- Iterations executed: ${report.iterations.length}`,
          `- Sub-queries executed: ${report.subAnswers.length}`,
          `- Distinct remote peers used: ${report.peersUsed}`,
          `- Starlark plan ticks: ${report.planTicks}`,
          `- Fan-out wall time: ${report.fanOutWallMs.toFixed(2)}ms`,
          subSummary ? `\n### Sub-Query Findings\n${subSummary}` : "",
        ]
          .filter(Boolean)
          .join("\n");

        return {
          content: [
            {
              type: "text" as const,
              text: summaryBlock,
            },
          ],
          ...(report.inferenceReceipt
            ? { _meta: { inference_receipt: report.inferenceReceipt } }
            : {}),
        };
      } catch (err) {
        return formatToolError("swarm_deep_research", err);
      }
    },
  );

  server.registerTool(
    "rag_ingest_document",
    {
      title: "Ingest Document into Harmony Sovereign RAG Corpus",
      description:
        "Upload and deduplicate a text or Markdown document into the distributed Harmony Sovereign RAG mesh with optional tenant/topic tags.",
      inputSchema: z.object({
        filename: z.string().min(1).describe("Logical filename (e.g. runbook.md)"),
        content: z.string().min(1).optional().describe("UTF-8 document text content"),
        content_base64: z
          .string()
          .min(1)
          .optional()
          .describe("Base64-encoded binary document payload (e.g. PDF/PNG/WAV)"),
        tags: z.array(z.string()).optional().describe("Optional tenant or topic tags"),
      }),
    },
    async ({ filename, content, content_base64, tags }) => {
      try {
        if (!content && !content_base64) {
          return formatToolError(
            "rag_ingest_document",
            new Error("Either content or content_base64 must be provided"),
          );
        }
        const res = await sdk.rag.ingestDocument({
          filename,
          content,
          contentBase64: content_base64,
          tags,
        });
        return {
          content: [
            {
              type: "text" as const,
              text: JSON.stringify(res, null, 2),
            },
          ],
        };
      } catch (err) {
        return formatToolError("rag_ingest_document", err);
      }
    },
  );

  server.registerTool(
    "rag_list_documents",
    {
      title: "List Harmony Sovereign RAG Corpus Documents",
      description: "List deduplicated documents indexed across Harmony Sovereign knowledge silos.",
      inputSchema: z.object({
        tag: z.string().optional().describe("Optional tag filter"),
      }),
    },
    async ({ tag }) => {
      try {
        const res = await sdk.rag.listDocuments({ tag });
        return {
          content: [
            {
              type: "text" as const,
              text: JSON.stringify(res, null, 2),
            },
          ],
        };
      } catch (err) {
        return formatToolError("rag_list_documents", err);
      }
    },
  );

  server.registerTool(
    "rag_delete_document",
    {
      title: "Delete Harmony Sovereign RAG Document",
      description:
        "Delete a document (or detach a tag) across Harmony Sovereign knowledge silos by document_id or BLAKE3 hash.",
      inputSchema: z.object({
        document_id: z.string().min(1).describe("16-char document_id or 64-char BLAKE3 digest"),
        tag: z.string().optional().describe("Optional tag to detach without deleting shared content"),
      }),
    },
    async ({ document_id, tag }) => {
      try {
        const res = await sdk.rag.deleteDocument(document_id, { tag });
        return {
          content: [
            {
              type: "text" as const,
              text: JSON.stringify(res, null, 2),
            },
          ],
        };
      } catch (err) {
        return formatToolError("rag_delete_document", err);
      }
    },
  );

  return server;
}
