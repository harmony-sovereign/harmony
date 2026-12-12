#!/usr/bin/env node
import { StdioServerTransport } from "@modelcontextprotocol/server/stdio";
import { startStreamableHttpMcpServer } from "./http.js";
import { createSwarmMcpServer } from "./server.js";

function parseFlag(args: string[], flag: string): string | undefined {
  const idx = args.indexOf(flag);
  if (idx !== -1 && idx + 1 < args.length) {
    return args[idx + 1];
  }
  return undefined;
}

function parseCsvFlag(raw: string | undefined): string[] | undefined {
  if (raw === undefined) {
    return undefined;
  }
  return raw
    .split(",")
    .map((item) => item.trim())
    .filter((item) => item.length > 0);
}

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  const transportMode = parseFlag(args, "--transport") ?? process.env["MCP_TRANSPORT"] ?? "stdio";
  const gatewayUrl =
    parseFlag(args, "--gateway-url") ??
    process.env["HARMONY_URL"] ??
    process.env["HARMONY_GATEWAY_URL"];
  const apiKey =
    parseFlag(args, "--api-key") ??
    process.env["HARMONY_API_KEY"];

  if (transportMode === "http") {
    const host = parseFlag(args, "--host") ?? process.env["MCP_HTTP_HOST"] ?? "127.0.0.1";
    const port = Number(parseFlag(args, "--port") ?? process.env["MCP_HTTP_PORT"] ?? "3333");
    const mcpAuthToken =
      parseFlag(args, "--mcp-auth-token") ?? process.env["MCP_HTTP_BEARER_TOKEN"];
    const allowUnauthenticatedHttp = args.includes("--allow-unauthenticated-http")
      ? true
      : undefined;
    const allowedOrigins = parseCsvFlag(parseFlag(args, "--allowed-origins"));
    const allowedHosts = parseCsvFlag(parseFlag(args, "--allowed-hosts"));
    const maxBodyBytesRaw = parseFlag(args, "--max-body-bytes");
    const maxBodyBytes = maxBodyBytesRaw !== undefined ? Number(maxBodyBytesRaw) : undefined;

    const running = await startStreamableHttpMcpServer({
      host,
      port,
      gatewayUrl,
      apiKey,
      mcpAuthToken,
      allowUnauthenticatedHttp,
      allowedOrigins,
      allowedHosts,
      maxBodyBytes,
    });
    process.stderr.write(`[@harmony-sovereign/mcp-server] Streamable HTTP listening at ${running.mcpUrl}\n`);
    const shutdown = async () => {
      await running.close();
      process.exit(0);
    };
    process.once("SIGINT", () => void shutdown());
    process.once("SIGTERM", () => void shutdown());
    return;
  }

  const server = createSwarmMcpServer({ gatewayUrl, apiKey });
  const transport = new StdioServerTransport();
  await server.connect(transport);
}

main().catch((err: unknown) => {
  process.stderr.write(
    `[@harmony-sovereign/mcp-server] Fatal error: ${err instanceof Error ? err.message : String(err)}\n`,
  );
  process.exit(1);
});
