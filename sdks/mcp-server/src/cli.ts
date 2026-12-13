#!/usr/bin/env node
import { StdioServerTransport } from "@modelcontextprotocol/server/stdio";
import { resolveMcpCliOptions } from "./cli-options.js";
import { startStreamableHttpMcpServer } from "./http.js";
import { createSwarmMcpServer } from "./server.js";

async function main(): Promise<void> {
  const opts = resolveMcpCliOptions(process.argv.slice(2));

  if (opts.transportMode === "http") {
    const running = await startStreamableHttpMcpServer({
      host: opts.host,
      port: opts.port,
      gatewayUrl: opts.gatewayUrl,
      apiKey: opts.apiKey,
      mcpAuthToken: opts.mcpAuthToken,
      allowUnauthenticatedHttp: opts.allowUnauthenticatedHttp,
      allowedOrigins: opts.allowedOrigins,
      allowedHosts: opts.allowedHosts,
      maxBodyBytes: opts.maxBodyBytes,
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

  const server = createSwarmMcpServer({
    gatewayUrl: opts.gatewayUrl,
    apiKey: opts.apiKey,
  });
  const transport = new StdioServerTransport();
  await server.connect(transport);
}

main().catch((err: unknown) => {
  process.stderr.write(
    `[@harmony-sovereign/mcp-server] Fatal error: ${err instanceof Error ? err.message : String(err)}\n`,
  );
  process.exit(1);
});
