import { readFileSync } from "node:fs";

export interface McpCliOptions {
  transportMode: string;
  gatewayUrl?: string;
  apiKey?: string;
  host: string;
  port: number;
  mcpAuthToken?: string;
  allowUnauthenticatedHttp?: boolean;
  allowedOrigins?: string[];
  allowedHosts?: string[];
  maxBodyBytes?: number;
}

export function parseCliFlag(args: string[], flag: string): string | undefined {
  const prefix = `${flag}=`;
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg === "--") {
      break;
    }
    if (arg === flag && i + 1 < args.length) {
      return args[i + 1];
    }
    if (arg !== undefined && arg.startsWith(prefix)) {
      return arg.slice(prefix.length);
    }
  }
  return undefined;
}

export function hasCliFlag(args: string[], flag: string): boolean {
  const prefix = `${flag}=`;
  for (const arg of args) {
    if (arg === "--") {
      break;
    }
    if (arg === flag || arg.startsWith(prefix)) {
      return true;
    }
  }
  return false;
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

function readSecretFile(filePath: string, sourceLabel: string): string {
  const trimmed = readFileSync(filePath, "utf8").trim();
  if (!trimmed) {
    throw new Error(`${sourceLabel} (${filePath}) is empty`);
  }
  return trimmed;
}

export function resolveMcpCliOptions(
  args: string[],
  env: Record<string, string | undefined> = process.env,
  warnWriter: (msg: string) => void = (msg) => {
    process.stderr.write(msg);
  },
): McpCliOptions {
  if (hasCliFlag(args, "--api-key")) {
    warnWriter(
      "[@harmony-sovereign/mcp-server] Warning: passing --api-key on the command line exposes the secret in OS process tables; prefer --api-key-file or HARMONY_API_KEY_FILE.\n",
    );
  }
  if (hasCliFlag(args, "--mcp-auth-token")) {
    warnWriter(
      "[@harmony-sovereign/mcp-server] Warning: passing --mcp-auth-token on the command line exposes the secret in OS process tables; prefer MCP_HTTP_BEARER_TOKEN.\n",
    );
  }

  const transportMode = parseCliFlag(args, "--transport") ?? env["MCP_TRANSPORT"] ?? "stdio";
  const gatewayUrl =
    parseCliFlag(args, "--gateway-url") ??
    env["HARMONY_URL"] ??
    env["HARMONY_GATEWAY_URL"];

  const cliApiKey = parseCliFlag(args, "--api-key");
  const cliApiKeyFile = parseCliFlag(args, "--api-key-file");
  const envApiKey = env["HARMONY_API_KEY"]?.trim();
  const envApiKeyFile = env["HARMONY_API_KEY_FILE"]?.trim();

  let apiKey: string | undefined;
  if (cliApiKey !== undefined && cliApiKey.trim().length > 0) {
    apiKey = cliApiKey.trim();
  } else if (cliApiKeyFile !== undefined && cliApiKeyFile.trim().length > 0) {
    apiKey = readSecretFile(cliApiKeyFile.trim(), "--api-key-file");
  } else if (envApiKey) {
    apiKey = envApiKey;
  } else if (envApiKeyFile) {
    apiKey = readSecretFile(envApiKeyFile, "HARMONY_API_KEY_FILE");
  }

  const host = parseCliFlag(args, "--host") ?? env["MCP_HTTP_HOST"] ?? "127.0.0.1";
  const port = Number(parseCliFlag(args, "--port") ?? env["MCP_HTTP_PORT"] ?? "3333");
  const mcpAuthToken =
    parseCliFlag(args, "--mcp-auth-token") ?? env["MCP_HTTP_BEARER_TOKEN"];
  const allowUnauthenticatedHttp = args.includes("--allow-unauthenticated-http")
    ? true
    : undefined;
  const allowedOrigins = parseCsvFlag(parseCliFlag(args, "--allowed-origins"));
  const allowedHosts = parseCsvFlag(parseCliFlag(args, "--allowed-hosts"));
  const maxBodyBytesRaw = parseCliFlag(args, "--max-body-bytes");
  const maxBodyBytes = maxBodyBytesRaw !== undefined ? Number(maxBodyBytesRaw) : undefined;

  return {
    transportMode,
    gatewayUrl,
    apiKey,
    host,
    port,
    mcpAuthToken,
    allowUnauthenticatedHttp,
    allowedOrigins,
    allowedHosts,
    maxBodyBytes,
  };
}
