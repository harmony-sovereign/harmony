import { createHash, timingSafeEqual } from "node:crypto";
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { isIP } from "node:net";
import { Readable } from "node:stream";
import { createMcpHandler } from "@modelcontextprotocol/server";
import { createSwarmMcpServer, type SwarmMcpServerOptions } from "./server.js";

/** Default maximum HTTP request body size for `/mcp` (16 MiB). */
export const MAX_MCP_HTTP_BODY_BYTES = 16 * 1024 * 1024;

const SECURITY_HEADERS: Record<string, string> = {
  "x-content-type-options": "nosniff",
  "cache-control": "no-store",
};

export interface StreamableHttpMcpOptions extends SwarmMcpServerOptions {
  host?: string;
  port?: number;
  path?: string;
  /** Maximum HTTP request body size in bytes (defaults to `MCP_MAX_BODY_BYTES` or 16 MiB). */
  maxBodyBytes?: number;
  /** Explicit allowlist of browser `Origin` header values (defaults to `MCP_ALLOWED_ORIGINS`, empty = deny all). */
  allowedOrigins?: string[];
  /** Optional additional `Host` header entries (`host[:port]` or `host`) allowed in addition to the bound address. */
  allowedHosts?: string[];
  /** Bearer token required on `/mcp` requests (defaults to `MCP_HTTP_BEARER_TOKEN`). Required when `host` is non-loopback unless `allowUnauthenticatedHttp` is true. */
  mcpAuthToken?: string;
  /** Explicitly permit starting a non-loopback HTTP MCP server without `mcpAuthToken`. */
  allowUnauthenticatedHttp?: boolean;
}

export interface RunningStreamableHttpMcpServer {
  host: string;
  port: number;
  mcpUrl: string;
  close: () => Promise<void>;
}

class PayloadTooLargeError extends Error {
  readonly statusCode = 413;

  constructor(maxBodyBytes: number) {
    super(`Request body exceeds maximum allowed size of ${maxBodyBytes} bytes`);
    this.name = "PayloadTooLargeError";
  }
}

function stripIpv6Brackets(host: string): string {
  const trimmed = host.trim();
  if (trimmed.startsWith("[") && trimmed.endsWith("]")) {
    return trimmed.slice(1, -1);
  }
  return trimmed;
}

function formatHostForAuthority(host: string): string {
  const unwrapped = stripIpv6Brackets(host).toLowerCase();
  if (isIP(unwrapped) === 6) {
    return `[${unwrapped}]`;
  }
  return unwrapped;
}

function normalizeIpAddress(rawIp: string | undefined): string | undefined {
  if (!rawIp) {
    return undefined;
  }
  const lower = stripIpv6Brackets(rawIp).toLowerCase();
  if (lower.startsWith("::ffff:")) {
    const v4 = lower.slice("::ffff:".length);
    if (isIP(v4) === 4) {
      return v4;
    }
  }
  return lower;
}

/** Returns `true` when `host` resolves to a loopback bind address (`127.0.0.0/8`, `::1`, or `localhost`). */
export function isLoopbackHost(host: string): boolean {
  const normalized = normalizeIpAddress(host);
  if (!normalized) {
    return false;
  }
  if (normalized === "localhost" || normalized === "::1" || normalized === "0:0:0:0:0:0:0:1") {
    return true;
  }
  return isIP(normalized) === 4 && normalized.startsWith("127.");
}

function isWildcardHost(host: string): boolean {
  const normalized = normalizeIpAddress(host);
  return (
    normalized === "0.0.0.0" ||
    normalized === "::" ||
    normalized === "0:0:0:0:0:0:0:0"
  );
}

function parseCsvEnv(name: string): string[] {
  const raw = process.env[name];
  if (!raw) {
    return [];
  }
  return raw
    .split(",")
    .map((entry) => entry.trim())
    .filter((entry) => entry.length > 0);
}

function parseBoolEnv(name: string): boolean {
  const raw = process.env[name]?.trim().toLowerCase();
  return raw === "1" || raw === "true" || raw === "yes";
}

function resolveMaxBodyBytes(option?: number): number {
  if (option !== undefined) {
    if (!Number.isSafeInteger(option) || option <= 0) {
      throw new Error("Invalid maxBodyBytes: must be a positive integer");
    }
    return option;
  }
  const envRaw = process.env["MCP_MAX_BODY_BYTES"]?.trim();
  if (envRaw !== undefined && envRaw !== "") {
    if (!/^\d+$/.test(envRaw)) {
      throw new Error("Invalid MCP_MAX_BODY_BYTES: must be a positive integer");
    }
    const parsed = Number(envRaw);
    if (!Number.isSafeInteger(parsed) || parsed <= 0) {
      throw new Error("Invalid MCP_MAX_BODY_BYTES: must be a positive integer");
    }
    return parsed;
  }
  return MAX_MCP_HTTP_BODY_BYTES;
}

function resolvePort(option?: number): number {
  if (option !== undefined) {
    if (!Number.isInteger(option) || option < 0 || option > 65535) {
      throw new Error("Invalid port: must be an integer between 0 and 65535");
    }
    return option;
  }
  const envRaw = process.env["MCP_HTTP_PORT"]?.trim();
  const parsed = envRaw ? Number(envRaw) : 3333;
  if (!Number.isInteger(parsed) || parsed < 0 || parsed > 65535) {
    throw new Error("Invalid MCP_HTTP_PORT: must be an integer between 0 and 65535");
  }
  return parsed;
}

function parseHostHeader(rawHost: string | undefined): { hostname: string; port: number } | undefined {
  if (typeof rawHost !== "string") {
    return undefined;
  }
  const trimmed = rawHost.trim().toLowerCase();
  if (trimmed.length === 0 || /[\s@/?#\\]/.test(trimmed)) {
    return undefined;
  }

  let hostname: string;
  let portStr: string | undefined;
  if (trimmed.startsWith("[")) {
    const match = /^\[([0-9a-f:.]+)\](?::(\d+))?$/.exec(trimmed);
    if (!match || !match[1]) {
      return undefined;
    }
    hostname = `[${match[1]}]`;
    portStr = match[2];
  } else {
    const match = /^([^:]+)(?::(\d+))?$/.exec(trimmed);
    if (!match || !match[1]) {
      return undefined;
    }
    hostname = match[1];
    portStr = match[2];
  }

  const port = portStr !== undefined ? Number(portStr) : 80;
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    return undefined;
  }
  return { hostname, port };
}

function isAllowedHostHeader(
  req: IncomingMessage,
  bindHost: string,
  boundPort: number,
  extraAllowedHosts: string[],
): boolean {
  const parsed = parseHostHeader(req.headers.host);
  if (!parsed) {
    return false;
  }

  for (const entry of extraAllowedHosts) {
    const normalizedEntry = entry.trim().toLowerCase();
    if (!normalizedEntry) {
      continue;
    }
    const parsedEntry = parseHostHeader(normalizedEntry);
    if (
      (normalizedEntry.includes(":") && !normalizedEntry.startsWith("[")) ||
      /^\[[^\]]+\]:\d+$/.test(normalizedEntry)
    ) {
      if (parsedEntry && parsedEntry.hostname === parsed.hostname && parsedEntry.port === parsed.port) {
        return true;
      }
    } else if (parsed.port === boundPort && parsed.hostname === formatHostForAuthority(normalizedEntry)) {
      return true;
    }
  }

  if (parsed.port !== boundPort) {
    return false;
  }

  const allowedHostnames = new Set<string>();
  if (isLoopbackHost(bindHost) || isWildcardHost(bindHost)) {
    allowedHostnames.add("127.0.0.1");
    allowedHostnames.add("localhost");
    allowedHostnames.add("[::1]");
  }
  if (!isWildcardHost(bindHost)) {
    allowedHostnames.add(formatHostForAuthority(bindHost));
  } else {
    const localAddress = normalizeIpAddress(req.socket.localAddress);
    if (localAddress) {
      allowedHostnames.add(formatHostForAuthority(localAddress));
    }
  }

  return allowedHostnames.has(parsed.hostname);
}

function normalizeOrigin(origin: string): string {
  return origin.trim().toLowerCase().replace(/\/+$/, "");
}

function isAllowedOriginHeader(req: IncomingMessage, allowedOrigins: Set<string>): boolean {
  const rawOrigin = req.headers.origin;
  if (rawOrigin === undefined) {
    return true;
  }
  if (typeof rawOrigin !== "string") {
    return false;
  }
  const normalized = normalizeOrigin(rawOrigin);
  if (normalized.length === 0 || normalized === "null") {
    return false;
  }
  return allowedOrigins.has(normalized);
}

function constantTimeTokenEquals(provided: string, expected: string): boolean {
  const providedDigest = createHash("sha256").update(provided, "utf8").digest();
  const expectedDigest = createHash("sha256").update(expected, "utf8").digest();
  return timingSafeEqual(providedDigest, expectedDigest);
}

function isAuthorizedBearer(req: IncomingMessage, expectedToken: string): boolean {
  const authHeader = req.headers.authorization;
  if (typeof authHeader !== "string") {
    return false;
  }
  const match = /^Bearer\s+(\S+)$/i.exec(authHeader.trim());
  if (!match || !match[1]) {
    return false;
  }
  return constantTimeTokenEquals(match[1], expectedToken);
}

function sendJsonResponse(
  res: ServerResponse,
  status: number,
  payload: Record<string, unknown>,
  extraHeaders: Record<string, string> = {},
  onFinish?: () => void,
): void {
  res.writeHead(status, {
    ...SECURITY_HEADERS,
    "content-type": "application/json",
    ...extraHeaders,
  });
  res.end(JSON.stringify(payload), onFinish);
}

async function readNodeRequestBody(
  req: IncomingMessage,
  maxBodyBytes: number,
): Promise<Uint8Array | undefined> {
  if (req.method === "GET" || req.method === "HEAD") {
    return undefined;
  }

  const rawContentLength = req.headers["content-length"];
  if (typeof rawContentLength === "string" && rawContentLength.trim() !== "") {
    const declaredLength = Number(rawContentLength.trim());
    if (Number.isFinite(declaredLength) && declaredLength > maxBodyBytes) {
      req.pause();
      throw new PayloadTooLargeError(maxBodyBytes);
    }
  }

  const chunks: Buffer[] = [];
  let totalBytes = 0;

  await new Promise<void>((resolve, reject) => {
    let settled = false;
    const cleanup = () => {
      req.off("data", onData);
      req.off("end", onEnd);
      req.off("error", onError);
      req.off("aborted", onAborted);
    };
    const onData = (chunk: Buffer | string) => {
      const buf = typeof chunk === "string" ? Buffer.from(chunk) : chunk;
      totalBytes += buf.byteLength;
      if (totalBytes > maxBodyBytes) {
        settled = true;
        cleanup();
        req.pause();
        reject(new PayloadTooLargeError(maxBodyBytes));
        return;
      }
      chunks.push(buf);
    };
    const onEnd = () => {
      if (!settled) {
        settled = true;
        cleanup();
        resolve();
      }
    };
    const onError = (err: Error) => {
      if (!settled) {
        settled = true;
        cleanup();
        reject(err);
      }
    };
    const onAborted = () => {
      if (!settled) {
        settled = true;
        cleanup();
        reject(new Error("Request aborted"));
      }
    };

    req.on("data", onData);
    req.on("end", onEnd);
    req.on("error", onError);
    req.on("aborted", onAborted);
  });

  if (chunks.length === 0) {
    return undefined;
  }
  return new Uint8Array(Buffer.concat(chunks));
}

async function toWebRequest(
  req: IncomingMessage,
  defaultHost: string,
  maxBodyBytes: number,
): Promise<Request> {
  const hostHeader = req.headers.host ?? defaultHost;
  const url = new URL(req.url ?? "/mcp", `http://${hostHeader}`);
  const headers = new Headers();
  for (const [key, value] of Object.entries(req.headers)) {
    if (Array.isArray(value)) {
      for (const item of value) {
        headers.append(key, item);
      }
    } else if (typeof value === "string") {
      headers.set(key, value);
    }
  }
  const body = await readNodeRequestBody(req, maxBodyBytes);
  const bodyInit = body
    ? new Uint8Array(body.buffer.slice(body.byteOffset, body.byteOffset + body.byteLength))
    : undefined;
  return new Request(url, {
    method: req.method ?? "GET",
    headers,
    body: bodyInit as BodyInit | undefined,
  });
}

async function writeWebResponse(webRes: Response, res: ServerResponse): Promise<void> {
  const headersObj: Record<string, string> = {};
  webRes.headers.forEach((value, key) => {
    headersObj[key] = value;
  });
  Object.assign(headersObj, SECURITY_HEADERS);
  res.writeHead(webRes.status, headersObj);

  if (!webRes.body) {
    res.end();
    return;
  }

  const nodeStream = Readable.fromWeb(
    webRes.body as unknown as import("node:stream/web").ReadableStream,
  );
  await new Promise<void>((resolve, reject) => {
    nodeStream.on("error", reject);
    res.on("error", reject);
    res.on("close", () => resolve());
    res.on("finish", () => resolve());
    nodeStream.pipe(res);
  });
}

/**
 * Create a Web-standard `{ fetch, close }` Streamable HTTP handler for `/mcp`.
 */
export function createSwarmMcpHttpHandler(options: SwarmMcpServerOptions = {}) {
  return createMcpHandler(() => createSwarmMcpServer(options));
}

/**
 * Start a standalone Node.js Streamable HTTP server serving MCP at `/mcp` (and `/healthz`).
 */
export async function startStreamableHttpMcpServer(
  options: StreamableHttpMcpOptions = {},
): Promise<RunningStreamableHttpMcpServer> {
  const rawHost = options.host ?? process.env["MCP_HTTP_HOST"]?.trim() ?? "127.0.0.1";
  const listenHost = stripIpv6Brackets(rawHost);
  const requestedPort = resolvePort(options.port);
  const mcpPath = options.path ?? "/mcp";
  const maxBodyBytes = resolveMaxBodyBytes(options.maxBodyBytes);
  const allowedOriginSet = new Set(
    (options.allowedOrigins ?? parseCsvEnv("MCP_ALLOWED_ORIGINS")).map(normalizeOrigin),
  );
  const extraAllowedHosts = options.allowedHosts ?? parseCsvEnv("MCP_ALLOWED_HOSTS");
  const mcpAuthToken =
    (options.mcpAuthToken ?? process.env["MCP_HTTP_BEARER_TOKEN"])?.trim() || undefined;
  const allowUnauthenticatedHttp =
    options.allowUnauthenticatedHttp ?? parseBoolEnv("MCP_ALLOW_UNAUTHENTICATED_HTTP");

  if (!isLoopbackHost(listenHost) && !mcpAuthToken && !allowUnauthenticatedHttp) {
    throw new Error(
      `Refusing to start Streamable HTTP MCP server on non-loopback host "${listenHost}" without MCP_HTTP_BEARER_TOKEN / mcpAuthToken (set allowUnauthenticatedHttp or --allow-unauthenticated-http to override).`,
    );
  }

  const mcpHandler = createSwarmMcpHttpHandler(options);
  let boundPort = requestedPort;

  const server = createServer(async (req, res) => {
    try {
      if (!isAllowedHostHeader(req, listenHost, boundPort, extraAllowedHosts)) {
        sendJsonResponse(res, 403, { error: "Forbidden: invalid or disallowed Host header" });
        return;
      }

      if (!isAllowedOriginHeader(req, allowedOriginSet)) {
        sendJsonResponse(res, 403, { error: "Forbidden: Origin not allowed" });
        return;
      }

      let pathname: string;
      try {
        pathname = new URL(req.url ?? "/", "http://localhost").pathname;
      } catch {
        sendJsonResponse(res, 400, { error: "Bad Request: malformed URL" });
        return;
      }

      if (pathname === "/healthz" && req.method === "GET") {
        sendJsonResponse(res, 200, { status: "ok" });
        return;
      }
      if (pathname !== mcpPath) {
        sendJsonResponse(res, 404, { error: "Not Found" });
        return;
      }

      if (mcpAuthToken && !isAuthorizedBearer(req, mcpAuthToken)) {
        sendJsonResponse(
          res,
          401,
          { error: "Unauthorized" },
          { "www-authenticate": "Bearer" },
        );
        return;
      }

      const webReq = await toWebRequest(
        req,
        `${formatHostForAuthority(listenHost)}:${boundPort}`,
        maxBodyBytes,
      );
      const webRes = await mcpHandler.fetch(webReq);
      await writeWebResponse(webRes, res);
    } catch (err) {
      if (err instanceof PayloadTooLargeError) {
        if (!res.headersSent) {
          sendJsonResponse(
            res,
            413,
            { error: err.message },
            { connection: "close" },
            () => {
              req.destroy();
            },
          );
        } else {
          req.destroy();
        }
        return;
      }

      if (!res.headersSent) {
        sendJsonResponse(res, 500, {
          error: err instanceof Error ? err.message : String(err),
        });
      } else {
        res.end();
      }
    }
  });

  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(requestedPort, listenHost, () => {
      server.off("error", reject);
      resolve();
    });
  });

  const addr = server.address();
  if (!addr || typeof addr === "string") {
    await mcpHandler.close();
    throw new Error("Failed to resolve bound TCP address for MCP HTTP server");
  }
  boundPort = addr.port;
  const authorityHost = formatHostForAuthority(listenHost);

  return {
    host: listenHost,
    port: boundPort,
    mcpUrl: `http://${authorityHost}:${boundPort}${mcpPath}`,
    close: async () => {
      await mcpHandler.close();
      await new Promise<void>((resolve) => {
        server.close(() => resolve());
      });
    },
  };
}
