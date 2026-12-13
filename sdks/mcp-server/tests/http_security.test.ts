import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { request as httpRequest } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Client, StreamableHTTPClientTransport } from "@modelcontextprotocol/client";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  MAX_MCP_HTTP_BODY_BYTES,
  isLoopbackHost,
  resolveMcpCliOptions,
  startStreamableHttpMcpServer,
} from "../src/index.js";

const cleanupCallbacks: Array<() => Promise<void>> = [];

interface RawHttpResult {
  status: number;
  headers: Record<string, string | string[] | undefined>;
  body: string;
}

function sendRawHttpRequest(options: {
  port: number;
  method?: string;
  path?: string;
  headers?: Record<string, string>;
  body?: string | string[];
}): Promise<RawHttpResult> {
  return new Promise((resolve, reject) => {
    const req = httpRequest(
      {
        host: "127.0.0.1",
        port: options.port,
        method: options.method ?? "POST",
        path: options.path ?? "/mcp",
        headers: options.headers,
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on("data", (chunk: Buffer) => chunks.push(chunk));
        res.on("end", () => {
          resolve({
            status: res.statusCode ?? 0,
            headers: res.headers,
            body: Buffer.concat(chunks).toString("utf8"),
          });
        });
      },
    );
    req.on("error", reject);
    if (Array.isArray(options.body)) {
      for (const chunk of options.body) {
        req.write(chunk);
      }
      req.end();
    } else if (options.body !== undefined) {
      req.end(options.body);
    } else {
      req.end();
    }
  });
}

afterEach(async () => {
  while (cleanupCallbacks.length > 0) {
    const fn = cleanupCallbacks.pop();
    if (fn) {
      await fn();
    }
  }
});

describe("@harmony-sovereign/mcp-server Streamable HTTP security (HARM-SEC-003)", () => {
  it("exports 16 MiB default body cap and classifies loopback vs non-loopback hosts", () => {
    expect(MAX_MCP_HTTP_BODY_BYTES).toBe(16 * 1024 * 1024);
    expect(isLoopbackHost("127.0.0.1")).toBe(true);
    expect(isLoopbackHost("localhost")).toBe(true);
    expect(isLoopbackHost("::1")).toBe(true);
    expect(isLoopbackHost("[::1]")).toBe(true);
    expect(isLoopbackHost("0.0.0.0")).toBe(false);
    expect(isLoopbackHost("::")).toBe(false);
    expect(isLoopbackHost("192.168.1.50")).toBe(false);
  });

  it("blocks DNS-rebinding Host headers with 403 and emits security headers on /mcp", async () => {
    const httpMcp = await startStreamableHttpMcpServer({
      host: "127.0.0.1",
      port: 0,
      gatewayUrl: "http://127.0.0.1:8787",
    });
    cleanupCallbacks.push(() => httpMcp.close());

    const rebindRes = await sendRawHttpRequest({
      port: httpMcp.port,
      method: "POST",
      path: "/mcp",
      headers: {
        host: `attacker.dns-rebind.com:${httpMcp.port}`,
        "content-type": "application/json",
      },
      body: "{}",
    });
    expect(rebindRes.status).toBe(403);
    expect(rebindRes.headers["x-content-type-options"]).toBe("nosniff");
    expect(rebindRes.headers["cache-control"]).toBe("no-store");

    const wrongPortRes = await sendRawHttpRequest({
      port: httpMcp.port,
      method: "GET",
      path: "/healthz",
      headers: {
        host: "127.0.0.1:3333",
      },
    });
    expect(wrongPortRes.status).toBe(403);

    const localhostHealth = await sendRawHttpRequest({
      port: httpMcp.port,
      method: "GET",
      path: "/healthz",
      headers: {
        host: `localhost:${httpMcp.port}`,
      },
    });
    expect(localhostHealth.status).toBe(200);
    expect(localhostHealth.headers["x-content-type-options"]).toBe("nosniff");
    expect(localhostHealth.headers["cache-control"]).toBe("no-store");
  });

  it("denies cross-origin browser requests by default (403) and honors explicit allowedOrigins", async () => {
    const defaultDenyServer = await startStreamableHttpMcpServer({
      host: "127.0.0.1",
      port: 0,
      gatewayUrl: "http://127.0.0.1:8787",
    });
    cleanupCallbacks.push(() => defaultDenyServer.close());

    const evilOriginRes = await sendRawHttpRequest({
      port: defaultDenyServer.port,
      method: "POST",
      path: "/mcp",
      headers: {
        host: `127.0.0.1:${defaultDenyServer.port}`,
        origin: "https://evil.example",
        "content-type": "application/json",
      },
      body: "{}",
    });
    expect(evilOriginRes.status).toBe(403);
    expect(evilOriginRes.headers["x-content-type-options"]).toBe("nosniff");
    expect(evilOriginRes.headers["cache-control"]).toBe("no-store");

    const nullOriginRes = await sendRawHttpRequest({
      port: defaultDenyServer.port,
      method: "POST",
      path: "/mcp",
      headers: {
        host: `127.0.0.1:${defaultDenyServer.port}`,
        origin: "null",
        "content-type": "application/json",
      },
      body: "{}",
    });
    expect(nullOriginRes.status).toBe(403);

    const allowlistServer = await startStreamableHttpMcpServer({
      host: "127.0.0.1",
      port: 0,
      gatewayUrl: "http://127.0.0.1:8787",
      allowedOrigins: ["https://trusted.example"],
    });
    cleanupCallbacks.push(() => allowlistServer.close());

    const blockedOtherOrigin = await sendRawHttpRequest({
      port: allowlistServer.port,
      method: "POST",
      path: "/mcp",
      headers: {
        host: `127.0.0.1:${allowlistServer.port}`,
        origin: "https://evil.example",
        "content-type": "application/json",
      },
      body: "{}",
    });
    expect(blockedOtherOrigin.status).toBe(403);

    const client = new Client({ name: "allowed-origin-client", version: "1.0.0" });
    const transport = new StreamableHTTPClientTransport(new URL(allowlistServer.mcpUrl), {
      requestInit: {
        headers: {
          Origin: "https://trusted.example",
        },
      },
    });
    await client.connect(transport);
    cleanupCallbacks.push(() => client.close());
    const { tools } = await client.listTools();
    expect(tools.length).toBeGreaterThan(0);
  });

  it("rejects request bodies exceeding maxBodyBytes with 413 Payload Too Large", async () => {
    const httpMcp = await startStreamableHttpMcpServer({
      host: "127.0.0.1",
      port: 0,
      maxBodyBytes: 256,
      gatewayUrl: "http://127.0.0.1:8787",
    });
    cleanupCallbacks.push(() => httpMcp.close());

    const oversizedPayload = JSON.stringify({ data: "x".repeat(512) });
    const contentLengthRes = await sendRawHttpRequest({
      port: httpMcp.port,
      method: "POST",
      path: "/mcp",
      headers: {
        host: `127.0.0.1:${httpMcp.port}`,
        "content-type": "application/json",
        "content-length": String(Buffer.byteLength(oversizedPayload)),
      },
      body: oversizedPayload,
    });
    expect(contentLengthRes.status).toBe(413);
    expect(contentLengthRes.headers["x-content-type-options"]).toBe("nosniff");
    expect(contentLengthRes.headers["cache-control"]).toBe("no-store");

    // Also enforce cap on chunked streaming requests without Content-Length
    const chunkedRes = await sendRawHttpRequest({
      port: httpMcp.port,
      method: "POST",
      path: "/mcp",
      headers: {
        host: `127.0.0.1:${httpMcp.port}`,
        "content-type": "application/json",
        "transfer-encoding": "chunked",
      },
      body: ["a".repeat(150), "b".repeat(150)],
    });
    expect(chunkedRes.status).toBe(413);
  });

  it("refuses non-loopback startup without MCP_HTTP_BEARER_TOKEN unless explicitly overridden", async () => {
    const prevToken = process.env["MCP_HTTP_BEARER_TOKEN"];
    const prevAllow = process.env["MCP_ALLOW_UNAUTHENTICATED_HTTP"];
    delete process.env["MCP_HTTP_BEARER_TOKEN"];
    delete process.env["MCP_ALLOW_UNAUTHENTICATED_HTTP"];
    cleanupCallbacks.push(async () => {
      if (prevToken !== undefined) process.env["MCP_HTTP_BEARER_TOKEN"] = prevToken;
      else delete process.env["MCP_HTTP_BEARER_TOKEN"];
      if (prevAllow !== undefined) process.env["MCP_ALLOW_UNAUTHENTICATED_HTTP"] = prevAllow;
      else delete process.env["MCP_ALLOW_UNAUTHENTICATED_HTTP"];
    });

    await expect(
      startStreamableHttpMcpServer({
        host: "0.0.0.0",
        port: 0,
        gatewayUrl: "http://127.0.0.1:8787",
      }),
    ).rejects.toThrow(/MCP_HTTP_BEARER_TOKEN/);

    const explicitOptIn = await startStreamableHttpMcpServer({
      host: "0.0.0.0",
      port: 0,
      allowUnauthenticatedHttp: true,
      gatewayUrl: "http://127.0.0.1:8787",
    });
    await explicitOptIn.close();
  });

  it("enforces constant-time Bearer token auth on /mcp when configured", async () => {
    const secretToken = "mcp-secret-token-0123456789abcdef";
    const httpMcp = await startStreamableHttpMcpServer({
      host: "0.0.0.0",
      port: 0,
      mcpAuthToken: secretToken,
      gatewayUrl: "http://127.0.0.1:8787",
    });
    cleanupCallbacks.push(() => httpMcp.close());

    const connectUrl = `http://127.0.0.1:${httpMcp.port}/mcp`;

    const missingAuth = await sendRawHttpRequest({
      port: httpMcp.port,
      method: "POST",
      path: "/mcp",
      headers: {
        host: `127.0.0.1:${httpMcp.port}`,
        "content-type": "application/json",
      },
      body: "{}",
    });
    expect(missingAuth.status).toBe(401);
    expect(missingAuth.headers["www-authenticate"]).toBe("Bearer");
    expect(missingAuth.headers["x-content-type-options"]).toBe("nosniff");
    expect(missingAuth.headers["cache-control"]).toBe("no-store");

    const wrongLengthToken = await sendRawHttpRequest({
      port: httpMcp.port,
      method: "POST",
      path: "/mcp",
      headers: {
        host: `127.0.0.1:${httpMcp.port}`,
        authorization: "Bearer short",
        "content-type": "application/json",
      },
      body: "{}",
    });
    expect(wrongLengthToken.status).toBe(401);

    const sameLengthWrongToken = await sendRawHttpRequest({
      port: httpMcp.port,
      method: "POST",
      path: "/mcp",
      headers: {
        host: `127.0.0.1:${httpMcp.port}`,
        authorization: `Bearer ${"x".repeat(secretToken.length)}`,
        "content-type": "application/json",
      },
      body: "{}",
    });
    expect(sameLengthWrongToken.status).toBe(401);

    const client = new Client({ name: "authed-mcp-client", version: "1.0.0" });
    const transport = new StreamableHTTPClientTransport(new URL(connectUrl), {
      requestInit: {
        headers: {
          Authorization: `Bearer ${secretToken}`,
        },
      },
    });
    await client.connect(transport);
    cleanupCallbacks.push(() => client.close());

    const { tools } = await client.listTools();
    expect(tools.map((t) => t.name)).toContain("swarm_search_knowledge");

    const validRawRes = await sendRawHttpRequest({
      port: httpMcp.port,
      method: "POST",
      path: "/mcp",
      headers: {
        host: `127.0.0.1:${httpMcp.port}`,
        authorization: `Bearer ${secretToken}`,
        accept: "application/json, text/event-stream",
        "content-type": "application/json",
      },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 1,
        method: "initialize",
        params: {
          protocolVersion: "2025-03-26",
          capabilities: {},
          clientInfo: { name: "raw-probe", version: "1.0.0" },
        },
      }),
    });
    expect(validRawRes.status).toBe(200);
    expect(validRawRes.headers["x-content-type-options"]).toBe("nosniff");
    expect(validRawRes.headers["cache-control"]).toBe("no-store");
  });

  it("loads API key from --api-key-file / HARMONY_API_KEY_FILE and warns on --api-key argv", () => {
    const dir = mkdtempSync(join(tmpdir(), "harmony-mcp-cli-"));
    cleanupCallbacks.push(async () => {
      rmSync(dir, { recursive: true, force: true });
    });

    const keyPath = join(dir, "api.key");
    writeFileSync(keyPath, "  file-secret-token-123\n", "utf8");

    const fileWarnings: string[] = [];
    const fromCliFile = resolveMcpCliOptions(
      ["--api-key-file", keyPath],
      {},
      (msg) => fileWarnings.push(msg),
    );
    expect(fromCliFile.apiKey).toBe("file-secret-token-123");
    expect(fileWarnings).toEqual([]);

    const envWarnings: string[] = [];
    const fromEnvFile = resolveMcpCliOptions(
      [],
      { HARMONY_API_KEY_FILE: keyPath },
      (msg) => envWarnings.push(msg),
    );
    expect(fromEnvFile.apiKey).toBe("file-secret-token-123");
    expect(envWarnings).toEqual([]);

    const emptyPath = join(dir, "empty.key");
    writeFileSync(emptyPath, "   \n", "utf8");
    const noopWarn = vi.fn();
    expect(() => resolveMcpCliOptions(["--api-key-file", emptyPath], {}, noopWarn)).toThrow(
      /empty/,
    );
    expect(() =>
      resolveMcpCliOptions(["--api-key-file", join(dir, "missing.key")], {}, noopWarn),
    ).toThrow();

    const argvWarnings: string[] = [];
    const fromArgv = resolveMcpCliOptions(
      ["--api-key", "raw-argv-secret"],
      {},
      (msg) => argvWarnings.push(msg),
    );
    expect(fromArgv.apiKey).toBe("raw-argv-secret");
    expect(argvWarnings.some((w) => w.includes("--api-key-file"))).toBe(true);
  });
});