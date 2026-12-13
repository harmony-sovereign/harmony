import {
  discoverGatewayFromConfig,
  getEnvVar,
  isLoopbackHost,
  isTruthyEnv,
} from "./config.js";
import {
  AuthenticationError,
  GatewayUnavailableError,
  HarmonySovereignError,
  RateLimitError,
} from "./errors.js";
import type { HarmonySovereignClientOptions } from "./types.js";

const RETRYABLE_STATUS_CODES = new Set([429, 502, 503, 504]);
const MAX_FETCH_KEEPALIVE_BODY_BYTES = 64 * 1024;
const textEncoder = new TextEncoder();

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal?.reason ?? new DOMException("Aborted", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

async function extractErrorMessage(response: Response): Promise<{ message: string; code?: string }> {
  try {
    const text = await response.text();
    if (!text) {
      return { message: `HTTP ${response.status} ${response.statusText}` };
    }
    const parsed: unknown = JSON.parse(text);
    if (parsed && typeof parsed === "object" && "error" in parsed) {
      const errObj = (parsed as { error?: { message?: unknown; code?: unknown } }).error;
      const msg =
        typeof errObj?.message === "string"
          ? errObj.message
          : `HTTP ${response.status} ${response.statusText}`;
      const code = typeof errObj?.code === "string" ? errObj.code : undefined;
      return { message: msg, code };
    }
    return { message: text };
  } catch {
    return { message: `HTTP ${response.status} ${response.statusText}` };
  }
}

function validateTransportSecurity(
  baseUrl: string,
  apiKey: string | undefined,
  allowInsecureHttp: boolean,
): void {
  let parsed: URL;
  try {
    parsed = new URL(baseUrl);
  } catch (cause) {
    throw new HarmonySovereignError(`Invalid Harmony Sovereign gateway URL: ${baseUrl}`, {
      code: "invalid_gateway_url",
      cause,
    });
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new HarmonySovereignError(
      `Unsupported gateway URL scheme "${parsed.protocol}"; expected http:// or https://`,
      { code: "invalid_gateway_url" },
    );
  }
  if (!apiKey || parsed.protocol !== "http:") {
    return;
  }
  if (isLoopbackHost(parsed.hostname)) {
    return;
  }
  if (!allowInsecureHttp) {
    throw new HarmonySovereignError(
      `Refusing to send Bearer apiKey over cleartext http:// to non-loopback host "${parsed.hostname}". ` +
        `Use https:// or pass allowInsecureHttp: true (or set HARMONY_ALLOW_INSECURE_HTTP=1) to override.`,
      { code: "insecure_http_bearer" },
    );
  }
  console.warn(
    `[@harmony-sovereign/sdk] WARNING: Sending Bearer apiKey over cleartext http:// to non-loopback host "${parsed.hostname}" because allowInsecureHttp is enabled.`,
  );
}

export class HttpTransport {
  public readonly baseUrl: string;
  private readonly apiKey?: string;
  private readonly timeoutMs: number;
  private readonly maxRetries: number;
  private readonly retryBaseDelayMs: number;
  private readonly keepAlive: boolean;
  private readonly fetchImpl: typeof globalThis.fetch;

  constructor(options: HarmonySovereignClientOptions = {}) {
    const explicitUrl = options.baseUrl?.trim();
    const envUrl =
      getEnvVar("HARMONY_URL") ??
      getEnvVar("HARMONY_GATEWAY_URL");
    const discovered =
      !explicitUrl && !envUrl ? discoverGatewayFromConfig(options.dataDir) : {};
    const resolvedBaseUrl =
      explicitUrl || envUrl || discovered.gatewayUrl || "http://127.0.0.1:8787";
    this.baseUrl = resolvedBaseUrl.replace(/\/+$/, "");
    this.apiKey =
      options.apiKey?.trim() ||
      getEnvVar("HARMONY_API_KEY") ||
      discovered.apiKey ||
      undefined;
    const allowInsecureHttp =
      options.allowInsecureHttp ?? isTruthyEnv("HARMONY_ALLOW_INSECURE_HTTP");
    validateTransportSecurity(this.baseUrl, this.apiKey, allowInsecureHttp);
    this.timeoutMs = options.timeoutMs ?? 30_000;
    this.maxRetries = options.maxRetries ?? 2;
    this.retryBaseDelayMs = options.retryBaseDelayMs ?? 200;
    this.keepAlive = options.keepAlive ?? true;
    this.fetchImpl = options.fetch ?? globalThis.fetch.bind(globalThis);
  }

  public async request(
    path: string,
    init: {
      method: "GET" | "POST" | "DELETE";
      body?: unknown;
      accept?: string;
      signal?: AbortSignal;
      stream?: boolean;
    },
  ): Promise<Response> {
    const url = `${this.baseUrl}${path}`;
    const headers: Record<string, string> = {
      Accept: init.accept ?? "application/json",
    };
    if (this.apiKey) {
      headers["Authorization"] = `Bearer ${this.apiKey}`;
    }
    let serializedBody: string | undefined;
    let bodyBytes = 0;
    if (init.body !== undefined) {
      headers["Content-Type"] = "application/json";
      serializedBody = JSON.stringify(init.body);
      bodyBytes = textEncoder.encode(serializedBody).byteLength;
    }
    const useKeepAlive =
      this.keepAlive && !init.stream && bodyBytes <= MAX_FETCH_KEEPALIVE_BODY_BYTES;

    let attempt = 0;
    while (true) {
      if (init.signal?.aborted) {
        throw init.signal.reason ?? new DOMException("Aborted", "AbortError");
      }

      const timeoutController = new AbortController();
      const timeoutId = init.stream
        ? undefined
        : setTimeout(() => timeoutController.abort(), this.timeoutMs);
      const combinedSignal = init.signal
        ? AbortSignal.any([init.signal, timeoutController.signal])
        : timeoutController.signal;

      let response: Response;
      try {
        response = await this.fetchImpl(url, {
          method: init.method,
          headers,
          body: serializedBody,
          keepalive: useKeepAlive,
          signal: combinedSignal,
        });
      } catch (cause) {
        if (timeoutId !== undefined) {
          clearTimeout(timeoutId);
        }
        if (init.signal?.aborted) {
          throw init.signal.reason ?? cause;
        }
        if (attempt < this.maxRetries) {
          const delay = this.retryBaseDelayMs * 2 ** attempt;
          attempt += 1;
          await sleep(delay, init.signal);
          continue;
        }
        throw new GatewayUnavailableError(`Failed to reach Harmony Sovereign gateway at ${url}`, {
          cause,
        });
      }

      if (timeoutId !== undefined) {
        clearTimeout(timeoutId);
      }

      if (response.ok) {
        return response;
      }

      if (RETRYABLE_STATUS_CODES.has(response.status) && attempt < this.maxRetries) {
        await response.body?.cancel();
        const delay = this.retryBaseDelayMs * 2 ** attempt;
        attempt += 1;
        await sleep(delay, init.signal);
        continue;
      }

      const { message, code } = await extractErrorMessage(response);
      if (response.status === 401 || response.status === 403) {
        throw new AuthenticationError(message, { statusCode: response.status, code });
      }
      if (response.status === 429) {
        throw new RateLimitError(message, { statusCode: 429, code });
      }
      if (response.status >= 500) {
        throw new GatewayUnavailableError(message, { statusCode: response.status, code });
      }
      throw new HarmonySovereignError(message, { statusCode: response.status, code });
    }
  }
}
