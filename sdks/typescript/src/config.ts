export interface DiscoveredGatewayConfig {
  gatewayUrl?: string;
  apiKey?: string;
}

interface NodeProcessLike {
  env?: Record<string, string | undefined>;
  getBuiltinModule?: (id: string) => unknown;
}

interface NodeFsLike {
  readFileSync(path: string, encoding: "utf8"): string;
}

interface NodeOsLike {
  homedir(): string;
}

interface NodePathLike {
  join(...paths: string[]): string;
}

function getNodeProcess(): NodeProcessLike | undefined {
  return (globalThis as { process?: NodeProcessLike }).process;
}

export function getEnvVar(name: string): string | undefined {
  const val = getNodeProcess()?.env?.[name];
  if (typeof val !== "string") {
    return undefined;
  }
  const trimmed = val.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

export function isTruthyEnv(name: string): boolean {
  const val = getEnvVar(name)?.toLowerCase();
  return val === "1" || val === "true" || val === "yes";
}

const PLACEHOLDER_SECRETS = new Set([
  "your_api_key_here",
  "your-api-key-here",
  "replace_me",
  "replace-me",
  "placeholder",
  "todo",
]);

export function isPlaceholderSecret(raw: string): boolean {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return true;
  }
  const lower = trimmed.toLowerCase();
  return (
    PLACEHOLDER_SECRETS.has(lower) ||
    lower.startsWith("change-me") ||
    lower.startsWith("changeme")
  );
}

function isIpv4Loopback(host: string): boolean {
  const parts = host.split(".");
  if (parts.length !== 4) {
    return false;
  }
  const octets: number[] = [];
  for (const part of parts) {
    if (!/^\d{1,3}$/.test(part)) {
      return false;
    }
    const num = Number(part);
    if (!Number.isInteger(num) || num < 0 || num > 255) {
      return false;
    }
    octets.push(num);
  }
  return octets[0] === 127;
}

/**
 * Returns `true` when `host` is a loopback hostname or IP (`localhost`, `127.0.0.0/8`, `::1`, `[::1]`, or `::ffff:127.0.0.0/8`).
 */
export function isLoopbackHost(host: string): boolean {
  let normalized = host.trim().toLowerCase();
  if (!normalized) {
    return false;
  }
  if (normalized.endsWith(".")) {
    normalized = normalized.slice(0, -1);
  }
  if (normalized.startsWith("[") && normalized.endsWith("]")) {
    normalized = normalized.slice(1, -1);
  }
  if (
    normalized === "localhost" ||
    normalized === "::1" ||
    normalized === "0:0:0:0:0:0:0:1"
  ) {
    return true;
  }
  if (normalized.startsWith("::ffff:")) {
    const mapped = normalized.slice("::ffff:".length);
    if (isIpv4Loopback(mapped)) {
      return true;
    }
    const hexMatch = /^([0-9a-f]{1,4}):([0-9a-f]{1,4})$/.exec(mapped);
    if (hexMatch && hexMatch[1]) {
      const hi = parseInt(hexMatch[1], 16);
      if ((hi >> 8) === 0x7f) {
        return true;
      }
    }
  }
  return isIpv4Loopback(normalized);
}

export function normalizeGatewayUrl(listenAddr: string): string {
  const trimmed = listenAddr.trim().replace(/\/+$/, "");
  if (!trimmed) {
    return "http://127.0.0.1:8787";
  }
  const withScheme =
    trimmed.startsWith("http://") || trimmed.startsWith("https://")
      ? trimmed
      : `http://${trimmed}`;
  try {
    const parsed = new URL(withScheme);
    if (parsed.hostname === "0.0.0.0" || parsed.hostname === "::" || parsed.hostname === "[::]") {
      parsed.hostname = "127.0.0.1";
    }
    return parsed.origin;
  } catch {
    return withScheme.replace("://0.0.0.0:", "://127.0.0.1:").replace("://[::]:", "://127.0.0.1:");
  }
}

function stripTomlCommentAndQuotes(rawValue: string): string {
  let inDouble = false;
  let inSingle = false;
  let escaped = false;
  let endIdx = rawValue.length;
  for (let i = 0; i < rawValue.length; i += 1) {
    const ch = rawValue[i];
    if (escaped) {
      escaped = false;
      continue;
    }
    if (inDouble && ch === "\\") {
      escaped = true;
      continue;
    }
    if (!inSingle && ch === '"') {
      inDouble = !inDouble;
      continue;
    }
    if (!inDouble && ch === "'") {
      inSingle = !inSingle;
      continue;
    }
    if (!inDouble && !inSingle && ch === "#") {
      endIdx = i;
      break;
    }
  }
  const value = rawValue.slice(0, endIdx).trim();
  if (
    (value.startsWith('"') && value.endsWith('"')) ||
    (value.startsWith("'") && value.endsWith("'"))
  ) {
    return value.slice(1, -1).trim();
  }
  return value;
}

function parseSwarmConfigTomlInternal(raw: string): {
  isGateway: boolean;
  config: DiscoveredGatewayConfig;
} {
  let currentSection = "";
  let role: string | undefined;
  let httpListenAddr: string | undefined;
  let apiKey: string | undefined;

  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) {
      continue;
    }
    if (trimmed.startsWith("[") && trimmed.endsWith("]")) {
      currentSection = trimmed.slice(1, -1).trim();
      continue;
    }
    if (currentSection !== "") {
      continue;
    }
    const eqIdx = trimmed.indexOf("=");
    if (eqIdx === -1) {
      continue;
    }
    const key = trimmed.slice(0, eqIdx).trim();
    const val = stripTomlCommentAndQuotes(trimmed.slice(eqIdx + 1));
    if (key === "role") {
      role = val;
    } else if (key === "http_listen_addr") {
      httpListenAddr = val;
    } else if (key === "api_key" && !isPlaceholderSecret(val)) {
      apiKey = val;
    }
  }

  if (role === "worker_only") {
    return { isGateway: false, config: {} };
  }
  if (role !== "gateway_worker" && role !== "gateway_only") {
    return { isGateway: false, config: {} };
  }
  if (!httpListenAddr) {
    return { isGateway: true, config: apiKey ? { apiKey } : {} };
  }
  return {
    isGateway: true,
    config: {
      gatewayUrl: normalizeGatewayUrl(httpListenAddr),
      ...(apiKey ? { apiKey } : {}),
    },
  };
}

/**
 * Parse root `config.toml` fields (`role`, `http_listen_addr`, optional `api_key`).
 * Secondary/worker-only profiles (`role = "worker_only"`) expose no HTTP gateway.
 */
export function parseSwarmConfigToml(raw: string): DiscoveredGatewayConfig {
  return parseSwarmConfigTomlInternal(raw).config;
}

/**
 * Parse `"api_token"` from `<dataDir>/node-profile.json`, ignoring empty or placeholder values.
 */
export function parseNodeProfileApiToken(raw: string): string | undefined {
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return undefined;
    }
    const token = (parsed as Record<string, unknown>)["api_token"];
    if (typeof token !== "string") {
      return undefined;
    }
    const trimmed = token.trim();
    if (isPlaceholderSecret(trimmed)) {
      return undefined;
    }
    return trimmed;
  } catch {
    return undefined;
  }
}

/**
 * Discover an active gateway URL and optional API key strictly from the root
 * `<dataDir>/config.toml` and `<dataDir>/node-profile.json` (`api_token`)
 * (default `~/.harmony`), ignoring isolated secondary worker directories under
 * `~/.harmony/nodes/port-*`.
 */
export function discoverGatewayFromConfig(dataDir?: string): DiscoveredGatewayConfig {
  const proc = getNodeProcess();
  if (!proc?.getBuiltinModule) {
    return {};
  }
  try {
    const fs = proc.getBuiltinModule("node:fs") as NodeFsLike | undefined;
    const os = proc.getBuiltinModule("node:os") as NodeOsLike | undefined;
    const path = proc.getBuiltinModule("node:path") as NodePathLike | undefined;
    if (!fs || !os || !path) {
      return {};
    }
    const rootDir =
      dataDir?.trim() ||
      getEnvVar("HARMONY_DATA_DIR") ||
      path.join(os.homedir(), ".harmony");

    let config: DiscoveredGatewayConfig = {};
    let hasConfigToml = false;
    let isGateway = false;
    try {
      const raw = fs.readFileSync(path.join(rootDir, "config.toml"), "utf8");
      hasConfigToml = true;
      const parsed = parseSwarmConfigTomlInternal(raw);
      isGateway = parsed.isGateway;
      config = parsed.config;
    } catch (err) {
      if ((err as { code?: string } | null)?.code !== "ENOENT") {
        return {};
      }
    }

    if (hasConfigToml && !isGateway) {
      return {};
    }

    if (!config.apiKey) {
      try {
        const rawProfile = fs.readFileSync(path.join(rootDir, "node-profile.json"), "utf8");
        const profileToken = parseNodeProfileApiToken(rawProfile);
        if (profileToken) {
          config = { ...config, apiKey: profileToken };
        }
      } catch {
        // node-profile.json absent or unreadable
      }
    }

    return config;
  } catch {
    return {};
  }
}
