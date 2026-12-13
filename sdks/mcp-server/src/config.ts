import { homedir } from "node:os";
import { join } from "node:path";
import {
  discoverGatewayFromConfig as sdkDiscoverGatewayFromConfig,
  type DiscoveredGatewayConfig,
} from "@harmony-sovereign/sdk";

/**
 * Resolve the root Harmony Sovereign data directory (`dataDir` -> `HARMONY_DATA_DIR` -> `~/.harmony`).
 */
export function resolveRootDataDir(dataDir?: string): string {
  const explicit = dataDir?.trim();
  if (explicit) {
    return explicit;
  }
  const envDir = process.env["HARMONY_DATA_DIR"]?.trim();
  if (envDir) {
    return envDir;
  }
  return join(homedir(), ".harmony");
}

/**
 * Read strictly `<rootDataDir>/config.toml` and `<rootDataDir>/node-profile.json`
 * (`api_token`), ignoring `<rootDataDir>/nodes/port-*`, to resolve the active Gateway
 * HTTP endpoint and optional Bearer token.
 */
export function discoverGatewayFromConfig(dataDir?: string): DiscoveredGatewayConfig {
  return sdkDiscoverGatewayFromConfig(resolveRootDataDir(dataDir));
}
