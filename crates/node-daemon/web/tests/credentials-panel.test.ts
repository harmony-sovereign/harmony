import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  buildCredentialsEnvText,
  buildCredentialsJsonText,
  CredentialsController,
} from "../src/dashboard/credentials-panel.js";
import { apiRotateToken, getAuthToken, setAuthToken } from "../src/shared/api-client.js";
import type { RevealedCredentialsResponse, SwarmStatus } from "../src/shared/types.js";

function mountCredentialsDom(): void {
  const html = readFileSync(resolve(process.cwd(), "dashboard/index.html"), "utf8");
  const parsed = new DOMParser().parseFromString(html, "text/html");
  document.body.innerHTML = "";
  const drawer = parsed.getElementById("credentials-drawer");
  const openBtn = parsed.getElementById("open-credentials");
  const revealOverlay = parsed.getElementById("credentials-reveal-overlay");
  if (!drawer || !openBtn || !revealOverlay) {
    throw new Error("Expected credentials DOM elements in dashboard/index.html");
  }
  document.body.appendChild(openBtn);
  document.body.appendChild(drawer);
  document.body.appendChild(revealOverlay);
}

function makeStatus(overrides: Partial<SwarmStatus> = {}): SwarmStatus {
  return {
    peer_id: "peer-gateway-0001",
    known_peers: 1,
    mesh_peers: 1,
    model_count: 1,
    total_layers: 28,
    models: ["qwen2.5"],
    verified_tokens_total: 0,
    requests_total: 0,
    failovers_total: 0,
    active_kv_sessions: 0,
    tokens_per_second: 0,
    kv_quant_mode: "turboquant",
    kv_compression_ratio: 4.8,
    kv_saved_bytes: 0,
    cache_hit: "none",
    early_exit_layer: null,
    active_adapter: null,
    rag_route_peers: [],
    rag_silos: 0,
    indexed_documents: 0,
    indexed_chunks: 0,
    rag_route_top_peers: 3,
    rag_max_context_tokens: 1500,
    cluster_auth_enabled: true,
    api_auth_enabled: true,
    allowed_peers_count: 0,
    audit_rate: 0.05,
    queue_tier: "consumer",
    status_generated_unix_ms: 1730000000000,
    layer_coverage: { covered_layers: 28, coverage_ratio: 1 },
    stages: [],
    local_model: null,
    peers: [],
    credentials: {
      api_auth_enabled: true,
      masked_token: "••••••••1234",
      token_last4: "1234",
      credentials_revealed: false,
      pending_ui_reveal: true,
      peer_id: "peer-gateway-0001",
      join_host: "192.168.1.50:7777",
      has_cluster_secret: true,
      gateway_url: "http://127.0.0.1:8787",
    },
    ...overrides,
  };
}


describe("CredentialsController (One-Time Reveal, Downloads & Regeneration)", () => {
  beforeEach(() => {
    localStorage.clear();
    sessionStorage.clear();
    mountCredentialsDom();
    vi.restoreAllMocks();
  });

  it("reveals newly generated credentials once, downloads .env/.json, clears plaintext on ack, and rotates keys", async () => {
    const clusterSecret = "b".repeat(64);
    const initialCreds: RevealedCredentialsResponse = {
      api_key: "a".repeat(60) + "1234",
      masked_token: "••••••••1234",
      token_last4: "1234",
      cluster_secret: clusterSecret,
      join_uri: "swarm://peer-gateway-0001@192.168.1.50:7777?token=" + clusterSecret,
      peer_id: "peer-gateway-0001",
      gateway_url: "http://127.0.0.1:8787",
      pending_ui_reveal: true,
    };
    const rotatedCreds: RevealedCredentialsResponse = {
      api_key: "c".repeat(60) + "9876",
      masked_token: "••••••••9876",
      token_last4: "9876",
      cluster_secret: null,
      join_uri: null,
      peer_id: "peer-gateway-0001",
      gateway_url: "http://127.0.0.1:8787",
      pending_ui_reveal: true,
    };

    const revealMock = vi.fn().mockResolvedValue(initialCreds);
    const ackMock = vi.fn().mockResolvedValue({ acknowledged: true });
    const rotateMock = vi.fn().mockResolvedValue(rotatedCreds);

    const createObjectURL = vi.fn(() => "blob:harmony-test");
    const revokeObjectURL = vi.fn();
    vi.stubGlobal("URL", { createObjectURL, revokeObjectURL });
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});

    setAuthToken(initialCreds.api_key);
    const controller = new CredentialsController({
      revealCredentials: revealMock,
      ackCredentials: ackMock,
      rotateToken: rotateMock,
    });

    controller.updateFromStatus(makeStatus());
    await vi.waitFor(() => {
      expect(controller.isRevealOpen()).toBe(true);
    });
    expect(revealMock).toHaveBeenCalledTimes(1);

    const tokenInput = document.getElementById("reveal-api-token") as HTMLInputElement;
    const clusterInput = document.getElementById("reveal-cluster-secret") as HTMLInputElement;
    const joinInput = document.getElementById("reveal-join-uri") as HTMLInputElement;
    expect(tokenInput.type).toBe("password");
    expect(tokenInput.value).toBe(initialCreds.api_key);
    expect(clusterInput.type).toBe("password");
    expect(clusterInput.value).toBe(clusterSecret);
    expect(joinInput.value).toBe(initialCreds.join_uri);

    (document.getElementById("reveal-api-token-toggle") as HTMLButtonElement).click();
    expect(tokenInput.type).toBe("text");
    (document.getElementById("reveal-cluster-secret-toggle") as HTMLButtonElement).click();
    expect(clusterInput.type).toBe("text");
    (document.getElementById("reveal-join-uri-toggle") as HTMLButtonElement).click();
    expect(joinInput.type).toBe("text");

    (document.getElementById("reveal-download-env") as HTMLButtonElement).click();
    (document.getElementById("reveal-download-json") as HTMLButtonElement).click();
    expect(createObjectURL).toHaveBeenCalledTimes(2);
    const envText = buildCredentialsEnvText(initialCreds);
    expect(envText).toContain(`HARMONY_API_KEY=${initialCreds.api_key}`);
    expect(envText).toContain(`HARMONY_GATEWAY_URL=${initialCreds.gateway_url}`);
    expect(envText).toContain(`HARMONY_CLUSTER_SECRET=${clusterSecret}`);
    expect(envText).toContain(`HARMONY_JOIN_URI=${initialCreds.join_uri}`);
    const jsonParsed = JSON.parse(buildCredentialsJsonText(initialCreds, "2026-12-10T00:00:00Z"));
    expect(jsonParsed.api_key).toBe(initialCreds.api_key);
    expect(jsonParsed.cluster_secret).toBe(clusterSecret);
    expect(jsonParsed.join_uri).toBe(initialCreds.join_uri);
    expect(jsonParsed.peer_id).toBe("peer-gateway-0001");

    (document.getElementById("reveal-ack-btn") as HTMLButtonElement).click();
    await vi.waitFor(() => {
      expect(controller.isRevealOpen()).toBe(false);
    });
    expect(ackMock).toHaveBeenCalledTimes(1);
    expect(controller.hasPlaintextInMemory()).toBe(false);
    expect(tokenInput.value).toBe("");
    expect(clusterInput.value).toBe("");
    expect(joinInput.value).toBe("");

    expect(document.getElementById("cred-masked-token")?.textContent).toBe("••••••••1234");
    expect(document.getElementById("cred-peer-id")?.textContent).toBe("peer-gateway-0001");
    expect(document.getElementById("cred-join-host")?.textContent).toBe("192.168.1.50:7777");

    (document.getElementById("cred-regenerate-btn") as HTMLButtonElement).click();
    expect((document.getElementById("cred-rotate-confirm") as HTMLElement).hidden).toBe(false);
    (document.getElementById("cred-rotate-confirm-btn") as HTMLButtonElement).click();

    await vi.waitFor(() => {
      expect(controller.isRevealOpen()).toBe(true);
    });
    expect(rotateMock).toHaveBeenCalledTimes(1);
    expect(getAuthToken()).toBe(rotatedCreds.api_key);
    expect(tokenInput.value).toBe(rotatedCreds.api_key);
    expect(clusterInput.value).toBe("");
    expect(joinInput.value).toBe("");
    expect((document.getElementById("reveal-cluster-secret-group") as HTMLElement).hidden).toBe(true);
    expect((document.getElementById("reveal-join-uri-group") as HTMLElement).hidden).toBe(true);
    expect(document.getElementById("cred-masked-token")?.textContent).toBe("••••••••9876");
  });

  it("apiRotateToken sends X-Harmony-Action: rotate-token and Bearer auth header", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          api_key: "d".repeat(64),
          masked_token: "••••••••dddd",
          token_last4: "dddd",
          cluster_secret: null,
          join_uri: null,
          peer_id: "peer-gateway-0001",
          gateway_url: "http://127.0.0.1:8787",
          pending_ui_reveal: true,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );
    vi.stubGlobal("fetch", fetchMock);
    setAuthToken("old-bearer-token");

    const rotated = await apiRotateToken();
    expect(rotated.cluster_secret).toBeNull();
    expect(rotated.join_uri).toBeNull();
    expect(fetchMock).toHaveBeenCalledWith(
      "/v1/swarm/token/rotate",
      expect.objectContaining({
        method: "POST",
        headers: {
          Accept: "application/json",
          "X-Harmony-Action": "rotate-token",
          Authorization: "Bearer old-bearer-token",
        },
      }),
    );
  });
});
