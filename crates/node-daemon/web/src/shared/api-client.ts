import type {
  A2aAgentCard,
  A2aTaskRequest,
  A2aTaskResponse,
  ChatMessage,
  CredentialsAckResponse,
  DeepResearchRequest,
  DocumentDeleteResponse,
  DocumentIngestResponse,
  DocumentListResponse,
  ModelListResponse,
  NodeHealthStatus,
  RagQueryRequest,
  RagQueryResponse,
  ResourcePreset,
  RevealedCredentialsResponse,
  SaveProfileRequest,
  SetupRecommendation,
  StageInfo,
  SwarmStatus,
  WorkloadKind,
} from "./types.js";

const LEGACY_SESSION_TOKEN_KEY = "harmony.dashboard.token";

export function getAuthTokenStorageKey(): string {
  const port = typeof window !== "undefined" ? window.location?.port : "";
  return `harmony_api_token_${port || "default"}`;
}

export class ApiError extends Error {
  public readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function mustGetElementById<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) {
    throw new Error(`Expected DOM element #${id}`);
  }
  return el as T;
}

export function normalizeHealthStatus(status: StageInfo["status"] | string | undefined): NodeHealthStatus {
  const upper = String(status ?? "HEALTHY").toUpperCase();
  if (upper === "QUARANTINED") return "QUARANTINED";
  if (upper === "DEGRADED") return "DEGRADED";
  return "HEALTHY";
}

export function getAuthToken(): string {
  const key = getAuthTokenStorageKey();
  try {
    const token = localStorage.getItem(key);
    if (token) return token;
  } catch {
    // Ignore storage access errors
  }
  try {
    const legacy = sessionStorage.getItem(LEGACY_SESSION_TOKEN_KEY);
    if (legacy) {
      try {
        localStorage.setItem(key, legacy);
        sessionStorage.removeItem(LEGACY_SESSION_TOKEN_KEY);
      } catch {
        // Ignore migration errors
      }
      return legacy;
    }
  } catch {
    // Ignore storage access errors
  }
  return "";
}

export function setAuthToken(token: string): void {
  const trimmed = token.trim();
  const key = getAuthTokenStorageKey();
  try {
    if (!trimmed) localStorage.removeItem(key);
    else localStorage.setItem(key, trimmed);
  } catch {
    // Ignore storage quota / private browsing errors
  }
  try {
    sessionStorage.removeItem(LEGACY_SESSION_TOKEN_KEY);
  } catch {
    // Ignore storage access errors
  }
}

export function authHeaders(extra: HeadersInit = {}): Record<string, string> {
  const headers: Record<string, string> = {};
  if (extra instanceof Headers) {
    extra.forEach((value, key) => {
      headers[key] = value;
    });
  } else if (Array.isArray(extra)) {
    for (const [key, value] of extra) {
      headers[key] = value;
    }
  } else {
    Object.assign(headers, extra);
  }
  const token = getAuthToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  return headers;
}

export function apiFetch(url: string, options: RequestInit = {}): Promise<Response> {
  return fetch(url, {
    ...options,
    headers: authHeaders(options.headers),
  });
}

export async function fetchJson<T>(url: string, options: RequestInit = {}): Promise<T> {
  const extraHeaders = authHeaders(options.headers);
  const res = await apiFetch(url, {
    ...options,
    headers: { Accept: "application/json", ...extraHeaders },
  });
  if (!res.ok) {
    const errBody = (await res.json().catch(() => ({}))) as { error?: { message?: string } };
    throw new ApiError(errBody.error?.message ?? `${url} failed (${res.status})`, res.status);
  }
  return (await res.json()) as T;
}

export async function fetchText(url: string, accept = "text/plain"): Promise<string> {
  const res = await apiFetch(url, {
    headers: { Accept: accept },
  });
  if (!res.ok) {
    throw new ApiError(`${url} failed (${res.status})`, res.status);
  }
  return res.text();
}

export async function readSse<T>(response: Response, onEvent: (ev: T) => void): Promise<void> {
  if (!response.body) return;
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const frames = buf.split(/\r?\n\r?\n/);
    buf = frames.pop() ?? "";
    for (const frame of frames) {
      for (const line of frame.split(/\r?\n/)) {
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (!payload || payload === "[DONE]") continue;
        onEvent(JSON.parse(payload) as T);
      }
    }
  }
}

export function apiGetModels(): Promise<ModelListResponse> {
  return fetchJson<ModelListResponse>("/v1/models");
}

export function apiGetStatus(): Promise<SwarmStatus> {
  return fetchJson<SwarmStatus>("/v1/swarm/status?format=json");
}

export async function apiVerifyTokenWithStatus(token: string): Promise<SwarmStatus> {
  const trimmed = token.trim();
  const res = await fetch("/v1/swarm/status?format=json", {
    headers: {
      Accept: "application/json",
      Authorization: `Bearer ${trimmed}`,
    },
  });
  if (!res.ok) {
    const errBody = (await res.json().catch(() => ({}))) as { error?: { message?: string } };
    throw new ApiError(
      errBody.error?.message ?? `/v1/swarm/status?format=json failed (${res.status})`,
      res.status,
    );
  }
  return (await res.json()) as SwarmStatus;
}

export function apiGetMetrics(): Promise<string> {
  return fetchText("/metrics?format=prom", "text/plain");
}

export function apiRevealCredentials(): Promise<RevealedCredentialsResponse> {
  return fetchJson<RevealedCredentialsResponse>("/v1/swarm/credentials/reveal", {
    method: "POST",
  });
}

export function apiAckCredentials(): Promise<CredentialsAckResponse> {
  return fetchJson<CredentialsAckResponse>("/v1/swarm/credentials/ack", {
    method: "POST",
  });
}

export function apiRotateToken(): Promise<RevealedCredentialsResponse> {
  return fetchJson<RevealedCredentialsResponse>("/v1/swarm/token/rotate", {
    method: "POST",
    headers: { "X-Harmony-Action": "rotate-token" },
  });
}

export function apiGetRecommendation(params?: {
  workload?: WorkloadKind;
  preset?: ResourcePreset;
}): Promise<SetupRecommendation> {
  const qs = new URLSearchParams();
  if (params?.workload) qs.set("workload", params.workload);
  if (params?.preset) qs.set("preset", params.preset);
  const suffix = qs.toString();
  return fetchJson<SetupRecommendation>(
    suffix ? `/v1/swarm/recommend?${suffix}` : "/v1/swarm/recommend",
  );
}

export function apiSaveProfile(payload: SaveProfileRequest): Promise<SetupRecommendation> {
  return fetchJson<SetupRecommendation>("/v1/swarm/profile", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function apiListDocuments(): Promise<DocumentListResponse> {
  return fetchJson<DocumentListResponse>("/v1/rag/documents");
}

export function apiUploadDocumentFile(file: File): Promise<DocumentIngestResponse> {
  const fd = new FormData();
  fd.append("file", file, file.name);
  return fetchJson<DocumentIngestResponse>("/v1/rag/documents", { method: "POST", body: fd });
}

export function apiIngestDocumentJson(params: {
  filename: string;
  content: string;
  tags: string[];
}): Promise<DocumentIngestResponse> {
  return fetchJson<DocumentIngestResponse>("/v1/rag/documents", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
}

export function apiDeleteDocument(id: string): Promise<DocumentDeleteResponse> {
  return fetchJson<DocumentDeleteResponse>(`/v1/rag/documents/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
}

export function apiRagQuery(params: RagQueryRequest, signal?: AbortSignal): Promise<RagQueryResponse> {
  const payload: RagQueryRequest = { query: params.query, top_k: params.top_k ?? 5 };
  if (Array.isArray(params.document_ids) && params.document_ids.length > 0) {
    payload.document_ids = params.document_ids;
  }
  return fetchJson<RagQueryResponse>("/v1/rag/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify(payload),
  });
}

export interface ChatCompletionRequest {
  model: string;
  stream: boolean;
  max_tokens: number;
  repetition_penalty: number;
  rag?: boolean;
  messages: ChatMessage[];
}

export function apiChatCompletion(
  body: ChatCompletionRequest,
  signal?: AbortSignal,
): Promise<Response> {
  return apiFetch("/v1/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify(body),
  });
}

export function apiChatStream(
  body: ChatCompletionRequest,
  signal?: AbortSignal,
): Promise<Response> {
  return apiChatCompletion(body, signal);
}

export function apiDeepResearchStream(params: DeepResearchRequest, signal?: AbortSignal): Promise<Response> {
  const payload: DeepResearchRequest = {
    query: params.query,
    max_iterations: params.max_iterations ?? 3,
    stream: true,
  };
  if (Array.isArray(params.document_ids) && params.document_ids.length > 0) {
    payload.document_ids = params.document_ids;
  }
  return apiFetch("/v1/research/deep", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    signal,
    body: JSON.stringify(payload),
  });
}

export function apiGetAgentCard(): Promise<A2aAgentCard> {
  return fetchJson<A2aAgentCard>("/.well-known/agent.json");
}

export function apiCreateA2aTask(
  params: A2aTaskRequest,
  signal?: AbortSignal,
): Promise<A2aTaskResponse> {
  return fetchJson<A2aTaskResponse>("/v1/a2a/tasks", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify(params),
  });
}

export function apiGetA2aTask(id: string, signal?: AbortSignal): Promise<A2aTaskResponse> {
  return fetchJson<A2aTaskResponse>(`/v1/a2a/tasks/${encodeURIComponent(id)}`, {
    signal,
  });
}

export class ExponentialBackoffPoller {
  private timerId: ReturnType<typeof setTimeout> | null = null;
  private failureCount = 0;
  private paused = false;
  private baseIntervalMs: number;
  private readonly maxBackoffMs: number;

  constructor(
    private readonly onPoll: () => Promise<void>,
    private readonly onStatusChange: (live: boolean, detail: string) => void,
    private readonly onUnauthorized?: () => void,
    baseIntervalMs = 1500,
    maxBackoffMs = 15000,
  ) {
    this.baseIntervalMs = baseIntervalMs;
    this.maxBackoffMs = maxBackoffMs;
  }

  public isPaused(): boolean {
    return this.paused;
  }

  public getFailureCount(): number {
    return this.failureCount;
  }

  public nextDelayMs(): number {
    if (this.failureCount === 0) return this.baseIntervalMs;
    return Math.min(this.maxBackoffMs, this.baseIntervalMs * Math.pow(2, this.failureCount - 1));
  }

  public setIntervalMs(ms: number): void {
    this.baseIntervalMs = Math.max(250, ms);
    this.scheduleNext();
  }

  public pause(): void {
    this.paused = true;
    if (this.timerId !== null) {
      clearTimeout(this.timerId);
      this.timerId = null;
    }
  }

  public resume(): void {
    this.paused = false;
    void this.runOnce();
  }

  public start(): void {
    this.paused = false;
    void this.runOnce();
  }

  public async runOnce(): Promise<void> {
    if (this.paused) return;
    if (this.timerId !== null) {
      clearTimeout(this.timerId);
      this.timerId = null;
    }
    try {
      await this.onPoll();
      this.failureCount = 0;
      this.onStatusChange(true, "");
    } catch (err) {
      this.failureCount += 1;
      if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
        this.onUnauthorized?.();
        this.onStatusChange(false, String(err.status));
      } else {
        this.onStatusChange(false, `retry #${this.failureCount}`);
      }
    } finally {
      this.scheduleNext();
    }
  }

  private scheduleNext(): void {
    if (this.timerId !== null) {
      clearTimeout(this.timerId);
      this.timerId = null;
    }
    if (this.paused) return;
    this.timerId = setTimeout(() => {
      void this.runOnce();
    }, this.nextDelayMs());
  }
}

