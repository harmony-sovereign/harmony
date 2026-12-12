import type {
  AttachedFileRef,
  ChatMessage,
  ChatSession,
  CitationRef,
  PersistedSessionsState,
} from "../shared/types.js";

export const SESSIONS_STORAGE_PREFIX = "harmony.console.sessions.v1";
export const MAX_SESSIONS = 50;
export const MAX_COMPRESSED_BYTES = 1_572_864; // 1.5 MiB
export const SESSION_TTL_MS = 30 * 24 * 60 * 60 * 1000; // 30 days
export const ARCHIVE_MESSAGE_MAX_CHARS = 16_384; // 16 KB
export const ARCHIVE_TRUNCATION_MARKER = "\n...[truncated in archive]";

const GZIP_PREFIX = "gz:v1:";
const RAW_PREFIX = "raw:v1:";

export function getOriginScopedSessionKey(baseKey = SESSIONS_STORAGE_PREFIX): string {
  const cleanBase = baseKey.trim() || SESSIONS_STORAGE_PREFIX;
  if (typeof window === "undefined") {
    return `${cleanBase}:default`;
  }
  const origin = window.location?.origin;
  if (origin && origin !== "null") {
    return `${cleanBase}:${origin}`;
  }
  const host = window.location?.host;
  return `${cleanBase}:${host || "local"}`;
}

export function utf8ByteLength(text: string): number {
  if (typeof TextEncoder !== "undefined") {
    return new TextEncoder().encode(text).byteLength;
  }
  return text.length;
}

export function stripHeavyPayloadsFromText(text: string): string {
  return String(text || "")
    .replace(
      /data:[a-zA-Z0-9.+_-]+\/[a-zA-Z0-9.+_-]+;base64,[A-Za-z0-9+/=_-]{32,}/g,
      "[stripped base64 data]",
    )
    .replace(
      /<untrusted_context>[\s\S]*?<\/untrusted_context>/gi,
      "[stripped rag context]",
    );
}

export function compactMessageForPersistence(msg: ChatMessage, isActive: boolean): ChatMessage {
  let content = stripHeavyPayloadsFromText(msg.content);
  if (!isActive && content.length > ARCHIVE_MESSAGE_MAX_CHARS) {
    const keepLen = Math.max(0, ARCHIVE_MESSAGE_MAX_CHARS - ARCHIVE_TRUNCATION_MARKER.length);
    content = `${content.slice(0, keepLen)}${ARCHIVE_TRUNCATION_MARKER}`;
  }
  return {
    role: msg.role,
    content,
  };
}

function stripAttachmentToMetadata(file: AttachedFileRef): AttachedFileRef {
  const clean: AttachedFileRef = {
    documentId: String(file.documentId),
    filename: String(file.filename || file.documentId),
  };
  if (typeof file.chunks === "number" && Number.isFinite(file.chunks)) {
    clean.chunks = file.chunks;
  }
  if (typeof file.compressedBytes === "number" && Number.isFinite(file.compressedBytes)) {
    clean.compressedBytes = file.compressedBytes;
  }
  if (typeof file.sizeBytes === "number" && Number.isFinite(file.sizeBytes)) {
    clean.sizeBytes = file.sizeBytes;
  }
  return clean;
}

function stripCitationsToMetadata(citations: readonly CitationRef[] | undefined): CitationRef[] | undefined {
  if (!Array.isArray(citations) || citations.length === 0) return undefined;
  const seen = new Set<string>();
  const out: CitationRef[] = [];
  for (const c of citations) {
    if (!c || typeof c.sourceId !== "string" || !c.sourceId.trim()) continue;
    const key = `${c.sourceId}|${c.peerId ?? ""}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(c.peerId ? { sourceId: c.sourceId, peerId: c.peerId } : { sourceId: c.sourceId });
  }
  return out.length > 0 ? out : undefined;
}

export function compactSessionForPersistence(session: ChatSession, isActive: boolean): ChatSession {
  let compactedSummary = stripHeavyPayloadsFromText(session.compactedSummary);
  if (!isActive && compactedSummary.length > ARCHIVE_MESSAGE_MAX_CHARS) {
    const keepLen = Math.max(0, ARCHIVE_MESSAGE_MAX_CHARS - ARCHIVE_TRUNCATION_MARKER.length);
    compactedSummary = `${compactedSummary.slice(0, keepLen)}${ARCHIVE_TRUNCATION_MARKER}`;
  }
  const cleanCitations = stripCitationsToMetadata(session.citations);
  return {
    id: session.id,
    title: session.title,
    mode: session.mode,
    messages: session.messages.map((m) => compactMessageForPersistence(m, isActive)),
    attachedFiles: session.attachedFiles.map(stripAttachmentToMetadata),
    ragDocumentIds: [...session.ragDocumentIds],
    ...(cleanCitations ? { citations: cleanCitations } : {}),
    compactedSummary,
    compactedTurns: session.compactedTurns,
    createdAt: session.createdAt,
    updatedAt: session.updatedAt,
  };
}

export function pruneExpiredSessions(
  sessions: readonly ChatSession[],
  nowMs = Date.now(),
  ttlMs = SESSION_TTL_MS,
): ChatSession[] {
  return sessions.filter((s) => nowMs - s.updatedAt <= ttlMs);
}

export function enforceMaxSessions(
  sessions: readonly ChatSession[],
  activeSessionId: string,
  maxSessions = MAX_SESSIONS,
): ChatSession[] {
  if (sessions.length <= maxSessions) return [...sessions];
  const sorted = [...sessions].sort((a, b) => {
    if (a.id === activeSessionId) return -1;
    if (b.id === activeSessionId) return 1;
    return b.updatedAt - a.updatedAt;
  });
  return sorted.slice(0, Math.max(1, maxSessions));
}

function uint8ToBase64(bytes: Uint8Array): string {
  const CHUNK = 0x8000;
  let binary = "";
  for (let i = 0; i < bytes.length; i += CHUNK) {
    binary += String.fromCharCode(...bytes.subarray(i, i + CHUNK));
  }
  return btoa(binary);
}

function base64ToUint8(b64: string): Uint8Array {
  const binary = atob(b64);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

async function readStreamToUint8Array(stream: ReadableStream<Uint8Array>): Promise<Uint8Array> {
  const reader = stream.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value && value.byteLength > 0) {
      chunks.push(value);
      total += value.byteLength;
    }
  }
  const out = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out;
}

export async function encodeSessionPayload(
  payload: PersistedSessionsState,
  forceRaw = false,
): Promise<string> {
  const json = JSON.stringify(payload);
  if (!forceRaw && typeof CompressionStream === "function") {
    const input = new TextEncoder().encode(json);
    const cs = new CompressionStream("gzip");
    const writer = cs.writable.getWriter();
    const readPromise = readStreamToUint8Array(cs.readable);
    readPromise.catch(() => {});
    await writer.write(input);
    await writer.close();
    const compressed = await readPromise;
    return `${GZIP_PREFIX}${uint8ToBase64(compressed)}`;
  }
  return `${RAW_PREFIX}${json}`;
}

export function decodeSessionPayloadSync(raw: string): PersistedSessionsState | null {
  if (!raw || typeof raw !== "string") return null;
  if (raw.startsWith(GZIP_PREFIX)) return null;
  const jsonStr = raw.startsWith(RAW_PREFIX) ? raw.slice(RAW_PREFIX.length) : raw;
  if (!jsonStr.trim().startsWith("{")) return null;
  try {
    const parsed = JSON.parse(jsonStr) as Partial<PersistedSessionsState>;
    if (parsed && parsed.version === 1 && Array.isArray(parsed.sessions)) {
      return parsed as PersistedSessionsState;
    }
    return null;
  } catch {
    return null;
  }
}

export async function decodeSessionPayload(raw: string): Promise<PersistedSessionsState | null> {
  if (!raw || typeof raw !== "string") return null;
  if (raw.startsWith(GZIP_PREFIX)) {
    if (typeof DecompressionStream !== "function") return null;
    try {
      const bytes = base64ToUint8(raw.slice(GZIP_PREFIX.length));
      const ds = new DecompressionStream("gzip");
      const writer = ds.writable.getWriter();
      const readPromise = readStreamToUint8Array(ds.readable);
      readPromise.catch(() => {});
      await writer.write(bytes as unknown as BufferSource);
      await writer.close();
      const decompressed = await readPromise;
      const json = new TextDecoder().decode(decompressed);
      const parsed = JSON.parse(json) as Partial<PersistedSessionsState>;
      if (parsed && parsed.version === 1 && Array.isArray(parsed.sessions)) {
        return parsed as PersistedSessionsState;
      }
      return null;
    } catch {
      return null;
    }
  }
  return decodeSessionPayloadSync(raw);
}

export interface PersistBoundsOptions {
  storageKey: string;
  state: PersistedSessionsState;
  maxSessions?: number;
  maxCompressedBytes?: number;
  ttlMs?: number;
  nowMs?: number;
  forceRaw?: boolean;
  shouldAbort?: () => boolean;
  storage?: Pick<Storage, "setItem" | "removeItem">;
}

export interface PersistBoundsResult {
  persisted: boolean;
  keptSessionIds: string[];
  evictedSessionIds: string[];
  encodedBytes: number;
  evictedCount: number;
}

function dropOldestNonActiveSession(
  sessions: ChatSession[],
  activeSessionId: string,
): boolean {
  let oldestIdx = -1;
  let oldestTime = Infinity;
  for (let i = 0; i < sessions.length; i += 1) {
    const s = sessions[i]!;
    if (s.id === activeSessionId) continue;
    if (s.updatedAt < oldestTime) {
      oldestTime = s.updatedAt;
      oldestIdx = i;
    }
  }
  if (oldestIdx < 0) return false;
  sessions.splice(oldestIdx, 1);
  return true;
}

export async function persistWithEvictionAndQuotaRecovery(
  options: PersistBoundsOptions,
): Promise<PersistBoundsResult> {
  const {
    storageKey,
    state,
    maxSessions = MAX_SESSIONS,
    maxCompressedBytes = MAX_COMPRESSED_BYTES,
    ttlMs = SESSION_TTL_MS,
    nowMs = Date.now(),
    forceRaw = false,
    shouldAbort,
    storage = typeof localStorage !== "undefined" ? localStorage : undefined,
  } = options;

  if (!storage || shouldAbort?.()) {
    return {
      persisted: false,
      keptSessionIds: state.sessions.map((s) => s.id),
      evictedSessionIds: [],
      encodedBytes: 0,
      evictedCount: 0,
    };
  }

  const initialCount = state.sessions.length;
  const freshOnly = pruneExpiredSessions(state.sessions, nowMs, ttlMs);
  const capped = enforceMaxSessions(freshOnly, state.activeSessionId, maxSessions);
  const working = capped.map((s) =>
    compactSessionForPersistence(s, s.id === state.activeSessionId),
  );

  let payload: PersistedSessionsState = {
    version: 1,
    activeSessionId: state.activeSessionId,
    sidebarCollapsed: state.sidebarCollapsed,
    sessions: working,
  };
  let encoded = await encodeSessionPayload(payload, forceRaw);
  let byteLen = utf8ByteLength(encoded);

  while (byteLen > maxCompressedBytes && working.length > 1) {
    if (!dropOldestNonActiveSession(working, state.activeSessionId)) break;
    payload = { ...payload, sessions: working };
    encoded = await encodeSessionPayload(payload, forceRaw);
    byteLen = utf8ByteLength(encoded);
  }

  // If a single session still exceeds maxCompressedBytes, trim oldest messages in the persisted snapshot.
  while (byteLen > maxCompressedBytes && working.length === 1 && working[0]!.messages.length > 1) {
    working[0]!.messages.shift();
    payload = { ...payload, sessions: working };
    encoded = await encodeSessionPayload(payload, forceRaw);
    byteLen = utf8ByteLength(encoded);
  }

  const computeEvicted = (): string[] => {
    const keptSet = new Set(working.map((s) => s.id));
    return state.sessions.filter((s) => !keptSet.has(s.id)).map((s) => s.id);
  };

  while (true) {
    if (shouldAbort?.()) {
      const evictedSessionIds = computeEvicted();
      return {
        persisted: false,
        keptSessionIds: working.map((s) => s.id),
        evictedSessionIds,
        encodedBytes: 0,
        evictedCount: Math.max(0, initialCount - working.length),
      };
    }
    try {
      storage.setItem(storageKey, encoded);
      const evictedSessionIds = computeEvicted();
      return {
        persisted: true,
        keptSessionIds: working.map((s) => s.id),
        evictedSessionIds,
        encodedBytes: byteLen,
        evictedCount: Math.max(0, initialCount - working.length),
      };
    } catch {
      if (working.length > 1 && dropOldestNonActiveSession(working, state.activeSessionId)) {
        payload = { ...payload, sessions: working };
        encoded = await encodeSessionPayload(payload, forceRaw);
        byteLen = utf8ByteLength(encoded);
        continue;
      }
      if (working.length === 1 && working[0]!.messages.length > 1) {
        working[0]!.messages.shift();
        payload = { ...payload, sessions: working };
        encoded = await encodeSessionPayload(payload, forceRaw);
        byteLen = utf8ByteLength(encoded);
        continue;
      }
      const evictedSessionIds = computeEvicted();
      return {
        persisted: false,
        keptSessionIds: working.map((s) => s.id),
        evictedSessionIds,
        encodedBytes: byteLen,
        evictedCount: Math.max(0, initialCount - working.length),
      };
    }
  }
}
