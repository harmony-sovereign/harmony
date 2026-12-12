import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SessionStore, createEmptySession } from "../src/chat/sessions.js";
import {
  ARCHIVE_MESSAGE_MAX_CHARS,
  MAX_COMPRESSED_BYTES,
  MAX_SESSIONS,
  SESSION_TTL_MS,
  compactSessionForPersistence,
  decodeSessionPayload,
  encodeSessionPayload,
  getOriginScopedSessionKey,
  persistWithEvictionAndQuotaRecovery,
} from "../src/console/sessionStorage.js";
import type { ChatSession, PersistedSessionsState } from "../src/shared/types.js";

function makeSession(overrides: Partial<ChatSession> = {}): ChatSession {
  const base = createEmptySession("chat", overrides.updatedAt ?? Date.now());
  return {
    ...base,
    ...overrides,
  };
}

describe("Console Session Storage Codec, Compaction, Retention & Security", () => {
  beforeEach(() => {
    localStorage.clear();
    sessionStorage.clear();
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("round-trips gzip compression (gz:v1:), falls back to raw:v1: without CompressionStream, and recovers from corrupt data", async () => {
    const s1 = makeSession({
      id: "s1",
      title: "Gzip round trip",
      messages: [
        { role: "user", content: "Hello swarm" },
        { role: "assistant", content: "Repeated prose ".repeat(40) },
      ],
      attachedFiles: [{ documentId: "d1", filename: "notes.md", chunks: 2, sizeBytes: 120 }],
    });
    const state: PersistedSessionsState = {
      version: 1,
      activeSessionId: "s1",
      sidebarCollapsed: false,
      sessions: [s1],
    };

    const gz = await encodeSessionPayload(state);
    expect(gz.startsWith("gz:v1:")).toBe(true);
    const decoded = await decodeSessionPayload(gz);
    expect(decoded).toEqual(state);

    // Fallback to raw:v1: when CompressionStream is unavailable
    vi.stubGlobal("CompressionStream", undefined);
    const raw = await encodeSessionPayload(state);
    expect(raw.startsWith("raw:v1:")).toBe(true);
    expect(await decodeSessionPayload(raw)).toEqual(state);
    vi.unstubAllGlobals();

    // Corrupt / tampered payloads recover cleanly as null without throwing
    expect(await decodeSessionPayload("gz:v1:!!!not-valid-base64!!!")).toBeNull();
    expect(await decodeSessionPayload("gz:v1:AAAA")).toBeNull();
    expect(await decodeSessionPayload("raw:v1:{broken-json")).toBeNull();
    expect(await decodeSessionPayload("tampered-garbage")).toBeNull();

    // SessionStore resets corrupt gz:v1: storage cleanly on hydrate()
    const scopedKey = getOriginScopedSessionKey();
    localStorage.setItem(scopedKey, "gz:v1:AAAA");
    const store = new SessionStore();
    const hydrated = await store.hydrate();
    expect(hydrated).toBe(false);
    expect(localStorage.getItem(scopedKey)).toBeNull();
    expect(store.getAllSessions()).toHaveLength(1);
  });

  it("strips base64 image blobs and RAG chunk bodies, and truncates inactive sessions at 16 KB", async () => {
    const base64Img = `data:image/png;base64,${"A".repeat(4096)}`;
    const ragCtx = "<untrusted_context>\n[1] Secret chunk body repeated text\n</untrusted_context>";
    const hugeBody = "X".repeat(ARCHIVE_MESSAGE_MAX_CHARS + 4000);

    const active = makeSession({
      id: "active-1",
      messages: [
        { role: "user", content: `Inspect ${base64Img}\n${ragCtx}` },
        { role: "assistant", content: hugeBody },
      ],
      attachedFiles: [
        {
          documentId: "img-1",
          filename: "screenshot.png",
          sizeBytes: 3000,
          // @ts-expect-error extra untrusted blob field must be stripped
          dataUrl: base64Img,
        },
      ],
      citations: [
        {
          sourceId: "brief.pdf#0",
          peerId: "peer-1",
          // @ts-expect-error full chunk text must not be persisted
          text: "Full chunk body",
        },
      ],
    });
    const inactive = makeSession({
      id: "archived-1",
      updatedAt: Date.now() - 10_000,
      messages: [{ role: "assistant", content: hugeBody }],
    });

    const persistedActive = compactSessionForPersistence(active, true);
    expect(persistedActive.messages[0]?.content).not.toContain("iVBOR");
    expect(persistedActive.messages[0]?.content).not.toContain("AAAA");
    expect(persistedActive.messages[0]?.content).toContain("[stripped base64 data]");
    expect(persistedActive.messages[0]?.content).toContain("[stripped rag context]");
    expect(persistedActive.messages[0]?.content).not.toContain("Secret chunk body");
    // Active thread keeps full prose (>16 KB)
    expect(persistedActive.messages[1]?.content.length).toBe(hugeBody.length);
    // Extra heavy properties stripped from attachment & citation metadata
    expect(Object.keys(persistedActive.attachedFiles[0]!)).not.toContain("dataUrl");
    expect(persistedActive.citations?.[0]).toEqual({ sourceId: "brief.pdf#0", peerId: "peer-1" });

    // Inactive thread is truncated to <= 16 KB with archive marker
    const persistedInactive = compactSessionForPersistence(inactive, false);
    expect(persistedInactive.messages[0]?.content.length).toBeLessThanOrEqual(ARCHIVE_MESSAGE_MAX_CHARS);
    expect(persistedInactive.messages[0]?.content.endsWith("[truncated in archive]")).toBe(true);
  });

  it("prunes 30-day TTL expired sessions, enforces MAX_SESSIONS & MAX_COMPRESSED_BYTES LRU eviction, and recovers from QuotaExceededError", async () => {
    expect(MAX_SESSIONS).toBe(50);
    expect(MAX_COMPRESSED_BYTES).toBe(1_572_864);
    expect(SESSION_TTL_MS).toBe(30 * 24 * 60 * 60 * 1000);

    const now = Date.now();
    // 1. 30-day TTL pruning on SessionStore.hydrate()
    const expired = makeSession({
      id: "expired-1",
      updatedAt: now - SESSION_TTL_MS - 60_000,
      messages: [{ role: "user", content: "Old expired thread" }],
    });
    const fresh = makeSession({
      id: "fresh-1",
      updatedAt: now - 5_000,
      messages: [{ role: "user", content: "Recent valid thread" }],
    });
    const scopedKey = getOriginScopedSessionKey();
    const encoded = await encodeSessionPayload({
      version: 1,
      activeSessionId: "expired-1",
      sessions: [expired, fresh],
    });
    localStorage.setItem(scopedKey, encoded);

    const store = new SessionStore();
    const hydrated = await store.hydrate();
    expect(hydrated).toBe(true);
    expect(store.getAllSessions().map((s) => s.id)).toEqual(["fresh-1"]);
    expect(store.getActiveSession().id).toBe("fresh-1");

    // 2. MAX_SESSIONS (50) LRU eviction keeps newest 50 + active
    const fiftyThree: ChatSession[] = [];
    for (let i = 0; i < 53; i += 1) {
      fiftyThree.push(
        makeSession({
          id: `s-${i}`,
          updatedAt: now + i * 1000,
          messages: [{ role: "user", content: `Thread ${i}` }],
        }),
      );
    }
    const maxRes = await persistWithEvictionAndQuotaRecovery({
      storageKey: scopedKey,
      state: { version: 1, activeSessionId: "s-52", sessions: fiftyThree },
      nowMs: now + 60_000,
    });
    expect(maxRes.persisted).toBe(true);
    expect(maxRes.keptSessionIds).toHaveLength(50);
    expect(maxRes.keptSessionIds).not.toContain("s-0");
    expect(maxRes.keptSessionIds).not.toContain("s-1");
    expect(maxRes.keptSessionIds).not.toContain("s-2");
    expect(maxRes.keptSessionIds).toContain("s-52");

    // 3. MAX_COMPRESSED_BYTES LRU eviction (using deterministic incompressible raw mode with small cap)
    const heavySessions = [0, 1, 2].map((idx) =>
      makeSession({
        id: `heavy-${idx}`,
        updatedAt: now + idx * 1000,
        messages: [{ role: "user", content: `Msg-${idx}-` + "Z".repeat(400) }],
      }),
    );
    const capRes = await persistWithEvictionAndQuotaRecovery({
      storageKey: scopedKey,
      state: { version: 1, activeSessionId: "heavy-2", sessions: heavySessions },
      maxCompressedBytes: 750,
      forceRaw: true,
      nowMs: now + 10_000,
    });
    expect(capRes.persisted).toBe(true);
    expect(capRes.keptSessionIds).toEqual(["heavy-2"]);
    expect(capRes.evictedCount).toBe(2);

    // 4. QuotaExceededError recovery retries after evicting oldest non-active sessions
    let attempts = 0;
    const flakyStorage = {
      setItem: vi.fn((_k: string, _v: string) => {
        attempts += 1;
        if (attempts <= 2) {
          throw new DOMException("Quota exceeded", "QuotaExceededError");
        }
      }),
      removeItem: vi.fn(),
    };
    const quotaRes = await persistWithEvictionAndQuotaRecovery({
      storageKey: scopedKey,
      state: { version: 1, activeSessionId: "heavy-2", sessions: heavySessions },
      storage: flakyStorage,
      nowMs: now + 10_000,
    });
    expect(quotaRes.persisted).toBe(true);
    expect(attempts).toBe(3);
    expect(quotaRes.keptSessionIds).toEqual(["heavy-2"]);
  });

  it("scopes localStorage by gateway origin, writes zero bytes in Ephemeral Mode, and purges immediately on Clear All History", async () => {
    const keyA = getOriginScopedSessionKey();
    expect(keyA.startsWith("harmony.console.sessions.v1:")).toBe(true);
    expect(keyA).not.toBe("harmony.console.sessions.v1");

    const store = new SessionStore();
    store.appendActiveTurns([{ role: "user", content: "Persisted turn" }], "", 0);
    await store.flushPersistence();
    expect(localStorage.getItem(keyA)).not.toBeNull();

    // Clear All History removes persisted key immediately and resets to a single empty session
    store.clearAllHistory();
    expect(localStorage.getItem(keyA)).toBeNull();
    expect(store.getAllSessions()).toHaveLength(1);
    expect(store.getActiveSession().messages).toHaveLength(0);

    // Ephemeral Mode writes zero bytes to localStorage across mutations
    const setItemSpy = vi.spyOn(Storage.prototype, "setItem");
    store.setEphemeralMode(true);
    store.appendActiveTurns([{ role: "user", content: "Top secret prompt" }], "", 0);
    store.createNewSession();
    store.setSidebarCollapsed(true);
    await store.flushPersistence();

    expect(setItemSpy).not.toHaveBeenCalled();
    expect(localStorage.getItem(keyA)).toBeNull();
  });
});
