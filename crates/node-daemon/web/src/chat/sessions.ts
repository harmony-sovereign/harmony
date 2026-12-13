import {
  MAX_COMPRESSED_BYTES,
  MAX_SESSIONS,
  SESSIONS_STORAGE_PREFIX,
  SESSION_TTL_MS,
  decodeSessionPayload,
  decodeSessionPayloadSync,
  enforceMaxSessions,
  getOriginScopedSessionKey,
  persistWithEvictionAndQuotaRecovery,
  pruneExpiredSessions,
} from "../console/sessionStorage.js";
import type {
  AttachedFileRef,
  ChatMessage,
  ChatSession,
  CitationRef,
  PersistedSessionsState,
  QueryMode,
} from "../shared/types.js";
import { escapeHtml } from "./message-list.js";

export const SESSIONS_STORAGE_KEY = SESSIONS_STORAGE_PREFIX;
export const LEGACY_STATE_STORAGE_KEY = "harmony.console.state.v2";

const MODE_BADGE_LABELS: Record<QueryMode, string> = {
  chat: "Chat",
  rag: "RAG",
  research: "Research",
};

export function normalizeMode(value: unknown): QueryMode {
  return value === "rag" || value === "research" ? value : "chat";
}

export function generateSessionId(): string {
  if (
    typeof crypto !== "undefined" &&
    typeof crypto.randomUUID === "function"
  ) {
    return crypto.randomUUID();
  }
  return `sess-${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
}

export function deriveSessionTitle(messages: readonly ChatMessage[]): string {
  const firstUser = messages.find(
    (m) => m.role === "user" && m.content.trim().length > 0,
  );
  if (!firstUser) return "New Chat";
  const collapsed = firstUser.content.trim().replace(/\s+/g, " ");
  if (collapsed.length <= 40) return collapsed;
  return `${collapsed.slice(0, 37).trimEnd()}...`;
}

export function formatRelativeTime(
  timestampMs: number,
  nowMs = Date.now(),
): string {
  const diffMs = Math.max(0, nowMs - timestampMs);
  const diffSec = Math.floor(diffMs / 1000);
  if (diffSec < 60) return "just now";
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHours = Math.floor(diffMin / 60);
  if (diffHours < 24) return `${diffHours}h ago`;
  const diffDays = Math.floor(diffHours / 24);
  if (diffDays < 7) return `${diffDays}d ago`;
  try {
    return new Date(timestampMs).toLocaleDateString();
  } catch {
    return `${diffDays}d ago`;
  }
}

export function createEmptySession(
  mode: QueryMode = "chat",
  nowMs = Date.now(),
): ChatSession {
  return {
    id: generateSessionId(),
    title: "New Chat",
    mode,
    messages: [],
    attachedFiles: [],
    ragDocumentIds: [],
    compactedSummary: "",
    compactedTurns: 0,
    createdAt: nowMs,
    updatedAt: nowMs,
  };
}

function sanitizeMessages(raw: unknown): ChatMessage[] {
  if (!Array.isArray(raw)) return [];
  return raw.filter(
    (m): m is ChatMessage =>
      Boolean(m) &&
      typeof m === "object" &&
      ((m as ChatMessage).role === "system" ||
        (m as ChatMessage).role === "user" ||
        (m as ChatMessage).role === "assistant") &&
      typeof (m as ChatMessage).content === "string",
  );
}

function sanitizeAttachedFiles(raw: unknown): AttachedFileRef[] {
  if (!Array.isArray(raw)) return [];
  const seen = new Set<string>();
  const out: AttachedFileRef[] = [];
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const rec = item as Partial<AttachedFileRef>;
    if (typeof rec.documentId !== "string" || !rec.documentId.trim()) continue;
    if (seen.has(rec.documentId)) continue;
    seen.add(rec.documentId);
    out.push({
      documentId: rec.documentId,
      filename:
        typeof rec.filename === "string" && rec.filename.trim()
          ? rec.filename
          : rec.documentId,
      chunks: typeof rec.chunks === "number" ? rec.chunks : undefined,
      compressedBytes:
        typeof rec.compressedBytes === "number"
          ? rec.compressedBytes
          : undefined,
      sizeBytes: typeof rec.sizeBytes === "number" ? rec.sizeBytes : undefined,
    });
  }
  return out;
}

function sanitizeCitations(raw: unknown): CitationRef[] | undefined {
  if (!Array.isArray(raw)) return undefined;
  const out: CitationRef[] = [];
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const c = item as Partial<CitationRef>;
    if (typeof c.sourceId !== "string" || !c.sourceId.trim()) continue;
    out.push(
      typeof c.peerId === "string" && c.peerId.trim()
        ? { sourceId: c.sourceId, peerId: c.peerId }
        : { sourceId: c.sourceId },
    );
  }
  return out.length > 0 ? out : undefined;
}

function sanitizeStringArray(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const item of raw) {
    if (typeof item === "string" && item.trim() && !seen.has(item)) {
      seen.add(item);
      out.push(item);
    }
  }
  return out;
}

function sanitizeSession(raw: unknown, nowMs = Date.now()): ChatSession | null {
  if (!raw || typeof raw !== "object") return null;
  const r = raw as Partial<ChatSession>;
  if (typeof r.id !== "string" || !r.id.trim()) return null;
  const messages = sanitizeMessages(r.messages);
  const title =
    typeof r.title === "string" && r.title.trim() && r.title !== "New Chat"
      ? r.title
      : deriveSessionTitle(messages);
  const createdAt =
    typeof r.createdAt === "number" && Number.isFinite(r.createdAt)
      ? r.createdAt
      : nowMs;
  const updatedAt =
    typeof r.updatedAt === "number" && Number.isFinite(r.updatedAt)
      ? r.updatedAt
      : createdAt;
  const citations = sanitizeCitations(r.citations);
  return {
    id: r.id,
    title,
    mode: normalizeMode(r.mode),
    messages,
    attachedFiles: sanitizeAttachedFiles(r.attachedFiles),
    ragDocumentIds: sanitizeStringArray(r.ragDocumentIds),
    ...(citations ? { citations } : {}),
    compactedSummary:
      typeof r.compactedSummary === "string" ? r.compactedSummary : "",
    compactedTurns:
      typeof r.compactedTurns === "number" && Number.isFinite(r.compactedTurns)
        ? r.compactedTurns
        : 0,
    createdAt,
    updatedAt,
  };
}

export interface SessionStoreOptions {
  storageKey?: string;
  maxSessions?: number;
  maxCompressedBytes?: number;
  ttlMs?: number;
  forceRaw?: boolean;
}

export class SessionStore {
  private readonly storageKey: string;
  private readonly maxSessions: number;
  private readonly maxCompressedBytes: number;
  private readonly ttlMs: number;
  private readonly forceRaw: boolean;
  private sessions: ChatSession[] = [];
  private activeSessionId = "";
  private sidebarCollapsed = false;
  private ephemeralMode = false;
  private persistEpoch = 0;
  private writeQueue: Promise<void> = Promise.resolve();
  private pendingAsyncHydration = false;
  private hydratePromise: Promise<boolean> | null = null;
  private hasUserMutation = false;

  constructor(optionsOrKey?: string | SessionStoreOptions) {
    if (typeof optionsOrKey === "string") {
      this.storageKey = getOriginScopedSessionKey(optionsOrKey);
      this.maxSessions = MAX_SESSIONS;
      this.maxCompressedBytes = MAX_COMPRESSED_BYTES;
      this.ttlMs = SESSION_TTL_MS;
      this.forceRaw = false;
    } else {
      this.storageKey = getOriginScopedSessionKey(optionsOrKey?.storageKey);
      this.maxSessions = optionsOrKey?.maxSessions ?? MAX_SESSIONS;
      this.maxCompressedBytes = optionsOrKey?.maxCompressedBytes ?? MAX_COMPRESSED_BYTES;
      this.ttlMs = optionsOrKey?.ttlMs ?? SESSION_TTL_MS;
      this.forceRaw = optionsOrKey?.forceRaw ?? false;
    }
    this.load();
  }

  public getStorageKey(): string {
    return this.storageKey;
  }

  public isEphemeralMode(): boolean {
    return this.ephemeralMode;
  }

  public setEphemeralMode(enabled: boolean): void {
    this.ephemeralMode = enabled;
    if (enabled) {
      this.persistEpoch += 1;
      try {
        localStorage.removeItem(this.storageKey);
      } catch {
        // Ignore storage errors
      }
      return;
    }
    const hasContent = this.sessions.some(
      (s) =>
        s.messages.length > 0 ||
        s.attachedFiles.length > 0 ||
        s.ragDocumentIds.length > 0 ||
        Boolean(s.compactedSummary),
    );
    if (hasContent || this.sidebarCollapsed || this.sessions.length > 1) {
      this.persist();
    }
  }

  public clearAllHistory(): ChatSession {
    this.persistEpoch += 1;
    this.hasUserMutation = true;
    this.pendingAsyncHydration = false;
    this.hydratePromise = null;
    try {
      localStorage.removeItem(this.storageKey);
      localStorage.removeItem(SESSIONS_STORAGE_KEY);
      localStorage.removeItem(LEGACY_STATE_STORAGE_KEY);
    } catch {
      // Ignore storage errors
    }
    const fresh = createEmptySession("chat", Date.now());
    this.sessions = [fresh];
    this.activeSessionId = fresh.id;
    return fresh;
  }

  private applyDecodedState(parsed: PersistedSessionsState, nowMs: number): boolean {
    const sanitized = parsed.sessions
      .map((s) => sanitizeSession(s, nowMs))
      .filter((s): s is ChatSession => s !== null);
    const nonExpired = pruneExpiredSessions(sanitized, nowMs, this.ttlMs);
    const expiredRemoved = nonExpired.length < sanitized.length;
    const requestedActive =
      typeof parsed.activeSessionId === "string" ? parsed.activeSessionId : "";
    const effectiveActive = nonExpired.some((s) => s.id === requestedActive)
      ? requestedActive
      : ([...nonExpired].sort((a, b) => b.updatedAt - a.updatedAt)[0]?.id ?? "");
    const capped = enforceMaxSessions(nonExpired, effectiveActive, this.maxSessions);
    this.sessions = capped;
    if (typeof parsed.sidebarCollapsed === "boolean") {
      this.sidebarCollapsed = parsed.sidebarCollapsed;
    }
    this.activeSessionId = capped.some((s) => s.id === effectiveActive)
      ? effectiveActive
      : ([...capped].sort((a, b) => b.updatedAt - a.updatedAt)[0]?.id ?? "");
    return expiredRemoved || capped.length < nonExpired.length;
  }

  public load(): void {
    const now = Date.now();
    this.sessions = [];
    this.activeSessionId = "";
    this.sidebarCollapsed = false;
    this.pendingAsyncHydration = false;
    this.hydratePromise = null;

    try {
      const raw = localStorage.getItem(this.storageKey);
      if (raw) {
        if (raw.startsWith("gz:v1:")) {
          this.pendingAsyncHydration = true;
        } else {
          const parsed = decodeSessionPayloadSync(raw);
          if (parsed) {
            const pruned = this.applyDecodedState(parsed, now);
            if (pruned && this.sessions.length > 0) {
              this.persist();
            }
          } else {
            localStorage.removeItem(this.storageKey);
          }
        }
      }
    } catch {
      // Ignore malformed sessions payload
    }

    if (!this.pendingAsyncHydration && this.sessions.length === 0) {
      const migrated = this.tryMigrateLegacyState(now);
      if (migrated) {
        this.sessions = [migrated];
        this.activeSessionId = migrated.id;
        this.persist();
      }
    }

    if (this.sessions.length === 0) {
      const initial = createEmptySession("chat", now);
      this.sessions = [initial];
      this.activeSessionId = initial.id;
    } else if (!this.sessions.some((s) => s.id === this.activeSessionId)) {
      const sorted = this.getSortedSessions();
      this.activeSessionId = sorted[0]?.id ?? this.sessions[0]!.id;
    }
  }

  private tryMigrateLegacyState(nowMs: number): ChatSession | null {
    try {
      const raw = localStorage.getItem(LEGACY_STATE_STORAGE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw) as {
        version?: number;
        mode?: unknown;
        compactedSummary?: unknown;
        history?: unknown;
      };
      if (!parsed || parsed.version !== 2) return null;
      const messages = sanitizeMessages(parsed.history);
      const mode = normalizeMode(parsed.mode);
      const compactedSummary =
        typeof parsed.compactedSummary === "string"
          ? parsed.compactedSummary
          : "";
      if (messages.length === 0 && mode === "chat" && !compactedSummary) {
        return null;
      }
      const session = createEmptySession(mode, nowMs);
      session.messages = messages;
      session.compactedSummary = compactedSummary;
      session.title = deriveSessionTitle(messages);
      return session;
    } catch {
      return null;
    }
  }

  public hydrate(): Promise<boolean> {
    if (!this.pendingAsyncHydration) {
      return Promise.resolve(false);
    }
    if (this.hydratePromise) {
      return this.hydratePromise;
    }
    this.hydratePromise = (async () => {
      this.pendingAsyncHydration = false;
      try {
        const raw = localStorage.getItem(this.storageKey);
        if (!raw) return false;
        const parsed = await decodeSessionPayload(raw);
        if (!parsed) {
          try {
            localStorage.removeItem(this.storageKey);
          } catch {
            // Ignore
          }
          return false;
        }
        if (this.hasUserMutation) {
          return false;
        }
        const now = Date.now();
        const pruned = this.applyDecodedState(parsed, now);
        if (this.sessions.length === 0) {
          const initial = createEmptySession("chat", now);
          this.sessions = [initial];
          this.activeSessionId = initial.id;
        }
        if (pruned) {
          this.persist();
        }
        return true;
      } catch {
        try {
          localStorage.removeItem(this.storageKey);
        } catch {
          // Ignore
        }
        return false;
      }
    })();
    return this.hydratePromise;
  }

  public persist(): void {
    if (this.ephemeralMode) return;
    this.hasUserMutation = true;
    const epoch = this.persistEpoch;
    const snapshot: PersistedSessionsState = {
      version: 1,
      activeSessionId: this.activeSessionId,
      sidebarCollapsed: this.sidebarCollapsed,
      sessions: this.sessions.map((s) => ({
        ...s,
        messages: s.messages.map((m) => ({ ...m })),
        attachedFiles: s.attachedFiles.map((f) => ({ ...f })),
        ragDocumentIds: [...s.ragDocumentIds],
        ...(s.citations ? { citations: s.citations.map((c) => ({ ...c })) } : {}),
      })),
    };

    this.writeQueue = this.writeQueue.then(async () => {
      if (epoch !== this.persistEpoch || this.ephemeralMode) return;
      const result = await persistWithEvictionAndQuotaRecovery({
        storageKey: this.storageKey,
        state: snapshot,
        maxSessions: this.maxSessions,
        maxCompressedBytes: this.maxCompressedBytes,
        ttlMs: this.ttlMs,
        forceRaw: this.forceRaw,
        shouldAbort: () => epoch !== this.persistEpoch || this.ephemeralMode,
      });
      if (result.persisted && epoch === this.persistEpoch && result.evictedSessionIds.length > 0) {
        const evicted = new Set(result.evictedSessionIds);
        this.sessions = this.sessions.filter((s) => !evicted.has(s.id));
      }
    });
  }

  public flushPersistence(): Promise<void> {
    return this.writeQueue;
  }

  public getActiveSession(): ChatSession {
    const found = this.sessions.find((s) => s.id === this.activeSessionId);
    if (found) return found;
    const fallback = this.sessions[0] ?? createEmptySession("chat");
    if (this.sessions.length === 0) {
      this.sessions.push(fallback);
    }
    this.activeSessionId = fallback.id;
    return fallback;
  }

  public getSortedSessions(): ChatSession[] {
    return [...this.sessions].sort((a, b) => b.updatedAt - a.updatedAt);
  }

  public getAllSessions(): readonly ChatSession[] {
    return this.sessions;
  }

  public isSidebarCollapsed(): boolean {
    return this.sidebarCollapsed;
  }

  public setSidebarCollapsed(collapsed: boolean): void {
    this.sidebarCollapsed = collapsed;
    this.persist();
  }

  private nextTimestamp(): number {
    const maxExisting = this.sessions.reduce((max, s) => Math.max(max, s.updatedAt), 0);
    return Math.max(Date.now(), maxExisting + 1);
  }

  public createNewSession(forceNew = false): ChatSession {
    const current = this.getActiveSession();
    const isEmpty =
      current.messages.length === 0 &&
      current.attachedFiles.length === 0 &&
      current.ragDocumentIds.length === 0 &&
      !current.compactedSummary;

    if (!forceNew && isEmpty) {
      current.mode = "chat";
      current.title = "New Chat";
      current.updatedAt = this.nextTimestamp();
      this.persist();
      return current;
    }

    const fresh = createEmptySession("chat", this.nextTimestamp());
    this.sessions.unshift(fresh);
    this.activeSessionId = fresh.id;
    this.persist();
    return fresh;
  }

  public selectSession(id: string): ChatSession | null {
    const target = this.sessions.find((s) => s.id === id);
    if (!target) return null;
    this.activeSessionId = target.id;
    this.persist();
    return target;
  }

  public deleteSession(id: string): ChatSession {
    this.sessions = this.sessions.filter((s) => s.id !== id);
    if (this.sessions.length === 0) {
      const fresh = createEmptySession("chat", Date.now());
      this.sessions = [fresh];
      this.activeSessionId = fresh.id;
    } else if (
      this.activeSessionId === id ||
      !this.sessions.some((s) => s.id === this.activeSessionId)
    ) {
      const sorted = this.getSortedSessions();
      this.activeSessionId = sorted[0]!.id;
    }
    this.persist();
    return this.getActiveSession();
  }

  public setActiveMode(mode: QueryMode): void {
    const active = this.getActiveSession();
    active.mode = mode;
    this.persist();
  }

  public appendActiveTurns(
    turns: readonly ChatMessage[],
    compactedSummary: string,
    compactedTurns: number,
  ): void {
    this.appendTurnsToSession(
      this.activeSessionId,
      turns,
      compactedSummary,
      compactedTurns,
    );
  }

  public appendTurnsToSession(
    sessionId: string,
    turns: readonly ChatMessage[],
    compactedSummary: string,
    compactedTurns: number,
  ): void {
    const target = this.sessions.find((s) => s.id === sessionId);
    if (!target) return;
    target.messages.push(...turns);
    target.compactedSummary = compactedSummary;
    target.compactedTurns = compactedTurns;
    target.title = deriveSessionTitle(target.messages);
    target.updatedAt = this.nextTimestamp();
    this.persist();
  }

  public setActiveCompaction(
    compactedSummary: string,
    compactedTurns: number,
  ): void {
    this.setSessionCompaction(
      this.activeSessionId,
      compactedSummary,
      compactedTurns,
    );
  }

  public setSessionCompaction(
    sessionId: string,
    compactedSummary: string,
    compactedTurns: number,
  ): void {
    const target = this.sessions.find((s) => s.id === sessionId);
    if (!target) return;
    target.compactedSummary = compactedSummary;
    target.compactedTurns = compactedTurns;
    this.persist();
  }

  public setActiveAttachedFiles(files: readonly AttachedFileRef[]): void {
    const active = this.getActiveSession();
    const seen = new Set<string>();
    const deduped: AttachedFileRef[] = [];
    for (const file of files) {
      if (!file.documentId || seen.has(file.documentId)) continue;
      seen.add(file.documentId);
      deduped.push({ ...file });
    }
    active.attachedFiles = deduped;
    active.updatedAt = this.nextTimestamp();
    this.persist();
  }

  public attachFileToActive(file: AttachedFileRef): void {
    const active = this.getActiveSession();
    if (!active.attachedFiles.some((f) => f.documentId === file.documentId)) {
      active.attachedFiles.push({ ...file });
      active.updatedAt = this.nextTimestamp();
      this.persist();
    }
  }

  public detachFileFromActive(documentId: string): boolean {
    const active = this.getActiveSession();
    const before = active.attachedFiles.length;
    active.attachedFiles = active.attachedFiles.filter(
      (f) => f.documentId !== documentId,
    );
    if (active.attachedFiles.length !== before) {
      active.updatedAt = this.nextTimestamp();
      this.persist();
      return true;
    }
    return false;
  }

  public setActiveRagDocumentIds(ids: readonly string[]): void {
    const active = this.getActiveSession();
    active.ragDocumentIds = Array.from(new Set(ids.filter(Boolean)));
    this.persist();
  }

  public attachRagDocumentToActive(documentId: string): void {
    if (!documentId) return;
    const active = this.getActiveSession();
    if (!active.ragDocumentIds.includes(documentId)) {
      active.ragDocumentIds.push(documentId);
      this.persist();
    }
  }

  public removeDocumentEverywhere(documentId: string): void {
    let changed = false;
    for (const session of this.sessions) {
      const prevAttached = session.attachedFiles.length;
      session.attachedFiles = session.attachedFiles.filter(
        (f) => f.documentId !== documentId,
      );
      const prevRag = session.ragDocumentIds.length;
      session.ragDocumentIds = session.ragDocumentIds.filter(
        (id) => id !== documentId,
      );
      if (
        session.attachedFiles.length !== prevAttached ||
        session.ragDocumentIds.length !== prevRag
      ) {
        changed = true;
      }
    }
    if (changed) {
      this.persist();
    }
  }
}

export interface SessionSidebarOptions {
  onNewChat: () => void;
  onSelectSession: (id: string) => void;
  onDeleteSession: (id: string) => void;
  onToggleCollapsed?: (collapsed: boolean) => void;
  onClearAllHistory?: () => void;
  onToggleEphemeralMode?: (enabled: boolean) => void;
}

export class SessionSidebarController {
  private readonly sidebarEl: HTMLElement | null;
  private readonly listEl: HTMLElement | null;
  private readonly toggleBtn: HTMLButtonElement | null;
  private readonly backdropEl: HTMLElement | null;
  private readonly newChatBtn: HTMLButtonElement | null;
  private readonly clearHistoryBtn: HTMLButtonElement | null;
  private readonly clearConfirmEl: HTMLElement | null;
  private readonly clearConfirmBtn: HTMLButtonElement | null;
  private readonly clearCancelBtn: HTMLButtonElement | null;
  private readonly ephemeralToggleEl: HTMLInputElement | null;
  private mobileOpen = false;

  constructor(private readonly options: SessionSidebarOptions) {
    this.sidebarEl = document.getElementById("chat-sidebar");
    this.listEl = document.getElementById("session-list");
    this.toggleBtn = document.getElementById(
      "sidebar-toggle-btn",
    ) as HTMLButtonElement | null;
    this.backdropEl = document.getElementById("sidebar-backdrop");
    this.newChatBtn = document.getElementById(
      "new-chat-btn",
    ) as HTMLButtonElement | null;
    this.clearHistoryBtn = document.getElementById(
      "clear-history-btn",
    ) as HTMLButtonElement | null;
    this.clearConfirmEl = document.getElementById("clear-history-confirm");
    this.clearConfirmBtn = document.getElementById(
      "clear-history-confirm-btn",
    ) as HTMLButtonElement | null;
    this.clearCancelBtn = document.getElementById(
      "clear-history-cancel-btn",
    ) as HTMLButtonElement | null;
    this.ephemeralToggleEl = document.getElementById(
      "ephemeral-mode-toggle",
    ) as HTMLInputElement | null;
    this.bindEvents();
  }

  public setEphemeralChecked(checked: boolean): void {
    if (this.ephemeralToggleEl) {
      this.ephemeralToggleEl.checked = checked;
    }
  }

      public setCollapsed(collapsed: boolean): void {
        if (!this.sidebarEl) return;
        this.sidebarEl.classList.toggle("collapsed", collapsed);
        if (this.toggleBtn) {
          this.toggleBtn.setAttribute(
            "aria-expanded",
            collapsed ? "false" : "true",
          );
        }
      }

      public setMobileOpen(open: boolean): void {
        this.mobileOpen = open;
        this.sidebarEl?.classList.toggle("mobile-open", open);
        if (this.backdropEl) {
          this.backdropEl.hidden = !open;
        }
      }

      public closeMobileDrawer(): void {
        if (this.mobileOpen) {
          this.setMobileOpen(false);
        }
      }

      public render(
        sessions: readonly ChatSession[],
        activeSessionId: string,
      ): void {
        if (!this.listEl) return;
        const sorted = [...sessions].sort((a, b) => b.updatedAt - a.updatedAt);
        this.listEl.innerHTML = sorted
          .map((session) => {
            const isActive = session.id === activeSessionId;
            const badgeLabel = MODE_BADGE_LABELS[session.mode] ?? "Chat";
            const relTime = formatRelativeTime(session.updatedAt);
            const attachCount = session.attachedFiles.length;
            const attachNote =
              attachCount > 0
                ? ` · ${attachCount} file${attachCount === 1 ? "" : "s"}`
                : "";
            return `<div class="session-item${isActive ? " active" : ""}" role="button" tabindex="0" data-session-id="${escapeHtml(session.id)}" aria-current="${isActive ? "true" : "false"}">
  <div class="session-item-top">
    <span class="session-title">${escapeHtml(session.title || "New Chat")}</span>
    <button type="button" class="session-delete-btn" data-delete-session="${escapeHtml(session.id)}" aria-label="Delete conversation ${escapeHtml(session.title || "New Chat")}" title="Delete conversation">×</button>
  </div>
  <div class="session-item-meta">
    <span class="session-mode-badge mode-${escapeHtml(session.mode)}">${escapeHtml(badgeLabel)}</span>
    <span class="session-time">${escapeHtml(relTime)}${escapeHtml(attachNote)}</span>
  </div>
</div>`;
          })
          .join("");
      }

      private bindEvents(): void {
        this.newChatBtn?.addEventListener("click", () => {
          this.closeMobileDrawer();
          this.options.onNewChat();
        });

        this.clearHistoryBtn?.addEventListener("click", () => {
          if (this.clearConfirmEl) {
            this.clearConfirmEl.hidden = !this.clearConfirmEl.hidden;
          } else {
            this.options.onClearAllHistory?.();
          }
        });

        this.clearCancelBtn?.addEventListener("click", () => {
          if (this.clearConfirmEl) {
            this.clearConfirmEl.hidden = true;
          }
        });

        this.clearConfirmBtn?.addEventListener("click", () => {
          if (this.clearConfirmEl) {
            this.clearConfirmEl.hidden = true;
          }
          this.closeMobileDrawer();
          this.options.onClearAllHistory?.();
        });

        this.ephemeralToggleEl?.addEventListener("change", () => {
          this.options.onToggleEphemeralMode?.(Boolean(this.ephemeralToggleEl?.checked));
        });

        this.toggleBtn?.addEventListener("click", () => {
          const isNarrow =
            typeof window !== "undefined" && window.innerWidth <= 820;
          if (isNarrow) {
            this.setMobileOpen(!this.mobileOpen);
            return;
          }
          if (!this.sidebarEl) return;
          const nextCollapsed = !this.sidebarEl.classList.contains("collapsed");
          this.setCollapsed(nextCollapsed);
          this.options.onToggleCollapsed?.(nextCollapsed);
        });

        this.backdropEl?.addEventListener("click", () => {
          this.setMobileOpen(false);
        });

        this.listEl?.addEventListener("click", (e) => {
          const target = e.target as HTMLElement | null;
          const delBtn = target?.closest<HTMLElement>("[data-delete-session]");
          if (delBtn) {
            e.stopPropagation();
            const id = delBtn.dataset.deleteSession;
            if (id) this.options.onDeleteSession(id);
            return;
          }
          const item = target?.closest<HTMLElement>("[data-session-id]");
          if (item?.dataset.sessionId) {
            this.closeMobileDrawer();
            this.options.onSelectSession(item.dataset.sessionId);
          }
        });

        this.listEl?.addEventListener("keydown", (e) => {
          if (e.key !== "Enter" && e.key !== " ") return;
          const target = e.target as HTMLElement | null;
          if (target?.closest("[data-delete-session]")) return;
          const item = target?.closest<HTMLElement>("[data-session-id]");
          if (item?.dataset.sessionId) {
            e.preventDefault();
            this.closeMobileDrawer();
            this.options.onSelectSession(item.dataset.sessionId);
          }
        });
      }
    }

    export interface AttachmentChipsOptions {
      onDetach: (documentId: string) => void;
    }

    export class AttachmentChipsController {
      private readonly hostEl: HTMLElement | null;

      constructor(private readonly options: AttachmentChipsOptions) {
        this.hostEl = document.getElementById("chat-attachment-chips");
        this.bindEvents();
      }

      public render(files: readonly AttachedFileRef[], mode: QueryMode): void {
        if (!this.hostEl) return;
        if (mode !== "chat" || files.length === 0) {
          this.hostEl.hidden = true;
          this.hostEl.innerHTML = "";
          return;
        }
        this.hostEl.hidden = false;
        this.hostEl.innerHTML = files
          .map(
            (file) =>
              `<span class="attachment-chip" data-doc-id="${escapeHtml(file.documentId)}"><span class="attachment-chip-name">${escapeHtml(file.filename)}</span><button type="button" class="attachment-chip-remove" data-detach-id="${escapeHtml(file.documentId)}" aria-label="Detach ${escapeHtml(file.filename)}" title="Detach from this chat">×</button></span>`,
          )
          .join("");
      }

      private bindEvents(): void {
        this.hostEl?.addEventListener("click", (e) => {
          const btn = (e.target as HTMLElement | null)?.closest<HTMLElement>(
            "[data-detach-id]",
          );
          if (!btn?.dataset.detachId) return;
          e.stopPropagation();
          this.options.onDetach(btn.dataset.detachId);
        });
      }
    }

