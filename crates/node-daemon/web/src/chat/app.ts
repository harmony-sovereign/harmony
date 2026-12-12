import {
  ApiError,
  apiChatStream,
  apiDeepResearchStream,
  apiGetModels,
  apiGetStatus,
  apiRagQuery,
  getAuthToken,
  mustGetElementById,
  readSse,
} from "../shared/api-client.js";
import type {
  ChatCompletionStreamEvent,
  ChatMessage,
  DeepResearchEvent,
  QueryMode,
  SwarmStatus,
  TelemetryMeta,
} from "../shared/types.js";
import { ChatAuthBannerController } from "./auth-banner.js";
import { ContextDrawerController } from "./context-drawer.js";
import {
  buildCompactedMessages,
  createAssistantCard,
  createUserMessage,
  estimateTokens,
  renderMarkdown,
  renderStreamingMarkdown,
  renderTelemetryStrip,
  renderThinkingLoader,
  scrollToBottom,
  updateThinkingPhase,
} from "./message-list.js";
import {
  appendResearchEvent,
  createResearchTimeline,
  formatRagSystemContextMessage,
  renderRagDisclosure,
} from "./research-timeline.js";
import {
  AttachmentChipsController,
  SESSIONS_STORAGE_KEY,
  SessionSidebarController,
  SessionStore,
} from "./sessions.js";
import { StreamTextSmoother } from "./stream-smoother.js";

const STORAGE_KEY = document.body.dataset.storageKey ?? SESSIONS_STORAGE_KEY;
const EMPTY_RAG_LABEL = document.body.dataset.emptyRagLabel ?? "0 matching knowledge chunks";

const messagesEl = mustGetElementById("messages");
const form = mustGetElementById<HTMLFormElement>("chat-form");
const promptEl = mustGetElementById<HTMLTextAreaElement>("prompt");
const sendBtn = mustGetElementById<HTMLButtonElement>("send");
const stopBtn = mustGetElementById<HTMLButtonElement>("stop-btn");
const modelEl = mustGetElementById("model");
const peersEl = mustGetElementById("peers");
const layersEl = mustGetElementById("layers");
const kvBadgeEl = mustGetElementById("kv-badge");
const modeHintEl = mustGetElementById("mode-hint");
const modeBtns = Array.from(document.querySelectorAll<HTMLButtonElement>(".mode-btn"));
const attachContextBtn = mustGetElementById<HTMLButtonElement>("attach-context-btn");
const contextBudgetPill = mustGetElementById("context-budget-pill");
const compactionPill = mustGetElementById("compaction-pill");

let model = "swarm-auto";
let mode: QueryMode = "chat";
let ragMaxContextTokens = 1500;
let activeController: AbortController | null = null;
let activeSmoother: StreamTextSmoother | null = null;
let statusCache: Pick<SwarmStatus, "kv_quant_mode" | "kv_compression_ratio"> = {
  kv_quant_mode: "auto",
  kv_compression_ratio: 1.0,
};

const MODE_HINTS: Record<QueryMode, string> = {
  chat: "Streaming speculative chat via /v1/chat/completions",
  rag: "TurboQuant-reranked Federated RAG grounding via /v1/rag/query",
  research: "Starlark recursive sub-query planner via /v1/research/deep",
};

const sessionStore = new SessionStore(
  STORAGE_KEY === "harmony.console.state.v2" ? SESSIONS_STORAGE_KEY : STORAGE_KEY,
);

function updateContextBudgetPill(): void {
  const active = sessionStore.getActiveSession();
  const historyTokens = active.messages.reduce((sum, m) => sum + estimateTokens(m.content), 0);
  const summaryTokens = estimateTokens(active.compactedSummary);
  const docTokens = contextDrawer.getTotalTokens();
  const draftTokens = estimateTokens(promptEl.value);
  const total = historyTokens + summaryTokens + docTokens + draftTokens;
  contextBudgetPill.textContent = `~${total} / ${ragMaxContextTokens} tok · ${contextDrawer.getDedupCount()} deduplicated`;
}

const chatAuth = new ChatAuthBannerController({
  onAuthenticated: () => {
    void refreshMeta();
    void contextDrawer.refreshDocuments(false);
  },
});

const attachmentChips = new AttachmentChipsController({
  onDetach: (documentId) => {
    sessionStore.detachFileFromActive(documentId);
    syncAttachmentsUi();
    renderSidebar();
  },
});

// Instantiate ContextDrawerController synchronously BEFORE restoreState() or submit handlers bind.
const contextDrawer = new ContextDrawerController({
  onDocumentsChanged: updateContextBudgetPill,
  onLayoutChange: () => scrollToBottom(messagesEl),
  onUnauthorized: (msg) => chatAuth.handleUnauthorized(msg),
  onDocumentAttached: (file) => {
    if (mode === "chat") {
      sessionStore.attachFileToActive(file);
    } else {
      sessionStore.attachRagDocumentToActive(file.documentId);
    }
    syncAttachmentsUi();
    renderSidebar();
  },
  onAttachmentsChanged: (ids, files) => {
    if (mode === "chat") {
      sessionStore.setActiveAttachedFiles(files);
    } else {
      sessionStore.setActiveRagDocumentIds(ids);
    }
    syncAttachmentsUi();
    renderSidebar();
  },
  onDocumentDeleted: (documentId) => {
    sessionStore.removeDocumentEverywhere(documentId);
    syncAttachmentsUi();
    renderSidebar();
  },
});

const sidebar = new SessionSidebarController({
  onNewChat: () => startNewChat(),
  onSelectSession: (id) => switchToSession(id),
  onDeleteSession: (id) => handleDeleteSession(id),
  onToggleCollapsed: (collapsed) => sessionStore.setSidebarCollapsed(collapsed),
  onClearAllHistory: () => handleClearAllHistory(),
  onToggleEphemeralMode: (enabled) => sessionStore.setEphemeralMode(enabled),
});

function syncDrawerAttachmentsForActiveSession(): void {
  const active = sessionStore.getActiveSession();
  const ids = mode === "chat" ? active.attachedFiles.map((f) => f.documentId) : active.ragDocumentIds;
  contextDrawer.setAttachedDocumentIds(ids);
}

function syncAttachmentsUi(): void {
  syncDrawerAttachmentsForActiveSession();
  const active = sessionStore.getActiveSession();
  attachmentChips.render(active.attachedFiles, mode);
  updateContextBudgetPill();
}

function renderSidebar(): void {
  sidebar.render(sessionStore.getAllSessions(), sessionStore.getActiveSession().id);
}

function updateCompactionPill(
  compactedTurns: number,
  compactedSummary = sessionStore.getActiveSession().compactedSummary,
): void {
  if (compactedSummary && compactedSummary.trim().length > 0) {
    compactionPill.hidden = false;
    compactionPill.textContent =
      compactedTurns > 0 ? `Compacted ${compactedTurns} earlier turn(s)` : "Context compacted";
  } else {
    compactionPill.hidden = true;
    compactionPill.textContent = "";
  }
}

function setMode(nextMode: string): void {
  mode = nextMode === "rag" || nextMode === "research" ? nextMode : "chat";
  sessionStore.setActiveMode(mode);
  modeBtns.forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  modeHintEl.textContent = MODE_HINTS[mode];
  contextDrawer.syncVisibility(mode);
  syncAttachmentsUi();
  renderSidebar();
}

modeBtns.forEach((btn) => btn.addEventListener("click", () => setMode(btn.dataset.mode ?? "chat")));

messagesEl.addEventListener("click", (e) => {
  const btn = (e.target as HTMLElement | null)?.closest<HTMLElement>(".copy-btn");
  if (!btn) return;
  void (async () => {
    try {
      await navigator.clipboard.writeText(decodeURIComponent(escape(atob(btn.dataset.code ?? ""))));
      btn.textContent = "Copied";
      setTimeout(() => {
        btn.textContent = "Copy";
      }, 1200);
    } catch {
      // Clipboard API unavailable in headless/non-HTTPS contexts
    }
  })();
});

function setGenerating(running: boolean): void {
  sendBtn.disabled = running;
  stopBtn.style.display = running ? "inline-block" : "none";
}

function abortActiveGeneration(): void {
  if (activeSmoother) {
    activeSmoother.flushAndStop();
    activeSmoother = null;
  }
  if (activeController) {
    activeController.abort();
    activeController = null;
  }
  setGenerating(false);
}

function renderActiveSession(): void {
  const active = sessionStore.getActiveSession();
  mode = active.mode;
  modeBtns.forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  modeHintEl.textContent = MODE_HINTS[mode];
  contextDrawer.syncVisibility(mode);

  messagesEl.innerHTML = "";
  if (active.messages.length === 0) {
    renderWelcomeCard();
  } else {
    for (const turn of active.messages) {
      if (turn.role === "user") createUserMessage(messagesEl, turn.content);
      else if (turn.role === "assistant") {
        const card = createAssistantCard(messagesEl);
        card.body.innerHTML = renderMarkdown(turn.content);
      }
    }
  }
  updateCompactionPill(active.compactedTurns, active.compactedSummary);
  syncAttachmentsUi();
  renderSidebar();
}

function startNewChat(): void {
  abortActiveGeneration();
  sessionStore.createNewSession();
  contextDrawer.setPinnedOpen(false, "chat");
  renderActiveSession();
  promptEl.focus();
}

function switchToSession(id: string): void {
  if (id === sessionStore.getActiveSession().id) return;
  abortActiveGeneration();
  const target = sessionStore.selectSession(id);
  if (!target) return;
  contextDrawer.setPinnedOpen(false, target.mode);
  renderActiveSession();
}

function handleDeleteSession(id: string): void {
  const deletingActive = id === sessionStore.getActiveSession().id;
  if (deletingActive) {
    abortActiveGeneration();
  }
  const nextActive = sessionStore.deleteSession(id);
  if (deletingActive) {
    contextDrawer.setPinnedOpen(false, nextActive.mode);
    renderActiveSession();
  } else {
    renderSidebar();
  }
}

function handleClearAllHistory(): void {
  abortActiveGeneration();
  sessionStore.clearAllHistory();
  contextDrawer.setPinnedOpen(false, "chat");
  renderActiveSession();
  promptEl.focus();
}

stopBtn.addEventListener("click", () => {
  activeSmoother?.flushAndStop();
  activeController?.abort();
});
attachContextBtn.addEventListener("click", () => contextDrawer.togglePinned(mode));

promptEl.addEventListener("input", () => updateContextBudgetPill());
promptEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    form.requestSubmit();
  }
});

async function refreshMeta(): Promise<void> {
  try {
    const [models, status] = await Promise.all([apiGetModels(), apiGetStatus()]);
    if (Array.isArray(models.data) && models.data.length > 0 && models.data[0]?.id) {
      model = models.data[0].id;
    }
    modelEl.textContent = `model: ${model}`;
    statusCache = status;
    peersEl.textContent = `peers: ${status.known_peers ?? "-"}`;
    layersEl.textContent = `layers: ${status.total_layers ?? "unknown"}`;
    ragMaxContextTokens = Number(status.rag_max_context_tokens) || 1500;
    const ratio = Number(status.kv_compression_ratio || 1.0);
    const qMode = status.kv_quant_mode || "auto";
    kvBadgeEl.textContent = `KV: ${qMode === "fp16" ? "FP16" : "TurboQuant"} (${ratio.toFixed(2)}x)`;
    if (status.api_auth_enabled && !getAuthToken()) {
      chatAuth.handleUnauthorized("Bearer token required", true);
    } else if (!status.api_auth_enabled) {
      chatAuth.confirmAuthNotRequired();
    } else {
      chatAuth.confirmAuthenticated(true);
    }
    updateContextBudgetPill();
  } catch (err) {
    if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
      modelEl.textContent = "model: auth required";
      chatAuth.handleUnauthorized(err.message, true);
    } else {
      modelEl.textContent = "model: unavailable";
    }
  }
}

function isAbortError(err: unknown, signal?: AbortSignal): boolean {
  if (signal?.aborted) return true;
  return (
    typeof err === "object" &&
    err !== null &&
    "name" in err &&
    (err as { name?: unknown }).name === "AbortError"
  );
}

async function streamCompletion(
  card: ReturnType<typeof createAssistantCard>,
  messages: ChatMessage[],
  signal: AbortSignal,
  extraMeta: TelemetryMeta = {},
  ragEnabled = false,
): Promise<string | null> {
  updateThinkingPhase(card.body, "Composing response...");
  const res = await apiChatStream(
    { model, stream: true, max_tokens: 512, repetition_penalty: 1.1, rag: ragEnabled, messages },
    signal,
  );
  if (!res.ok) {
    const err = (await res.json().catch(() => ({}))) as { error?: { message?: string } };
    const msg = err.error?.message ?? res.statusText;
    if (res.status === 401 || res.status === 403) {
      chatAuth.handleUnauthorized(msg, true);
    }
    card.body.innerHTML = renderMarkdown(`Error: ${msg}`);
    return null;
  }

  let telemetry: TelemetryMeta | null = null;
  const smoother = new StreamTextSmoother({
    onRelease: () => scrollToBottom(messagesEl),
    onRender: (visibleText, streaming) => {
      renderStreamingMarkdown(card.body, visibleText, streaming);
      messagesEl.scrollTop = messagesEl.scrollHeight;
    },
  });
  activeSmoother = smoother;

  try {
    await readSse<ChatCompletionStreamEvent>(res, (ev) => {
      if (ev.error) smoother.pushDelta(`\n\nError: ${ev.error.message ?? "stream error"}`);
      const delta = ev.choices?.[0]?.delta?.content;
      if (typeof delta === "string") smoother.pushDelta(delta);
      if (ev.swarm_telemetry) telemetry = ev.swarm_telemetry;
    });
  } catch (err) {
    const partial = smoother.flushAndStop();
    activeSmoother = null;
    if (isAbortError(err, signal) && partial.trim().length > 0) {
      renderTelemetryStrip(card.strip, { ...extraMeta, ...(telemetry ?? {}) }, statusCache);
      return partial;
    }
    throw err;
  }

  const fullText = smoother.finish();
  activeSmoother = null;
  renderTelemetryStrip(card.strip, { ...extraMeta, ...(telemetry ?? {}) }, statusCache);
  return fullText;
}

async function runChatOrRag(
  card: ReturnType<typeof createAssistantCard>,
  prompt: string,
  signal: AbortSignal,
  forceRag: boolean,
): Promise<void> {
  const active = sessionStore.getActiveSession();
  const targetSessionId = active.id;
  const attachedIds = forceRag
    ? [...active.ragDocumentIds]
    : active.attachedFiles.map((f) => f.documentId);
  const useRag = forceRag || attachedIds.length > 0;
  let requestMessages: ChatMessage[];
  let extraMeta: TelemetryMeta = {};
  let nextSummary = active.compactedSummary;
  let nextCompactedTurns = active.compactedTurns;

  if (useRag) {
    updateThinkingPhase(card.body, "Retrieving context...");
    const body = await apiRagQuery({ query: prompt, top_k: 5, document_ids: attachedIds }, signal);
    const chunks = Array.isArray(body.chunks) ? body.chunks : [];
    const ragChunksLabel =
      chunks.length === 0
        ? EMPTY_RAG_LABEL
        : `${chunks.length} matching knowledge chunk${chunks.length === 1 ? "" : "s"}`;
    extraMeta = {
      rag_chunks_label: ragChunksLabel,
      ragRoutePeers: Array.isArray(body.rag_route_peers) ? body.rag_route_peers : [],
      ttft_ms: body.latency_ms,
      stage_hops: body.queried_peers,
      kv_quant_mode: body.kv_quant_mode,
      cacheHit: body.cache_hit ?? "none",
      queueTier: body.queue_tier ?? "consumer",
    };
    const compacted = buildCompactedMessages(active.messages, ragMaxContextTokens, active.compactedSummary);
    nextSummary = compacted.summary;
    nextCompactedTurns = compacted.compactedTurns;
    sessionStore.setSessionCompaction(targetSessionId, nextSummary, nextCompactedTurns);
    if (sessionStore.getActiveSession().id === targetSessionId) {
      updateCompactionPill(nextCompactedTurns, nextSummary);
    }
    if (chunks.length > 0) {
      renderRagDisclosure(card.timelineHost, chunks, body.queried_peers, "Attached/RAG");
      const systemContext = formatRagSystemContextMessage(chunks);
      requestMessages = systemContext
        ? [
            { role: "system", content: systemContext },
            ...compacted.messages,
            { role: "user", content: prompt },
          ]
        : [...compacted.messages, { role: "user", content: prompt }];
    } else {
      requestMessages = [...compacted.messages, { role: "user", content: prompt }];
    }
  } else {
    const nextHist: ChatMessage[] = [...active.messages, { role: "user", content: prompt }];
    const compacted = buildCompactedMessages(nextHist, ragMaxContextTokens, active.compactedSummary);
    nextSummary = compacted.summary;
    nextCompactedTurns = compacted.compactedTurns;
    sessionStore.setSessionCompaction(targetSessionId, nextSummary, nextCompactedTurns);
    if (sessionStore.getActiveSession().id === targetSessionId) {
      updateCompactionPill(nextCompactedTurns, nextSummary);
    }
    requestMessages = compacted.messages;
  }

  const fullText = await streamCompletion(card, requestMessages, signal, extraMeta, useRag);
  if (fullText !== null) {
    const turns: ChatMessage[] = [{ role: "user", content: prompt }];
    if (fullText) turns.push({ role: "assistant", content: fullText });
    sessionStore.appendTurnsToSession(targetSessionId, turns, nextSummary, nextCompactedTurns);
    renderSidebar();
    updateContextBudgetPill();
  }
}

async function runDeepResearch(
  card: ReturnType<typeof createAssistantCard>,
  prompt: string,
  signal: AbortSignal,
): Promise<void> {
  const active = sessionStore.getActiveSession();
  const targetSessionId = active.id;
  const listEl = createResearchTimeline(card.timelineHost);
  updateThinkingPhase(card.body, "Retrieving context...");
  const res = await apiDeepResearchStream(
    { query: prompt, max_iterations: 3, document_ids: [...active.ragDocumentIds] },
    signal,
  );
  if (!res.ok) {
    const err = (await res.json().catch(() => ({}))) as { error?: { message?: string } };
    const msg = err.error?.message ?? res.statusText;
    if (res.status === 401 || res.status === 403) {
      chatAuth.handleUnauthorized(msg, true);
    }
    card.body.innerHTML = renderMarkdown(`Error: ${msg}`);
    return;
  }
  let finalAnswer = "";
  let researchError = "";
  let finalEventMeta: TelemetryMeta | null = null;
  const smoother = new StreamTextSmoother({
    onRelease: () => scrollToBottom(messagesEl),
    onRender: (visibleText, streaming) => {
      renderStreamingMarkdown(card.body, visibleText, streaming);
      messagesEl.scrollTop = messagesEl.scrollHeight;
    },
  });
  activeSmoother = smoother;

  try {
    await readSse<DeepResearchEvent>(res, (ev) => {
      appendResearchEvent(listEl, ev, EMPTY_RAG_LABEL);
      if (ev.type === "progress" || ev.type === "iteration_start" || ev.type === "sub_query_dispatched") {
        updateThinkingPhase(card.body, "Composing response...");
      } else if (ev.type === "final_answer") {
        finalAnswer = ev.answer || "";
        finalEventMeta = {
          ttft_ms: ev.ttft_ms ?? ev.plan_time_ms,
          tokens_per_second: ev.tokens_per_second,
          stage_hops: ev.stage_hops ?? ev.peers_used,
          kv_quant_mode: ev.kv_quant_mode,
          cacheHit: ev.cache_hit,
          earlyExitLayer: ev.early_exit_layer,
          activeAdapter: ev.active_adapter,
          ragRoutePeers: ev.rag_route_peers,
          queueTier: ev.queue_tier,
        };
        smoother.pushDelta(finalAnswer);
      } else if (ev.type === "error") {
        researchError = ev.error?.message ?? "deep research failed";
      }
      scrollToBottom(messagesEl);
    });
  } finally {
    if (researchError) {
      smoother.flushAndStop();
      card.body.innerHTML = renderMarkdown(`Error: ${researchError}`);
    } else if (finalAnswer) {
      smoother.finish();
    } else {
      smoother.flushAndStop();
    }
    activeSmoother = null;
  }

  if (finalEventMeta) renderTelemetryStrip(card.strip, finalEventMeta, statusCache);
  if (finalAnswer) {
    sessionStore.appendTurnsToSession(
      targetSessionId,
      [
        { role: "user", content: prompt },
        { role: "assistant", content: finalAnswer },
      ],
      active.compactedSummary,
      active.compactedTurns,
    );
    renderSidebar();
    updateContextBudgetPill();
  }
}

function renderWelcomeCard(): void {
  const welcome = createAssistantCard(messagesEl);
  welcome.body.innerHTML = renderMarkdown(
    "Ready. Choose **Chat**, **Federated RAG**, or **Deep Research** below to run distributed inference across the swarm.",
  );
}

function restoreState(): void {
  sidebar.setCollapsed(sessionStore.isSidebarCollapsed());
  renderActiveSession();
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const prompt = promptEl.value.trim();
  if (!prompt || activeController) return;
  createUserMessage(messagesEl, prompt);
  promptEl.value = "";
  updateContextBudgetPill();
  const controller = new AbortController();
  activeController = controller;
  setGenerating(true);
  const card = createAssistantCard(messagesEl);
  renderThinkingLoader(card.body, "Routing across swarm...");
  void (async () => {
    try {
      if (mode === "research") await runDeepResearch(card, prompt, controller.signal);
      else await runChatOrRag(card, prompt, controller.signal, mode === "rag");
    } catch (err) {
      const isAbort = isAbortError(err, controller.signal);
      if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
        chatAuth.handleUnauthorized(err.message, true);
        card.body.innerHTML = renderMarkdown(
          `Error: ${err.message}. Enter your API token in the banner above.`,
        );
      } else {
        card.body.innerHTML = isAbort
          ? "<p><em>Generation cancelled (CancelSession sent to swarm).</em></p>"
          : renderMarkdown(`Network error: ${err instanceof Error ? err.message : String(err)}`);
      }
    } finally {
      activeSmoother = null;
      activeController = null;
      setGenerating(false);
      void refreshMeta();
      if (!chatAuth.isVisible()) {
        promptEl.focus();
      }
    }
  })();
});

chatAuth.initOnBoot();
restoreState();
void sessionStore.hydrate().then((hydrated) => {
  if (hydrated) {
    restoreState();
  }
});
void refreshMeta();
void contextDrawer.refreshDocuments(false);


