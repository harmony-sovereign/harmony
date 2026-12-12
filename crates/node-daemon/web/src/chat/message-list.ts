import type { ChatMessage, SwarmStatus, TelemetryMeta } from "../shared/types.js";

export function escapeHtml(s: unknown): string {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function estimateTokens(text: string): number {
  return Math.ceil(String(text || "").length / 4);
}

function highlightCode(code: string): string {
  let escaped = escapeHtml(code);
  escaped = escaped.replace(/(\/\/[^\n]*|#[^\n]*)/g, '<span class="tok-cmt">$1</span>');
  escaped = escaped.replace(/(&quot;[^&]*?&quot;|'[^']*?')/g, '<span class="tok-str">$1</span>');
  escaped = escaped.replace(/\b(\d+(?:\.\d+)?)\b/g, '<span class="tok-num">$1</span>');
  escaped = escaped.replace(
    /\b(fn|let|mut|pub|async|await|impl|struct|enum|match|return|def|class|import|from|const|function|if|else|for|while|true|false|null|None)\b/g,
    '<span class="tok-kw">$1</span>',
  );
  return escaped;
}

function renderInline(line: string): string {
  let out = escapeHtml(line);
  out = out.replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>');
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/\*([^*]+)\*/g, "<em>$1</em>");
  out = out.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>',
  );
  return out;
}

export function renderMarkdown(md: string): string {
  const text = String(md || "");
  const fenceRe = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g;
  let html = "";
  let lastIdx = 0;
  let match: RegExpExecArray | null;

  const renderProse = (segment: string): string => {
    const lines = segment.split(/\r?\n/);
    let acc = "";
    let inList = false;
    for (const raw of lines) {
      const line = raw.trimEnd();
      const listMatch = /^[-*]\s+(.*)$/.exec(line);
      if (listMatch) {
        if (!inList) {
          acc += "<ul>";
          inList = true;
        }
        acc += `<li>${renderInline(listMatch[1] ?? "")}</li>`;
        continue;
      }
      if (inList) {
        acc += "</ul>";
        inList = false;
      }
      if (!line.trim()) continue;
      const h3 = /^###\s+(.*)$/.exec(line);
      const h2 = /^##\s+(.*)$/.exec(line);
      const h1 = /^#\s+(.*)$/.exec(line);
      const bq = /^>\s+(.*)$/.exec(line);
      if (h3) acc += `<h3>${renderInline(h3[1] ?? "")}</h3>`;
      else if (h2) acc += `<h2>${renderInline(h2[1] ?? "")}</h2>`;
      else if (h1) acc += `<h1>${renderInline(h1[1] ?? "")}</h1>`;
      else if (bq) acc += `<blockquote>${renderInline(bq[1] ?? "")}</blockquote>`;
      else acc += `<p>${renderInline(line)}</p>`;
    }
    if (inList) acc += "</ul>";
    return acc;
  };

  while ((match = fenceRe.exec(text)) !== null) {
    if (match.index > lastIdx) html += renderProse(text.slice(lastIdx, match.index));
    const lang = escapeHtml(match[1] || "code");
    const rawCode = match[2] ?? "";
    const b64 = btoa(unescape(encodeURIComponent(rawCode)));
    html += `<div class="code-block"><div class="code-head"><span>${lang}</span><button type="button" class="copy-btn" data-code="${b64}">Copy</button></div><pre><code>${highlightCode(rawCode)}</code></pre></div>`;
    lastIdx = fenceRe.lastIndex;
  }
  if (lastIdx < text.length) html += renderProse(text.slice(lastIdx));
  return html || "<p></p>";
}

export function buildCompactedMessages(
  allHistory: readonly ChatMessage[],
  maxContextTokens: number,
  prevSummary = "",
): { compactedTurns: number; summary: string; messages: ChatMessage[] } {
  const budget = Math.max(256, Number(maxContextTokens) || 1500);
  const historyTokens = allHistory.reduce((sum, m) => sum + estimateTokens(m.content), 0);
  if (allHistory.length > 10 || historyTokens > Math.floor(budget * 0.75)) {
    const cutIdx = Math.max(0, allHistory.length - 6);
    const older = allHistory.slice(0, cutIdx);
    const recent = allHistory.slice(cutIdx);
    const olderLines = older.map((m) => {
      const role = m.role === "assistant" ? "Assistant" : "User";
      const snippet = String(m.content || "").replace(/\s+/g, " ").trim().slice(0, 180);
      return `- ${role}: ${snippet}`;
    });
    const summary = [prevSummary, ...olderLines].filter(Boolean).join("\n").slice(-1600);
    return {
      compactedTurns: older.length,
      summary,
      messages: [
        { role: "system", content: `[Earlier conversation context]\n${summary}` },
        ...recent,
      ],
    };
  }
  if (prevSummary) {
    return {
      compactedTurns: 0,
      summary: prevSummary,
      messages: [
        { role: "system", content: `[Earlier conversation context]\n${prevSummary}` },
        ...allHistory,
      ],
    };
  }
  return { compactedTurns: 0, summary: prevSummary, messages: [...allHistory] };
}

export function scrollToBottom(messagesEl: HTMLElement): void {
  const apply = (): void => {
    messagesEl.scrollTop = messagesEl.scrollHeight;
  };
  apply();
  if (typeof requestAnimationFrame === "function") {
    requestAnimationFrame(apply);
  }
}

export function createUserMessage(messagesEl: HTMLElement, text: string): void {
  const wrap = document.createElement("div");
  wrap.className = "msg-wrap user-wrap";
  const box = document.createElement("div");
  box.className = "msg user";
  box.textContent = text;
  wrap.appendChild(box);
  messagesEl.appendChild(wrap);
  scrollToBottom(messagesEl);
}

export interface AssistantCardHandles {
  body: HTMLDivElement;
  strip: HTMLDivElement;
  timelineHost: HTMLDivElement;
}

export function createAssistantCard(messagesEl: HTMLElement): AssistantCardHandles {
  const wrap = document.createElement("div");
  wrap.className = "msg-wrap assistant-wrap";
  const box = document.createElement("div");
  box.className = "msg assistant";
  const timelineHost = document.createElement("div");
  const body = document.createElement("div");
  body.className = "md-body";
  box.appendChild(timelineHost);
  box.appendChild(body);
  const strip = document.createElement("div");
  strip.className = "telemetry-strip";
  wrap.appendChild(box);
  wrap.appendChild(strip);
  messagesEl.appendChild(wrap);
  scrollToBottom(messagesEl);
  return { body, strip, timelineHost };
}

export function renderThinkingLoader(bodyEl: HTMLElement, phaseLabel: string): void {
  bodyEl.innerHTML = `<div class="thinking-loader" role="status" aria-live="polite"><span class="thinking-dots" aria-hidden="true"><span></span><span></span><span></span></span><span class="thinking-status">${escapeHtml(phaseLabel)}</span></div>`;
}

export function updateThinkingPhase(bodyEl: HTMLElement, phaseLabel: string): void {
  const statusEl = bodyEl.querySelector<HTMLElement>(".thinking-status");
  if (statusEl) {
    statusEl.textContent = phaseLabel;
  } else {
    renderThinkingLoader(bodyEl, phaseLabel);
  }
}

export function renderStreamingMarkdown(bodyEl: HTMLElement, md: string, streaming: boolean): void {
  const rendered = renderMarkdown(md);
  if (!streaming) {
    bodyEl.innerHTML = rendered;
    return;
  }
  const caret = '<span class="stream-caret" aria-hidden="true">▍</span>';
  const inlineMatch = /(<\/(?:p|li|h1|h2|h3|blockquote)>)$/.exec(rendered);
  if (inlineMatch?.[1]) {
    bodyEl.innerHTML = `${rendered.slice(0, rendered.length - inlineMatch[1].length)}${caret}${inlineMatch[1]}`;
  } else {
    bodyEl.innerHTML = `${rendered}${caret}`;
  }
}

export function renderTelemetryStrip(
  stripEl: HTMLElement,
  tele: TelemetryMeta | null | undefined,
  statusCache: Pick<SwarmStatus, "kv_quant_mode" | "kv_compression_ratio">,
): void {
  if (!tele) return;
  const pills: string[] = [];
  if (typeof tele.rag_chunks_label === "string") pills.push(tele.rag_chunks_label);
  if (typeof tele.ttft_ms === "number") pills.push(`TTFT ${tele.ttft_ms.toFixed(1)} ms`);
  if (typeof tele.tokens_per_second === "number") pills.push(`${tele.tokens_per_second.toFixed(1)} tok/s`);
  if (typeof tele.acceptance_rate === "number") pills.push(`Accept ${(tele.acceptance_rate * 100).toFixed(0)}%`);
  const kvMode = tele.kv_quant_mode || statusCache.kv_quant_mode || "auto";
  const kvRatio =
    typeof tele.kv_compression_ratio === "number"
      ? tele.kv_compression_ratio
      : Number(statusCache.kv_compression_ratio || 1.0);
  const kvLabel =
    kvMode === "fp16"
      ? "FP16"
      : `TurboQuant 3.5-bit${kvRatio > 1.05 ? ` (${kvRatio.toFixed(2)}x)` : ""}`;
  pills.push(`KV: ${kvLabel}`);
  if (typeof tele.stage_hops === "number") pills.push(`Hops: ${tele.stage_hops}`);
  const cacheHit = tele.cacheHit ?? tele.cache_hit;
  if (typeof cacheHit === "string") pills.push(`Cache: ${cacheHit}`);
  const earlyExitLayer = tele.earlyExitLayer ?? tele.early_exit_layer;
  if (typeof earlyExitLayer === "number") pills.push(`EarlyExit: L${earlyExitLayer}`);
  const activeAdapter = tele.activeAdapter ?? tele.active_adapter;
  if (typeof activeAdapter === "string" && activeAdapter) pills.push(`LoRA: ${activeAdapter}`);
  const ragRoutePeers = tele.ragRoutePeers ?? tele.rag_route_peers;
  if (Array.isArray(ragRoutePeers) && ragRoutePeers.length > 0) pills.push(`RAGRoute: ${ragRoutePeers.length}`);
  const queueTier = tele.queueTier ?? tele.queue_tier;
  if (typeof queueTier === "string") pills.push(`Tier: ${queueTier}`);
  stripEl.innerHTML = pills.map((p) => `<span class="tele-pill">${escapeHtml(p)}</span>`).join("");
}
