import type { ChatMessage, SwarmStatus, TelemetryMeta } from "../shared/types.js";

export function escapeHtml(s: unknown): string {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function estimateTokens(text: string): number {
  return Math.ceil(String(text || "").length / 4);
}

const HIGHLIGHT_TOKEN_RE = new RegExp(
  [
    "(\\/\\/[^\\n]*|(?<!&)#[^\\n]*|--[^\\n]*|\\/\\*[\\s\\S]*?\\*\\/)",
    "(&quot;(?:\\\\&quot;|\\\\&#39;|\\\\.|(?!&quot;)[^\\n])*?&quot;|&#39;(?:\\\\&#39;|\\\\&quot;|\\\\.|(?!&#39;)[^\\n])*?&#39;|`(?:\\\\.|[^`\\n])*?`)",
    "(&(?:amp|lt|gt|quot|#39);)",
    "\\b(0[xXbBoO][0-9a-fA-F_]+|\\d[\\d_]*(?:\\.\\d[\\d_]*)?(?:[eE][+-]?\\d+)?)\\b",
    "\\b(as|async|await|break|case|catch|chan|class|const|continue|crate|debugger|declare|def|default|defer|del|delete|do|done|dyn|elif|else|enum|esac|except|export|extends|extern|fallthrough|false|False|fi|finally|fn|for|from|func|function|get|global|go|goto|if|impl|implements|import|in|instanceof|interface|iota|is|keyof|lambda|let|local|loop|map|match|mod|move|mut|namespace|never|new|nil|nonlocal|not|null|None|of|or|package|pass|private|protected|pub|public|raise|range|readonly|ref|return|select|self|set|static|struct|super|switch|then|this|throw|time|trait|true|True|try|type|typeof|undefined|unknown|unsafe|until|use|var|void|where|while|with|yield|SELECT|FROM|WHERE|INSERT|INTO|VALUES|UPDATE|SET|DELETE|CREATE|TABLE|ALTER|DROP|JOIN|INNER|LEFT|RIGHT|OUTER|ON|GROUP|BY|ORDER|ASC|DESC|LIMIT|OFFSET|HAVING|UNION|ALL|AND|OR|NOT|NULL|IS|IN|EXISTS|DISTINCT|PRIMARY|KEY|FOREIGN|REFERENCES|INDEX|select|from|where|insert|into|values|update|create|table|alter|drop|join|inner|left|right|outer|on|group|by|order|asc|desc|limit|offset|having|union|all|and|exists|distinct|primary|key|foreign|references|index)\\b",
    "\\b(bool|char|str|String|usize|isize|u8|u16|u32|u64|u128|i8|i16|i32|i64|i128|f32|f64|Vec|Option|Result|Box|Arc|Rc|HashMap|BTreeMap|HashSet|Path|PathBuf|Self|number|string|boolean|bigint|symbol|object|Promise|Record|Array|Map|Set|Error|int|float|bytes|list|dict|tuple|int8|int16|int32|int64|uint|uint8|uint16|uint32|uint64|float32|float64|rune|byte|error|any|VARCHAR|INT|INTEGER|BIGINT|BOOLEAN|TEXT|TIMESTAMP|JSONB|UUID|varchar|integer|text|timestamp|jsonb|uuid|[A-Z][a-zA-Z0-9_]*[a-z][a-zA-Z0-9_]*)\\b",
  ].join("|"),
  "g",
);

export function highlightCode(code: string): string {
  const escaped = escapeHtml(code);
  return escaped.replace(
    HIGHLIGHT_TOKEN_RE,
    (
      match: string,
      cmt?: string,
      str?: string,
      entity?: string,
      num?: string,
      kw?: string,
      typ?: string,
    ) => {
      if (cmt !== undefined) return `<span class="tok-cmt">${cmt}</span>`;
      if (str !== undefined) return `<span class="tok-str">${str}</span>`;
      if (entity !== undefined) return entity;
      if (num !== undefined) return `<span class="tok-num">${num}</span>`;
      if (kw !== undefined) return `<span class="tok-kw">${kw}</span>`;
      if (typ !== undefined) return `<span class="tok-type">${typ}</span>`;
      return match;
    },
  );
}

const INLINE_TOKEN_RE =
  /`([^`]+)`|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)|\*\*([^*]+)\*\*|\*([^*]+)\*/g;

function renderInline(line: string): string {
  const escaped = escapeHtml(line);
  return escaped.replace(
    INLINE_TOKEN_RE,
    (
      match: string,
      code?: string,
      linkText?: string,
      linkUrl?: string,
      bold?: string,
      italic?: string,
    ) => {
      if (code !== undefined) return `<code class="inline-code">${code}</code>`;
      if (linkText !== undefined && linkUrl !== undefined) {
        return `<a href="${linkUrl}" target="_blank" rel="noopener noreferrer">${linkText}</a>`;
      }
      if (bold !== undefined) return `<strong>${bold}</strong>`;
      if (italic !== undefined) return `<em>${italic}</em>`;
      return match;
    },
  );
}

function renderCodeBlock(langRaw: string, rawCode: string, streaming: boolean): string {
  const lang = escapeHtml(langRaw.trim() || "text");
  const streamingCls = streaming ? " is-streaming" : "";
  return `<div class="code-block${streamingCls}"><div class="code-header code-head"><span class="code-lang">${lang}</span><button type="button" class="copy-code-btn copy-btn">Copy</button></div><pre><code>${highlightCode(rawCode)}</code></pre></div>`;
}

export function renderMarkdown(md: string): string {
  const text = String(md || "");
  if (!text) return "<p></p>";

  const renderProse = (segment: string): string => {
    const lines = segment.split(/\r?\n/);
    let acc = "";
    let listTag: "ul" | "ol" | null = null;
    const closeList = (): void => {
      if (listTag) {
        acc += `</${listTag}>`;
        listTag = null;
      }
    };
    for (const raw of lines) {
      const line = raw.trimEnd();
      const ulMatch = /^[-*]\s+(.*)$/.exec(line);
      const olMatch = /^\d+\.\s+(.*)$/.exec(line);
      if (ulMatch) {
        if (listTag !== "ul") {
          closeList();
          acc += "<ul>";
          listTag = "ul";
        }
        acc += `<li>${renderInline(ulMatch[1] ?? "")}</li>`;
        continue;
      }
      if (olMatch) {
        if (listTag !== "ol") {
          closeList();
          acc += "<ol>";
          listTag = "ol";
        }
        acc += `<li>${renderInline(olMatch[1] ?? "")}</li>`;
        continue;
      }
      closeList();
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
    closeList();
    return acc;
  };

  const lines = text.split(/\r?\n/);
  let html = "";
  let inFence = false;
  let fenceLang = "";
  let codeLines: string[] = [];
  let proseLines: string[] = [];

  for (const line of lines) {
    if (!inFence) {
      const openMatch = /^[ ]{0,3}```([a-zA-Z0-9_+#.-]*)[ \t]*$/.exec(line);
      if (openMatch) {
        if (proseLines.length > 0) {
          html += renderProse(proseLines.join("\n"));
          proseLines = [];
        }
        inFence = true;
        fenceLang = openMatch[1] ?? "";
        codeLines = [];
        continue;
      }
      proseLines.push(line);
    } else if (/^[ ]{0,3}```[ \t]*$/.test(line)) {
      html += renderCodeBlock(fenceLang, codeLines.join("\n"), false);
      inFence = false;
      fenceLang = "";
      codeLines = [];
    } else {
      codeLines.push(line);
    }
  }

  if (inFence) {
    html += renderCodeBlock(fenceLang, codeLines.join("\n"), true);
  } else if (proseLines.length > 0) {
    html += renderProse(proseLines.join("\n"));
  }
  return html || "<p></p>";
}

export function bindCodeCopyHandler(containerEl: HTMLElement): void {
  const timers = new WeakMap<HTMLElement, ReturnType<typeof setTimeout>>();
  containerEl.addEventListener("click", (e) => {
    const btn = (e.target as HTMLElement | null)?.closest<HTMLElement>(
      ".copy-code-btn, .copy-btn",
    );
    if (!btn) return;
    const block = btn.closest(".code-block");
    const codeEl = block?.querySelector("pre code");
    const codeText = codeEl?.textContent ?? "";
    void (async () => {
      try {
        await navigator.clipboard.writeText(codeText);
        btn.textContent = "Copied";
        btn.classList.add("copied");
        const prev = timers.get(btn);
        if (prev) clearTimeout(prev);
        timers.set(
          btn,
          setTimeout(() => {
            btn.textContent = "Copy";
            btn.classList.remove("copied");
            timers.delete(btn);
          }, 1200),
        );
      } catch {
        // Clipboard API unavailable in headless/non-HTTPS contexts
      }
    })();
  });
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
  const parts: string[] = [];
  if (typeof tele.rag_chunks_label === "string") parts.push(tele.rag_chunks_label);
  if (typeof tele.ttft_ms === "number") parts.push(`TTFT ${tele.ttft_ms.toFixed(0)} ms`);
  if (typeof tele.tokens_per_second === "number") parts.push(`${tele.tokens_per_second.toFixed(1)} tok/s`);
  if (typeof tele.stage_hops === "number") {
    parts.push(`${tele.stage_hops} ${tele.stage_hops === 1 ? "hop" : "hops"}`);
  }

  const kvMode = tele.kv_quant_mode || statusCache.kv_quant_mode || "auto";
  const kvRatio =
    typeof tele.kv_compression_ratio === "number"
      ? tele.kv_compression_ratio
      : Number(statusCache.kv_compression_ratio || 1.0);
  const kvLabel =
    kvMode === "fp16"
      ? "FP16"
      : `TurboQuant 3.5-bit${kvRatio > 1.05 ? ` (${kvRatio.toFixed(2)}x)` : ""}`;
  parts.push(kvLabel);

  const cacheHit = tele.cacheHit ?? tele.cache_hit;
  if (typeof cacheHit === "string") {
    parts.push(cacheHit === "none" ? "Cache miss" : `Cache ${cacheHit}`);
  }

  const breakdownRows: Array<[string, string]> = [];
  if (typeof tele.ttft_ms === "number") {
    breakdownRows.push(["TTFT (time to first token)", `${tele.ttft_ms.toFixed(1)} ms`]);
  }
  if (typeof tele.tokens_per_second === "number") {
    breakdownRows.push(["Generation speed", `${tele.tokens_per_second.toFixed(1)} tok/s`]);
  }
  if (typeof tele.acceptance_rate === "number") {
    breakdownRows.push(["Accept % (speculative drafts)", `${(tele.acceptance_rate * 100).toFixed(0)}%`]);
  }
  if (typeof tele.stage_hops === "number") {
    breakdownRows.push(["Hops (pipeline stages)", String(tele.stage_hops)]);
  }
  breakdownRows.push(["KV (cache precision)", kvLabel]);
  const earlyExitLayer = tele.earlyExitLayer ?? tele.early_exit_layer;
  if (typeof earlyExitLayer === "number") {
    breakdownRows.push(["Early exit layer", `Layer ${earlyExitLayer}`]);
  }
  const activeAdapter = tele.activeAdapter ?? tele.active_adapter;
  if (typeof activeAdapter === "string" && activeAdapter) {
    breakdownRows.push(["LoRA adapter", activeAdapter]);
  }
  const ragRoutePeers = tele.ragRoutePeers ?? tele.rag_route_peers;
  if (Array.isArray(ragRoutePeers) && ragRoutePeers.length > 0) {
    breakdownRows.push(["RAGRoute (peers queried)", String(ragRoutePeers.length)]);
  }
  const queueTier = tele.queueTier ?? tele.queue_tier;
  if (typeof queueTier === "string") {
    breakdownRows.push(["Tier (scheduling priority)", queueTier]);
  }

  const rowsHtml = breakdownRows
    .map(
      ([k, v]) =>
        `<div class="telemetry-breakdown-row"><span class="telemetry-breakdown-label">${escapeHtml(k)}</span><span class="tabular-nums">${escapeHtml(v)}</span></div>`,
    )
    .join("");

  stripEl.innerHTML = `
    <button type="button" class="telemetry-summary-btn" aria-expanded="false" title="Click for metric breakdown">${escapeHtml(parts.join(" · "))}</button>
    <div class="telemetry-breakdown" role="region" aria-label="Response telemetry breakdown">${rowsHtml}</div>
  `;

  const summaryBtn = stripEl.querySelector<HTMLButtonElement>(".telemetry-summary-btn");
  summaryBtn?.addEventListener("click", () => {
    const isOpen = stripEl.classList.toggle("open");
    summaryBtn.setAttribute("aria-expanded", String(isOpen));
  });
}
