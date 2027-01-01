"use strict";
(() => {
  // src/shared/api-client.ts
  var LEGACY_SESSION_TOKEN_KEY = "harmony.dashboard.token";
  function getAuthTokenStorageKey() {
    const port = typeof window !== "undefined" ? window.location?.port : "";
    return `harmony_api_token_${port || "default"}`;
  }
  var ApiError = class extends Error {
    status;
    constructor(message, status) {
      super(message);
      this.name = "ApiError";
      this.status = status;
    }
  };
  function mustGetElementById(id) {
    const el2 = document.getElementById(id);
    if (!el2) {
      throw new Error(`Expected DOM element #${id}`);
    }
    return el2;
  }
  function normalizeHealthStatus(status) {
    const upper = String(status ?? "HEALTHY").toUpperCase();
    if (upper === "QUARANTINED") return "QUARANTINED";
    if (upper === "DEGRADED") return "DEGRADED";
    return "HEALTHY";
  }
  function getAuthToken() {
    const key = getAuthTokenStorageKey();
    try {
      const token = localStorage.getItem(key);
      if (token) return token;
    } catch {
    }
    try {
      const legacy = sessionStorage.getItem(LEGACY_SESSION_TOKEN_KEY);
      if (legacy) {
        try {
          localStorage.setItem(key, legacy);
          sessionStorage.removeItem(LEGACY_SESSION_TOKEN_KEY);
        } catch {
        }
        return legacy;
      }
    } catch {
    }
    return "";
  }
  function setAuthToken(token) {
    const trimmed = token.trim();
    const key = getAuthTokenStorageKey();
    try {
      if (!trimmed) localStorage.removeItem(key);
      else localStorage.setItem(key, trimmed);
    } catch {
    }
    try {
      sessionStorage.removeItem(LEGACY_SESSION_TOKEN_KEY);
    } catch {
    }
  }
  function authHeaders(extra = {}) {
    const headers = {};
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
  function apiFetch(url, options = {}) {
    return fetch(url, {
      ...options,
      headers: authHeaders(options.headers)
    });
  }
  async function fetchJson(url, options = {}) {
    const extraHeaders = authHeaders(options.headers);
    const res = await apiFetch(url, {
      ...options,
      headers: { Accept: "application/json", ...extraHeaders }
    });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new ApiError(errBody.error?.message ?? `${url} failed (${res.status})`, res.status);
    }
    return await res.json();
  }
  async function fetchText(url, accept = "text/plain") {
    const res = await apiFetch(url, {
      headers: { Accept: accept }
    });
    if (!res.ok) {
      throw new ApiError(`${url} failed (${res.status})`, res.status);
    }
    return res.text();
  }
  function apiGetStatus() {
    return fetchJson("/v1/swarm/status?format=json");
  }
  async function apiVerifyTokenWithStatus(token) {
    const trimmed = token.trim();
    const res = await fetch("/v1/swarm/status?format=json", {
      headers: {
        Accept: "application/json",
        Authorization: `Bearer ${trimmed}`
      }
    });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new ApiError(
        errBody.error?.message ?? `/v1/swarm/status?format=json failed (${res.status})`,
        res.status
      );
    }
    return await res.json();
  }
  function apiGetMetrics() {
    return fetchText("/metrics?format=prom", "text/plain");
  }
  function apiRevealCredentials() {
    return fetchJson("/v1/swarm/credentials/reveal", {
      method: "POST"
    });
  }
  function apiAckCredentials() {
    return fetchJson("/v1/swarm/credentials/ack", {
      method: "POST"
    });
  }
  function apiRotateToken() {
    return fetchJson("/v1/swarm/token/rotate", {
      method: "POST",
      headers: { "X-Harmony-Action": "rotate-token" }
    });
  }
  function apiGetRecommendation(params) {
    const qs = new URLSearchParams();
    if (params?.workload) qs.set("workload", params.workload);
    if (params?.preset) qs.set("preset", params.preset);
    const suffix = qs.toString();
    return fetchJson(
      suffix ? `/v1/swarm/recommend?${suffix}` : "/v1/swarm/recommend"
    );
  }
  function apiSaveProfile(payload) {
    return fetchJson("/v1/swarm/profile", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
  }
  function apiListDocuments() {
    return fetchJson("/v1/rag/documents");
  }
  function apiDeleteDocument(id) {
    return fetchJson(`/v1/rag/documents/${encodeURIComponent(id)}`, {
      method: "DELETE"
    });
  }
  var ExponentialBackoffPoller = class {
    constructor(onPoll, onStatusChange, onUnauthorized, baseIntervalMs = 1500, maxBackoffMs = 15e3) {
      this.onPoll = onPoll;
      this.onStatusChange = onStatusChange;
      this.onUnauthorized = onUnauthorized;
      this.baseIntervalMs = baseIntervalMs;
      this.maxBackoffMs = maxBackoffMs;
    }
    onPoll;
    onStatusChange;
    onUnauthorized;
    timerId = null;
    failureCount = 0;
    paused = false;
    baseIntervalMs;
    maxBackoffMs;
    isPaused() {
      return this.paused;
    }
    getFailureCount() {
      return this.failureCount;
    }
    nextDelayMs() {
      if (this.failureCount === 0) return this.baseIntervalMs;
      return Math.min(this.maxBackoffMs, this.baseIntervalMs * Math.pow(2, this.failureCount - 1));
    }
    setIntervalMs(ms) {
      this.baseIntervalMs = Math.max(250, ms);
      this.scheduleNext();
    }
    pause() {
      this.paused = true;
      if (this.timerId !== null) {
        clearTimeout(this.timerId);
        this.timerId = null;
      }
    }
    resume() {
      this.paused = false;
      void this.runOnce();
    }
    start() {
      this.paused = false;
      void this.runOnce();
    }
    async runOnce() {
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
    scheduleNext() {
      if (this.timerId !== null) {
        clearTimeout(this.timerId);
        this.timerId = null;
      }
      if (this.paused) return;
      this.timerId = setTimeout(() => {
        void this.runOnce();
      }, this.nextDelayMs());
    }
  };

  // src/shared/theme.ts
  var THEME_STORAGE_KEY = "harmony.theme";
  function getStoredThemePreference() {
    try {
      const raw = localStorage.getItem(THEME_STORAGE_KEY);
      if (raw === "dark" || raw === "light" || raw === "system") {
        return raw;
      }
    } catch {
    }
    return "dark";
  }
  function resolveTheme(pref) {
    if (pref === "light" || pref === "dark") return pref;
    if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
      return window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
    }
    return "dark";
  }
  function applyThemePreference(pref) {
    const resolved = resolveTheme(pref);
    if (typeof document !== "undefined") {
      document.documentElement.setAttribute("data-theme", resolved);
      document.documentElement.setAttribute("data-theme-pref", pref);
    }
    try {
      localStorage.setItem(THEME_STORAGE_KEY, pref);
    } catch {
    }
    return resolved;
  }
  function initThemeSwitcher(container = document, onThemeChange) {
    const syncButtons = (pref) => {
      const btns2 = Array.from(container.querySelectorAll("[data-theme-option]"));
      for (const btn of btns2) {
        const opt = btn.dataset.themeOption;
        const active = opt === pref;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-pressed", active ? "true" : "false");
      }
    };
    const initialPref = getStoredThemePreference();
    const initialResolved = applyThemePreference(initialPref);
    syncButtons(initialPref);
    onThemeChange?.(initialResolved, initialPref);
    const btns = Array.from(container.querySelectorAll("[data-theme-option]"));
    for (const btn of btns) {
      btn.addEventListener("click", () => {
        const next = btn.dataset.themeOption;
        if (next !== "dark" && next !== "light" && next !== "system") return;
        const resolved = applyThemePreference(next);
        syncButtons(next);
        onThemeChange?.(resolved, next);
      });
    }
    if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
      const mql = window.matchMedia("(prefers-color-scheme: light)");
      const handleMediaChange = () => {
        const currentPref = getStoredThemePreference();
        if (currentPref === "system") {
          const resolved = applyThemePreference("system");
          syncButtons("system");
          onThemeChange?.(resolved, "system");
        }
      };
      if (typeof mql.addEventListener === "function") {
        mql.addEventListener("change", handleMediaChange);
      }
    }
  }

  // src/dashboard/auth-modal.ts
  var INVALID_TOKEN_MESSAGE = "Authentication failed: token does not match the gateway's active API token printed in your terminal.";
  var AuthModalController = class {
    overlayEl;
    cardEl;
    inputEl;
    toggleVisBtn;
    copyBtn;
    errorEl;
    saveBtn;
    cancelBtn;
    verifyStatus;
    onAuthenticated;
    onAuthStatusChange;
    verifying = false;
    authRequired = true;
    isAuthenticated = false;
    manualOpen = false;
    attentionTimer = null;
    constructor(options = {}) {
      this.overlayEl = mustGetElementById("auth-overlay");
      this.cardEl = this.overlayEl.querySelector(".modal-card");
      this.inputEl = mustGetElementById("token-input");
      this.toggleVisBtn = mustGetElementById("token-toggle-vis");
      this.copyBtn = mustGetElementById("token-copy");
      this.errorEl = mustGetElementById("token-error");
      this.saveBtn = mustGetElementById("token-save");
      this.cancelBtn = mustGetElementById("token-cancel");
      this.verifyStatus = options.verifyStatus ?? ((token) => apiVerifyTokenWithStatus(token));
      this.onAuthenticated = options.onAuthenticated;
      this.onAuthStatusChange = options.onAuthStatusChange;
      this.syncDismissControls();
      this.bindEvents();
    }
    isOpen() {
      return this.overlayEl.classList.contains("show");
    }
    isBlocking() {
      return this.authRequired && !this.isAuthenticated;
    }
    isManualOpen() {
      return this.manualOpen;
    }
    setAuthState(authRequired, isAuthenticated) {
      this.authRequired = authRequired;
      this.isAuthenticated = isAuthenticated;
      if (this.isOpen()) {
        this.syncDismissControls();
        this.syncPageInert(this.isBlocking());
      } else {
        this.syncPageInert(false);
      }
    }
    requireAuth() {
      this.authRequired = true;
      this.isAuthenticated = false;
      this.manualOpen = false;
      this.show();
    }
    openManual() {
      this.manualOpen = true;
      this.show();
    }
    show() {
      const wasOpen = this.isOpen();
      this.overlayEl.classList.add("show");
      this.overlayEl.setAttribute("aria-hidden", "false");
      this.syncDismissControls();
      this.syncPageInert(this.isBlocking());
      if (!wasOpen) {
        this.inputEl.type = "password";
        this.syncToggleButton();
        this.inputEl.value = getAuthToken();
        this.clearError();
        this.inputEl.focus();
      }
    }
    hide(force = false) {
      if (!force && this.isOpen() && this.isBlocking()) {
        this.triggerAttention();
        return;
      }
      this.overlayEl.classList.remove("show");
      this.overlayEl.setAttribute("aria-hidden", "true");
      this.manualOpen = false;
      this.syncPageInert(false);
      this.clearAttention();
      this.inputEl.type = "password";
      this.syncToggleButton();
      this.clearError();
    }
    toggleVisibility() {
      const showPlain = this.inputEl.type === "password";
      this.inputEl.type = showPlain ? "text" : "password";
      this.syncToggleButton();
    }
    async copyToken() {
      const value = this.inputEl.value.trim();
      if (!value) {
        this.showError("Nothing to copy: paste or enter a token first.");
        return;
      }
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        try {
          await navigator.clipboard.writeText(value);
          this.copyBtn.textContent = "Copied";
          setTimeout(() => {
            this.copyBtn.textContent = "Copy";
          }, 1200);
        } catch {
          this.showError("Clipboard copy is unavailable in this browser context.");
        }
      }
    }
    async saveToken() {
      if (this.verifying) return false;
      const candidate = this.inputEl.value.trim();
      if (!candidate) {
        this.showError("Please enter the API token printed in your terminal.");
        this.focusAndSelectInput();
        return false;
      }
      this.verifying = true;
      this.saveBtn.disabled = true;
      this.saveBtn.textContent = "Verifying...";
      this.clearError();
      try {
        const status = await this.verifyStatus(candidate);
        setAuthToken(candidate);
        this.isAuthenticated = true;
        if (status && typeof status === "object" && "api_auth_enabled" in status) {
          this.authRequired = Boolean(status.api_auth_enabled);
        }
        this.clearError();
        this.hide(true);
        this.onAuthStatusChange?.(true, "");
        this.onAuthenticated?.();
        return true;
      } catch (err) {
        if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
          this.showError(INVALID_TOKEN_MESSAGE);
          this.onAuthStatusChange?.(false, String(err.status));
        } else {
          const msg = err instanceof Error ? err.message : String(err);
          this.showError(`Failed to verify token: ${msg}`);
        }
        this.focusAndSelectInput();
        return false;
      } finally {
        this.verifying = false;
        this.saveBtn.disabled = false;
        this.saveBtn.textContent = "Save Token";
      }
    }
    focusAndSelectInput() {
      this.inputEl.focus();
      if (typeof this.inputEl.select === "function") {
        this.inputEl.select();
      }
    }
    syncDismissControls() {
      const blocking = this.isBlocking();
      this.cancelBtn.hidden = blocking;
      this.cancelBtn.disabled = blocking;
    }
    syncPageInert(locked) {
      document.body.classList.toggle("auth-locked", locked);
      for (const child of Array.from(document.body.children)) {
        if (child === this.overlayEl || child.tagName === "SCRIPT") continue;
        if (locked) {
          child.setAttribute("inert", "");
          if ("inert" in child) {
            child.inert = true;
          }
        } else {
          child.removeAttribute("inert");
          if ("inert" in child) {
            child.inert = false;
          }
        }
      }
    }
    clearAttention() {
      if (this.attentionTimer !== null) {
        clearTimeout(this.attentionTimer);
        this.attentionTimer = null;
      }
      this.cardEl?.classList.remove("auth-attention");
    }
    triggerAttention() {
      this.inputEl.focus();
      if (!this.cardEl) return;
      this.clearAttention();
      void this.cardEl.offsetWidth;
      this.cardEl.classList.add("auth-attention");
      this.attentionTimer = setTimeout(() => {
        this.cardEl?.classList.remove("auth-attention");
        this.attentionTimer = null;
      }, 300);
    }
    showError(message) {
      this.errorEl.textContent = message;
      this.errorEl.hidden = false;
    }
    clearError() {
      this.errorEl.textContent = "";
      this.errorEl.hidden = true;
    }
    syncToggleButton() {
      const isVisible = this.inputEl.type === "text";
      this.toggleVisBtn.textContent = isVisible ? "Hide" : "Show";
      this.toggleVisBtn.setAttribute("aria-label", isVisible ? "Hide token" : "Show token");
      this.toggleVisBtn.setAttribute("aria-pressed", isVisible ? "true" : "false");
    }
    bindEvents() {
      this.saveBtn.addEventListener("click", () => {
        void this.saveToken();
      });
      this.cancelBtn.addEventListener("click", () => {
        if (this.isBlocking()) {
          this.triggerAttention();
          return;
        }
        this.hide();
      });
      this.toggleVisBtn.addEventListener("click", () => this.toggleVisibility());
      this.copyBtn.addEventListener("click", () => {
        void this.copyToken();
      });
      this.overlayEl.addEventListener("click", (e) => {
        if (e.target !== this.overlayEl) return;
        if (this.isBlocking()) {
          this.triggerAttention();
        } else {
          this.hide();
        }
      });
      document.addEventListener(
        "keydown",
        (e) => {
          if (e.key !== "Escape" || !this.overlayEl.isConnected || !this.isOpen()) return;
          e.preventDefault();
          e.stopImmediatePropagation();
          if (this.isBlocking()) {
            this.triggerAttention();
          } else {
            this.hide();
          }
        },
        true
      );
      this.inputEl.addEventListener("input", () => {
        if (!this.errorEl.hidden) this.clearError();
      });
      this.inputEl.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          void this.saveToken();
        }
      });
    }
  };

  // src/chat/message-list.ts
  function escapeHtml(s) {
    return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }
  var HIGHLIGHT_TOKEN_RE = new RegExp(
    [
      "(\\/\\/[^\\n]*|(?<!&)#[^\\n]*|--[^\\n]*|\\/\\*[\\s\\S]*?\\*\\/)",
      "(&quot;(?:\\\\&quot;|\\\\&#39;|\\\\.|(?!&quot;)[^\\n])*?&quot;|&#39;(?:\\\\&#39;|\\\\&quot;|\\\\.|(?!&#39;)[^\\n])*?&#39;|`(?:\\\\.|[^`\\n])*?`)",
      "(&(?:amp|lt|gt|quot|#39);)",
      "\\b(0[xXbBoO][0-9a-fA-F_]+|\\d[\\d_]*(?:\\.\\d[\\d_]*)?(?:[eE][+-]?\\d+)?)\\b",
      "\\b(as|async|await|break|case|catch|chan|class|const|continue|crate|debugger|declare|def|default|defer|del|delete|do|done|dyn|elif|else|enum|esac|except|export|extends|extern|fallthrough|false|False|fi|finally|fn|for|from|func|function|get|global|go|goto|if|impl|implements|import|in|instanceof|interface|iota|is|keyof|lambda|let|local|loop|map|match|mod|move|mut|namespace|never|new|nil|nonlocal|not|null|None|of|or|package|pass|private|protected|pub|public|raise|range|readonly|ref|return|select|self|set|static|struct|super|switch|then|this|throw|time|trait|true|True|try|type|typeof|undefined|unknown|unsafe|until|use|var|void|where|while|with|yield|SELECT|FROM|WHERE|INSERT|INTO|VALUES|UPDATE|SET|DELETE|CREATE|TABLE|ALTER|DROP|JOIN|INNER|LEFT|RIGHT|OUTER|ON|GROUP|BY|ORDER|ASC|DESC|LIMIT|OFFSET|HAVING|UNION|ALL|AND|OR|NOT|NULL|IS|IN|EXISTS|DISTINCT|PRIMARY|KEY|FOREIGN|REFERENCES|INDEX|select|from|where|insert|into|values|update|create|table|alter|drop|join|inner|left|right|outer|on|group|by|order|asc|desc|limit|offset|having|union|all|and|exists|distinct|primary|key|foreign|references|index)\\b",
      "\\b(bool|char|str|String|usize|isize|u8|u16|u32|u64|u128|i8|i16|i32|i64|i128|f32|f64|Vec|Option|Result|Box|Arc|Rc|HashMap|BTreeMap|HashSet|Path|PathBuf|Self|number|string|boolean|bigint|symbol|object|Promise|Record|Array|Map|Set|Error|int|float|bytes|list|dict|tuple|int8|int16|int32|int64|uint|uint8|uint16|uint32|uint64|float32|float64|rune|byte|error|any|VARCHAR|INT|INTEGER|BIGINT|BOOLEAN|TEXT|TIMESTAMP|JSONB|UUID|varchar|integer|text|timestamp|jsonb|uuid|[A-Z][a-zA-Z0-9_]*[a-z][a-zA-Z0-9_]*)\\b"
    ].join("|"),
    "g"
  );

  // src/dashboard/charts.ts
  var THROUGHPUT_ROLLING_WINDOW_MS = 5e3;
  var PALETTE = ["#3b82f6", "#22b573", "#eab308", "#0ea5e9", "#f97316", "#ec4899", "#14b8a6", "#6366f1"];
  function shortPeer(peerId) {
    return (peerId || "unknown").slice(0, 8);
  }
  function colorForPeer(peerId) {
    let hash = 0;
    for (let i = 0; i < peerId.length; i++) hash = (hash << 5) - hash + peerId.charCodeAt(i) | 0;
    return PALETTE[Math.abs(hash) % PALETTE.length] ?? "#3b82f6";
  }
  function statusCell(kind, label) {
    return `<span class="status-cell ${kind}">${escapeHtml(label)}</span>`;
  }
  function isLocalInProcessPeer(peer, status) {
    if (peer.is_local === true) return true;
    return Boolean(status.peer_id) && peer.peer_id === status.peer_id;
  }
  function computeRollingThroughputToks(history2, nowMs, totalVerified, backendTokPerSec, windowMs = THROUGHPUT_ROLLING_WINDOW_MS) {
    const safeBackend = Number.isFinite(backendTokPerSec) && backendTokPerSec > 0 ? backendTokPerSec : 0;
    if (!history2.length) {
      return safeBackend;
    }
    const cutoff = nowMs - windowMs;
    const anchor = history2.find((point) => point.at >= cutoff) ?? history2[history2.length - 1];
    if (!anchor || nowMs <= anchor.at) {
      return safeBackend;
    }
    const dtSec = (nowMs - anchor.at) / 1e3;
    const deltaTokens = Math.max(0, totalVerified - anchor.totalVerified);
    const windowedRate = dtSec > 0 ? deltaTokens / dtSec : 0;
    return windowedRate > 0 ? windowedRate : safeBackend;
  }
  function attachChartCrosshair(svg, tooltipEl, pointCount, padL, innerW, padT, innerH, formatTooltip) {
    if (!tooltipEl || pointCount <= 0) {
      if (tooltipEl) tooltipEl.hidden = true;
      return;
    }
    let crosshair = svg.querySelector(".chart-crosshair");
    if (!crosshair) {
      crosshair = document.createElementNS("http://www.w3.org/2000/svg", "line");
      crosshair.setAttribute("class", "chart-crosshair");
      crosshair.setAttribute("y1", String(padT));
      crosshair.setAttribute("y2", String(padT + innerH));
      crosshair.setAttribute("stroke", "var(--stroke-strong)");
      crosshair.setAttribute("stroke-width", "1");
      crosshair.setAttribute("stroke-dasharray", "3 3");
      crosshair.style.display = "none";
      svg.appendChild(crosshair);
    }
    svg.onmousemove = (ev) => {
      const rect = svg.getBoundingClientRect();
      if (!rect.width) return;
      const relX = (ev.clientX - rect.left) / rect.width * 800;
      const ratio = Math.max(0, Math.min(1, (relX - padL) / Math.max(1, innerW)));
      const idx = pointCount <= 1 ? 0 : Math.round(ratio * (pointCount - 1));
      const snapX = padL + (pointCount <= 1 ? 0 : idx / (pointCount - 1) * innerW);
      crosshair?.setAttribute("x1", String(snapX));
      crosshair?.setAttribute("x2", String(snapX));
      if (crosshair) crosshair.style.display = "block";
      tooltipEl.textContent = formatTooltip(idx);
      tooltipEl.hidden = false;
    };
    svg.onmouseleave = () => {
      if (crosshair) crosshair.style.display = "none";
      tooltipEl.hidden = true;
    };
  }
  function drawLineChart(svg, seriesByName, options) {
    const width = 800;
    const height = 190;
    const padL = 48;
    const padR = 12;
    const padT = 12;
    const padB = 20;
    const innerW = width - padL - padR;
    const innerH = height - padT - padB;
    const allValues = [];
    for (const series of Object.values(seriesByName)) {
      for (const point of series) {
        if (point.y !== null && Number.isFinite(point.y)) {
          allValues.push(point.y);
        }
      }
    }
    const minY = allValues.length > 0 ? Math.min(options.minY ?? 0, ...allValues) : options.minY ?? 0;
    const maxY = allValues.length > 0 ? Math.max(Math.max(...allValues) * 1.2, options.minMaxY ?? 0.1, minY + 1e-3) : Math.max(options.emptyMaxY ?? 1, minY + 1e-3);
    const spanY = Math.max(1e-6, maxY - minY);
    const grid = [];
    for (let i = 0; i <= 4; i++) {
      const y = padT + innerH * i / 4;
      const value = maxY - (maxY - minY) * i / 4;
      grid.push(`<line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="var(--chart-grid)" stroke-width="1" />`);
      grid.push(`<text x="6" y="${y + 4}" fill="var(--muted)" font-size="10" font-family="var(--mono)">${value.toFixed(1)}</text>`);
    }
    const lines = [];
    const xScale = (idx, len) => padL + (len <= 1 ? 0 : idx / (len - 1) * innerW);
    const yScale = (value) => padT + (maxY - value) / spanY * innerH;
    for (const [name, series] of Object.entries(seriesByName)) {
      if (!series.length) continue;
      const color = options.colors?.[name] ?? "var(--accent)";
      const segments = [];
      let currentPts = [];
      const flushSegment = () => {
        if (currentPts.length >= 2) {
          const d = currentPts.map((pt, i) => `${i === 0 ? "M" : "L"}${pt.x},${pt.y}`).join(" ");
          segments.push(`<path data-series="${escapeHtml(name)}" d="${d}" fill="none" stroke="${color}" stroke-width="2" />`);
        } else if (currentPts.length === 1 && currentPts[0]) {
          segments.push(`<circle data-series="${escapeHtml(name)}" cx="${currentPts[0].x}" cy="${currentPts[0].y}" r="3" fill="${color}" />`);
        }
        currentPts = [];
      };
      series.forEach((p, idx) => {
        if (p.y === null || !Number.isFinite(p.y)) {
          flushSegment();
          return;
        }
        currentPts.push({ x: xScale(idx, series.length), y: yScale(p.y) });
      });
      flushSegment();
      lines.push(...segments);
    }
    const emptyOverlay = allValues.length === 0 && options.emptyLabel ? `<text x="${padL + innerW / 2}" y="${padT + innerH / 2 + 4}" text-anchor="middle" fill="var(--muted)" font-size="12" font-family="var(--sans)">${escapeHtml(options.emptyLabel)}</text>` : "";
    svg.innerHTML = `<rect x="0" y="0" width="${width}" height="${height}" fill="var(--chart-bg)" />${grid.join("")}${lines.join("")}${emptyOverlay}`;
    const hist = options.history ?? [];
    attachChartCrosshair(
      svg,
      options.tooltipEl ?? null,
      hist.length,
      padL,
      innerW,
      padT,
      innerH,
      (idx) => {
        const pt = hist[idx];
        if (!pt) return "";
        const time = new Date(pt.at).toLocaleTimeString();
        const vals = Object.entries(seriesByName).map(([peerId, s]) => {
          const val = s[idx]?.y;
          return val !== null && val !== void 0 ? `${shortPeer(peerId)}: ${val.toFixed(1)} ms` : null;
        }).filter(Boolean).join(" \xB7 ");
        return vals ? `${time} \xB7 ${vals}` : time;
      }
    );
  }
  function updateRttChart(status, history2, hiddenRttPeers2) {
    const svg = document.getElementById("rtt-chart");
    const legend = document.getElementById("rtt-legend");
    const tooltipEl = document.getElementById("rtt-tooltip");
    if (!svg || !legend) return;
    const peers = (status.peers || []).slice().sort((a, b) => (a.layer_range?.start || 0) - (b.layer_range?.start || 0));
    const colors = {};
    const seriesByPeer = {};
    for (const peer of peers) {
      if (isLocalInProcessPeer(peer, status) || hiddenRttPeers2.has(peer.peer_id)) continue;
      const series = history2.map((h) => {
        const raw = h.rttByPeer[peer.peer_id];
        return { y: raw !== null && raw !== void 0 && Number.isFinite(Number(raw)) ? Number(raw) : null };
      });
      if (!series.some((pt) => pt.y !== null)) continue;
      colors[peer.peer_id] = colorForPeer(peer.peer_id);
      seriesByPeer[peer.peer_id] = series;
    }
    drawLineChart(svg, seriesByPeer, {
      colors,
      minY: 0,
      minMaxY: 0.1,
      emptyMaxY: 1,
      emptyLabel: "No remote QUIC RTT samples yet",
      tooltipEl,
      history: history2
    });
    legend.innerHTML = peers.map((peer) => {
      const color = colorForPeer(peer.peer_id);
      const rangeText = `[${Number(peer.layer_range?.start || 0)}, ${Number(peer.layer_range?.end || 0)})`;
      if (isLocalInProcessPeer(peer, status)) {
        return `<span class="legend-item off" data-local-peer="${escapeHtml(peer.peer_id)}"><span class="legend-dot" style="background:var(--muted)"></span>${escapeHtml(shortPeer(peer.peer_id))} ${rangeText} in-process</span>`;
      }
      const cls = hiddenRttPeers2.has(peer.peer_id) ? "legend-item off" : "legend-item";
      const hasRtt = peer.rtt_ms !== null && peer.rtt_ms !== void 0 && Number.isFinite(Number(peer.rtt_ms));
      const label = `${escapeHtml(shortPeer(peer.peer_id))} ${rangeText} ${hasRtt ? `${Number(peer.rtt_ms).toFixed(1)} ms` : "n/a"}`;
      return `<button class="${cls}" data-peer="${escapeHtml(peer.peer_id)}" type="button"><span class="legend-dot" style="background:${color}"></span>${label}</button>`;
    }).join("");
    for (const btn of Array.from(legend.querySelectorAll("button[data-peer]"))) {
      btn.addEventListener("click", () => {
        const peer = btn.getAttribute("data-peer");
        if (!peer) return;
        if (hiddenRttPeers2.has(peer)) hiddenRttPeers2.delete(peer);
        else hiddenRttPeers2.add(peer);
        updateRttChart(status, history2, hiddenRttPeers2);
      });
    }
  }
  function updateThroughputChart(history2) {
    const svg = document.getElementById("throughput-chart");
    const legend = document.getElementById("throughput-legend");
    const tooltipEl = document.getElementById("throughput-tooltip");
    if (!svg || !legend) return;
    const width = 800;
    const height = 190;
    const padL = 48;
    const padR = 42;
    const padT = 12;
    const padB = 20;
    const innerW = width - padL - padR;
    const innerH = height - padT - padB;
    const tokValues = history2.map((h) => Math.max(0, Number(h.tokPerSec || 0)));
    const kvValues = history2.map((h) => Math.max(0, Math.round(Number(h.kvSessions || 0))));
    const peakTok = tokValues.length ? Math.max(...tokValues) : 0;
    const peakKv = kvValues.length ? Math.max(...kvValues) : 0;
    const maxTok = Math.max(2, peakTok * 1.2);
    const kvStep = Math.max(1, Math.ceil(Math.max(1, peakKv * 1.25) / 4));
    const maxKv = kvStep * 4;
    const grid = [];
    for (let i = 0; i <= 4; i++) {
      const y = padT + innerH * i / 4;
      const tokTick = maxTok - maxTok * i / 4;
      const kvTick = maxKv - kvStep * i;
      grid.push(`<line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="var(--chart-grid)" stroke-width="1" />`);
      grid.push(`<text x="6" y="${y + 4}" fill="var(--accent)" font-size="10" font-family="var(--mono)">${tokTick.toFixed(1)}</text>`);
      grid.push(`<text x="${width - 6}" y="${y + 4}" text-anchor="end" fill="var(--status-info)" font-size="10" font-family="var(--mono)">${kvTick}</text>`);
    }
    const xScale = (idx, len) => padL + (len <= 1 ? 0 : idx / (len - 1) * innerW);
    const yTok = (val) => padT + (maxTok - val) / maxTok * innerH;
    const yKv = (val) => padT + (maxKv - val) / maxKv * innerH;
    const shapes = [];
    if (history2.length >= 2) {
      const tokPath = tokValues.map((v, i) => `${i === 0 ? "M" : "L"}${xScale(i, tokValues.length)},${yTok(v)}`).join(" ");
      const kvPath = kvValues.map((v, i) => `${i === 0 ? "M" : "L"}${xScale(i, kvValues.length)},${yKv(v)}`).join(" ");
      shapes.push(`<path data-series="throughput" d="${tokPath}" fill="none" stroke="var(--accent)" stroke-width="2" />`);
      shapes.push(`<path data-series="kv" d="${kvPath}" fill="none" stroke="var(--status-info)" stroke-width="2" />`);
    } else if (history2.length === 1) {
      shapes.push(`<circle data-series="throughput" cx="${xScale(0, 1)}" cy="${yTok(tokValues[0] ?? 0)}" r="3" fill="var(--accent)" />`);
      shapes.push(`<circle data-series="kv" cx="${xScale(0, 1)}" cy="${yKv(kvValues[0] ?? 0)}" r="3" fill="var(--status-info)" />`);
    }
    const emptyHint = peakTok === 0 && peakKv === 0 ? `<text x="${padL + innerW / 2}" y="${padT + innerH / 2 + 4}" text-anchor="middle" fill="var(--muted)" font-size="12" font-family="var(--sans)">Send a chat prompt to start live throughput samples</text>` : "";
    svg.innerHTML = `<rect x="0" y="0" width="${width}" height="${height}" fill="var(--chart-bg)" />${grid.join("")}${shapes.join("")}${emptyHint}`;
    attachChartCrosshair(svg, tooltipEl, history2.length, padL, innerW, padT, innerH, (idx) => {
      const pt = history2[idx];
      if (!pt) return "";
      return `${new Date(pt.at).toLocaleTimeString()} \xB7 ${pt.tokPerSec.toFixed(1)} tok/s \xB7 ${Math.round(pt.kvSessions)} KV`;
    });
    const latest = history2[history2.length - 1] ?? { tokPerSec: 0, kvSessions: 0 };
    legend.innerHTML = `<span class="legend-item"><span class="legend-dot" style="background:var(--accent)"></span>Throughput ${Number(latest.tokPerSec || 0).toFixed(1)} tok/s (left)</span><span class="legend-item"><span class="legend-dot" style="background:var(--status-info)"></span>KV sessions ${Math.round(Number(latest.kvSessions || 0))} (right)</span>`;
  }
  function labelsToText(labels, peerMap) {
    const parts = [];
    for (const [k, v] of Object.entries(labels || {})) {
      if (k === "peer_id") {
        const peer = peerMap.get(v);
        if (peer) {
          parts.push(`${k}=${shortPeer(v)} [${Number(peer.layer_range?.start || 0)}, ${Number(peer.layer_range?.end || 0)})`);
          continue;
        }
        parts.push(`${k}=${shortPeer(v)}`);
        continue;
      }
      parts.push(`${k}=${v}`);
    }
    return parts.join(", ");
  }
  function metricStatus(name, value) {
    if (name === "harmony_failovers_total") {
      return value === 0 ? statusCell("ok", "0 failovers") : value <= 2 ? statusCell("warn", "recovering") : statusCell("bad", "frequent");
    }
    if (name === "harmony_peer_rtt_ms") {
      return value < 10 ? statusCell("ok", "low RTT") : value <= 50 ? statusCell("warn", "medium RTT") : statusCell("bad", "high RTT");
    }
    if (name === "harmony_active_peers") return value > 0 ? statusCell("ok", "online") : statusCell("bad", "no peers");
    if (name === "harmony_tokens_per_second") return value > 0 ? statusCell("ok", "decoding") : statusCell("warn", "idle");
    return statusCell("ok", "ok");
  }
  function matchesCategory(name, category) {
    if (category === "all") return true;
    if (category === "peers") {
      return /peer|rtt|loss|retransmit|mtu|stage|layer/.test(name);
    }
    if (category === "tokens") {
      return /token|kv|cache|early_exit|aswt|throughput/.test(name);
    }
    if (category === "governance") {
      return /audit|queue|rag|adapter|model|failover|request/.test(name);
    }
    return true;
  }
  function renderMetricsTable(metricsBodyEl2, metrics, peerMap, filter) {
    const query = (filter?.query ?? "").trim().toLowerCase();
    const category = filter?.category ?? "all";
    const rows = metrics.samples.filter((sample) => {
      if (!matchesCategory(sample.name, category)) return false;
      if (!query) return true;
      const help = (metrics.help[sample.name] ?? "").toLowerCase();
      return sample.name.toLowerCase().includes(query) || help.includes(query);
    }).map((sample) => {
      const help = metrics.help[sample.name] ?? "";
      const type = metrics.type[sample.name] ?? "";
      const labels = labelsToText(sample.labels, peerMap);
      return `
      <tr>
        <td class="mono">${escapeHtml(sample.name)}</td>
        <td class="mono">${escapeHtml(labels || "-")}</td>
        <td class="tabular-nums">${Number(sample.value).toLocaleString(void 0, { maximumFractionDigits: 6 })}</td>
        <td>${escapeHtml(type || "-")}</td>
        <td>${escapeHtml(help || "-")}</td>
        <td>${metricStatus(sample.name, Number(sample.value))}</td>
      </tr>
    `;
    }).join("");
    metricsBodyEl2.innerHTML = rows || `<tr><td colspan="6">No matching metrics found</td></tr>`;
  }

  // src/dashboard/corpus-table.ts
  async function refreshCorpusTable(corpusBodyEl2, onDeleted) {
    const data = await apiListDocuments();
    const docs = Array.isArray(data.documents) ? data.documents : [];
    if (!docs.length) {
      corpusBodyEl2.innerHTML = `<tr><td colspan="8">No indexed documents in swarm corpus. Upload documents from the Chat console.</td></tr>`;
      return;
    }
    corpusBodyEl2.innerHTML = docs.map((doc) => {
      const tags = Array.isArray(doc.tags) && doc.tags.length ? doc.tags.join(", ") : "-";
      const ready = doc.vectors_ready ? `<span class="status-cell ok">Ready</span>` : `<span class="status-cell warn">Lexical</span>`;
      const fullHash = String(doc.blake3 || doc.document_id || "");
      const hashShort = `${String(doc.document_id || "").slice(0, 8)} (${String(doc.blake3 || "").slice(0, 10)}...)`;
      return `
        <tr>
          <td>${escapeHtml(doc.filename)}</td>
          <td><button type="button" class="copy-hash-btn" data-copy-hash="${escapeHtml(fullHash)}" title="Copy full BLAKE3 hash">${escapeHtml(hashShort)}</button></td>
          <td class="tabular-nums">${Number(doc.chunks || 0)}</td>
          <td class="tabular-nums">${Number(doc.compressed_bytes || 0).toLocaleString()} B</td>
          <td class="mono">${escapeHtml(String(doc.source_peer || "").slice(0, 12))}</td>
          <td>${ready}</td>
          <td>${escapeHtml(tags)}</td>
          <td>
            <div class="corpus-action-wrap">
              <button type="button" class="btn corpus-del" data-doc-id="${escapeHtml(doc.document_id)}">Delete</button>
              <span class="corpus-confirm" hidden>
                <button type="button" class="btn-primary corpus-del-confirm" data-doc-id="${escapeHtml(doc.document_id)}">Confirm</button>
                <button type="button" class="btn corpus-del-cancel">Cancel</button>
              </span>
            </div>
          </td>
        </tr>
      `;
    }).join("");
    for (const hashBtn of Array.from(corpusBodyEl2.querySelectorAll(".copy-hash-btn"))) {
      hashBtn.addEventListener("click", () => {
        const hash = hashBtn.dataset.copyHash;
        if (!hash || !navigator.clipboard) return;
        const orig = hashBtn.textContent;
        void navigator.clipboard.writeText(hash).then(() => {
          hashBtn.textContent = "Copied";
          setTimeout(() => {
            hashBtn.textContent = orig;
          }, 1200);
        }).catch(() => {
        });
      });
    }
    for (const btn of Array.from(corpusBodyEl2.querySelectorAll(".corpus-del"))) {
      btn.addEventListener("click", () => {
        const wrap = btn.closest(".corpus-action-wrap");
        const confirmSpan = wrap?.querySelector(".corpus-confirm");
        if (confirmSpan) {
          btn.hidden = true;
          confirmSpan.hidden = false;
        }
      });
    }
    for (const cancelBtn of Array.from(corpusBodyEl2.querySelectorAll(".corpus-del-cancel"))) {
      cancelBtn.addEventListener("click", () => {
        const wrap = cancelBtn.closest(".corpus-action-wrap");
        const delBtn = wrap?.querySelector(".corpus-del");
        const confirmSpan = wrap?.querySelector(".corpus-confirm");
        if (delBtn && confirmSpan) {
          confirmSpan.hidden = true;
          delBtn.hidden = false;
        }
      });
    }
    for (const confirmBtn of Array.from(corpusBodyEl2.querySelectorAll(".corpus-del-confirm"))) {
      confirmBtn.addEventListener("click", () => {
        const id = confirmBtn.dataset.docId;
        if (!id) return;
        confirmBtn.disabled = true;
        void (async () => {
          try {
            await apiDeleteDocument(id);
            if (onDeleted) await onDeleted();
          } catch {
            confirmBtn.disabled = false;
          }
        })();
      });
    }
  }

  // src/dashboard/credentials-panel.ts
  function buildCredentialsEnvText(creds) {
    const lines = [
      "# Harmony Sovereign generated credentials (keep secret)",
      `HARMONY_API_KEY=${creds.api_key}`,
      `HARMONY_GATEWAY_URL=${creds.gateway_url}`
    ];
    if (creds.cluster_secret && creds.cluster_secret.trim().length > 0) {
      lines.push(`HARMONY_CLUSTER_SECRET=${creds.cluster_secret}`);
    }
    if (creds.join_uri && creds.join_uri.trim().length > 0) {
      lines.push(`HARMONY_JOIN_URI=${creds.join_uri}`);
    }
    return `${lines.join("\n")}
`;
  }
  function buildCredentialsJsonText(creds, exportedAt = (/* @__PURE__ */ new Date()).toISOString()) {
    return JSON.stringify(
      {
        api_key: creds.api_key,
        cluster_secret: creds.cluster_secret ?? null,
        join_uri: creds.join_uri,
        peer_id: creds.peer_id,
        gateway_url: creds.gateway_url,
        exported_at: exportedAt
      },
      null,
      2
    );
  }
  function triggerBlobDownload(filename, mimeType, content) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = filename;
    anchor.style.display = "none";
    document.body.appendChild(anchor);
    anchor.click();
    document.body.removeChild(anchor);
    setTimeout(() => URL.revokeObjectURL(url), 1e3);
  }
  var CredentialsController = class {
    drawerEl;
    openBtn;
    statusLineEl;
    maskedTokenEl;
    peerIdEl;
    joinHostEl;
    regenBtn;
    confirmBoxEl;
    confirmYesBtn;
    confirmNoBtn;
    revealOverlayEl;
    revealApiTokenEl;
    revealApiToggleBtn;
    revealApiCopyBtn;
    revealClusterGroupEl;
    revealClusterEl;
    revealClusterToggleBtn;
    revealClusterCopyBtn;
    revealJoinGroupEl;
    revealJoinUriEl;
    revealJoinToggleBtn;
    revealJoinCopyBtn;
    downloadEnvBtn;
    downloadJsonBtn;
    revealStatusEl;
    ackBtn;
    fetchReveal;
    sendAck;
    sendRotate;
    onCredentialsRotated;
    onAcked;
    activeReveal = null;
    revealAttemptedForBoot = false;
    rotating = false;
    constructor(options = {}) {
      this.drawerEl = mustGetElementById("credentials-drawer");
      this.openBtn = mustGetElementById("open-credentials");
      this.statusLineEl = mustGetElementById("cred-status-line");
      this.maskedTokenEl = mustGetElementById("cred-masked-token");
      this.peerIdEl = mustGetElementById("cred-peer-id");
      this.joinHostEl = mustGetElementById("cred-join-host");
      this.regenBtn = mustGetElementById("cred-regenerate-btn");
      this.confirmBoxEl = mustGetElementById("cred-rotate-confirm");
      this.confirmYesBtn = mustGetElementById("cred-rotate-confirm-btn");
      this.confirmNoBtn = mustGetElementById("cred-rotate-cancel");
      this.revealOverlayEl = mustGetElementById("credentials-reveal-overlay");
      this.revealApiTokenEl = mustGetElementById("reveal-api-token");
      this.revealApiToggleBtn = mustGetElementById("reveal-api-token-toggle");
      this.revealApiCopyBtn = mustGetElementById("reveal-api-token-copy");
      this.revealClusterGroupEl = document.getElementById("reveal-cluster-secret-group");
      this.revealClusterEl = document.getElementById("reveal-cluster-secret");
      this.revealClusterToggleBtn = document.getElementById("reveal-cluster-secret-toggle");
      this.revealClusterCopyBtn = document.getElementById("reveal-cluster-secret-copy");
      this.revealJoinGroupEl = mustGetElementById("reveal-join-uri-group");
      this.revealJoinUriEl = mustGetElementById("reveal-join-uri");
      this.revealJoinToggleBtn = mustGetElementById("reveal-join-uri-toggle");
      this.revealJoinCopyBtn = mustGetElementById("reveal-join-uri-copy");
      this.downloadEnvBtn = mustGetElementById("reveal-download-env");
      this.downloadJsonBtn = mustGetElementById("reveal-download-json");
      this.revealStatusEl = mustGetElementById("reveal-status");
      this.ackBtn = mustGetElementById("reveal-ack-btn");
      this.fetchReveal = options.revealCredentials ?? (() => apiRevealCredentials());
      this.sendAck = options.ackCredentials ?? (() => apiAckCredentials());
      this.sendRotate = options.rotateToken ?? (() => apiRotateToken());
      this.onCredentialsRotated = options.onCredentialsRotated;
      this.onAcked = options.onAcked;
      this.bindEvents();
    }
    isRevealOpen() {
      return this.revealOverlayEl.classList.contains("show");
    }
    hasPlaintextInMemory() {
      return this.activeReveal !== null;
    }
    updateFromStatus(status) {
      const creds = status.credentials;
      if (!creds) {
        this.statusLineEl.textContent = status.api_auth_enabled ? "Bearer auth active" : "Bearer auth disabled";
        this.maskedTokenEl.textContent = status.api_auth_enabled ? "\u2022\u2022\u2022\u2022\u2022\u2022\u2022\u2022" : "disabled";
        this.peerIdEl.textContent = status.peer_id || "--";
        this.joinHostEl.textContent = "--";
        return;
      }
      this.maskedTokenEl.textContent = creds.masked_token ?? (creds.api_auth_enabled ? "\u2022\u2022\u2022\u2022\u2022\u2022\u2022\u2022" : "disabled");
      this.peerIdEl.textContent = creds.peer_id || status.peer_id || "--";
      this.joinHostEl.textContent = creds.join_host ?? "--";
      if (!creds.api_auth_enabled) {
        this.statusLineEl.textContent = "Bearer auth disabled";
        this.regenBtn.disabled = true;
      } else if (creds.pending_ui_reveal) {
        this.statusLineEl.textContent = "One-time reveal pending acknowledgement";
        this.regenBtn.disabled = false;
      } else {
        this.statusLineEl.textContent = "Bearer auth active \xB7 keys already revealed (masked)";
        this.regenBtn.disabled = false;
      }
      if (creds.pending_ui_reveal && !this.revealAttemptedForBoot && !this.isRevealOpen()) {
        this.revealAttemptedForBoot = true;
        void this.openPendingReveal();
      }
    }
    async openPendingReveal() {
      try {
        const revealed = await this.fetchReveal();
        this.showRevealModal(revealed);
      } catch {
      }
    }
    showRevealModal(revealed) {
      this.activeReveal = revealed;
      this.revealApiTokenEl.type = "password";
      this.revealApiTokenEl.value = revealed.api_key;
      this.syncToggle(this.revealApiTokenEl, this.revealApiToggleBtn, "API token");
      if (this.revealClusterGroupEl && this.revealClusterEl && this.revealClusterToggleBtn) {
        if (revealed.cluster_secret && revealed.cluster_secret.trim().length > 0) {
          this.revealClusterGroupEl.hidden = false;
          this.revealClusterEl.type = "password";
          this.revealClusterEl.value = revealed.cluster_secret;
          this.syncToggle(this.revealClusterEl, this.revealClusterToggleBtn, "Cluster Secret");
        } else {
          this.revealClusterGroupEl.hidden = true;
          this.revealClusterEl.value = "";
        }
      }
      if (revealed.join_uri && revealed.join_uri.trim().length > 0) {
        this.revealJoinGroupEl.hidden = false;
        this.revealJoinUriEl.type = "password";
        this.revealJoinUriEl.value = revealed.join_uri;
        this.syncToggle(this.revealJoinUriEl, this.revealJoinToggleBtn, "Join URI");
      } else {
        this.revealJoinGroupEl.hidden = true;
        this.revealJoinUriEl.value = "";
      }
      this.revealStatusEl.textContent = "";
      this.revealStatusEl.hidden = true;
      this.revealOverlayEl.classList.add("show");
      this.revealOverlayEl.setAttribute("aria-hidden", "false");
    }
    async acknowledgeReveal() {
      this.ackBtn.disabled = true;
      try {
        await this.sendAck();
        this.clearPlaintextAndClose();
        this.onAcked?.();
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        this.revealStatusEl.textContent = `Failed to acknowledge credentials: ${msg}`;
        this.revealStatusEl.hidden = false;
      } finally {
        this.ackBtn.disabled = false;
      }
    }
    clearPlaintextAndClose() {
      this.activeReveal = null;
      this.revealApiTokenEl.value = "";
      this.revealApiTokenEl.type = "password";
      this.syncToggle(this.revealApiTokenEl, this.revealApiToggleBtn, "API token");
      if (this.revealClusterGroupEl && this.revealClusterEl && this.revealClusterToggleBtn) {
        this.revealClusterEl.value = "";
        this.revealClusterEl.type = "password";
        this.syncToggle(this.revealClusterEl, this.revealClusterToggleBtn, "Cluster Secret");
        this.revealClusterGroupEl.hidden = true;
      }
      this.revealJoinUriEl.value = "";
      this.revealJoinUriEl.type = "password";
      this.syncToggle(this.revealJoinUriEl, this.revealJoinToggleBtn, "Join URI");
      this.revealJoinGroupEl.hidden = true;
      this.revealStatusEl.textContent = "";
      this.revealStatusEl.hidden = true;
      this.revealOverlayEl.classList.remove("show");
      this.revealOverlayEl.setAttribute("aria-hidden", "true");
    }
    async confirmRotation() {
      if (this.rotating) return;
      this.rotating = true;
      this.confirmYesBtn.disabled = true;
      this.confirmYesBtn.textContent = "Regenerating...";
      try {
        const rotated = await this.sendRotate();
        setAuthToken(rotated.api_key);
        this.confirmBoxEl.hidden = true;
        this.maskedTokenEl.textContent = rotated.masked_token;
        this.peerIdEl.textContent = rotated.peer_id;
        this.statusLineEl.textContent = "Keys rotated \xB7 save your new credentials";
        this.showRevealModal(rotated);
        this.onCredentialsRotated?.(rotated.api_key);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        this.statusLineEl.textContent = `Rotation failed: ${msg}`;
      } finally {
        this.rotating = false;
        this.confirmYesBtn.disabled = false;
        this.confirmYesBtn.textContent = "Confirm Regeneration";
      }
    }
    downloadEnv() {
      if (!this.activeReveal) return;
      const text = buildCredentialsEnvText(this.activeReveal);
      triggerBlobDownload("harmony-credentials.env", "text/plain;charset=utf-8", text);
    }
    downloadJson() {
      if (!this.activeReveal) return;
      const text = buildCredentialsJsonText(this.activeReveal);
      triggerBlobDownload("harmony-credentials.json", "application/json;charset=utf-8", text);
    }
    syncToggle(input, btn, label) {
      const visible = input.type === "text";
      btn.textContent = visible ? "Hide" : "Show";
      btn.setAttribute("aria-label", visible ? `Hide ${label}` : `Show ${label}`);
      btn.setAttribute("aria-pressed", visible ? "true" : "false");
    }
    async copyField(input, btn) {
      const value = input.value.trim();
      if (!value) return;
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        try {
          await navigator.clipboard.writeText(value);
          btn.textContent = "Copied";
          setTimeout(() => {
            btn.textContent = "Copy";
          }, 1200);
        } catch {
          this.revealStatusEl.textContent = "Clipboard copy is unavailable in this browser context.";
          this.revealStatusEl.hidden = false;
        }
      }
    }
    bindEvents() {
      const backdrop = document.getElementById("access-drawer-backdrop");
      const closeBtn = document.getElementById("access-drawer-close");
      const openDrawer = () => {
        if (backdrop) {
          backdrop.classList.add("open");
          backdrop.setAttribute("aria-hidden", "false");
        } else if (typeof this.drawerEl.scrollIntoView === "function") {
          this.drawerEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
        }
      };
      const closeDrawer = () => {
        if (backdrop) {
          backdrop.classList.remove("open");
          backdrop.setAttribute("aria-hidden", "true");
        }
      };
      this.openBtn.addEventListener("click", openDrawer);
      closeBtn?.addEventListener("click", closeDrawer);
      backdrop?.addEventListener("click", (ev) => {
        if (ev.target === backdrop) closeDrawer();
      });
      document.addEventListener("keydown", (ev) => {
        if (ev.key === "Escape" && backdrop?.classList.contains("open")) {
          closeDrawer();
        }
      });
      this.regenBtn.addEventListener("click", () => {
        this.confirmBoxEl.hidden = false;
      });
      this.confirmNoBtn.addEventListener("click", () => {
        this.confirmBoxEl.hidden = true;
      });
      this.confirmYesBtn.addEventListener("click", () => {
        void this.confirmRotation();
      });
      this.revealApiToggleBtn.addEventListener("click", () => {
        this.revealApiTokenEl.type = this.revealApiTokenEl.type === "password" ? "text" : "password";
        this.syncToggle(this.revealApiTokenEl, this.revealApiToggleBtn, "API token");
      });
      if (this.revealClusterEl && this.revealClusterToggleBtn && this.revealClusterCopyBtn) {
        const clusterEl = this.revealClusterEl;
        const clusterToggle = this.revealClusterToggleBtn;
        const clusterCopy = this.revealClusterCopyBtn;
        clusterToggle.addEventListener("click", () => {
          clusterEl.type = clusterEl.type === "password" ? "text" : "password";
          this.syncToggle(clusterEl, clusterToggle, "Cluster Secret");
        });
        clusterCopy.addEventListener("click", () => {
          void this.copyField(clusterEl, clusterCopy);
        });
      }
      this.revealJoinToggleBtn.addEventListener("click", () => {
        this.revealJoinUriEl.type = this.revealJoinUriEl.type === "password" ? "text" : "password";
        this.syncToggle(this.revealJoinUriEl, this.revealJoinToggleBtn, "Join URI");
      });
      this.revealApiCopyBtn.addEventListener("click", () => {
        void this.copyField(this.revealApiTokenEl, this.revealApiCopyBtn);
      });
      this.revealJoinCopyBtn.addEventListener("click", () => {
        void this.copyField(this.revealJoinUriEl, this.revealJoinCopyBtn);
      });
      this.downloadEnvBtn.addEventListener("click", () => this.downloadEnv());
      this.downloadJsonBtn.addEventListener("click", () => this.downloadJson());
      this.ackBtn.addEventListener("click", () => {
        void this.acknowledgeReveal();
      });
    }
  };

  // src/dashboard/kpi-grid.ts
  function mean(values) {
    if (!values.length) return Number.NaN;
    return values.reduce((a, b) => a + b, 0) / values.length;
  }
  function metricValue(metrics, name) {
    const sample = metrics.samples.find((s) => s.name === name);
    return sample ? sample.value : 0;
  }
  function formatBytes(bytes) {
    if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
    if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${Math.round(bytes)} B`;
  }
  function infoPopover(label, what, target, metricName, alignRight = false) {
    return `
    <div class="info-popover-wrap${alignRight ? " align-right" : ""}">
      <button type="button" class="info-trigger" aria-label="About ${escapeHtml(label)}" aria-expanded="false">?</button>
      <div class="info-popover" role="tooltip">
        <strong>What it is</strong>
        <p>${escapeHtml(what)}</p>
        <strong>Healthy target</strong>
        <p>${escapeHtml(target)}</p>
        <div class="info-metric-name">${escapeHtml(metricName)}</div>
      </div>
    </div>
  `;
  }
  function updateKpis(kpisEl2, status, metrics, throughputToks, coverage) {
    const knownPeers = Number(status.known_peers || 0);
    const meshPeers = Number(status.mesh_peers || 0);
    const peers = Array.isArray(status.peers) ? status.peers : [];
    const totalNodes = peers.length > 0 ? peers.length : Math.max(knownPeers, meshPeers);
    const healthyNodes = peers.length > 0 ? peers.filter((p) => normalizeHealthStatus(p.health_status) === "HEALTHY").length : knownPeers;
    const gpuNodes = peers.filter((p) => Number(p.available_vram_mb || 0) > 0).length;
    const cpuNodes = Math.max(0, totalNodes - gpuNodes);
    const hwSummaryParts = [];
    if (gpuNodes > 0) hwSummaryParts.push(`${gpuNodes} GPU`);
    if (cpuNodes > 0) hwSummaryParts.push(`${cpuNodes} CPU`);
    const hwSummary = hwSummaryParts.length > 0 ? hwSummaryParts.join(" \xB7 ") : "No workers yet";
    const totalLayers = Number(status.total_layers || 0);
    const verifiedTotal = Number(
      metricValue(metrics, "harmony_verified_tokens_total") || status.verified_tokens_total || 0
    );
    const meanRtt = mean(
      peers.filter(
        (p) => p.is_local !== true && (!status.peer_id || p.peer_id !== status.peer_id) && p.rtt_ms !== null && p.rtt_ms !== void 0
      ).map((p) => Number(p.rtt_ms)).filter((v) => Number.isFinite(v))
    );
    const covPct = totalLayers > 0 ? Math.min(100, Math.round(coverage.covered / totalLayers * 100)) : 0;
    const computedOverlapLayers = (coverage.overlaps ?? []).reduce(
      (sum, r) => sum + Math.max(0, r.end - r.start),
      0
    );
    const statusOverlapCount = Number(
      status.overlapping_layer_count ?? 0
    );
    const overlappingLayerCount = Number.isFinite(statusOverlapCount) && statusOverlapCount > 0 ? statusOverlapCount : computedOverlapLayers;
    const hasOverlap = overlappingLayerCount > 0;
    const hasGap = coverage.gaps.length > 0;
    const covSub = coverage.covered === 0 ? "Waiting for layer assignments" : hasOverlap && hasGap ? `${coverage.gaps.length} gap(s) and ${overlappingLayerCount} overlapping layer(s) detected` : hasOverlap ? `Overlap on ${overlappingLayerCount} layer(s)` : totalLayers > 0 && coverage.covered >= totalLayers ? "Every transformer layer is assigned" : `${coverage.gaps.length} uncovered gap(s) \xB7 /readyz warming up`;
    const covBarClass = coverage.covered === 0 ? "bad" : hasGap || hasOverlap ? "warn" : "";
    const rttDisplay = Number.isFinite(meanRtt) ? `${meanRtt.toFixed(1)} ms` : "Local only";
    const rttSub = !Number.isFinite(meanRtt) ? "In-process execution" : meanRtt < 10 ? "Target < 10 ms LAN" : meanRtt <= 50 ? "Elevated RTT \xB7 check Wi-Fi or link" : "High RTT \xB7 > 50 ms";
    const throughputState = throughputToks > 0 ? "Active" : "Idle";
    const throughputSub = `${throughputState} \xB7 ${Math.floor(verifiedTotal).toLocaleString()} verified tokens`;
    kpisEl2.innerHTML = `
    <div class="metric-block">
      <div class="metric-label-row">
        <span class="metric-label">Layer coverage</span>
        ${infoPopover(
      "Layer coverage",
      "Half-open [start, end) layer slices assigned across workers. Gaps or overlaps prevent clean pipeline routing.",
      "100% coverage holds /readyz in ready state; < 100% holds /readyz in warming_up.",
      "harmony_total_layers"
    )}
      </div>
      <div class="metric-value tabular-nums">${coverage.covered} / ${totalLayers || "--"}</div>
      <div class="metric-bar"><div class="metric-bar-fill ${covBarClass}" style="width:${covPct}%"></div></div>
      <div class="metric-sub">${escapeHtml(covSub)}</div>
    </div>

    <div class="metric-block">
      <div class="metric-label-row">
        <span class="metric-label">Healthy nodes</span>
        ${infoPopover(
      "Healthy nodes",
      "Gateway and compute workers passing heartbeat health checks, split by GPU (VRAM > 0) vs CPU.",
      "All registered peers healthy with 0 quarantined nodes.",
      "harmony_active_peers"
    )}
      </div>
      <div class="metric-value tabular-nums">${healthyNodes} / ${totalNodes}</div>
      <div class="metric-sub">${escapeHtml(hwSummary)}</div>
    </div>

    <div class="metric-block">
      <div class="metric-label-row">
        <span class="metric-label">Throughput</span>
        ${infoPopover(
      "Throughput",
      "Rolling verified token generation rate across the pipeline.",
      "Steady decode speed matching GPU/CPU tier; 0.0 tok/s when idle.",
      "harmony_tokens_per_second"
    )}
      </div>
      <div class="metric-value tabular-nums">${throughputToks.toFixed(1)} tok/s</div>
      <div class="metric-sub">${escapeHtml(throughputSub)}</div>
    </div>

    <div class="metric-block">
      <div class="metric-label-row">
        <span class="metric-label">Inter-stage RTT</span>
        ${infoPopover(
      "Inter-stage RTT",
      "Mean QUIC round-trip latency between pipeline hops. Spikes come from Wi-Fi jitter, CPU stalls, or firewall hairpinning.",
      "Target < 10 ms on wired LAN.",
      "harmony_peer_rtt_ms",
      true
    )}
      </div>
      <div class="metric-value tabular-nums">${escapeHtml(rttDisplay)}</div>
      <div class="metric-sub">${escapeHtml(rttSub)}</div>
    </div>
  `;
    const capEl = document.getElementById("capabilities-row");
    if (capEl) {
      const kvSessions = Number(
        metricValue(metrics, "harmony_active_kv_sessions") || status.active_kv_sessions || 0
      );
      const requests = Number(metricValue(metrics, "harmony_requests_total") || status.requests_total || 0);
      const failovers = Number(metricValue(metrics, "harmony_failovers_total") || status.failovers_total || 0);
      const kvCompression = Number(
        metricValue(metrics, "harmony_kv_compression_ratio") || status.kv_compression_ratio || 1
      );
      const kvSavedBytes = Number(metricValue(metrics, "harmony_kv_saved_bytes") || status.kv_saved_bytes || 0);
      const kvQuantMode = status.kv_quant_mode || "auto";
      const exactHits = status.cache_hits_total?.exact ?? 0;
      const semanticHits = status.cache_hits_total?.semantic ?? 0;
      const cacheText = exactHits + semanticHits === 0 ? "No cache hits yet" : `${exactHits} exact \xB7 ${semanticHits} semantic`;
      const earlyExitLayer = status.early_exit_layer ?? null;
      const earlyExitsTotal = Number(
        status.early_exits_total ?? metricValue(metrics, "harmony_early_exits_total") ?? 0
      );
      const exitText = earlyExitLayer !== null ? `Early exit L${earlyExitLayer} (${earlyExitsTotal})` : "Early exit off";
      const activeAdapter = status.active_adapter || (status.available_adapters?.length ? status.available_adapters.join(", ") : "No LoRA");
      const ragSilos = Number(
        status.rag_silos ?? (Array.isArray(status.rag_route_peers) ? status.rag_route_peers.length : 0)
      );
      const indexedDocs = Number(status.indexed_documents || 0);
      const indexedChunks = Number(status.indexed_chunks || 0);
      const auditRate = Number(status.audit_rate ?? 0.05);
      const queueTier = status.queue_tier || "consumer";
      capEl.innerHTML = `
      <div class="cap-item">
        <div class="cap-title-row">
          <span class="cap-title">KV sessions &amp; failovers</span>
          ${infoPopover(
        "KV sessions and failovers",
        "Active KV cache sessions, total served requests, and automatic route failovers triggered by peer timeouts or faults.",
        "0 failovers indicates stable pipeline routing.",
        "harmony_active_kv_sessions \xB7 harmony_failovers_total"
      )}
        </div>
        <div class="cap-detail">${kvSessions} active \xB7 ${Math.floor(requests)} req \xB7 ${Math.floor(failovers)} failovers</div>
      </div>

      <div class="cap-item">
        <div class="cap-title-row">
          <span class="cap-title">KV compression (TurboQuant)</span>
          ${infoPopover(
        "KV compression",
        "TurboQuant shrinks KV cache memory on RAM-constrained workers while keeping GPU attention in FP16 where supported.",
        "Higher ratio saves RAM for longer context windows.",
        "harmony_kv_compression_ratio \xB7 harmony_kv_saved_bytes"
      )}
        </div>
        <div class="cap-detail">${kvCompression.toFixed(2)}x \xB7 ${formatBytes(kvSavedBytes)} saved \xB7 ${escapeHtml(kvQuantMode)}</div>
      </div>

      <div class="cap-item">
        <div class="cap-title-row">
          <span class="cap-title">Cache, early exit &amp; LoRA</span>
          ${infoPopover(
        "Cache, early exit and LoRA",
        "Exact and semantic prompt cache hits, confidence-gated early-exit layer count, and active hot-swappable LoRA adapter.",
        "Cache hits and early exits reduce latency without sacrificing quality.",
        "harmony_cache_hits_total \xB7 harmony_early_exits_total"
      )}
        </div>
        <div class="cap-detail">${escapeHtml(cacheText)} \xB7 ${escapeHtml(exitText)} \xB7 ${escapeHtml(activeAdapter)}</div>
      </div>

      <div class="cap-item">
        <div class="cap-title-row">
          <span class="cap-title">Retrieval &amp; governance</span>
          ${infoPopover(
        "Retrieval and governance",
        "Federated RAG silos, indexed documents/chunks, risk-adaptive audit sampling rate, and queue tier (consumer = standard single-user/small-team scheduling).",
        "Contributors earn priority scheduling; audit rate decays to 5% on healthy peers.",
        "harmony_rag_silos \xB7 harmony_queue_requests_total",
        true
      )}
        </div>
        <div class="cap-detail">${ragSilos} silos \xB7 ${indexedDocs} docs (${indexedChunks} ch) \xB7 ${(auditRate * 100).toFixed(0)}% audit \xB7 ${escapeHtml(queueTier)}</div>
      </div>
    `;
    }
    const summaryEl = document.getElementById("cluster-summary-line");
    if (summaryEl) {
      const modelName = status.models?.[0] ?? "swarm-auto";
      summaryEl.textContent = `${modelName} \xB7 ${totalNodes} ${totalNodes === 1 ? "node" : "nodes"} \xB7 ${coverage.covered}/${totalLayers || "--"} layers`;
    }
  }

  // src/dashboard/pipeline-topology.ts
  var PEER_RATE_WINDOW_MS = 5e3;
  function shortPeer2(id) {
    return (id || "unknown").slice(0, 8);
  }
  function normalizeHostIp(rawHost) {
    const trimmed = String(rawHost || "").trim();
    const unwrapped = trimmed.startsWith("[") && trimmed.endsWith("]") ? trimmed.slice(1, -1) : trimmed;
    const lower = unwrapped.toLowerCase();
    if (lower === "0.0.0.0" || lower === "::" || lower === "::1" || lower === "localhost" || lower === "local / gateway" || lower === "::ffff:0.0.0.0" || /^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(lower) || /^::ffff:127\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(lower)) {
      return "127.0.0.1";
    }
    return unwrapped;
  }
  function formatHostLabel(hostIp) {
    if (hostIp === "127.0.0.1") {
      return "Local host (127.0.0.1)";
    }
    if (hostIp === "quarantined") {
      return "Quarantined";
    }
    return `Host ${hostIp}`;
  }
  function parseHostFromAddr(addr) {
    const trimmed = String(addr || "").trim();
    if (!trimmed) return "127.0.0.1";
    if (trimmed.startsWith("[")) {
      const close = trimmed.indexOf("]");
      if (close > 1) {
        return normalizeHostIp(trimmed.slice(1, close));
      }
    }
    const lastColon = trimmed.lastIndexOf(":");
    const firstColon = trimmed.indexOf(":");
    if (lastColon > 0 && firstColon === lastColon) {
      return normalizeHostIp(trimmed.slice(0, lastColon));
    }
    return normalizeHostIp(trimmed);
  }
  function hostFromListenAddr(peer) {
    if (peer.host_ip && peer.host_ip !== "unknown") {
      return normalizeHostIp(peer.host_ip);
    }
    return parseHostFromAddr(peer.listen_addr);
  }
  function peerProcessRamMb(peer) {
    if (peer.process_rss_mb !== void 0 && Number(peer.process_rss_mb) > 0) {
      return Number(peer.process_rss_mb);
    }
    return Number(peer.ram_used_mb || 0);
  }
  function groupPeersByMachine(peers) {
    const byHost = /* @__PURE__ */ new Map();
    for (const p of peers) {
      const host = hostFromListenAddr(p);
      const bucket = byHost.get(host);
      if (bucket) bucket.push(p);
      else byHost.set(host, [p]);
    }
    return Array.from(byHost.entries()).map(([hostIp, hostPeers]) => {
      const hostTotals = hostPeers.map((p) => Number(p.host_ram_total_mb || 0)).filter((v) => Number.isFinite(v) && v > 0);
      const totalRamMb = hostTotals.length > 0 ? Math.max(...hostTotals) : hostPeers.reduce((sum, p) => sum + Number(p.available_ram_mb || 0), 0);
      return {
        hostIp,
        totalRamMb,
        totalVramMb: hostPeers.reduce((sum, p) => sum + Number(p.available_vram_mb || 0), 0),
        peers: hostPeers
      };
    });
  }
  function precisionFromWireDtype(raw) {
    const norm = String(raw || "").trim().toLowerCase();
    if (!norm) return null;
    if (norm === "int8_per_token" || norm === "int8") {
      return { precision: "INT8", color: "var(--accent)" };
    }
    if (norm === "f16" || norm === "fp16" || norm === "bf16" || norm === "f32" || norm === "fp32") {
      return { precision: "FP16", color: "var(--status-info)" };
    }
    if (norm === "int4" || norm === "hadamard_int4") {
      return { precision: "INT4", color: "var(--status-warn)" };
    }
    return null;
  }
  function resolveWirePrecision(peer, direction = "outbound") {
    const telemetry = peer;
    const rawDtype = direction === "inbound" ? telemetry?.inbound_wire_dtype ?? telemetry?.outbound_wire_dtype : telemetry?.outbound_wire_dtype ?? telemetry?.inbound_wire_dtype;
    const fromTelemetry = precisionFromWireDtype(rawDtype);
    if (fromTelemetry) {
      return fromTelemetry;
    }
    const rtt = peer?.rtt_ms !== null && peer?.rtt_ms !== void 0 ? Number(peer.rtt_ms) : Number.NaN;
    if (Number.isFinite(rtt) && rtt > 15) {
      return { precision: "INT4", color: "var(--status-warn)" };
    }
    if (peer?.quantization_capable === false) {
      return { precision: "FP16", color: "var(--status-info)" };
    }
    return { precision: "INT8", color: "var(--accent)" };
  }
  function healthBadgeClass(status) {
    if (status === "QUARANTINED") return "bad";
    if (status === "DEGRADED") return "warn";
    return "ok";
  }
  function groupContiguousRanges(flags) {
    const ranges = [];
    let i = 0;
    while (i < flags.length) {
      if (!flags[i]) {
        i += 1;
        continue;
      }
      const start = i;
      while (i < flags.length && flags[i]) i += 1;
      ranges.push({ start, end: i });
    }
    return ranges;
  }
  function computeCoverage(status) {
    const totalLayers = Number(status.total_layers || 0);
    const peers = (status.peers || []).slice().sort((a, b) => (a.layer_range?.start || 0) - (b.layer_range?.start || 0));
    if (!totalLayers || totalLayers <= 0) return { covered: 0, ratio: 0, gaps: [], overlaps: [], spans: [] };
    const counts = Array(totalLayers).fill(0);
    const rawSpans = [];
    for (const peer of peers) {
      const start = Math.max(0, Math.min(totalLayers, Number(peer.layer_range?.start || 0)));
      const end = Math.max(start, Math.min(totalLayers, Number(peer.layer_range?.end || start)));
      if (peer.execution_mode === "TensorSlice") {
        for (let i = start; i < end; i += 1) counts[i] = (counts[i] ?? 0) + 1;
      }
      rawSpans.push({ start, end, peer });
    }
    const gaps = groupContiguousRanges(counts.map((c) => c === 0));
    const overlaps = groupContiguousRanges(counts.map((c) => c > 1));
    const spans = rawSpans.map((s) => {
      let hasOverlap = false;
      for (let i = s.start; i < s.end; i += 1) {
        if ((counts[i] ?? 0) > 1) {
          hasOverlap = true;
          break;
        }
      }
      return { ...s, overlaps: hasOverlap };
    });
    const covered = counts.filter((c) => c > 0).length;
    return { covered, ratio: covered / totalLayers, gaps, overlaps, spans };
  }
  function formatLayerSpanText(range) {
    const count = Math.max(0, range.end - range.start);
    if (count <= 1) return `layer ${range.start}`;
    return `layers ${range.start} to ${range.end - 1}`;
  }
  function renderTopologySvg(svgEl, status, stages, prevForwards2, selectedPeerId2, onSelect) {
    const w = 800;
    const h = 170;
    const tokRate = Number(status.tokens_per_second || 0);
    const nodes = [
      {
        id: status.peer_id,
        label: "Gateway",
        sub: shortPeer2(status.peer_id),
        status: "HEALTHY",
        active: tokRate > 0
      },
      ...stages.map((s) => {
        const prev = prevForwards2.get(s.peer_id) ?? s.forward_steps;
        const active = tokRate > 0 || Number(s.forward_steps || 0) > prev;
        return {
          id: s.peer_id,
          label: `Stage ${s.stage_index}`,
          sub: `[${s.layer_range.start}, ${s.layer_range.end})`,
          status: normalizeHealthStatus(s.status),
          steps: s.forward_steps || 0,
          active
        };
      })
    ];
    if (stages.length > 0) {
      nodes.push({
        id: `${status.peer_id}#ret`,
        label: "Gateway",
        sub: "Output",
        status: "HEALTHY",
        active: tokRate > 0
      });
    }
    const count = Math.max(1, nodes.length);
    const padX = 72;
    const stepX = count > 1 ? (w - padX * 2) / (count - 1) : 0;
    const cy = 84;
    const strokeWidth = Math.max(2, Math.min(4, 2 + tokRate / 12));
    const peerById = new Map((status.peers || []).map((p) => [p.peer_id, p]));
    const edges = [];
    for (let i = 0; i < nodes.length - 1; i += 1) {
      const left = nodes[i];
      const right = nodes[i + 1];
      if (!left || !right) continue;
      const x1 = padX + i * stepX + 42;
      const x2 = padX + (i + 1) * stepX - 42;
      const leftPeer = peerById.get(left.id);
      const rightPeer = peerById.get(right.id);
      const { precision, color } = leftPeer?.outbound_wire_dtype ? resolveWirePrecision(leftPeer, "outbound") : rightPeer?.inbound_wire_dtype ? resolveWirePrecision(rightPeer, "inbound") : resolveWirePrecision(rightPeer ?? leftPeer);
      const pulsing = left.active || right.active;
      const midX = (x1 + x2) / 2;
      edges.push(
        `<line x1="${x1}" y1="${cy}" x2="${x2}" y2="${cy}" stroke="${color}" stroke-width="${strokeWidth}" class="${pulsing ? "pulse-edge" : ""}" />`
      );
      edges.push(
        `<text x="${midX}" y="${cy - 10}" text-anchor="middle" fill="${color}" font-size="10" font-family="var(--mono)">${precision}</text>`
      );
    }
    const boxes = nodes.map((n, idx) => {
      const cx = count === 1 ? w / 2 : padX + idx * stepX;
      const baseId = n.id.replace("#ret", "");
      const stroke = baseId === selectedPeerId2 ? "var(--accent)" : n.status === "QUARANTINED" ? "var(--status-err)" : n.status === "DEGRADED" ? "var(--status-warn)" : "var(--stroke-strong)";
      return `
      <g class="topo-node" data-peer-id="${escapeHtml(baseId)}" style="cursor:pointer">
        <rect x="${cx - 44}" y="${cy - 30}" width="88" height="60" rx="8" fill="var(--elevated)" stroke="${stroke}" stroke-width="1.5" />
        <text x="${cx}" y="${cy - 9}" text-anchor="middle" fill="var(--accent)" font-size="11" font-weight="600" font-family="var(--sans)">${escapeHtml(n.label)}</text>
        <text x="${cx}" y="${cy + 8}" text-anchor="middle" fill="var(--ink)" font-size="10" font-family="var(--mono)">${escapeHtml(n.sub)}</text>
        <text x="${cx}" y="${cy + 23}" text-anchor="middle" fill="var(--muted)" font-size="9" font-family="var(--mono)">${n.steps !== void 0 ? `fwd ${n.steps}` : escapeHtml(n.status.toLowerCase())}</text>
      </g>
    `;
    });
    svgEl.innerHTML = `<rect x="0" y="0" width="${w}" height="${h}" fill="var(--chart-bg)" />${edges.join("")}${boxes.join("")}`;
    for (const g of Array.from(svgEl.querySelectorAll(".topo-node"))) {
      g.addEventListener("click", () => {
        const pid = g.dataset.peerId;
        if (pid) onSelect(pid);
      });
    }
  }
  function isIntermediatePipelineStage(peer, totalLayers) {
    const start = Number(peer.layer_range?.start || 0);
    const end = Number(peer.layer_range?.end || 0);
    const layerCount = Math.max(0, end - start);
    return totalLayers > 0 && layerCount > 0 && end < totalLayers;
  }
  function computePeerRates(peerCounters2, peerId, nowTokens, nowSteps, nowAt) {
    const prev = peerCounters2.get(peerId);
    const points = prev?.history ? prev.history.slice() : prev ? [{ tokens: prev.tokens, steps: prev.steps ?? 0, at: prev.at }] : [];
    const last = points[points.length - 1];
    const isDuplicateClickRender = last !== void 0 && nowAt - last.at < 200 && nowTokens === last.tokens && nowSteps === last.steps;
    if (!isDuplicateClickRender) {
      points.push({ tokens: nowTokens, steps: nowSteps, at: nowAt });
      while (points.length > 2 && points[0] && nowAt - points[0].at > PEER_RATE_WINDOW_MS) {
        points.shift();
      }
    }
    peerCounters2.set(peerId, { tokens: nowTokens, steps: nowSteps, at: nowAt, history: points });
    const anchor = points[0];
    const latest = points[points.length - 1];
    if (!anchor || !latest || latest.at <= anchor.at) {
      return { tokRate: 0, stepRate: 0 };
    }
    const dtSec = (latest.at - anchor.at) / 1e3;
    return {
      tokRate: Math.max(0, (latest.tokens - anchor.tokens) / dtSec),
      stepRate: Math.max(0, (latest.steps - anchor.steps) / dtSec)
    };
  }
  function renderInspector(inspectorEl, peer, totalLayers = 0) {
    if (!peer) {
      inspectorEl.textContent = "Select a stage or node row to inspect hardware, KV, and audit telemetry.";
      return;
    }
    const adapters = Array.isArray(peer.advertised_adapters) && peer.advertised_adapters.length ? peer.advertised_adapters.join(", ") : "none";
    const intermediate = isIntermediatePipelineStage(peer, totalLayers);
    const stageMetricsLine = intermediate ? `slice=[${Number(peer.layer_range?.start || 0)}, ${Number(peer.layer_range?.end || 0)}) \xB7 forward_steps=${Number(peer.forward_steps || 0)} \xB7 forwarded=${Number(peer.forwarded_tokens || 0)} \xB7 stage=intermediate` : `slice=[${Number(peer.layer_range?.start || 0)}, ${Number(peer.layer_range?.end || 0)}) \xB7 forward_steps=${Number(peer.forward_steps || 0)} \xB7 verified=${Number(peer.verified_tokens || 0)} \xB7 forwarded=${Number(peer.forwarded_tokens || 0)}`;
    const procRamMb = peerProcessRamMb(peer);
    const standbyCode = peer.standby_reason_code;
    const standbySuffix = standbyCode ? ` \xB7 standby=${escapeHtml(standbyCode)}` : "";
    inspectorEl.innerHTML = `
    <div><strong>Node ${escapeHtml(peer.peer_id)}</strong> (${escapeHtml(peer.health_status || "HEALTHY")})${standbySuffix}</div>
    <div>addr=${escapeHtml(peer.listen_addr || "local")} \xB7 role=${escapeHtml(peer.role || "Worker")} \xB7 mode=${escapeHtml(peer.execution_mode)}</div>
    <div>${stageMetricsLine}</div>
    <div>kv=${escapeHtml(peer.kv_quant_mode || "auto")} (${Number(peer.kv_compression_ratio || 1).toFixed(2)}x, saved=${Number(peer.kv_saved_bytes || 0)} B) \xB7 sessions=${Number(peer.active_sessions || 0)} \xB7 queue=${Number(peer.queue_depth || 0)}</div>
    <div>cpu=${Number(peer.cpu_load_pct || 0).toFixed(1)}% \xB7 ram=${procRamMb}/${Number(peer.available_ram_mb || 0)} MB \xB7 vram=${Number(peer.available_vram_mb || 0)} MB \xB7 audit=${(Number(peer.audit_rate ?? 1) * 100).toFixed(1)}% \xB7 adapters=${escapeHtml(adapters)}</div>
  `;
  }
  function renderMachineCard(group, totalLayers, selectedPeerId2, peerCounters2) {
    const rows = group.peers.map((peer) => {
      const start = Number(peer.layer_range?.start || 0);
      const end = Number(peer.layer_range?.end || 0);
      const layerCount = Math.max(0, end - start);
      const nowTokens = Number(peer.verified_tokens || 0);
      const nowSteps = Number(peer.forward_steps || 0);
      const nowAt = Date.now();
      const { tokRate, stepRate } = computePeerRates(peerCounters2, peer.peer_id, nowTokens, nowSteps, nowAt);
      const intermediate = isIntermediatePipelineStage(peer, totalLayers);
      const hasGpu = Number(peer.available_vram_mb || 0) > 0;
      const hwLabel = hasGpu ? `GPU \xB7 ${(peer.available_vram_mb / 1024).toFixed(1)} GB VRAM` : `CPU \xB7 ${(peer.available_ram_mb / 1024).toFixed(1)} GB RAM`;
      const health = normalizeHealthStatus(peer.health_status);
      const sel = peer.peer_id === selectedPeerId2 ? "stage selected" : "stage";
      const stageLabel = layerCount > 0 ? `Layers ${start} to ${end - 1} \xB7 --layers ${start}-${end}` : peer.role || "Gateway";
      const rttLabel = peer.rtt_ms !== null && Number.isFinite(Number(peer.rtt_ms)) ? `${Number(peer.rtt_ms).toFixed(1)} ms` : "local";
      const offloadMs = Number(peer.offload_h2d_ms || 0);
      const procRamMb = peerProcessRamMb(peer);
      const telemetryLine = intermediate ? `CPU ${Number(peer.cpu_load_pct || 0).toFixed(0)}% \xB7 RAM ${procRamMb}/${Number(peer.available_ram_mb || 0)} MB \xB7 fwd ${nowSteps} \xB7 offload ${offloadMs.toFixed(1)} ms \xB7 ${stepRate.toFixed(1)} steps/s` : `CPU ${Number(peer.cpu_load_pct || 0).toFixed(0)}% \xB7 RAM ${procRamMb}/${Number(peer.available_ram_mb || 0)} MB \xB7 fwd ${nowSteps} \xB7 offload ${offloadMs.toFixed(1)} ms \xB7 ${tokRate.toFixed(1)} tok/s`;
      return `
        <div class="${sel}" data-peer-id="${escapeHtml(peer.peer_id)}">
          <div>
            <div class="stage-title">${escapeHtml(shortPeer2(peer.peer_id))} \xB7 ${escapeHtml(stageLabel)}</div>
            <div class="stage-meta-line">${escapeHtml(hwLabel)} \xB7 ${escapeHtml(telemetryLine)}</div>
          </div>
          <div class="stage-right">
            <span class="mono">${escapeHtml(rttLabel)}</span>
            <span class="status-cell ${healthBadgeClass(health)}">${escapeHtml(health)}</span>
          </div>
        </div>
      `;
    }).join("");
    return `
    <div class="machine-group">
      <div class="machine-head">
        <span>${escapeHtml(formatHostLabel(group.hostIp))}</span>
        <span class="mono tabular-nums">${group.peers.length} ${group.peers.length === 1 ? "node" : "nodes"} \xB7 ${(group.totalRamMb / 1024).toFixed(1)} GB RAM${group.totalVramMb > 0 ? ` \xB7 ${(group.totalVramMb / 1024).toFixed(1)} GB VRAM` : ""}</span>
      </div>
      <div class="stage-row">${rows}</div>
    </div>
  `;
  }
  function renderPipelineTopology(status, coverage, opts) {
    const { peerCounters: peerCounters2, prevForwards: prevForwards2, selectedPeerId: selectedPeerId2, onSelect } = opts;
    const pipelineMetaEl = document.getElementById("pipeline-meta");
    const coverageEl = document.getElementById("pipeline-coverage");
    const gapsEl = document.getElementById("pipeline-gaps");
    const svgEl = document.getElementById("pipeline-svg");
    const machinesEl = document.getElementById("pipeline-machines");
    const inspectorEl = document.getElementById("node-inspector");
    if (!pipelineMetaEl || !coverageEl || !gapsEl || !svgEl || !machinesEl || !inspectorEl) return;
    const totalLayers = Number(status.total_layers || 0);
    const peers = (status.peers || []).slice().sort((a, b) => (a.layer_range?.start || 0) - (b.layer_range?.start || 0));
    const stages = Array.isArray(status.stages) && status.stages.length ? status.stages : peers.filter((p) => Number(p.layer_range?.end || 0) > Number(p.layer_range?.start || 0)).map((p, idx) => ({
      stage_index: idx,
      peer_id: p.peer_id,
      layer_range: p.layer_range,
      status: p.health_status || "HEALTHY",
      rtt_ms: p.rtt_ms,
      forward_steps: p.forward_steps || 0
    }));
    pipelineMetaEl.textContent = `Gateway ${shortPeer2(status.peer_id)} \xB7 ${status.local_model?.execution_mode ?? "TensorSlice"} \xB7 ${totalLayers || "--"} layers`;
    coverageEl.innerHTML = !totalLayers || totalLayers <= 0 ? "" : coverage.spans.filter((s) => s.end > s.start).map(
      (s) => `<div class="coverage-span${s.overlaps ? " overlap" : ""}" style="left:${s.start / totalLayers * 100}%;width:${Math.max(
        1,
        (s.end - s.start) / totalLayers * 100
      )}%"></div>`
    ).join("");
    const alerts = [];
    for (const ov of coverage.overlaps || []) {
      alerts.push(
        `<div class="overlap-alert">Overlap detected: ${escapeHtml(formatLayerSpanText(ov))} hosted on multiple nodes. Adjust --layers to eliminate duplicate work.</div>`
      );
    }
    for (const g of coverage.gaps) {
      alerts.push(
        `<div class="gap-alert">Missing ${escapeHtml(formatLayerSpanText(g))} ([${g.start}, ${g.end})). Assign a worker to complete the pipeline.</div>`
      );
    }
    gapsEl.innerHTML = alerts.join("");
    const selectPeer = (pid) => {
      onSelect(pid);
      renderPipelineTopology(status, coverage, { ...opts, selectedPeerId: pid });
    };
    renderTopologySvg(svgEl, status, stages, prevForwards2, selectedPeerId2, selectPeer);
    for (const s of stages) prevForwards2.set(s.peer_id, Number(s.forward_steps || 0));
    if (!peers.length) {
      machinesEl.innerHTML = `<div class="gap-alert">No registered peers available.</div>`;
      renderInspector(inspectorEl, null);
      return;
    }
    const machineGroups = groupPeersByMachine(peers);
    machinesEl.innerHTML = machineGroups.map((g) => renderMachineCard(g, totalLayers, selectedPeerId2, peerCounters2)).join("");
    for (const el2 of Array.from(machinesEl.querySelectorAll(".stage"))) {
      el2.addEventListener("click", () => {
        const pid = el2.dataset.peerId;
        if (pid) selectPeer(pid);
      });
    }
    const inspected = peers.find((p) => p.peer_id === selectedPeerId2) ?? peers[0] ?? null;
    renderInspector(inspectorEl, inspected, totalLayers);
  }

  // src/dashboard/raw-data-view.ts
  var RawDataController = class {
    source = "json";
    format = "pretty";
    lastJsonPayload = null;
    lastPromText = "";
    viewTelemetryEl;
    viewRawEl;
    tabTelemetryBtn;
    tabRawBtn;
    sourceJsonBtn;
    sourcePromBtn;
    formatPrettyBtn;
    formatRawBtn;
    refreshBtn;
    copyBtn;
    downloadBtn;
    authPromptEl;
    openAccessBtn;
    outputEl;
    fetchStatus;
    fetchMetrics;
    onOpenAccess;
    constructor(options = {}) {
      this.viewTelemetryEl = document.getElementById("view-telemetry");
      this.viewRawEl = document.getElementById("view-raw");
      this.tabTelemetryBtn = document.getElementById("nav-tab-telemetry");
      this.tabRawBtn = document.getElementById("nav-tab-raw");
      this.sourceJsonBtn = document.getElementById("raw-source-json");
      this.sourcePromBtn = document.getElementById("raw-source-prom");
      this.formatPrettyBtn = document.getElementById("raw-format-pretty");
      this.formatRawBtn = document.getElementById("raw-format-raw");
      this.refreshBtn = document.getElementById("raw-refresh-btn");
      this.copyBtn = document.getElementById("raw-copy-btn");
      this.downloadBtn = document.getElementById("raw-download-btn");
      this.authPromptEl = document.getElementById("raw-auth-prompt");
      this.openAccessBtn = document.getElementById("raw-open-access-btn");
      this.outputEl = document.getElementById("raw-output");
      this.fetchStatus = options.fetchStatus ?? (() => apiGetStatus());
      this.fetchMetrics = options.fetchMetrics ?? (() => apiGetMetrics());
      this.onOpenAccess = options.onOpenAccess;
      this.bindEvents();
    }
    showView(view) {
      const isRaw = view === "raw";
      if (this.viewTelemetryEl) this.viewTelemetryEl.hidden = isRaw;
      if (this.viewRawEl) this.viewRawEl.hidden = !isRaw;
      this.tabTelemetryBtn?.classList.toggle("active", !isRaw);
      this.tabTelemetryBtn?.setAttribute("aria-pressed", String(!isRaw));
      this.tabRawBtn?.classList.toggle("active", isRaw);
      this.tabRawBtn?.setAttribute("aria-pressed", String(isRaw));
      if (isRaw) {
        void this.refresh();
      }
    }
    async refresh() {
      if (!this.outputEl) return;
      if (this.authPromptEl) this.authPromptEl.hidden = true;
      this.outputEl.textContent = "Loading...";
      try {
        if (this.source === "json") {
          this.lastJsonPayload = await this.fetchStatus();
        } else {
          this.lastPromText = await this.fetchMetrics();
        }
        this.renderOutput();
      } catch (err) {
        if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
          if (this.authPromptEl) this.authPromptEl.hidden = false;
          this.outputEl.textContent = "Unauthorized: set a valid Bearer token in Access.";
          return;
        }
        const msg = err instanceof Error ? err.message : String(err);
        this.outputEl.textContent = `Failed to load ${this.source === "json" ? "status JSON" : "Prometheus metrics"}: ${msg}`;
      }
    }
    getFormattedText() {
      if (this.source === "json") {
        if (this.lastJsonPayload === null) return "";
        return this.format === "pretty" ? JSON.stringify(this.lastJsonPayload, null, 2) : JSON.stringify(this.lastJsonPayload);
      }
      if (this.format === "pretty") {
        return this.lastPromText;
      }
      return this.lastPromText.split(/\r?\n/).filter((line) => line.trim().length > 0 && !line.trim().startsWith("#")).join("\n");
    }
    renderOutput() {
      if (!this.outputEl) return;
      this.outputEl.textContent = this.getFormattedText() || "No data available.";
    }
    setSource(next) {
      this.source = next;
      this.sourceJsonBtn?.classList.toggle("active", next === "json");
      this.sourceJsonBtn?.setAttribute("aria-pressed", String(next === "json"));
      this.sourcePromBtn?.classList.toggle("active", next === "prom");
      this.sourcePromBtn?.setAttribute("aria-pressed", String(next === "prom"));
      void this.refresh();
    }
    setFormat(next) {
      this.format = next;
      this.formatPrettyBtn?.classList.toggle("active", next === "pretty");
      this.formatPrettyBtn?.setAttribute("aria-pressed", String(next === "pretty"));
      this.formatRawBtn?.classList.toggle("active", next === "raw");
      this.formatRawBtn?.setAttribute("aria-pressed", String(next === "raw"));
      this.renderOutput();
    }
    bindEvents() {
      this.tabTelemetryBtn?.addEventListener("click", () => this.showView("telemetry"));
      this.tabRawBtn?.addEventListener("click", () => this.showView("raw"));
      this.sourceJsonBtn?.addEventListener("click", () => this.setSource("json"));
      this.sourcePromBtn?.addEventListener("click", () => this.setSource("prom"));
      this.formatPrettyBtn?.addEventListener("click", () => this.setFormat("pretty"));
      this.formatRawBtn?.addEventListener("click", () => this.setFormat("raw"));
      this.refreshBtn?.addEventListener("click", () => void this.refresh());
      this.openAccessBtn?.addEventListener("click", () => this.onOpenAccess?.());
      this.copyBtn?.addEventListener("click", () => {
        const text = this.getFormattedText();
        if (!text || !navigator.clipboard) return;
        void navigator.clipboard.writeText(text).then(() => {
          if (this.copyBtn) {
            this.copyBtn.textContent = "Copied";
            setTimeout(() => {
              if (this.copyBtn) this.copyBtn.textContent = "Copy";
            }, 1200);
          }
        }).catch(() => {
        });
      });
      this.downloadBtn?.addEventListener("click", () => {
        const text = this.getFormattedText();
        if (!text) return;
        const ext = this.source === "json" ? "json" : "prom";
        const mime = this.source === "json" ? "application/json;charset=utf-8" : "text/plain;charset=utf-8";
        const blob = new Blob([text], { type: mime });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `harmony-telemetry.${ext}`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1e3);
      });
    }
  };

  // src/dashboard/setup-wizard-model.ts
  var DEFAULT_ENGINE_SETTINGS = {
    spilloverPolicy: "gpu-preferred",
    wireQuant: "fp16",
    offloadMode: "auto",
    noLanDiscovery: false,
    hfRevision: "",
    moeSplitMode: "auto",
    moeCpuRepack: "auto",
    moeExpertReplicas: 2
  };
  function analyzeLayerCoverage(slices, totalLayers) {
    const total = Math.max(1, Math.floor(totalLayers || 28));
    const counts = new Array(total).fill(0);
    const normalizedSlices = slices.filter((s) => Number.isFinite(s.start) && Number.isFinite(s.end) && s.end > s.start).map((s) => {
      const start = Math.max(0, Math.min(total, Math.floor(s.start)));
      const end = Math.max(start, Math.min(total, Math.floor(s.end)));
      for (let i = start; i < end; i += 1) {
        counts[i] = (counts[i] ?? 0) + 1;
      }
      const count = Math.max(0, end - start);
      const inclusiveLabel = count > 0 ? `Layers ${start}-${end - 1} (${count} layers)` : "0 layers";
      return {
        ...s,
        start,
        end,
        count,
        cliFlag: `--layers ${start}-${end}`,
        inclusiveLabel
      };
    });
    const missingLayers = [];
    const overlappingLayers = [];
    let coveredCount = 0;
    for (let i = 0; i < total; i += 1) {
      const c = counts[i] ?? 0;
      if (c > 0) coveredCount += 1;
      if (c === 0) missingLayers.push(i);
      if (c > 1) overlappingLayers.push(i);
    }
    return {
      totalLayers: total,
      coveredCount,
      missingLayers,
      overlappingLayers,
      slices: normalizedSlices,
      isComplete: missingLayers.length === 0 && overlappingLayers.length === 0
    };
  }
  function parseLayerInput(raw, totalLayers) {
    const trimmed = raw.trim();
    if (!trimmed || trimmed.toLowerCase() === "auto") {
      return { valid: true, mode: "auto", message: "Auto-assigns an uncovered layer slice." };
    }
    const m = trimmed.match(/^(\d+)\s*-\s*(\d+)$/);
    if (!m?.[1] || !m[2]) {
      return {
        valid: false,
        mode: "range",
        message: "Expected 'auto' or half-open 'START-END' (e.g. 0-13)."
      };
    }
    const start = Number(m[1]);
    const end = Number(m[2]);
    if (start >= end) {
      return {
        valid: false,
        mode: "range",
        message: `Invalid range ${start}-${end}: START must be strictly less than END.`
      };
    }
    if (totalLayers > 0 && end > totalLayers) {
      return {
        valid: false,
        mode: "range",
        message: `End layer ${end} exceeds model total_layers (${totalLayers}).`
      };
    }
    const count = end - start;
    return {
      valid: true,
      mode: "range",
      start,
      end,
      message: `Covers layers ${start}..${end - 1} (${count} layers) via --layers ${start}-${end}.`
    };
  }
  function isMoeModel(model) {
    if (!model) return false;
    const hay = `${model.model_id} ${model.display_name} ${model.repo_id}`.toLowerCase();
    return /\bmoe\b|a3b|a22b|mixtral|deepseek-v[23]|qwen3-\d+b-a\d+b/.test(hay);
  }
  function isPinnedSha(revision) {
    return /^[0-9a-f]{40}$/i.test(revision.trim());
  }
  function deriveClusterComputeSummary(rec, liveStatus, model) {
    const localDiscreteGpus = rec.scan.local_host.gpus.filter((g) => !g.unified_memory);
    const localVramMb = localDiscreteGpus.reduce((acc, g) => acc + (g.usable_vram_mb || 0), 0);
    const peers = liveStatus?.peers?.length ? liveStatus.peers : rec.scan.mesh.peers;
    let peerGpuCount = 0;
    let peerVramMb = 0;
    let cpuNodeCount = 0;
    for (const p of peers) {
      if ((p.available_vram_mb || 0) > 0) {
        peerGpuCount += 1;
        peerVramMb += p.available_vram_mb;
      } else if ((p.available_ram_mb || 0) > 0) {
        cpuNodeCount += 1;
      }
    }
    const gpuCount = Math.max(peerGpuCount, localDiscreteGpus.length);
    const totalVramMb = Math.max(peerVramMb, localVramMb);
    const totalVramGb = Math.round(totalVramMb / 1024 * 10) / 10;
    const hasGpu = gpuCount > 0 || totalVramMb > 0 || rec.contribute_vram_gb > 0;
    const parts = [];
    if (gpuCount > 0) parts.push(`${gpuCount} ${gpuCount === 1 ? "GPU" : "GPUs"}`);
    if (cpuNodeCount > 0) parts.push(`${cpuNodeCount} CPU ${cpuNodeCount === 1 ? "node" : "nodes"}`);
    const acceleratorLabel = parts.length > 0 ? parts.join(" + ") : "Local CPU";
    let throughputLabel = model?.estimated_tok_per_sec_band ?? "N/A";
    if (model && !model.fits_cluster) {
      throughputLabel = "Needs more memory";
    } else if (hasGpu) {
      throughputLabel = cpuNodeCount > 0 && gpuCount > 0 ? "20-55 tok/s (Hybrid GPU + CPU)" : "30-70 tok/s (GPU)";
    } else if ((model?.available_replicas ?? 1) >= 2) {
      throughputLabel = "12-30 tok/s (Multi-Replica CPU)";
    } else {
      throughputLabel = "5-15 tok/s (CPU)";
    }
    return { gpuCount, cpuNodeCount, totalVramGb, hasGpu, acceleratorLabel, throughputLabel };
  }
  function getEngineStateBadges(model, settings) {
    const moeIsActive = isMoeModel(model);
    const offloadIsArmedNoOp = settings.spilloverPolicy === "gpu-only";
    return {
      moeBadge: moeIsActive ? "Active" : "Armed (no-op for dense model)",
      moeIsActive,
      offloadBadge: offloadIsArmedNoOp ? "Armed (no-op with gpu-only)" : "Active",
      offloadIsArmedNoOp
    };
  }
  function resolveDynamicBaseUrl(endpoints, liveStatus, windowOrigin) {
    const origin = (windowOrigin ?? (typeof window !== "undefined" && window.location?.origin ? window.location.origin : "")).trim().replace(/\/+$/, "");
    if (origin && origin !== "null" && /^https?:\/\//i.test(origin)) {
      return origin;
    }
    const gwUrl = liveStatus?.credentials?.gateway_url?.trim().replace(/\/+$/, "");
    if (gwUrl && /^https?:\/\//i.test(gwUrl)) {
      return gwUrl;
    }
    return (endpoints.http_base_url || "http://127.0.0.1:8787").replace(/\/+$/, "");
  }
  function resolveDynamicEndpoints(endpoints, liveStatus, windowOrigin) {
    const base = resolveDynamicBaseUrl(endpoints, liveStatus, windowOrigin);
    return {
      ...endpoints,
      http_base_url: base,
      chat_completions_url: `${base}/v1/chat/completions`,
      models_url: `${base}/v1/models`,
      rag_documents_url: `${base}/v1/rag/documents`,
      rag_query_url: `${base}/v1/rag/query`,
      deep_research_url: `${base}/v1/research/deep`,
      a2a_tasks_url: `${base}/v1/a2a/tasks`,
      a2a_agent_card_url: `${base}/.well-known/agent.json`,
      dashboard_url: `${base}/dashboard`
    };
  }
  function countRestartRequiredChanges(settings) {
    let count = 0;
    if (settings.spilloverPolicy !== DEFAULT_ENGINE_SETTINGS.spilloverPolicy) count += 1;
    if (settings.wireQuant !== DEFAULT_ENGINE_SETTINGS.wireQuant) count += 1;
    if (settings.offloadMode !== DEFAULT_ENGINE_SETTINGS.offloadMode) count += 1;
    if (settings.noLanDiscovery !== DEFAULT_ENGINE_SETTINGS.noLanDiscovery) count += 1;
    if (settings.hfRevision.trim() !== "") count += 1;
    if (settings.moeSplitMode !== DEFAULT_ENGINE_SETTINGS.moeSplitMode) count += 1;
    if (settings.moeCpuRepack !== DEFAULT_ENGINE_SETTINGS.moeCpuRepack) count += 1;
    if (settings.moeExpertReplicas !== DEFAULT_ENGINE_SETTINGS.moeExpertReplicas) count += 1;
    return count;
  }
  function appendGlobalAndHfFlags(rawCommand, settings, isGatewayOnly) {
    const extra = [];
    const rev = settings.hfRevision.trim();
    if (rev && rawCommand.includes("--hf-model") && !rawCommand.includes("--hf-revision")) {
      extra.push(`--hf-revision ${rev}`);
    }
    if (settings.wireQuant !== "fp16") {
      extra.push(`--wire-quant ${settings.wireQuant}`);
    }
    if (settings.noLanDiscovery && !rawCommand.includes("--no-lan-discovery")) {
      extra.push("--no-lan-discovery");
    }
    if (!isGatewayOnly) {
      if (settings.spilloverPolicy !== "gpu-preferred") {
        extra.push(`--spillover-policy ${settings.spilloverPolicy}`);
      }
      if (settings.offloadMode !== "auto") {
        extra.push(`--offload-mode ${settings.offloadMode}`);
      }
      if (settings.moeSplitMode !== "auto") {
        extra.push(`--moe-split-mode ${settings.moeSplitMode}`);
      }
      if (settings.moeCpuRepack !== "auto") {
        extra.push(`--moe-cpu-repack ${settings.moeCpuRepack}`);
      }
      if (settings.moeExpertReplicas !== 2) {
        extra.push(`--moe-expert-replicas ${settings.moeExpertReplicas}`);
      }
    }
    if (extra.length === 0) return rawCommand;
    const subMatch = rawCommand.match(/\s+(contribute|serve)\b/);
    if (subMatch && subMatch.index !== void 0) {
      const idx = subMatch.index;
      return `${rawCommand.slice(0, idx)} ${extra.join(" ")}${rawCommand.slice(idx)}`;
    }
    return `${rawCommand} ${extra.join(" ")}`;
  }
  function buildJoinNewNodeCommand(rec, liveStatus, model, settings, layersValue) {
    const peerId = liveStatus?.credentials?.peer_id || rec.scan.mesh.peers[0]?.peer_id || "<SEED_PEER_ID>";
    const joinHost = liveStatus?.credentials?.join_host || rec.scan.mesh.peers[0]?.host_ip || "<SEED_HOST_IP>";
    const repoId = model?.repo_id || "Qwen/Qwen2.5-Coder-1.5B-Instruct";
    const layers = layersValue.trim() || "auto";
    const raw = [
      `RAYON_NUM_THREADS=${rec.rayon_num_threads}`,
      `harmony --listen-addr 0.0.0.0:7777`,
      `--hf-model ${repoId}`,
      `--layers ${layers}`,
      `--join "swarm://${peerId}@${joinHost}:7777?token=<CLUSTER_SECRET>"`,
      `contribute`
    ].join(" ");
    return {
      label: "Add New Node (--join)",
      role: "worker-join",
      command: appendGlobalAndHfFlags(raw, settings, false)
    };
  }
  function buildAugmentedCommands(rec, liveStatus, model, settings, layersValue, formatShell, shell) {
    const base = [
      ...model?.node_commands ?? [],
      ...(model?.replica_node_commands ?? []).map((cmd) => ({
        ...cmd,
        label: `HA Replica: ${cmd.label}`
      })),
      buildJoinNewNodeCommand(rec, liveStatus, model, settings, layersValue)
    ];
    return base.map((cmd) => {
      const isGw = cmd.role === "gateway";
      const augmented = appendGlobalAndHfFlags(cmd.command, settings, isGw);
      return {
        ...cmd,
        command: formatShell(augmented, shell)
      };
    });
  }
  function generateLauncherScript(params) {
    const cleanCmd = params.command.replace(/^RAYON_NUM_THREADS=\S+\s+/, "").replace(/^\$env:RAYON_NUM_THREADS\s*=\s*"[^"]+"\s*;\s*/, "").trim();
    const threadsMatch = params.command.match(/^RAYON_NUM_THREADS=(\S+)\s+/) ?? params.command.match(/^\$env:RAYON_NUM_THREADS\s*=\s*"([^"]+)"/);
    const threads = threadsMatch?.[1] ?? "4";
    const gpuIdx = String(params.gpuIndex ?? 0);
    if (params.shell === "windows") {
      const lines2 = [
        "# Harmony Sovereign Worker Launcher (PowerShell)",
        params.modelRepoId ? `# Model: ${params.modelRepoId}` : "# Model: auto",
        '$ErrorActionPreference = "Stop"',
        `$env:RAYON_NUM_THREADS = "${threads}"`
      ];
      if (params.hasGpu) {
        lines2.push('$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"');
        lines2.push(`$env:CUDA_VISIBLE_DEVICES = "${gpuIdx}"`);
      }
      lines2.push("# Set your cluster secret before running (never commit real secrets):");
      lines2.push('if (-not $env:HARMONY_CLUSTER_SECRET) { $env:HARMONY_CLUSTER_SECRET = "<CLUSTER_SECRET>" }');
      lines2.push("");
      const formattedPs = cleanCmd.replace(/<CLUSTER_SECRET>/g, "$env:HARMONY_CLUSTER_SECRET").replace(/\s+(--[a-z-]+|contribute|serve)\b/g, " `\n  $1");
      lines2.push(formattedPs);
      lines2.push("");
      return {
        filename: "start-harmony-worker.ps1",
        content: lines2.join("\n"),
        mimeType: "text/plain;charset=utf-8"
      };
    }
    const lines = [
      "#!/usr/bin/env bash",
      "set -euo pipefail",
      "# Harmony Sovereign Worker Launcher (Bash)",
      params.modelRepoId ? `# Model: ${params.modelRepoId}` : "# Model: auto",
      `export RAYON_NUM_THREADS="${threads}"`
    ];
    if (params.hasGpu) {
      lines.push('export CUDA_DEVICE_ORDER="PCI_BUS_ID"');
      lines.push(`export CUDA_VISIBLE_DEVICES="${gpuIdx}"`);
    }
    lines.push(': "${HARMONY_CLUSTER_SECRET:=<CLUSTER_SECRET>}"');
    lines.push("export HARMONY_CLUSTER_SECRET");
    lines.push("");
    const formattedBash = cleanCmd.replace(/<CLUSTER_SECRET>/g, "${HARMONY_CLUSTER_SECRET}").replace(/\s+(--[a-z-]+|contribute|serve)\b/g, " \\\n  $1");
    lines.push(`exec ${formattedBash}`);
    lines.push("");
    return {
      filename: "start-harmony-worker.sh",
      content: lines.join("\n"),
      mimeType: "text/x-shellscript;charset=utf-8"
    };
  }

  // src/dashboard/setup-wizard.ts
  var WIZARD_DISMISSED_KEY = "harmony.wizard.dismissed";
  var SLICE_PALETTE = ["#059669", "#0284c7", "#7c3aed", "#d97706", "#0d9488", "#db2777"];
  function detectDefaultShellTarget() {
    if (typeof navigator === "undefined") return "posix";
    const ua = navigator.userAgent ?? "";
    const platform = navigator.platform ?? "";
    if (/windows/i.test(ua) || /^win/i.test(platform)) {
      return "windows";
    }
    return "posix";
  }
  function formatCommandForShell(rawCommand, shell) {
    const trimmed = rawCommand.trim();
    if (!trimmed) return "";
    let threads = null;
    let rest = trimmed;
    const posixThreadMatch = rest.match(/^RAYON_NUM_THREADS=(\S+)\s+([\s\S]+)$/);
    const psThreadMatch = rest.match(/^\$env:RAYON_NUM_THREADS\s*=\s*"([^"]+)"\s*;\s*([\s\S]+)$/);
    if (posixThreadMatch?.[1] && posixThreadMatch[2]) {
      threads = posixThreadMatch[1];
      rest = posixThreadMatch[2].trim();
    } else if (psThreadMatch?.[1] && psThreadMatch[2]) {
      threads = psThreadMatch[1];
      rest = psThreadMatch[2].trim();
    }
    rest = rest.replace(/^(?:\.\\target\\release\\|\.\/target\/release\/)?harmony(?:\.exe)?\b/, "").trim();
    if (shell === "windows") {
      const exe = rest ? `harmony.exe ${rest}` : "harmony.exe";
      return threads ? `$env:RAYON_NUM_THREADS="${threads}"; ${exe}` : exe;
    }
    const bin = rest ? `harmony ${rest}` : "harmony";
    return threads ? `RAYON_NUM_THREADS=${threads} ${bin}` : bin;
  }
  function buildClusterSecretHint(shell) {
    if (shell === "windows") {
      return {
        label: "Non-loopback (0.0.0.0) admission requires the same --cluster-secret on all nodes:",
        snippet: "$env:HARMONY_CLUSTER_SECRET = (openssl rand -hex 32)"
      };
    }
    return {
      label: "Non-loopback (0.0.0.0) admission requires the same --cluster-secret on all nodes:",
      snippet: "export HARMONY_CLUSTER_SECRET=$(openssl rand -hex 32)"
    };
  }
  function resolvePhysicalCores(host) {
    const logical = Math.max(1, Math.floor(host.logical_cores || 1));
    const physical = Math.floor(host.physical_cores || 0);
    if (physical > 0) {
      return Math.min(physical, logical);
    }
    return logical > 1 ? Math.max(1, Math.floor(logical / 2)) : 1;
  }
  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== void 0) node.textContent = text;
    return node;
  }
  function createAccelIconSvg(hasGpu) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("width", "15");
    svg.setAttribute("height", "15");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "2");
    svg.setAttribute("aria-hidden", "true");
    const rect = document.createElementNS(ns, "rect");
    const path = document.createElementNS(ns, "path");
    if (hasGpu) {
      rect.setAttribute("x", "3");
      rect.setAttribute("y", "6");
      rect.setAttribute("width", "18");
      rect.setAttribute("height", "12");
      rect.setAttribute("rx", "2");
      const circle = document.createElementNS(ns, "circle");
      circle.setAttribute("cx", "9");
      circle.setAttribute("cy", "12");
      circle.setAttribute("r", "2.5");
      path.setAttribute("d", "M15 10h3M15 14h3M7 18v2M17 18v2");
      svg.append(rect, circle, path);
    } else {
      rect.setAttribute("x", "6");
      rect.setAttribute("y", "6");
      rect.setAttribute("width", "12");
      rect.setAttribute("height", "12");
      rect.setAttribute("rx", "1.5");
      path.setAttribute("d", "M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4");
      svg.append(rect, path);
    }
    return svg;
  }
  function copyText(text, statusEl, label) {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      void navigator.clipboard.writeText(text).then(() => {
        statusEl.textContent = `Copied ${label}`;
      }).catch(() => {
        statusEl.textContent = `${label}: ${text}`;
      });
    } else {
      statusEl.textContent = `${label}: ${text}`;
    }
  }
  function triggerDownload(filename, content, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }
  var SetupWizardController = class {
    overlayEl;
    openBtn;
    closeBtn;
    osPosixBtn;
    osWindowsBtn;
    modeSimpleBtn;
    modeDetailedBtn;
    simpleViewEl;
    detailedViewEl;
    statusEl;
    capacityBannerEl;
    layerMapEl;
    guidedSummaryEl;
    hardwareTableEl;
    modelsTableEl;
    ramSliderEl;
    ramValueEl;
    vramSliderEl;
    vramValueEl;
    ragTokensEl;
    layersInputEl;
    layersValidationEl;
    spilloverSelectEl;
    spilloverWarningEl;
    offloadSelectEl;
    offloadStateEl;
    wireQuantSelectEl;
    noLanDiscoveryEl;
    hfRevisionEl;
    revisionWarningEl;
    moeDetailsEl;
    moeStateEl;
    moeSplitSelectEl;
    moeRepackSelectEl;
    moeReplicasInputEl;
    moeReplicasDecBtn;
    moeReplicasIncBtn;
    restartDiffEl;
    commandsDrawerEl;
    toggleCommandsBtn;
    copyActiveCmdBtn;
    downloadLauncherBtn;
    applySetupBtn;
    cmdTabsEl;
    secretHintEl;
    cmdPreviewEl;
    endpointsListEl;
    rec = null;
    liveStatus = null;
    readyzReady = null;
    viewMode = "simple";
    shellTarget = detectDefaultShellTarget();
    workload = "all-rounder";
    preset = "balanced";
    selectedModelId = "";
    activeCmdIndex = 0;
    commandsDrawerOpen = false;
    isSaving = false;
    onUnauthorized;
    engineSettings = { ...DEFAULT_ENGINE_SETTINGS };
    constructor(options) {
      this.onUnauthorized = options?.onUnauthorized;
      this.overlayEl = mustGetElementById("setup-wizard-overlay");
      this.openBtn = mustGetElementById("open-setup-wizard");
      this.closeBtn = mustGetElementById("wizard-close");
      this.osPosixBtn = document.getElementById("wizard-os-posix");
      this.osWindowsBtn = document.getElementById("wizard-os-windows");
      this.modeSimpleBtn = mustGetElementById("wizard-mode-simple");
      this.modeDetailedBtn = mustGetElementById("wizard-mode-detailed");
      this.simpleViewEl = mustGetElementById("wizard-simple-view");
      this.detailedViewEl = mustGetElementById("wizard-detailed-view");
      this.statusEl = mustGetElementById("wizard-status");
      this.capacityBannerEl = mustGetElementById("wizard-capacity-banner");
      this.layerMapEl = document.getElementById("wizard-layer-map");
      this.guidedSummaryEl = document.getElementById("wizard-guided-summary");
      this.hardwareTableEl = mustGetElementById("wizard-hardware-table");
      this.modelsTableEl = mustGetElementById("wizard-models-table");
      this.ramSliderEl = mustGetElementById("wizard-ram-slider");
      this.ramValueEl = mustGetElementById("wizard-ram-value");
      this.vramSliderEl = mustGetElementById("wizard-vram-slider");
      this.vramValueEl = mustGetElementById("wizard-vram-value");
      this.ragTokensEl = mustGetElementById("wizard-rag-tokens");
      this.layersInputEl = mustGetElementById("wizard-layers-input");
      this.layersValidationEl = document.getElementById("wizard-layers-validation");
      this.spilloverSelectEl = document.getElementById("wizard-spillover-policy");
      this.spilloverWarningEl = document.getElementById("wizard-spillover-warning");
      this.offloadSelectEl = document.getElementById("wizard-offload-mode");
      this.offloadStateEl = document.getElementById("wizard-offload-state");
      this.wireQuantSelectEl = document.getElementById("wizard-wire-quant");
      this.noLanDiscoveryEl = document.getElementById("wizard-no-lan-discovery");
      this.hfRevisionEl = document.getElementById("wizard-hf-revision");
      this.revisionWarningEl = document.getElementById("wizard-revision-warning");
      this.moeDetailsEl = document.getElementById("wizard-moe-details");
      this.moeStateEl = document.getElementById("wizard-moe-state");
      this.moeSplitSelectEl = document.getElementById("wizard-moe-split-mode");
      this.moeRepackSelectEl = document.getElementById("wizard-moe-cpu-repack");
      this.moeReplicasInputEl = document.getElementById("wizard-moe-expert-replicas");
      this.moeReplicasDecBtn = document.getElementById("wizard-moe-replicas-dec");
      this.moeReplicasIncBtn = document.getElementById("wizard-moe-replicas-inc");
      this.restartDiffEl = document.getElementById("wizard-restart-diff");
      this.commandsDrawerEl = document.getElementById("wizard-commands-drawer");
      this.toggleCommandsBtn = document.getElementById("wizard-toggle-commands");
      this.copyActiveCmdBtn = document.getElementById("wizard-copy-active-cmd");
      this.downloadLauncherBtn = document.getElementById("wizard-download-launcher");
      this.applySetupBtn = mustGetElementById("wizard-apply-setup");
      this.cmdTabsEl = mustGetElementById("wizard-cmd-tabs");
      this.secretHintEl = document.getElementById("wizard-secret-hint");
      this.cmdPreviewEl = mustGetElementById("wizard-cmd-preview");
      this.endpointsListEl = mustGetElementById("wizard-endpoints-list");
      this.syncShellButtons();
      this.bindEvents();
    }
    hasLoaded() {
      return this.rec !== null;
    }
    updateSwarmStatus(status) {
      this.liveStatus = status;
      this.updateHeaderStatus();
      if (this.rec) {
        this.renderHeroAndLayerMap(this.rec);
        this.renderCommandsAndEndpoints(this.rec);
      }
    }
    async initOnBoot() {
      try {
        const [rec] = await Promise.all([apiGetRecommendation(), this.pollReadyz()]);
        this.applyRecommendation(rec);
        const dismissed = this.isDismissed();
        if (!rec.is_configured && !dismissed) {
          this.setViewMode("simple");
          this.open();
        } else {
          this.close(false);
        }
      } catch (err) {
        this.statusEl.textContent = err instanceof Error ? err.message : "Advisor unavailable";
      }
    }
    async pollReadyz() {
      try {
        const res = await fetch("/readyz", { headers: { Accept: "application/json" } });
        const data = await res.json().catch(() => null);
        this.readyzReady = data?.ready ?? res.ok;
      } catch {
        this.readyzReady = null;
      }
    }
    open() {
      this.overlayEl.classList.add("show");
      this.overlayEl.setAttribute("aria-hidden", "false");
      document.body.classList.add("modal-open");
    }
    close(rememberDismiss = true) {
      this.overlayEl.classList.remove("show");
      this.overlayEl.setAttribute("aria-hidden", "true");
      document.body.classList.remove("modal-open");
      if (rememberDismiss) {
        try {
          sessionStorage.setItem(WIZARD_DISMISSED_KEY, "1");
        } catch {
        }
      }
    }
    isDismissed() {
      try {
        return sessionStorage.getItem(WIZARD_DISMISSED_KEY) === "1";
      } catch {
        return false;
      }
    }
    setViewMode(mode) {
      this.viewMode = mode;
      const isSimple = mode === "simple";
      this.simpleViewEl.hidden = !isSimple;
      this.detailedViewEl.hidden = isSimple;
      this.modeSimpleBtn.classList.toggle("active", isSimple);
      this.modeDetailedBtn.classList.toggle("active", !isSimple);
      this.modeSimpleBtn.setAttribute("aria-pressed", String(isSimple));
      this.modeDetailedBtn.setAttribute("aria-pressed", String(!isSimple));
    }
    setShellTarget(target) {
      this.shellTarget = target;
      this.syncShellButtons();
      if (this.rec) {
        this.renderCommandsAndEndpoints(this.rec);
      }
    }
    syncShellButtons() {
      this.osPosixBtn?.classList.toggle("active", this.shellTarget === "posix");
      this.osWindowsBtn?.classList.toggle("active", this.shellTarget === "windows");
    }
    bindEvents() {
      this.openBtn.addEventListener("click", () => {
        this.open();
        if (!this.rec) {
          void this.refreshRecommendation();
        }
      });
      this.closeBtn.addEventListener("click", () => this.close(true));
      this.osPosixBtn?.addEventListener("click", () => this.setShellTarget("posix"));
      this.osWindowsBtn?.addEventListener("click", () => this.setShellTarget("windows"));
      this.overlayEl.addEventListener("click", (e) => {
        if (e.target === this.overlayEl) this.close(true);
      });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && this.overlayEl.isConnected && this.overlayEl.classList.contains("show") && !document.body.classList.contains("auth-locked")) {
          e.preventDefault();
          this.close(true);
        }
      });
      this.modeSimpleBtn.addEventListener("click", () => this.setViewMode("simple"));
      this.modeDetailedBtn.addEventListener("click", () => this.setViewMode("detailed"));
      const workloadCards = Array.from(this.overlayEl.querySelectorAll("[data-workload]"));
      workloadCards.forEach((card, idx) => {
        card.addEventListener("click", () => {
          const w = card.dataset.workload;
          if (!w) return;
          this.workload = w;
          this.syncWorkloadActive();
          void this.refreshRecommendation(true);
        });
        card.addEventListener("keydown", (e) => {
          if (e.key === "ArrowRight" || e.key === "ArrowDown") {
            e.preventDefault();
            workloadCards[(idx + 1) % workloadCards.length]?.focus();
          } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
            e.preventDefault();
            workloadCards[(idx - 1 + workloadCards.length) % workloadCards.length]?.focus();
          } else if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            card.click();
          }
        });
      });
      for (const btn of this.overlayEl.querySelectorAll("[data-preset]")) {
        btn.addEventListener("click", () => {
          const p = btn.dataset.preset;
          if (!p) return;
          this.preset = p;
          this.syncPresetActive();
          void this.refreshRecommendation(true);
        });
      }
      for (const tipBtn of this.overlayEl.querySelectorAll("[data-tip-toggle]")) {
        tipBtn.addEventListener("click", () => {
          const tipId = tipBtn.dataset.tipToggle;
          const tipEl = tipId ? document.getElementById(tipId) : null;
          if (!tipEl) return;
          const nextHidden = !tipEl.hidden;
          tipEl.hidden = nextHidden;
          tipBtn.setAttribute("aria-expanded", String(!nextHidden));
        });
      }
      this.ramSliderEl.addEventListener("input", () => {
        const val = Number(this.ramSliderEl.value || 0);
        this.ramValueEl.textContent = `${val.toFixed(1)} GB`;
      });
      this.vramSliderEl.addEventListener("input", () => {
        const val = Number(this.vramSliderEl.value || 0);
        this.vramValueEl.textContent = `${val.toFixed(1)} GB`;
      });
      this.layersInputEl.addEventListener("input", () => this.onEngineSettingChanged());
      this.spilloverSelectEl?.addEventListener("change", () => this.onEngineSettingChanged());
      this.offloadSelectEl?.addEventListener("change", () => this.onEngineSettingChanged());
      this.wireQuantSelectEl?.addEventListener("change", () => this.onEngineSettingChanged());
      this.noLanDiscoveryEl?.addEventListener("change", () => this.onEngineSettingChanged());
      this.hfRevisionEl?.addEventListener("input", () => this.onEngineSettingChanged());
      this.moeSplitSelectEl?.addEventListener("change", () => this.onEngineSettingChanged());
      this.moeRepackSelectEl?.addEventListener("change", () => this.onEngineSettingChanged());
      this.moeReplicasInputEl?.addEventListener("input", () => this.onEngineSettingChanged());
      this.moeReplicasDecBtn?.addEventListener("click", () => {
        if (!this.moeReplicasInputEl) return;
        this.moeReplicasInputEl.value = String(Math.max(1, Number(this.moeReplicasInputEl.value || 2) - 1));
        this.onEngineSettingChanged();
      });
      this.moeReplicasIncBtn?.addEventListener("click", () => {
        if (!this.moeReplicasInputEl) return;
        this.moeReplicasInputEl.value = String(Math.min(16, Number(this.moeReplicasInputEl.value || 2) + 1));
        this.onEngineSettingChanged();
      });
      this.toggleCommandsBtn?.addEventListener("click", () => {
        this.commandsDrawerOpen = !this.commandsDrawerOpen;
        if (this.commandsDrawerEl) this.commandsDrawerEl.hidden = !this.commandsDrawerOpen;
        if (this.toggleCommandsBtn) {
          this.toggleCommandsBtn.textContent = this.commandsDrawerOpen ? "Hide Launch Commands" : "View Launch Commands";
        }
      });
      this.copyActiveCmdBtn?.addEventListener("click", () => {
        const text = this.cmdPreviewEl.textContent ?? "";
        if (text) copyText(text, this.statusEl, "launch command");
      });
      this.downloadLauncherBtn?.addEventListener("click", () => this.downloadLauncher());
      this.applySetupBtn.addEventListener("click", () => {
        void this.saveProfile(this.viewMode === "detailed");
      });
    }
    onEngineSettingChanged() {
      this.engineSettings = {
        spilloverPolicy: this.spilloverSelectEl?.value ?? "gpu-preferred",
        wireQuant: this.wireQuantSelectEl?.value ?? "fp16",
        offloadMode: this.offloadSelectEl?.value ?? "auto",
        noLanDiscovery: Boolean(this.noLanDiscoveryEl?.checked),
        hfRevision: this.hfRevisionEl?.value.trim() ?? "",
        moeSplitMode: this.moeSplitSelectEl?.value ?? "auto",
        moeCpuRepack: this.moeRepackSelectEl?.value ?? "auto",
        moeExpertReplicas: Math.max(
          1,
          Math.min(16, Math.floor(Number(this.moeReplicasInputEl?.value || 2)))
        )
      };
      if (this.rec) {
        this.syncEngineBadgesAndWarnings(this.rec);
        this.renderHeroAndLayerMap(this.rec);
        this.renderGuidedSummary(this.rec);
        this.renderCommandsAndEndpoints(this.rec);
      }
    }
    async refreshRecommendation(preferWorkloadTop = false) {
      this.statusEl.textContent = "Scanning cluster & ranking models...";
      try {
        const rec = await apiGetRecommendation({ workload: this.workload, preset: this.preset });
        this.applyRecommendation(rec, preferWorkloadTop);
        this.updateHeaderStatus();
      } catch (err) {
        if (err instanceof ApiError && err.status === 401) {
          this.statusEl.textContent = "Authentication required (401). Please sign in via Access and retry.";
          this.onUnauthorized?.();
          return;
        }
        this.statusEl.textContent = err instanceof Error ? err.message : "Failed to fetch recommendation";
      }
    }
    async saveProfile(fromDetailed) {
      if (!this.rec || this.isSaving) return;
      const model = this.selectedModel() ?? this.rec.recommended_models[0];
      if (!model) {
        this.statusEl.textContent = "No eligible model selected.";
        return;
      }
      const payload = fromDetailed ? {
        workload: this.workload,
        preset: this.preset,
        selected_model_id: model.model_id,
        contribute_ram_gb: Number(this.ramSliderEl.value || this.rec.contribute_ram_gb),
        contribute_vram_gb: Number(this.vramSliderEl.value || this.rec.contribute_vram_gb),
        rayon_num_threads: this.rec.rayon_num_threads,
        layers: this.layersInputEl.value.trim() || this.rec.suggested_layers,
        rag_max_context_tokens: Number(this.ragTokensEl.value || this.rec.rag_max_context_tokens),
        max_knowledge_gb: this.rec.max_knowledge_gb,
        trusted_providers: this.rec.active_profile?.trusted_providers ?? ["huggingface"]
      } : {
        workload: this.workload,
        preset: this.preset,
        selected_model_id: model.model_id,
        contribute_ram_gb: this.rec.contribute_ram_gb,
        contribute_vram_gb: this.rec.contribute_vram_gb,
        rayon_num_threads: this.rec.rayon_num_threads,
        layers: this.rec.suggested_layers === "none" ? "auto" : this.rec.suggested_layers,
        rag_max_context_tokens: this.rec.rag_max_context_tokens,
        max_knowledge_gb: this.rec.max_knowledge_gb,
        trusted_providers: this.rec.active_profile?.trusted_providers ?? ["huggingface"]
      };
      this.isSaving = true;
      this.applySetupBtn.disabled = true;
      this.statusEl.textContent = "Saving node-profile.json...";
      try {
        const saved = await apiSaveProfile(payload);
        this.applyRecommendation(saved);
        this.statusEl.textContent = `Saved profile (${model.repo_id}) - restart workers to reload weights.`;
      } catch (err) {
        if (err instanceof ApiError && err.status === 401) {
          this.statusEl.textContent = "Authentication required (401). Please sign in via Access and retry.";
          this.onUnauthorized?.();
          return;
        }
        this.statusEl.textContent = err instanceof Error ? err.message : "Failed to save profile";
      } finally {
        this.isSaving = false;
        this.applySetupBtn.disabled = false;
      }
    }
    applyRecommendation(rec, preferWorkloadTop = false) {
      this.rec = rec;
      this.workload = rec.workload;
      this.preset = rec.preset;
      const matchesSavedWorkload = !preferWorkloadTop && rec.active_profile?.workload === rec.workload;
      const preferredId = matchesSavedWorkload ? rec.active_profile?.selected_model_id : void 0;
      const matchedPreferred = preferredId ? rec.recommended_models.find((m) => m.model_id === preferredId)?.model_id : void 0;
      const firstFitting = rec.recommended_models.find((m) => m.fits_cluster)?.model_id;
      this.selectedModelId = matchedPreferred ?? firstFitting ?? rec.recommended_models[0]?.model_id ?? "";
      this.activeCmdIndex = 0;
      this.syncWorkloadActive();
      this.syncPresetActive();
      this.syncSliders(rec);
      this.syncEngineBadgesAndWarnings(rec);
      this.updateHeaderStatus();
      this.renderHeroAndLayerMap(rec);
      this.renderGuidedSummary(rec);
      this.renderHardwareTable(rec);
      this.renderModelsTable(rec);
      this.renderCommandsAndEndpoints(rec);
    }
    selectedModel() {
      if (!this.rec) return void 0;
      return this.rec.recommended_models.find((m) => m.model_id === this.selectedModelId) ?? this.rec.recommended_models[0];
    }
    updateHeaderStatus() {
      if (!this.rec) return;
      const peers = this.liveStatus?.peers?.length ? this.liveStatus.peers : this.rec.scan.mesh.peers;
      const totalLayers = this.liveStatus?.total_layers ?? this.selectedModel()?.total_layers ?? this.rec.scan.mesh.active_total_layers ?? 28;
      const coveredLayers = this.liveStatus?.layer_coverage?.covered_layers ?? analyzeLayerCoverage(
        peers.map((p, idx) => ({
          label: p.host_ip || `Peer ${idx + 1}`,
          start: p.layer_range.start,
          end: p.layer_range.end,
          isGpu: (p.available_vram_mb || 0) > 0
        })),
        totalLayers
      ).coveredCount;
      const isReady = this.readyzReady === true || totalLayers > 0 && coveredLayers >= totalLayers;
      const stateWord = isReady ? "Ready" : "Warming up";
      const peerWord = `${peers.length} ${peers.length === 1 ? "peer" : "peers"}`;
      this.statusEl.textContent = `${stateWord} \xB7 ${peerWord} \xB7 ${coveredLayers}/${totalLayers} layers`;
    }
    syncWorkloadActive() {
      for (const card of this.overlayEl.querySelectorAll("[data-workload]")) {
        const active = card.dataset.workload === this.workload;
        card.classList.toggle("active", active);
        card.setAttribute("aria-checked", String(active));
      }
    }
    syncPresetActive() {
      for (const btn of this.overlayEl.querySelectorAll("[data-preset]")) {
        btn.classList.toggle("active", btn.dataset.preset === this.preset);
      }
    }
    syncSliders(rec) {
      const maxRam = Math.max(0.5, Math.round(rec.scan.local_host.available_ram_mb / 1024 * 2) / 2);
      this.ramSliderEl.max = String(maxRam);
      this.ramSliderEl.value = String(rec.contribute_ram_gb);
      this.ramValueEl.textContent = `${rec.contribute_ram_gb.toFixed(1)} GB`;
      const usableVramMb = rec.scan.local_host.gpus.filter((g) => !g.unified_memory).reduce((acc, g) => acc + g.usable_vram_mb, 0);
      const maxVram = Math.max(0, Math.round(usableVramMb / 1024 * 2) / 2);
      this.vramSliderEl.max = String(Math.max(maxVram, rec.contribute_vram_gb));
      this.vramSliderEl.value = String(rec.contribute_vram_gb);
      this.vramValueEl.textContent = `${rec.contribute_vram_gb.toFixed(1)} GB`;
      this.ragTokensEl.value = String(rec.rag_max_context_tokens);
      this.layersInputEl.value = rec.suggested_layers === "none" ? "auto" : rec.suggested_layers;
    }
    syncEngineBadgesAndWarnings(rec) {
      const model = this.selectedModel() ?? rec.recommended_models[0];
      const totalLayers = model?.total_layers ?? 28;
      const layerCheck = parseLayerInput(this.layersInputEl.value, totalLayers);
      if (this.layersValidationEl) {
        this.layersValidationEl.textContent = layerCheck.message;
        this.layersValidationEl.className = layerCheck.valid ? "inline-validation" : "inline-validation error";
      }
      if (this.spilloverWarningEl) {
        if (this.engineSettings.spilloverPolicy === "gpu-only") {
          this.spilloverWarningEl.textContent = "gpu-only excludes CPU-only workers and forbids RAM overflow.";
          this.spilloverWarningEl.hidden = false;
        } else {
          this.spilloverWarningEl.hidden = true;
        }
      }
      const badges = getEngineStateBadges(model, this.engineSettings);
      if (this.offloadStateEl) {
        this.offloadStateEl.textContent = badges.offloadBadge;
        this.offloadStateEl.className = badges.offloadIsArmedNoOp ? "status-badge state-armed" : "status-badge state-active";
      }
      if (this.moeStateEl) {
        this.moeStateEl.textContent = badges.moeBadge;
        this.moeStateEl.className = badges.moeIsActive ? "status-badge state-active" : "status-badge state-armed";
      }
      if (this.moeDetailsEl) {
        this.moeDetailsEl.open = badges.moeIsActive;
      }
      if (this.revisionWarningEl) {
        const rev = this.engineSettings.hfRevision;
        if (!rev) {
          this.revisionWarningEl.textContent = "Unpinned revision (main). Pin a 40-char SHA for multi-node consistency.";
          this.revisionWarningEl.hidden = false;
        } else if (!isPinnedSha(rev)) {
          this.revisionWarningEl.textContent = "Revision is not a 40-character commit SHA; weight/tokenizer drift is possible.";
          this.revisionWarningEl.hidden = false;
        } else {
          this.revisionWarningEl.hidden = true;
        }
      }
      const restartCount = countRestartRequiredChanges(this.engineSettings);
      if (this.restartDiffEl) {
        if (restartCount > 0) {
          this.restartDiffEl.textContent = `${restartCount} restart-required ${restartCount === 1 ? "change" : "changes"}. Download updated launcher or copy per-node commands to apply.`;
          this.restartDiffEl.hidden = false;
        } else {
          this.restartDiffEl.hidden = true;
        }
      }
    }
    renderHeroAndLayerMap(rec) {
      const model = this.selectedModel() ?? rec.recommended_models[0];
      if (!model) {
        this.capacityBannerEl.textContent = rec.plain_english_summary;
        if (this.layerMapEl) this.layerMapEl.replaceChildren();
        return;
      }
      const compute = deriveClusterComputeSummary(rec, this.liveStatus, model);
      const headlineRow = el("div", "hero-headline-row");
      headlineRow.append(el("h3", "hero-model-title", `${model.repo_id} \xB7 ${compute.acceleratorLabel}`));
      const metaLine = el("div", "hero-meta-line");
      const accelSpan = el("span", "hero-accel-icon");
      accelSpan.append(createAccelIconSvg(compute.hasGpu));
      const dot = () => {
        const s = el("span", void 0, "\xB7");
        s.setAttribute("aria-hidden", "true");
        return s;
      };
      metaLine.append(
        accelSpan,
        el("span", void 0, compute.throughputLabel),
        dot(),
        el("span", void 0, model.spdx_license),
        dot(),
        el("span", void 0, model.provider_badge),
        dot(),
        el("span", void 0, model.replica_tier_label)
      );
      if (!isPinnedSha(this.engineSettings.hfRevision)) {
        metaLine.append(el("span", "inline-amber-badge", "Unpinned revision (main)"));
      }
      this.capacityBannerEl.replaceChildren(headlineRow, metaLine);
      this.renderLayerMap(rec, model, compute.hasGpu);
    }
    renderLayerMap(rec, model, hasGpu) {
      if (!this.layerMapEl) return;
      const peers = this.liveStatus?.peers?.length ? this.liveStatus.peers : rec.scan.mesh.peers;
      const totalLayers = this.liveStatus?.total_layers ?? model.total_layers ?? 28;
      const sliceInputs = peers.filter((p) => p.layer_range.end > p.layer_range.start).map((p, idx) => ({
        label: p.host_ip || p.peer_id.slice(0, 10) || `Node ${idx + 1}`,
        start: p.layer_range.start,
        end: p.layer_range.end,
        isGpu: (p.available_vram_mb || 0) > 0
      }));
      if (sliceInputs.length === 0) {
        const parsed = parseLayerInput(this.layersInputEl.value, totalLayers);
        const start = parsed.valid && parsed.mode === "range" ? parsed.start ?? 0 : 0;
        const end = parsed.valid && parsed.mode === "range" ? parsed.end ?? totalLayers : totalLayers;
        sliceInputs.push({
          label: hasGpu ? "Local GPU" : "Local CPU",
          start,
          end,
          isGpu: hasGpu
        });
      }
      const report = analyzeLayerCoverage(sliceInputs, totalLayers);
      const header = el("div", "layer-map-header");
      header.append(
        el("span", void 0, `Layer Allocation Map (0..${report.totalLayers - 1})`),
        el("span", "tabular-nums", `${report.coveredCount}/${report.totalLayers} covered`)
      );
      const bar = el("div", "layer-bar");
      bar.setAttribute("role", "img");
      bar.setAttribute(
        "aria-label",
        `Layer allocation map ${report.coveredCount} of ${report.totalLayers} layers covered`
      );
      for (let i = 0; i < report.totalLayers; i += 1) {
        const owners = report.slices.map((s, idx) => ({ s, idx })).filter(({ s }) => i >= s.start && i < s.end);
        if (owners.length === 0) {
          const cell = el("span", "layer-cell gap");
          cell.title = `Layer ${i}: missing`;
          bar.append(cell);
        } else if (owners.length > 1) {
          const cell = el("span", "layer-cell overlap");
          cell.title = `Layer ${i}: overlap (${owners.length} nodes)`;
          bar.append(cell);
        } else {
          const firstOwner = owners[0];
          const cell = el("span", "layer-cell");
          cell.style.background = SLICE_PALETTE[firstOwner.idx % SLICE_PALETTE.length] ?? "#059669";
          cell.title = `Layer ${i}: ${firstOwner.s.label}`;
          bar.append(cell);
        }
      }
      const legend = el("div", "layer-slice-legend");
      report.slices.forEach((s, idx) => {
        const item = el("div", "layer-slice-item");
        const swatch = el("span", "slice-swatch");
        swatch.style.background = SLICE_PALETTE[idx % SLICE_PALETTE.length] ?? "#059669";
        item.append(
          swatch,
          el("span", "slice-node", s.label),
          el("span", "slice-range", s.inclusiveLabel),
          el("code", "slice-cli", s.cliFlag)
        );
        legend.append(item);
      });
      const nodes = [header, bar, legend];
      if (report.missingLayers.length) {
        nodes.push(
          el(
            "div",
            "inline-validation error",
            `Missing layers: ${report.missingLayers.join(", ")} (/readyz remains 503 warming_up)`
          )
        );
      }
      if (report.overlappingLayers.length) {
        nodes.push(
          el(
            "div",
            "inline-validation warn",
            `Overlapping layers: ${report.overlappingLayers.join(", ")}`
          )
        );
      }
      this.layerMapEl.replaceChildren(...nodes);
    }
    renderGuidedSummary(rec) {
      if (!this.guidedSummaryEl) return;
      const model = this.selectedModel() ?? rec.recommended_models[0];
      const badges = getEngineStateBadges(model, this.engineSettings);
      const revLabel = isPinnedSha(this.engineSettings.hfRevision) ? this.engineSettings.hfRevision.slice(0, 10) : "main (unpinned)";
      const makeRow = (label, parts) => {
        const row = el("div", "guided-row");
        const val = el("span", "guided-value");
        for (const p of parts) {
          val.append(typeof p === "string" ? document.createTextNode(p) : p);
        }
        row.append(el("span", "guided-label", label), val);
        return row;
      };
      const wireMode = this.engineSettings.wireQuant === "int8" ? "aswt-int8" : this.engineSettings.wireQuant;
      this.guidedSummaryEl.replaceChildren(
        makeRow("Placement", [
          "Layers: ",
          el("code", void 0, this.layersInputEl.value.trim() || "auto"),
          " \xB7 Spillover: ",
          el("code", void 0, this.engineSettings.spilloverPolicy),
          " \xB7 Offload: ",
          el("code", void 0, this.engineSettings.offloadMode)
        ]),
        makeRow("Network", [
          "Wire: ",
          el("code", void 0, wireMode),
          " \xB7 Revision: ",
          el("code", void 0, revLabel)
        ]),
        makeRow("MoE Engine", [
          `${badges.moeBadge} (split: `,
          el("code", void 0, this.engineSettings.moeSplitMode),
          ", repack: ",
          el("code", void 0, this.engineSettings.moeCpuRepack),
          ", replicas: ",
          el("code", void 0, String(this.engineSettings.moeExpertReplicas)),
          ")"
        ])
      );
    }
    renderHardwareTable(rec) {
      const host = rec.scan.local_host;
      const gapText = rec.scan.mesh.uncovered_gaps.length ? rec.scan.mesh.uncovered_gaps.map((g) => `[${g.start}..${g.end})`).join(", ") : "None";
      const physicalCores = resolvePhysicalCores(host);
      const summaryEl = el(
        "div",
        "mono",
        `Local: ${physicalCores}P/${host.logical_cores}L cores | ${Math.round(host.available_ram_mb / 1024)} GB free RAM | ${host.free_disk_gb.toFixed(1)} GB free disk | Gaps: ${gapText}`
      );
      const gpuEl = el("div", "mono");
      gpuEl.append(document.createTextNode("GPU: "));
      if (host.gpus.length) {
        host.gpus.forEach((g, idx) => {
          if (idx > 0) gpuEl.append(document.createElement("br"));
          gpuEl.append(
            document.createTextNode(
              `${g.vendor} ${g.name} (${g.usable_vram_mb} MB usable / ${g.display_reserve_mb} MB reserve)`
            )
          );
        });
      } else {
        gpuEl.append(document.createTextNode("CPU / TurboQuant only"));
      }
      let meshEl;
      if (rec.scan.mesh.peers.length) {
        const wrap = el("div", "wizard-table-wrap");
        const table = el("table");
        const thead = el("thead");
        const headRow = el("tr");
        for (const h of ["Peer", "Host IP", "RTT", "Memory", "Layers"]) {
          headRow.append(el("th", void 0, h));
        }
        thead.append(headRow);
        const tbody = el("tbody");
        for (const p of rec.scan.mesh.peers) {
          const tr = el("tr");
          tr.append(
            el("td", void 0, p.peer_id.slice(0, 12)),
            el("td", void 0, p.host_ip),
            el("td", void 0, p.rtt_ms !== null ? `${p.rtt_ms.toFixed(1)} ms` : "--"),
            el(
              "td",
              void 0,
              `${Math.round(p.available_ram_mb / 1024)} GB RAM / ${Math.round(p.available_vram_mb / 1024)} GB VRAM`
            ),
            el("td", void 0, `[${p.layer_range.start}..${p.layer_range.end})`)
          );
          tbody.append(tr);
        }
        table.append(thead, tbody);
        wrap.append(table);
        meshEl = wrap;
      } else {
        meshEl = el("div", "mono", "No remote mesh peers discovered yet (seed mode).");
      }
      this.hardwareTableEl.replaceChildren(summaryEl, gpuEl, meshEl);
    }
    renderModelsTable(rec) {
      const table = el("table");
      const thead = el("thead");
      const headRow = el("tr");
      for (const h of ["Pick", "Model", "Replica Tier", "Execution", "Est. Speed", "License"]) {
        headRow.append(el("th", void 0, h));
      }
      thead.append(headRow);
      const tbody = el("tbody");
      for (const m of rec.recommended_models) {
        const tr = el("tr");
        tr.dataset.modelRow = m.model_id;
        const pickTd = el("td");
        const radio = el("input");
        radio.type = "radio";
        radio.name = "wizard-model-choice";
        radio.value = m.model_id;
        radio.checked = m.model_id === this.selectedModelId;
        radio.addEventListener("change", () => {
          this.selectedModelId = radio.value;
          this.activeCmdIndex = 0;
          this.syncEngineBadgesAndWarnings(rec);
          this.renderHeroAndLayerMap(rec);
          this.renderGuidedSummary(rec);
          this.renderCommandsAndEndpoints(rec);
        });
        pickTd.append(radio);
        const modelTd = el("td");
        const linkWrap = el("div");
        const link = el("a", "wizard-repo-link", m.repo_id);
        if (/^https?:\/\//i.test(m.repo_url)) {
          link.href = m.repo_url;
        } else {
          link.href = "#";
        }
        link.target = "_blank";
        link.rel = "noreferrer";
        linkWrap.append(link);
        modelTd.append(el("strong", void 0, m.display_name), linkWrap);
        const parenIdx = m.replica_tier_label.indexOf(" (");
        const replicaHead = parenIdx > 0 ? m.replica_tier_label.slice(0, parenIdx) : m.replica_tier_label;
        const replicaSub = parenIdx > 0 ? m.replica_tier_label.slice(parenIdx + 2).replace(/\)$/, "") : "";
        const tierTd = el("td");
        const replicaStatus = el("div", "replica-status");
        replicaStatus.append(el("strong", void 0, replicaHead));
        if (replicaSub) replicaStatus.append(el("span", "muted-subtext", replicaSub));
        tierTd.append(replicaStatus);
        const execLabel = m.execution_mode === "native_slice" ? "Native Slice" : "Local Runtime";
        const execTd = el("td");
        const badgeStack = el("div", "wizard-badge-stack");
        badgeStack.append(el("span", "wizard-badge", execLabel));
        if (m.requires_hf_token) {
          badgeStack.append(el("span", "wizard-badge warn", "HF_TOKEN Required"));
        }
        execTd.append(badgeStack);
        const speedTd = el("td");
        speedTd.append(el("span", "muted-subtext", m.estimated_tok_per_sec_band));
        const licTd = el("td");
        licTd.append(el("span", "wizard-badge", m.spdx_license));
        tr.append(pickTd, modelTd, tierTd, execTd, speedTd, licTd);
        tbody.append(tr);
      }
      table.append(thead, tbody);
      this.modelsTableEl.replaceChildren(table);
    }
    renderCommandsAndEndpoints(rec) {
      const model = this.selectedModel();
      const commands = buildAugmentedCommands(
        rec,
        this.liveStatus,
        model,
        this.engineSettings,
        this.layersInputEl.value,
        formatCommandForShell,
        this.shellTarget
      );
      if (this.activeCmdIndex >= commands.length) this.activeCmdIndex = 0;
      const cmdButtons = commands.map((cmd, idx) => {
        const btn = el("button", `mode-btn ${idx === this.activeCmdIndex ? "active" : ""}`.trim(), cmd.label);
        btn.type = "button";
        btn.dataset.cmdIndex = String(idx);
        btn.addEventListener("click", () => {
          this.activeCmdIndex = idx;
          this.renderCommandsAndEndpoints(rec);
        });
        return btn;
      });
      this.cmdTabsEl.replaceChildren(...cmdButtons);
      const activeCommand = commands[this.activeCmdIndex]?.command ?? "";
      this.cmdPreviewEl.textContent = activeCommand;
      if (this.secretHintEl) {
        if (activeCommand.includes("--cluster-secret") || activeCommand.includes("0.0.0.0:") || activeCommand.includes("--join")) {
          const hint = buildClusterSecretHint(this.shellTarget);
          this.secretHintEl.textContent = `${hint.label} ${hint.snippet}`;
          this.secretHintEl.hidden = false;
        } else {
          this.secretHintEl.textContent = "";
          this.secretHintEl.hidden = true;
        }
      }
      const eps = resolveDynamicEndpoints(rec.endpoints, this.liveStatus);
      const pills = [
        ["OpenAI Chat", eps.chat_completions_url],
        ["RAG Docs", eps.rag_documents_url],
        ["A2A Tasks", eps.a2a_tasks_url],
        ["MCP Server", eps.mcp_stdio_command]
      ];
      const epButtons = pills.map(([label, value], idx) => {
        const btn = el("button", "chip", `${label}: ${value}`);
        btn.type = "button";
        btn.dataset.copyEp = String(idx);
        btn.addEventListener("click", () => {
          copyText(value, this.statusEl, label);
        });
        return btn;
      });
      this.endpointsListEl.replaceChildren(...epButtons);
    }
    downloadLauncher() {
      if (!this.rec) return;
      const model = this.selectedModel() ?? this.rec.recommended_models[0];
      const commands = buildAugmentedCommands(
        this.rec,
        this.liveStatus,
        model,
        this.engineSettings,
        this.layersInputEl.value,
        formatCommandForShell,
        this.shellTarget
      );
      const active = commands[this.activeCmdIndex] ?? commands[0];
      if (!active) return;
      const compute = deriveClusterComputeSummary(this.rec, this.liveStatus, model);
      const script = generateLauncherScript({
        shell: this.shellTarget,
        command: active.command,
        hasGpu: compute.hasGpu,
        modelRepoId: model?.repo_id
      });
      triggerDownload(script.filename, script.content, script.mimeType);
      this.statusEl.textContent = `Downloaded ${script.filename}`;
    }
  };

  // src/dashboard/app.ts
  var HISTORY_LIMIT = 60;
  var kpisEl = mustGetElementById("kpis");
  var corpusBodyEl = mustGetElementById("corpus-body");
  var metricsBodyEl = mustGetElementById("metrics-body");
  var refreshRateEl = mustGetElementById("refresh-rate");
  var toggleRefreshEl = mustGetElementById("toggle-refresh");
  var lastRefreshEl = mustGetElementById("last-refresh");
  var connBadgeEl = mustGetElementById("connection-badge");
  var connDotEl = document.getElementById("connection-dot");
  var metricsSearchEl = document.getElementById("metrics-search");
  var metricsCategoryEl = document.getElementById("metrics-category");
  var wizard = new SetupWizardController({
    onUnauthorized: () => authModal.requireAuth()
  });
  var history = [];
  var peerCounters = /* @__PURE__ */ new Map();
  var prevForwards = /* @__PURE__ */ new Map();
  var hiddenRttPeers = /* @__PURE__ */ new Set();
  var selectedPeerId = null;
  var lastStatus = null;
  var lastMetrics = null;
  var lastPeerMap = /* @__PURE__ */ new Map();
  function initPopoverHandlers() {
    document.addEventListener("click", (ev) => {
      const target = ev.target;
      const trigger = target?.closest(".info-trigger");
      const openWraps = Array.from(document.querySelectorAll(".info-popover-wrap.open"));
      if (trigger) {
        const wrap = trigger.closest(".info-popover-wrap");
        const wasOpen = wrap?.classList.contains("open") ?? false;
        for (const w of openWraps) {
          w.classList.remove("open");
          w.querySelector(".info-trigger")?.setAttribute("aria-expanded", "false");
        }
        if (wrap && !wasOpen) {
          wrap.classList.add("open");
          trigger.setAttribute("aria-expanded", "true");
        }
        return;
      }
      if (!target?.closest(".info-popover")) {
        for (const w of openWraps) {
          w.classList.remove("open");
          w.querySelector(".info-trigger")?.setAttribute("aria-expanded", "false");
        }
      }
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        for (const w of Array.from(document.querySelectorAll(".info-popover-wrap.open"))) {
          w.classList.remove("open");
          w.querySelector(".info-trigger")?.setAttribute("aria-expanded", "false");
        }
      }
    });
  }
  initPopoverHandlers();
  initThemeSwitcher(document, () => {
    if (lastStatus) {
      updateRttChart(lastStatus, history, hiddenRttPeers);
      updateThroughputChart(history);
    }
  });
  function parsePrometheus(text) {
    const help = {};
    const type = {};
    const samples = [];
    for (const raw of text.split(/\r?\n/)) {
      const line = raw.trim();
      if (!line) continue;
      if (line.startsWith("# HELP ")) {
        const rest = line.slice(7);
        const sp = rest.indexOf(" ");
        if (sp > 0) help[rest.slice(0, sp)] = rest.slice(sp + 1);
        continue;
      }
      if (line.startsWith("# TYPE ")) {
        const [name, kind] = line.slice(7).split(/\s+/, 2);
        if (name && kind) type[name] = kind;
        continue;
      }
      const m = line.match(/^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{.*\})?\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)$/);
      if (!m?.[1] || !m[3]) continue;
      const labels = {};
      if (m[2]?.startsWith("{")) {
        const parts = m[2].slice(1, -1).match(/(?:[^,"]|"(?:\\.|[^"\\])*")+/g) ?? [];
        for (const part of parts) {
          const idx = part.indexOf("=");
          if (idx > 0) labels[part.slice(0, idx).trim()] = part.slice(idx + 1).trim().replace(/^"|"$/g, "");
        }
      }
      samples.push({ name: m[1], labels, value: Number(m[3]) });
    }
    return { help, type, samples };
  }
  function setConnectionStatus(live, detail = "") {
    if (connDotEl) {
      connDotEl.className = live ? "status-dot" : "status-dot warn";
    }
    connBadgeEl.textContent = live ? "Connected" : detail ? `Reconnecting (${detail})` : "Reconnecting";
  }
  var rawDataController = new RawDataController({
    onOpenAccess: () => {
      const backdrop = document.getElementById("access-drawer-backdrop");
      backdrop?.classList.add("open");
      backdrop?.setAttribute("aria-hidden", "false");
    }
  });
  function renderFilteredMetrics() {
    if (!lastMetrics) return;
    renderMetricsTable(metricsBodyEl, lastMetrics, lastPeerMap, {
      query: metricsSearchEl?.value ?? "",
      category: metricsCategoryEl?.value || "all"
    });
  }
  metricsSearchEl?.addEventListener("input", renderFilteredMetrics);
  metricsCategoryEl?.addEventListener("change", renderFilteredMetrics);
  var credentialsController = new CredentialsController({
    onCredentialsRotated: () => {
      void poller.runOnce();
    },
    onAcked: () => {
      void poller.runOnce();
    }
  });
  var authModal = new AuthModalController({
    onAuthStatusChange: setConnectionStatus,
    onAuthenticated: () => {
      void poller.runOnce();
      if (!wizard.hasLoaded()) {
        void wizard.initOnBoot();
      }
    }
  });
  async function pollOnce() {
    const [status, metricsText] = await Promise.all([apiGetStatus(), apiGetMetrics()]);
    authModal.setAuthState(Boolean(status.api_auth_enabled), true);
    if (authModal.isOpen() && !authModal.isManualOpen()) {
      authModal.hide(true);
    }
    credentialsController.updateFromStatus(status);
    wizard.updateSwarmStatus(status);
    const metrics = parsePrometheus(metricsText);
    const peerMap = new Map((status.peers || []).map((p) => [p.peer_id, p]));
    lastStatus = status;
    lastMetrics = metrics;
    lastPeerMap = peerMap;
    const coverage = computeCoverage(status);
    const totalVerified = Number(
      metricValue(metrics, "harmony_verified_tokens_total") || status.verified_tokens_total || 0
    );
    const now = Date.now();
    const backendToks = Number(
      status.tokens_per_second || metricValue(metrics, "harmony_tokens_per_second") || 0
    );
    const throughputToks = computeRollingThroughputToks(history, now, totalVerified, backendToks);
    const kvSessions = Number(
      metricValue(metrics, "harmony_active_kv_sessions") || status.active_kv_sessions || 0
    );
    const rttByPeer = {};
    for (const s of metrics.samples) {
      if (s.name === "harmony_peer_rtt_ms" && s.labels.peer_id) {
        const peer = peerMap.get(s.labels.peer_id);
        if (peer && isLocalInProcessPeer(peer, status)) continue;
        if (status.peer_id && s.labels.peer_id === status.peer_id) continue;
        rttByPeer[s.labels.peer_id] = Number(s.value);
      }
    }
    for (const p of status.peers || []) {
      if (isLocalInProcessPeer(p, status)) continue;
      if (!Object.prototype.hasOwnProperty.call(rttByPeer, p.peer_id) && p.rtt_ms !== null && p.rtt_ms !== void 0 && Number.isFinite(Number(p.rtt_ms))) {
        rttByPeer[p.peer_id] = Number(p.rtt_ms);
      }
    }
    history.push({ at: now, totalVerified, tokPerSec: throughputToks, kvSessions, rttByPeer });
    while (history.length > HISTORY_LIMIT) history.shift();
    updateKpis(kpisEl, status, metrics, throughputToks, coverage);
    renderPipelineTopology(status, coverage, {
      peerCounters,
      prevForwards,
      selectedPeerId,
      onSelect: (pid) => {
        selectedPeerId = pid;
      }
    });
    updateRttChart(status, history, hiddenRttPeers);
    updateThroughputChart(history);
    renderFilteredMetrics();
    await refreshCorpusTable(corpusBodyEl, () => poller.runOnce()).catch(() => {
    });
    lastRefreshEl.textContent = `\xB7 Updated ${(/* @__PURE__ */ new Date()).toLocaleTimeString()}`;
  }
  var poller = new ExponentialBackoffPoller(
    pollOnce,
    setConnectionStatus,
    () => authModal.requireAuth(),
    Number(refreshRateEl.value || 1500)
  );
  toggleRefreshEl.addEventListener("click", () => {
    if (poller.isPaused()) {
      poller.resume();
      toggleRefreshEl.textContent = "Pause";
    } else {
      poller.pause();
      toggleRefreshEl.textContent = "Resume";
    }
  });
  refreshRateEl.addEventListener("change", () => {
    const val = Number(refreshRateEl.value || 1500);
    if (val <= 0) {
      poller.pause();
      toggleRefreshEl.textContent = "Resume";
    } else {
      poller.setIntervalMs(val);
      if (poller.isPaused()) {
        poller.resume();
        toggleRefreshEl.textContent = "Pause";
      }
    }
  });
  mustGetElementById("set-token").addEventListener("click", () => authModal.openManual());
  mustGetElementById("clear-token").addEventListener("click", () => {
    setAuthToken("");
    authModal.setAuthState(true, false);
    authModal.hide(true);
    void poller.runOnce();
  });
  poller.start();
  void wizard.initOnBoot();
})();
