import {
  apiGetMetrics,
  apiGetStatus,
  ExponentialBackoffPoller,
  mustGetElementById,
  setAuthToken,
} from "../shared/api-client.js";
import { initThemeSwitcher } from "../shared/theme.js";
import type { PeerDetail, SwarmStatus } from "../shared/types.js";
import { AuthModalController } from "./auth-modal.js";
import {
  computeRollingThroughputToks,
  isLocalInProcessPeer,
  type MetricCategory,
  renderMetricsTable,
  type TelemetryHistoryPoint,
  updateRttChart,
  updateThroughputChart,
} from "./charts.js";
import { refreshCorpusTable } from "./corpus-table.js";
import { CredentialsController } from "./credentials-panel.js";
import { metricValue, type ParsedPrometheus, updateKpis } from "./kpi-grid.js";
import { computeCoverage, type PeerCounterSample, renderPipelineTopology } from "./pipeline-topology.js";
import { RawDataController } from "./raw-data-view.js";
import { SetupWizardController } from "./setup-wizard.js";

const HISTORY_LIMIT = 60;
const kpisEl = mustGetElementById("kpis");
const corpusBodyEl = mustGetElementById("corpus-body");
const metricsBodyEl = mustGetElementById("metrics-body");
const refreshRateEl = mustGetElementById<HTMLSelectElement>("refresh-rate");
const toggleRefreshEl = mustGetElementById<HTMLButtonElement>("toggle-refresh");
const lastRefreshEl = mustGetElementById("last-refresh");
const connBadgeEl = mustGetElementById("connection-badge");
const connDotEl = document.getElementById("connection-dot");
const metricsSearchEl = document.getElementById("metrics-search") as HTMLInputElement | null;
const metricsCategoryEl = document.getElementById("metrics-category") as HTMLSelectElement | null;
const wizard = new SetupWizardController({
  onUnauthorized: () => authModal.requireAuth(),
});

const history: TelemetryHistoryPoint[] = [];
const peerCounters = new Map<string, PeerCounterSample>();
const prevForwards = new Map<string, number>();
const hiddenRttPeers = new Set<string>();
let selectedPeerId: string | null = null;
let lastStatus: SwarmStatus | null = null;
let lastMetrics: ParsedPrometheus | null = null;
let lastPeerMap = new Map<string, PeerDetail>();

function initPopoverHandlers(): void {
  document.addEventListener("click", (ev) => {
    const target = ev.target as HTMLElement | null;
    const trigger = target?.closest<HTMLButtonElement>(".info-trigger");
    const openWraps = Array.from(document.querySelectorAll<HTMLElement>(".info-popover-wrap.open"));
    if (trigger) {
      const wrap = trigger.closest<HTMLElement>(".info-popover-wrap");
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
      for (const w of Array.from(document.querySelectorAll<HTMLElement>(".info-popover-wrap.open"))) {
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

export function parsePrometheus(text: string): ParsedPrometheus {
  const help: Record<string, string> = {};
  const type: Record<string, string> = {};
  const samples: ParsedPrometheus["samples"] = [];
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
    const labels: Record<string, string> = {};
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

function setConnectionStatus(live: boolean, detail = ""): void {
  if (connDotEl) {
    connDotEl.className = live ? "status-dot" : "status-dot warn";
  }
  connBadgeEl.textContent = live ? "Connected" : detail ? `Reconnecting (${detail})` : "Reconnecting";
}

const rawDataController = new RawDataController({
  onOpenAccess: () => {
    const backdrop = document.getElementById("access-drawer-backdrop");
    backdrop?.classList.add("open");
    backdrop?.setAttribute("aria-hidden", "false");
  },
});

function renderFilteredMetrics(): void {
  if (!lastMetrics) return;
  renderMetricsTable(metricsBodyEl, lastMetrics, lastPeerMap, {
    query: metricsSearchEl?.value ?? "",
    category: (metricsCategoryEl?.value as MetricCategory) || "all",
  });
}

metricsSearchEl?.addEventListener("input", renderFilteredMetrics);
metricsCategoryEl?.addEventListener("change", renderFilteredMetrics);

const credentialsController = new CredentialsController({
  onCredentialsRotated: () => {
    void poller.runOnce();
  },
  onAcked: () => {
    void poller.runOnce();
  },
});

const authModal = new AuthModalController({
  onAuthStatusChange: setConnectionStatus,
  onAuthenticated: () => {
    void poller.runOnce();
    if (!wizard.hasLoaded()) {
      void wizard.initOnBoot();
    }
  },
});

async function pollOnce(): Promise<void> {
  const [status, metricsText] = await Promise.all([apiGetStatus(), apiGetMetrics()]);
  authModal.setAuthState(Boolean(status.api_auth_enabled), true);
  if (authModal.isOpen() && !authModal.isManualOpen()) {
    authModal.hide(true);
  }
  credentialsController.updateFromStatus(status);
  wizard.updateSwarmStatus(status);
  const metrics = parsePrometheus(metricsText);
  const peerMap = new Map<string, PeerDetail>((status.peers || []).map((p) => [p.peer_id, p]));
  lastStatus = status;
  lastMetrics = metrics;
  lastPeerMap = peerMap;
  const coverage = computeCoverage(status);

  const totalVerified = Number(
    metricValue(metrics, "harmony_verified_tokens_total") || status.verified_tokens_total || 0,
  );
  const now = Date.now();
  const backendToks = Number(
    status.tokens_per_second || metricValue(metrics, "harmony_tokens_per_second") || 0,
  );
  const throughputToks = computeRollingThroughputToks(history, now, totalVerified, backendToks);
  const kvSessions = Number(
    metricValue(metrics, "harmony_active_kv_sessions") || status.active_kv_sessions || 0,
  );
  const rttByPeer: Record<string, number> = {};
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
    if (
      !Object.prototype.hasOwnProperty.call(rttByPeer, p.peer_id) &&
      p.rtt_ms !== null &&
      p.rtt_ms !== undefined &&
      Number.isFinite(Number(p.rtt_ms))
    ) {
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
    },
  });
  updateRttChart(status, history, hiddenRttPeers);
  updateThroughputChart(history);
  renderFilteredMetrics();
  await refreshCorpusTable(corpusBodyEl, () => poller.runOnce()).catch(() => {});

  lastRefreshEl.textContent = `· Updated ${new Date().toLocaleTimeString()}`;
}

export const poller = new ExponentialBackoffPoller(
  pollOnce,
  setConnectionStatus,
  () => authModal.requireAuth(),
  Number(refreshRateEl.value || 1500),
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

void rawDataController;
poller.start();
void wizard.initOnBoot();

