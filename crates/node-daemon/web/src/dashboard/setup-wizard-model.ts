import type {
  EndpointDirectory,
  ModelRecommendation,
  NodeCommandSpec,
  SetupRecommendation,
  SwarmStatus,
} from "../shared/types.js";

export type ShellTarget = "posix" | "windows";
export type SpilloverPolicy = "gpu-preferred" | "allow-cpu-hot-path" | "gpu-only";
export type WireQuantMode = "fp16" | "int8" | "auto";
export type OffloadMode = "auto" | "always-cpu-ram" | "always-gpu-prefetch";
export type MoeSplitMode = "auto" | "layer" | "role-aware";
export type CpuRepackMode = "auto" | "off" | "force";

export interface EngineSettings {
  spilloverPolicy: SpilloverPolicy;
  wireQuant: WireQuantMode;
  offloadMode: OffloadMode;
  noLanDiscovery: boolean;
  hfRevision: string;
  moeSplitMode: MoeSplitMode;
  moeCpuRepack: CpuRepackMode;
  moeExpertReplicas: number;
}

export const DEFAULT_ENGINE_SETTINGS: EngineSettings = {
  spilloverPolicy: "gpu-preferred",
  wireQuant: "fp16",
  offloadMode: "auto",
  noLanDiscovery: false,
  hfRevision: "",
  moeSplitMode: "auto",
  moeCpuRepack: "auto",
  moeExpertReplicas: 2,
};

export interface LayerSliceInput {
  label: string;
  start: number;
  end: number;
  isGpu: boolean;
}

export interface LayerCoverageReport {
  totalLayers: number;
  coveredCount: number;
  missingLayers: number[];
  overlappingLayers: number[];
  slices: Array<LayerSliceInput & { count: number; cliFlag: string; inclusiveLabel: string }>;
  isComplete: boolean;
}

export function analyzeLayerCoverage(
  slices: LayerSliceInput[],
  totalLayers: number,
): LayerCoverageReport {
  const total = Math.max(1, Math.floor(totalLayers || 28));
  const counts = new Array<number>(total).fill(0);

  const normalizedSlices = slices
    .filter((s) => Number.isFinite(s.start) && Number.isFinite(s.end) && s.end > s.start)
    .map((s) => {
      const start = Math.max(0, Math.min(total, Math.floor(s.start)));
      const end = Math.max(start, Math.min(total, Math.floor(s.end)));
      for (let i = start; i < end; i += 1) {
        counts[i] = (counts[i] ?? 0) + 1;
      }
      const count = Math.max(0, end - start);
      const inclusiveLabel =
        count > 0 ? `Layers ${start}-${end - 1} (${count} layers)` : "0 layers";
      return {
        ...s,
        start,
        end,
        count,
        cliFlag: `--layers ${start}-${end}`,
        inclusiveLabel,
      };
    });

  const missingLayers: number[] = [];
  const overlappingLayers: number[] = [];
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
    isComplete: missingLayers.length === 0 && overlappingLayers.length === 0,
  };
}

export function parseLayerInput(
  raw: string,
  totalLayers: number,
): { valid: boolean; mode: "auto" | "range"; start?: number; end?: number; message: string } {
  const trimmed = raw.trim();
  if (!trimmed || trimmed.toLowerCase() === "auto") {
    return { valid: true, mode: "auto", message: "Auto-assigns an uncovered layer slice." };
  }
  const m = trimmed.match(/^(\d+)\s*-\s*(\d+)$/);
  if (!m?.[1] || !m[2]) {
    return {
      valid: false,
      mode: "range",
      message: "Expected 'auto' or half-open 'START-END' (e.g. 0-13).",
    };
  }
  const start = Number(m[1]);
  const end = Number(m[2]);
  if (start >= end) {
    return {
      valid: false,
      mode: "range",
      message: `Invalid range ${start}-${end}: START must be strictly less than END.`,
    };
  }
  if (totalLayers > 0 && end > totalLayers) {
    return {
      valid: false,
      mode: "range",
      message: `End layer ${end} exceeds model total_layers (${totalLayers}).`,
    };
  }
  const count = end - start;
  return {
    valid: true,
    mode: "range",
    start,
    end,
    message: `Covers layers ${start}..${end - 1} (${count} layers) via --layers ${start}-${end}.`,
  };
}

export function isMoeModel(
  model: Pick<ModelRecommendation, "model_id" | "display_name" | "repo_id"> | undefined,
): boolean {
  if (!model) return false;
  const hay = `${model.model_id} ${model.display_name} ${model.repo_id}`.toLowerCase();
  return /\bmoe\b|a3b|a22b|mixtral|deepseek-v[23]|qwen3-\d+b-a\d+b/.test(hay);
}

export function isPinnedSha(revision: string): boolean {
  return /^[0-9a-f]{40}$/i.test(revision.trim());
}

export interface ClusterComputeSummary {
  gpuCount: number;
  cpuNodeCount: number;
  totalVramGb: number;
  hasGpu: boolean;
  acceleratorLabel: string;
  throughputLabel: string;
}

export function deriveClusterComputeSummary(
  rec: SetupRecommendation,
  liveStatus: SwarmStatus | null,
  model: ModelRecommendation | undefined,
): ClusterComputeSummary {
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
  const totalVramGb = Math.round((totalVramMb / 1024) * 10) / 10;
  const hasGpu = gpuCount > 0 || totalVramMb > 0 || rec.contribute_vram_gb > 0;

  const parts: string[] = [];
  if (gpuCount > 0) parts.push(`${gpuCount} ${gpuCount === 1 ? "GPU" : "GPUs"}`);
  if (cpuNodeCount > 0) parts.push(`${cpuNodeCount} CPU ${cpuNodeCount === 1 ? "node" : "nodes"}`);
  const acceleratorLabel = parts.length > 0 ? parts.join(" + ") : "Local CPU";

  let throughputLabel = model?.estimated_tok_per_sec_band ?? "N/A";
  if (model && !model.fits_cluster) {
    throughputLabel = "Needs more memory";
  } else if (hasGpu) {
    throughputLabel =
      cpuNodeCount > 0 && gpuCount > 0 ? "20-55 tok/s (Hybrid GPU + CPU)" : "30-70 tok/s (GPU)";
  } else if ((model?.available_replicas ?? 1) >= 2) {
    throughputLabel = "12-30 tok/s (Multi-Replica CPU)";
  } else {
    throughputLabel = "5-15 tok/s (CPU)";
  }

  return { gpuCount, cpuNodeCount, totalVramGb, hasGpu, acceleratorLabel, throughputLabel };
}

export interface EngineStateBadges {
  moeBadge: string;
  moeIsActive: boolean;
  offloadBadge: string;
  offloadIsArmedNoOp: boolean;
}

export function getEngineStateBadges(
  model: ModelRecommendation | undefined,
  settings: EngineSettings,
): EngineStateBadges {
  const moeIsActive = isMoeModel(model);
  const offloadIsArmedNoOp = settings.spilloverPolicy === "gpu-only";
  return {
    moeBadge: moeIsActive ? "Active" : "Armed (no-op for dense model)",
    moeIsActive,
    offloadBadge: offloadIsArmedNoOp ? "Armed (no-op with gpu-only)" : "Active",
    offloadIsArmedNoOp,
  };
}

export function resolveDynamicBaseUrl(
  endpoints: EndpointDirectory,
  liveStatus: SwarmStatus | null,
  windowOrigin?: string,
): string {
  const origin = (
    windowOrigin ??
    (typeof window !== "undefined" && window.location?.origin ? window.location.origin : "")
  )
    .trim()
    .replace(/\/+$/, "");

  if (origin && origin !== "null" && /^https?:\/\//i.test(origin)) {
    return origin;
  }

  const gwUrl = liveStatus?.credentials?.gateway_url?.trim().replace(/\/+$/, "");
  if (gwUrl && /^https?:\/\//i.test(gwUrl)) {
    return gwUrl;
  }

  return (endpoints.http_base_url || "http://127.0.0.1:8787").replace(/\/+$/, "");
}

export function resolveDynamicEndpoints(
  endpoints: EndpointDirectory,
  liveStatus: SwarmStatus | null,
  windowOrigin?: string,
): EndpointDirectory {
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
    dashboard_url: `${base}/dashboard`,
  };
}

export function countRestartRequiredChanges(settings: EngineSettings): number {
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
function appendGlobalAndHfFlags(
  rawCommand: string,
  settings: EngineSettings,
  isGatewayOnly: boolean,
): string {
  const extra: string[] = [];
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

  // Insert before subcommand (`contribute` or `serve`) so non-global flags like --hf-revision remain valid.
  const subMatch = rawCommand.match(/\s+(contribute|serve)\b/);
  if (subMatch && subMatch.index !== undefined) {
    const idx = subMatch.index;
    return `${rawCommand.slice(0, idx)} ${extra.join(" ")}${rawCommand.slice(idx)}`;
  }
  return `${rawCommand} ${extra.join(" ")}`;
}

export function buildJoinNewNodeCommand(
  rec: SetupRecommendation,
  liveStatus: SwarmStatus | null,
  model: ModelRecommendation | undefined,
  settings: EngineSettings,
  layersValue: string,
): NodeCommandSpec {
  const peerId = liveStatus?.credentials?.peer_id || rec.scan.mesh.peers[0]?.peer_id || "<SEED_PEER_ID>";
  const joinHost =
    liveStatus?.credentials?.join_host ||
    rec.scan.mesh.peers[0]?.host_ip ||
    "<SEED_HOST_IP>";
  const repoId = model?.repo_id || "Qwen/Qwen2.5-Coder-1.5B-Instruct";
  const layers = layersValue.trim() || "auto";
  const raw = [
    `RAYON_NUM_THREADS=${rec.rayon_num_threads}`,
    `harmony --listen-addr 0.0.0.0:7777`,
    `--hf-model ${repoId}`,
    `--layers ${layers}`,
    `--join "swarm://${peerId}@${joinHost}:7777?token=<CLUSTER_SECRET>"`,
    `contribute`,
  ].join(" ");
  return {
    label: "Add New Node (--join)",
    role: "worker-join",
    command: appendGlobalAndHfFlags(raw, settings, false),
  };
}

export function buildAugmentedCommands(
  rec: SetupRecommendation,
  liveStatus: SwarmStatus | null,
  model: ModelRecommendation | undefined,
  settings: EngineSettings,
  layersValue: string,
  formatShell: (cmd: string, shell: ShellTarget) => string,
  shell: ShellTarget,
): NodeCommandSpec[] {
  const base = [
    ...(model?.node_commands ?? []),
    ...(model?.replica_node_commands ?? []).map((cmd) => ({
      ...cmd,
      label: `HA Replica: ${cmd.label}`,
    })),
    buildJoinNewNodeCommand(rec, liveStatus, model, settings, layersValue),
  ];

  return base.map((cmd) => {
    const isGw = cmd.role === "gateway";
    const augmented = appendGlobalAndHfFlags(cmd.command, settings, isGw);
    return {
      ...cmd,
      command: formatShell(augmented, shell),
    };
  });
}

export function generateLauncherScript(params: {
  shell: ShellTarget;
  command: string;
  hasGpu: boolean;
  gpuIndex?: number;
  modelRepoId?: string;
}): { filename: string; content: string; mimeType: string } {
  const cleanCmd = params.command
    .replace(/^RAYON_NUM_THREADS=\S+\s+/, "")
    .replace(/^\$env:RAYON_NUM_THREADS\s*=\s*"[^"]+"\s*;\s*/, "")
    .trim();

  const threadsMatch =
    params.command.match(/^RAYON_NUM_THREADS=(\S+)\s+/) ??
    params.command.match(/^\$env:RAYON_NUM_THREADS\s*=\s*"([^"]+)"/);
  const threads = threadsMatch?.[1] ?? "4";
  const gpuIdx = String(params.gpuIndex ?? 0);

  if (params.shell === "windows") {
    const lines = [
      "# Harmony Sovereign Worker Launcher (PowerShell)",
      params.modelRepoId ? `# Model: ${params.modelRepoId}` : "# Model: auto",
      '$ErrorActionPreference = "Stop"',
      `$env:RAYON_NUM_THREADS = "${threads}"`,
    ];
    if (params.hasGpu) {
      lines.push('$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"');
      lines.push(`$env:CUDA_VISIBLE_DEVICES = "${gpuIdx}"`);
    }
    lines.push('# Set your cluster secret before running (never commit real secrets):');
    lines.push('if (-not $env:HARMONY_CLUSTER_SECRET) { $env:HARMONY_CLUSTER_SECRET = "<CLUSTER_SECRET>" }');
    lines.push("");

    const formattedPs = cleanCmd
      .replace(/<CLUSTER_SECRET>/g, "$env:HARMONY_CLUSTER_SECRET")
      .replace(/\s+(--[a-z-]+|contribute|serve)\b/g, " `\n  $1");
    lines.push(formattedPs);
    lines.push("");
    return {
      filename: "start-harmony-worker.ps1",
      content: lines.join("\n"),
      mimeType: "text/plain;charset=utf-8",
    };
  }

  const lines = [
    "#!/usr/bin/env bash",
    "set -euo pipefail",
    "# Harmony Sovereign Worker Launcher (Bash)",
    params.modelRepoId ? `# Model: ${params.modelRepoId}` : "# Model: auto",
    `export RAYON_NUM_THREADS="${threads}"`,
  ];
  if (params.hasGpu) {
    lines.push('export CUDA_DEVICE_ORDER="PCI_BUS_ID"');
    lines.push(`export CUDA_VISIBLE_DEVICES="${gpuIdx}"`);
  }
  lines.push(': "${HARMONY_CLUSTER_SECRET:=<CLUSTER_SECRET>}"');
  lines.push("export HARMONY_CLUSTER_SECRET");
  lines.push("");

  const formattedBash = cleanCmd
    .replace(/<CLUSTER_SECRET>/g, "${HARMONY_CLUSTER_SECRET}")
    .replace(/\s+(--[a-z-]+|contribute|serve)\b/g, " \\\n  $1");
  lines.push(`exec ${formattedBash}`);
  lines.push("");
  return {
    filename: "start-harmony-worker.sh",
    content: lines.join("\n"),
    mimeType: "text/x-shellscript;charset=utf-8",
  };
}


