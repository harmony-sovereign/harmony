//! Curated open-source LLM catalog indexed by `WorkloadKind` and `ModelSourceProvider`.

use super::model_providers::ProviderRegistry;
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

/// Primary user workload driving model selection and context-window tuning.
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    ValueEnum,
)]
#[serde(rename_all = "kebab-case")]
pub enum WorkloadKind {
    Coding,
    Security,
    General,
    #[default]
    #[value(name = "all-rounder")]
    AllRounder,
}

impl WorkloadKind {
    /// Parse a workload slug from HTTP query strings or interactive prompts.
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "coding" | "code" => Some(Self::Coding),
            "security" | "cyber-security" | "cybersecurity" | "sec" => Some(Self::Security),
            "general" => Some(Self::General),
            "all-rounder" | "all_rounder" | "allrounder" | "all" => Some(Self::AllRounder),
            _ => None,
        }
    }

    /// Recommended `--rag-max-context-tokens` default for this workload.
    pub fn recommended_rag_context_tokens(self) -> usize {
        match self {
            Self::Coding => 2560,
            Self::Security => 3072,
            Self::General => 1500,
            Self::AllRounder => 2048,
        }
    }

    /// Human-readable display label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Coding => "Coding",
            Self::Security => "Cyber Security",
            Self::General => "General",
            Self::AllRounder => "All-Rounder",
        }
    }
}

/// Decoder family supported by `compute_plane::CandleConfig`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelArchitecture {
    Qwen2,
    Llama,
    Mistral,
}

/// How the swarm executes a catalog model across participating nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlueprintExecutionMode {
    /// Pure-Rust `CandleSliceBackend` sharded by layer range (`--hf-model` / `--candle-model`).
    NativeSlice,
    /// Loopback whole-model runtime bridge (`--local-runtime-url`).
    LocalRuntime,
}

/// Verified metadata and memory sizing blueprint for a candidate open-source model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelBlueprint {
    pub id: String,
    pub display_name: String,
    pub provider_id: String,
    pub repo_id: String,
    pub spdx_license: String,
    pub architecture: ModelArchitecture,
    pub execution_mode: BlueprintExecutionMode,
    pub total_layers: u16,
    /// Effective quantized/working cluster weight footprint in GB (Q4/TurboQuant sizing baseline).
    pub weight_gb: f64,
    /// Full-precision FP16/BF16 weight footprint in GB for dedicated GPU sizing diagnostics.
    pub fp16_weight_gb: f64,
    /// Minimum usable RAM/VRAM needed on a participating slice worker in GB.
    pub min_ram_per_node_gb: f64,
    /// True when upstream repository requires an authenticated `HF_TOKEN` gated license agreement.
    pub requires_hf_token: bool,
    pub workloads: Vec<WorkloadKind>,
    pub summary: String,
    pub strengths: Vec<String>,
}

/// Pipeline replica sizing result for one model blueprint on a scanned cluster.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlueprintFit {
    pub available_replicas: u32,
    pub nodes_per_replica: u32,
    pub fits_cluster: bool,
}

#[allow(clippy::too_many_arguments)]
fn bp(
    id: &str,
    display_name: &str,
    provider_id: &str,
    repo_id: &str,
    spdx_license: &str,
    architecture: ModelArchitecture,
    execution_mode: BlueprintExecutionMode,
    total_layers: u16,
    weight_gb: f64,
    fp16_weight_gb: f64,
    min_ram_per_node_gb: f64,
    requires_hf_token: bool,
    workloads: Vec<WorkloadKind>,
    summary: &str,
    strengths: &[&str],
) -> ModelBlueprint {
    ModelBlueprint {
        id: id.to_string(),
        display_name: display_name.to_string(),
        provider_id: provider_id.to_string(),
        repo_id: repo_id.to_string(),
        spdx_license: spdx_license.to_string(),
        architecture,
        execution_mode,
        total_layers,
        weight_gb,
        fp16_weight_gb,
        min_ram_per_node_gb,
        requires_hf_token,
        workloads,
        summary: summary.to_string(),
        strengths: strengths.iter().map(|s| (*s).to_string()).collect(),
    }
}

/// Return the curated built-in open-source model catalog.
pub fn builtin_model_catalog() -> Vec<ModelBlueprint> {
    use BlueprintExecutionMode::{LocalRuntime, NativeSlice};
    use ModelArchitecture::{Llama, Mistral, Qwen2};
    use WorkloadKind::{AllRounder, Coding, General, Security};

    vec![
        bp(
            "qwen2.5-coder-1.5b",
            "Qwen 2.5 Coder 1.5B",
            "huggingface",
            "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "Apache-2.0",
            Qwen2,
            NativeSlice,
            28,
            1.1,
            3.1,
            1.5,
            false,
            vec![Coding, AllRounder],
            "Ultra-lightweight code completion and shell assistant for edge laptops.",
            &["Fast CPU/edge inference", "Zero-auth Apache-2.0"],
        ),
        bp(
            "qwen2.5-coder-7b",
            "Qwen 2.5 Coder 7B",
            "huggingface",
            "Qwen/Qwen2.5-Coder-7B-Instruct",
            "Apache-2.0",
            Qwen2,
            NativeSlice,
            28,
            5.2,
            15.2,
            3.0,
            false,
            vec![Coding, AllRounder],
            "High-efficiency polyglot software engineering and refactoring model.",
            &[
                "Strong multi-language coding",
                "Fits 16 GB nodes & HA 2-replica clusters",
            ],
        ),
        bp(
            "qwen2.5-coder-14b",
            "Qwen 2.5 Coder 14B",
            "huggingface",
            "Qwen/Qwen2.5-Coder-14B-Instruct",
            "Apache-2.0",
            Qwen2,
            NativeSlice,
            48,
            9.0,
            29.5,
            4.0,
            false,
            vec![Coding, AllRounder],
            "Repository-scale code synthesis, debugging, and test generation.",
            &["Deep multi-file reasoning", "Zero-auth Apache-2.0"],
        ),
        bp(
            "devstral-small-2505",
            "Devstral Small 2505 (24B)",
            "huggingface",
            "mistralai/Devstral-Small-2505",
            "Apache-2.0",
            Mistral,
            NativeSlice,
            40,
            14.5,
            47.0,
            6.0,
            false,
            vec![Coding],
            "Agentic software engineering model specialized for codebase tool use.",
            &["Tool-calling & SWE workflows", "Apache-2.0 licensed"],
        ),
        bp(
            "qwen2.5-coder-32b",
            "Qwen 2.5 Coder 32B",
            "huggingface",
            "Qwen/Qwen2.5-Coder-32B-Instruct",
            "Apache-2.0",
            Qwen2,
            NativeSlice,
            64,
            19.5,
            65.0,
            6.0,
            false,
            vec![Coding, AllRounder],
            "Flagship open-source coding model for complex architecture & code review.",
            &["Top-tier open coding quality", "64-layer sharded pipeline"],
        ),
        bp(
            "qwen2.5-3b",
            "Qwen 2.5 3B",
            "huggingface",
            "Qwen/Qwen2.5-3B-Instruct",
            "Qwen-Research",
            Qwen2,
            NativeSlice,
            36,
            2.2,
            6.2,
            2.0,
            false,
            vec![Security, General, AllRounder],
            "Compact instruction model suited for IOC triage and edge security log parsing.",
            &["Fits < 6 GB pools", "Fast structured extraction"],
        ),
        bp(
            "foundation-sec-8b",
            "Foundation-Sec 8B",
            "huggingface",
            "fdtn-ai/Foundation-Sec-8B-Instruct",
            "Apache-2.0",
            Llama,
            NativeSlice,
            32,
            5.5,
            16.1,
            3.5,
            false,
            vec![Security, AllRounder],
            "Purpose-built cybersecurity model for threat intelligence, CVE triage, and SOC workflows.",
            &["Cybersecurity fine-tune", "Zero-auth Apache-2.0"],
        ),
        bp(
            "qwen2.5-1.5b",
            "Qwen 2.5 1.5B",
            "huggingface",
            "Qwen/Qwen2.5-1.5B-Instruct",
            "Apache-2.0",
            Qwen2,
            NativeSlice,
            28,
            1.1,
            3.1,
            1.5,
            false,
            vec![General, AllRounder],
            "Minimal-footprint general assistant for constrained hardware.",
            &["Runs on almost any host", "Apache-2.0 licensed"],
        ),
        bp(
            "qwen2.5-7b",
            "Qwen 2.5 7B",
            "huggingface",
            "Qwen/Qwen2.5-7B-Instruct",
            "Apache-2.0",
            Qwen2,
            NativeSlice,
            28,
            5.2,
            15.2,
            3.0,
            false,
            vec![General, AllRounder],
            "Balanced everyday assistant for RAG Q&A, summarization, and JSON tools.",
            &["Reliable tool calling", "Strong RAG faithfulness"],
        ),
        bp(
            "qwen2.5-14b",
            "Qwen 2.5 14B",
            "huggingface",
            "Qwen/Qwen2.5-14B-Instruct",
            "Apache-2.0",
            Qwen2,
            NativeSlice,
            48,
            9.0,
            29.5,
            4.0,
            false,
            vec![General, Security, AllRounder],
            "High-accuracy general & security reasoning model for multi-node LANs.",
            &["Strong analytical depth", "Zero-auth Apache-2.0"],
        ),
        bp(
            "qwen2.5-32b",
            "Qwen 2.5 32B",
            "huggingface",
            "Qwen/Qwen2.5-32B-Instruct",
            "Apache-2.0",
            Qwen2,
            NativeSlice,
            64,
            19.5,
            65.0,
            6.0,
            false,
            vec![General, Security, AllRounder],
            "Large general reasoning & deep research model across multi-node clusters.",
            &["Deep research synthesis", "64-layer distributed pipeline"],
        ),
        bp(
            "llama-3.3-70b",
            "Llama 3.3 70B",
            "huggingface",
            "meta-llama/Llama-3.3-70B-Instruct",
            "Llama-3.3",
            Llama,
            NativeSlice,
            80,
            42.5,
            141.0,
            8.0,
            true,
            vec![Security, General, AllRounder],
            "Frontier 70B instruction model for large GPU/RAM clusters (requires HF_TOKEN).",
            &["Frontier 70B reasoning", "80-layer cluster scaling"],
        ),
        bp(
            "ollama-qwen2.5-coder-7b",
            "Ollama Qwen 2.5 Coder 7B",
            "ollama",
            "qwen2.5-coder:7b",
            "Apache-2.0",
            Qwen2,
            LocalRuntime,
            28,
            4.7,
            15.2,
            6.0,
            false,
            vec![Coding, AllRounder],
            "Whole-model coding drafter/embedding bridge via local Ollama daemon.",
            &["Reuses local Ollama pull", "Zero extra download"],
        ),
    ]
}

/// Compute pipeline replica fit (`0`, `1`, `2`, `3+`) for a model blueprint.
pub fn compute_replica_fit(
    blueprint: &ModelBlueprint,
    max_node_budget_gb: f64,
    cluster_pool_gb: f64,
    total_nodes: u32,
) -> BlueprintFit {
    let pipeline_mem_gb = blueprint.weight_gb * 1.20;
    if total_nodes == 0
        || cluster_pool_gb < pipeline_mem_gb
        || max_node_budget_gb < blueprint.min_ram_per_node_gb * 0.5
    {
        return BlueprintFit {
            available_replicas: 0,
            nodes_per_replica: 1,
            fits_cluster: false,
        };
    }

    let avg_node_gb = (cluster_pool_gb / f64::from(total_nodes)).max(0.1);
    let nodes_per_replica = (pipeline_mem_gb / avg_node_gb).ceil().max(1.0) as u32;
    if nodes_per_replica > total_nodes {
        return BlueprintFit {
            available_replicas: 0,
            nodes_per_replica,
            fits_cluster: false,
        };
    }

    let raw_replicas = (cluster_pool_gb / pipeline_mem_gb).floor() as u32;
    let node_capped = total_nodes / nodes_per_replica;
    let available_replicas = raw_replicas.min(node_capped);
    BlueprintFit {
        available_replicas,
        nodes_per_replica,
        fits_cluster: available_replicas >= 1,
    }
}

/// Score a model blueprint deterministically for `workload` and `available_replicas`.
pub fn score_blueprint(
    blueprint: &ModelBlueprint,
    workload: WorkloadKind,
    available_replicas: u32,
) -> i64 {
    let fit_bonus = if available_replicas >= 1 { 10_000 } else { 0 };
    let license_bonus = if !blueprint.requires_hf_token
        && matches!(blueprint.spdx_license.as_str(), "Apache-2.0" | "MIT")
    {
        250
    } else if !blueprint.requires_hf_token {
        100
    } else {
        0
    };

    let workload_bonus = match workload {
        WorkloadKind::Coding => {
            if blueprint.id.contains("coder") || blueprint.id.contains("devstral") {
                300
            } else if blueprint.workloads.contains(&WorkloadKind::Coding) {
                150
            } else {
                0
            }
        }
        WorkloadKind::Security => {
            if blueprint.id == "foundation-sec-8b" {
                320
            } else if blueprint.workloads.contains(&WorkloadKind::Security)
                && blueprint.weight_gb >= 8.0
            {
                240
            } else if blueprint.workloads.contains(&WorkloadKind::Security) {
                220
            } else {
                0
            }
        }
        WorkloadKind::General => {
            let mut s = if blueprint.workloads.contains(&WorkloadKind::General) {
                250
            } else {
                0
            };
            if blueprint.id.contains("coder") {
                s -= 40;
            }
            s
        }
        WorkloadKind::AllRounder => {
            let mut s = if blueprint.workloads.contains(&WorkloadKind::AllRounder) {
                220
            } else {
                0
            };
            if blueprint.workloads.contains(&WorkloadKind::General) {
                s += 30;
            }
            s
        }
    };

    let capability_tier = (20.0 * (blueprint.weight_gb + 1.0).ln()).round() as i64;
    let ha_bonus = if available_replicas >= 3 {
        85
    } else if available_replicas == 2 {
        60
    } else if available_replicas == 1 {
        10
    } else {
        0
    };

    fit_bonus + license_bonus + workload_bonus + capability_tier + ha_bonus
}

/// Filter catalog by enabled providers and rank models for `workload`.
pub fn rank_blueprints_for_cluster<'a>(
    catalog: &'a [ModelBlueprint],
    registry: &ProviderRegistry,
    workload: WorkloadKind,
    max_node_budget_gb: f64,
    cluster_pool_gb: f64,
    total_nodes: u32,
) -> Vec<(&'a ModelBlueprint, BlueprintFit, i64)> {
    let mut ranked: Vec<(&ModelBlueprint, BlueprintFit, i64)> = catalog
        .iter()
        .filter(|bp| registry.is_enabled(&bp.provider_id))
        .map(|bp| {
            let fit = compute_replica_fit(bp, max_node_budget_gb, cluster_pool_gb, total_nodes);
            let score = score_blueprint(bp, workload, fit.available_replicas);
            (bp, fit, score)
        })
        .collect();

    ranked.sort_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| b.1.available_replicas.cmp(&a.1.available_replicas))
            .then_with(|| {
                b.0.weight_gb
                    .partial_cmp(&a.0.weight_gb)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.0.id.cmp(&b.0.id))
    });
    ranked
}

#[cfg(test)]
#[path = "model_catalog_tests.rs"]
mod tests;
