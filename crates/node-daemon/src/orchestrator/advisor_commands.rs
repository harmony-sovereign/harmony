//! Launch command planning for Swarm Setup & Model Advisor (`node_commands` and
//! optional `replica_node_commands`) with model-fit topology and seed port resolution.

use super::model_providers::ProviderRegistry;
use super::scanner::{EnvironmentScan, NodeCommandSpec};
use crate::cli::parse_layer_range;

/// Planned primary and optional multi-replica launch commands for a target model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AdvisorCommandPlan {
    pub node_commands: Vec<NodeCommandSpec>,
    pub replica_node_commands: Vec<NodeCommandSpec>,
}

fn is_single_host_mesh(scan: &EnvironmentScan) -> bool {
    scan.mesh.peers.is_empty()
        || scan.mesh.peers.iter().all(|p| {
            let ip = p.host_ip.trim();
            ip == "127.0.0.1" || ip == "::1" || ip.eq_ignore_ascii_case("localhost")
        })
}

fn format_cli_command(rayon_threads: Option<u32>, args: &str, windows: bool) -> String {
    if windows {
        match rayon_threads {
            Some(t) => {
                format!("$env:RAYON_NUM_THREADS = \"{t}\"; .\\target\\release\\harmony.exe {args}")
            }
            None => format!(".\\target\\release\\harmony.exe {args}"),
        }
    } else {
        match rayon_threads {
            Some(t) => format!("RAYON_NUM_THREADS={t} harmony {args}"),
            None => format!("harmony {args}"),
        }
    }
}

/// Resolve the seed bootstrap target, strictly preferring peers bound to port `7777`
/// so secondary workers (`:7778`) or gateways (`:7779`) never act as bootstrap targets.
pub(crate) fn resolve_seed_bootstrap_hint(scan: &EnvironmentScan, single_host: bool) -> String {
    if let Some(seed_peer) = scan.mesh.peers.iter().find(|p| {
        p.listen_addr
            .rsplit(':')
            .next()
            .is_some_and(|port| port == "7777")
    }) {
        let addr = if let Some(port) = seed_peer.listen_addr.strip_prefix("0.0.0.0:") {
            format!("127.0.0.1:{port}")
        } else {
            seed_peer.listen_addr.clone()
        };
        return format!("{}@{}", seed_peer.peer_id, addr);
    }
    if single_host {
        "<WORKER_1_PEER_ID>@127.0.0.1:7777".to_string()
    } else {
        "<WORKER_1_PEER_ID>@<SEED_IP>:7777".to_string()
    }
}

fn parse_partial_slice(suggested_layers: &str, total_layers: u16) -> Option<(u16, u16)> {
    let trimmed = suggested_layers.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("auto")
        || trimmed.eq_ignore_ascii_case("none")
    {
        return None;
    }
    let (start, end) = parse_layer_range(trimmed).ok()?;
    if total_layers > 0 && start == 0 && end >= total_layers {
        return None;
    }
    Some((start, end))
}

fn resolve_split_slices(total_layers: u16, partial_slice: Option<(u16, u16)>) -> (String, String) {
    let total = if total_layers > 1 { total_layers } else { 28 };
    let split_at = match partial_slice {
        Some((start, end)) if start == 0 && end < total => end,
        Some((start, end)) if start > 0 && end <= total => start,
        _ => (total / 2).max(1),
    };
    let split_at = if split_at > 0 && split_at < total {
        split_at
    } else {
        (total / 2).max(1)
    };
    (format!("0-{split_at}"), format!("{split_at}-{total}"))
}

fn build_gateway_source_flags(source_args: &[String]) -> String {
    match source_args {
        [flag, val] if flag == "--hf-model" => format!("--hf-model {val}"),
        [flag, model_path] if flag == "--candle-model" => {
            let trimmed = model_path.trim_end_matches(['/', '\\']);
            let dir = if trimmed.ends_with(".safetensors") || trimmed.ends_with(".gguf") {
                trimmed
                    .rsplit_once(['/', '\\'])
                    .map(|(parent, _)| parent)
                    .filter(|p| !p.is_empty())
                    .unwrap_or(".")
            } else {
                trimmed
            };
            let sep = if dir.contains('\\') && !dir.contains('/') {
                '\\'
            } else {
                '/'
            };
            format!("--tokenizer-path {dir}{sep}tokenizer.json")
        }
        other => other.join(" "),
    }
}

/// Build primary `node_commands` and optional `replica_node_commands` for a model blueprint.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_advisor_command_plan(
    registry: &ProviderRegistry,
    provider_id: &str,
    repo_id: &str,
    contribute_ram_gb: f64,
    contribute_vram_gb: f64,
    single_worker_threads: u32,
    split_worker_threads: u32,
    rag_max_context_tokens: usize,
    suggested_layers: &str,
    total_layers: u16,
    weight_gb: f64,
    scan: &EnvironmentScan,
    http_listen_addr: &str,
    windows: bool,
) -> AdvisorCommandPlan {
    let source_args = registry
        .get_enabled(provider_id)
        .map(|p| p.cli_source_args(repo_id))
        .unwrap_or_else(|| vec!["--hf-model".to_string(), repo_id.to_string()]);
    let source_flags = source_args.join(" ");
    let vram_flag = if contribute_vram_gb > 0.0 {
        format!(" --contribute-vram-gb {contribute_vram_gb:.1}")
    } else {
        String::new()
    };
    let single_host = is_single_host_mesh(scan);
    let (w1_listen, w2_listen, gw_listen) = if single_host {
        ("127.0.0.1:7777", "127.0.0.1:7778", "127.0.0.1:7779")
    } else {
        ("0.0.0.0:7777", "0.0.0.0:7778", "0.0.0.0:7779")
    };
    let bootstrap_hint = resolve_seed_bootstrap_hint(scan, single_host);
    let cluster_secret_flag = if w1_listen.starts_with("0.0.0.0:") {
        " --cluster-secret <CLUSTER_SECRET>"
    } else {
        ""
    };

    let gw_source_flags = build_gateway_source_flags(&source_args);
    let gw_args = format!(
        "--listen-addr {gw_listen} --bootstrap-peers {bootstrap_hint}{cluster_secret_flag} {gw_source_flags} --rag-max-context-tokens {rag_max_context_tokens} serve --http-listen-addr {http_listen_addr}"
    );
    let gw_cmd = NodeCommandSpec {
        label: "HTTP Gateway Only".to_string(),
        role: "gateway".to_string(),
        command: format_cli_command(None, &gw_args, windows),
    };

    let single_node_budget_gb = contribute_ram_gb + contribute_vram_gb;
    let partial_slice = parse_partial_slice(suggested_layers, total_layers);
    let single_node_fit =
        partial_slice.is_none() && (weight_gb <= 0.0 || single_node_budget_gb >= weight_gb * 1.20);

    if single_node_fit {
        let w1_args = format!(
            "--listen-addr {w1_listen}{cluster_secret_flag} {source_flags} --layers auto --contribute-ram-gb {contribute_ram_gb:.1}{vram_flag} --rag-max-context-tokens {rag_max_context_tokens} contribute"
        );
        let replica_w1_args = format!(
            "--listen-addr {w1_listen}{cluster_secret_flag} {source_flags} --layers auto --contribute-ram-gb {contribute_ram_gb:.1}{vram_flag} --rag-max-context-tokens {rag_max_context_tokens} contribute"
        );
        let replica_w2_args = format!(
            "--listen-addr {w2_listen} --bootstrap-peers {bootstrap_hint}{cluster_secret_flag} {source_flags} --layers auto --contribute-ram-gb {contribute_ram_gb:.1}{vram_flag} contribute"
        );
        return AdvisorCommandPlan {
            node_commands: vec![
                NodeCommandSpec {
                    label: "Worker 1 (Seed)".to_string(),
                    role: "seed".to_string(),
                    command: format_cli_command(Some(single_worker_threads), &w1_args, windows),
                },
                gw_cmd.clone(),
            ],
            replica_node_commands: vec![
                NodeCommandSpec {
                    label: "Worker 1 (Seed)".to_string(),
                    role: "seed".to_string(),
                    command: format_cli_command(
                        Some(split_worker_threads),
                        &replica_w1_args,
                        windows,
                    ),
                },
                NodeCommandSpec {
                    label: "Worker 2 (Replica)".to_string(),
                    role: "worker".to_string(),
                    command: format_cli_command(
                        Some(split_worker_threads),
                        &replica_w2_args,
                        windows,
                    ),
                },
                gw_cmd,
            ],
        };
    }

    let (w1_layers, w2_layers) = resolve_split_slices(total_layers, partial_slice);
    let w1_args = format!(
        "--listen-addr {w1_listen}{cluster_secret_flag} {source_flags} --layers {w1_layers} --contribute-ram-gb {contribute_ram_gb:.1}{vram_flag} --rag-max-context-tokens {rag_max_context_tokens} contribute"
    );
    let w2_args = format!(
        "--listen-addr {w2_listen} --bootstrap-peers {bootstrap_hint}{cluster_secret_flag} {source_flags} --layers {w2_layers} --contribute-ram-gb {contribute_ram_gb:.1}{vram_flag} contribute"
    );

    AdvisorCommandPlan {
        node_commands: vec![
            NodeCommandSpec {
                label: "Worker 1 (Seed)".to_string(),
                role: "seed".to_string(),
                command: format_cli_command(Some(split_worker_threads), &w1_args, windows),
            },
            NodeCommandSpec {
                label: "Worker 2 (Join / Gap)".to_string(),
                role: "worker".to_string(),
                command: format_cli_command(Some(split_worker_threads), &w2_args, windows),
            },
            gw_cmd,
        ],
        replica_node_commands: Vec::new(),
    }
}
