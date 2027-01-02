//! `harmony` CLI binary entrypoint: initializes `tracing_subscriber`,
//! handles `scan` / `setup` onboarding commands, and launches [`node_daemon::Orchestrator`].

use anyhow::{bail, Context, Result};
use clap::Parser;
use node_daemon::cli::launch::{
    build_http_base_url, build_http_base_url_with_tls, export_credentials_file,
    render_harmony_animation, spawn_dashboard_ready_watcher_with_tls, HarmonyAnimOptions,
    ONE_TIME_REVEAL_NOTICE,
};
use node_daemon::cli::print_config::format_effective_config;
use node_daemon::cli::swarm_config::{
    build_expiring_invite_uri, detect_primary_lan_ip, ensure_cluster_secret, load_swarm_config,
    parse_invite_ttl, resolve_identity_for_port, rotate_cluster_secret, SwarmJoinUri,
    CLUSTER_SECRET_FILENAME,
};
use node_daemon::cli::warn_if_cli_secret_args;
use node_daemon::cli::wizard::{detect_wizard_hardware, run_wizard_with_opts, WizardRunOpts};
use node_daemon::cli::{CliArgs, CliCommand, Config, NodeMode};
use node_daemon::onboarding::{run_scan_command, run_setup_wizard, ScanCommandOpts};
use node_daemon::orchestrator::read_api_key_file_sync;
use node_daemon::orchestrator::scanner::{
    load_api_token_from_profile, load_cluster_secret_from_profile, load_credentials_revealed,
    load_or_create_api_token_state, mark_credentials_revealed, mask_secret_last4, resolve_data_dir,
    rotate_api_token, sanitize_secret_option,
};
use node_daemon::Orchestrator;
use std::io::IsTerminal;
use std::net::SocketAddr;
use std::path::Path;
use std::time::Duration;
use tracing_subscriber::EnvFilter;

fn resolve_cluster_secret_for_export(data_dir: &Path) -> Option<String> {
    load_cluster_secret_from_profile(data_dir).ok().flatten()
}

fn build_standalone_join_uri(
    data_dir: &Path,
    cluster_secret: Option<&str>,
) -> Option<(String, Option<String>)> {
    let saved = load_swarm_config(data_dir).ok().flatten();
    let port = saved
        .as_ref()
        .and_then(|s| s.listen_addr.parse::<SocketAddr>().ok())
        .map(|s| s.port())
        .unwrap_or(7777);
    let (_, peer_id) = resolve_identity_for_port(data_dir, port).ok()?;
    let uri = cluster_secret.map(|secret| {
        SwarmJoinUri {
            peer_id: peer_id.clone(),
            host: detect_primary_lan_ip().to_string(),
            port,
            token: secret.to_string(),
            exp: None,
            sig: None,
        }
        .format_swarm_uri()
    });
    Some((peer_id, uri))
}

fn run_invite_command(
    cli_args: &CliArgs,
    data_dir: &Path,
    ttl: &str,
    host_override: Option<&str>,
    port_override: Option<u16>,
) -> Result<()> {
    let ttl_secs = parse_invite_ttl(ttl)?;
    let (explicit_secret, _) = sanitize_secret_option(
        cli_args
            .cluster_secret
            .clone()
            .or_else(|| std::env::var("HARMONY_CLUSTER_SECRET").ok()),
    );
    let cluster_secret = if let Some(secret) = explicit_secret {
        secret
    } else if let Some(path) = cli_args.cluster_secret_file.clone().or_else(|| {
        std::env::var("HARMONY_CLUSTER_SECRET_FILE")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
    }) {
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("reading cluster secret file {}", path.display()))?;
        let trimmed = raw.trim().to_string();
        if trimmed.is_empty() {
            bail!("cluster secret file {} is empty", path.display());
        }
        trimmed
    } else if let Some(saved_secret) = load_cluster_secret_from_profile(data_dir)? {
        saved_secret
    } else {
        bail!(
            "No cluster secret found in --cluster-secret, --cluster-secret-file, or {}. Start a seed node first or pass --cluster-secret.",
            data_dir.display()
        );
    };
    let saved = load_swarm_config(data_dir).ok().flatten();
    let port = port_override
        .or_else(|| {
            saved
                .as_ref()
                .and_then(|s| s.listen_addr.parse::<SocketAddr>().ok())
                .map(|s| s.port())
        })
        .unwrap_or(7777);
    let (_, peer_id) = resolve_identity_for_port(data_dir, port)?;
    let host = host_override
        .map(str::trim)
        .filter(|h| !h.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| detect_primary_lan_ip().to_string());
    let uri = build_expiring_invite_uri(&peer_id, &host, port, &cluster_secret, ttl_secs)?;
    println!("{}", uri.format_swarm_uri());
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli_args = CliArgs::parse();
    if let Some(CliCommand::VerifyReceipt(ref vr_args)) = cli_args.command {
        let mut stdout = std::io::stdout().lock();
        node_daemon::cli::verify_cmd::run_verify_receipt_command(vr_args, &mut stdout)?;
        return Ok(());
    }
    if let Some(CliCommand::VerifyCard(ref vc_args)) = cli_args.command {
        let mut stdout = std::io::stdout().lock();
        node_daemon::cli::verify_cmd::run_verify_card_command(vc_args, &mut stdout)?;
        return Ok(());
    }
    let raw_args: Vec<String> = std::env::args().collect();
    warn_if_cli_secret_args(&raw_args);
    let _ = dotenvy::dotenv();

    let data_dir = resolve_data_dir(cli_args.data_dir.as_deref());
    let (explicit_key, _) = sanitize_secret_option(
        cli_args
            .api_key
            .clone()
            .or_else(|| std::env::var("HARMONY_API_KEY").ok()),
    );
    let explicit_key = if let Some(key) = explicit_key {
        Some(key)
    } else if let Some(path) = cli_args.api_key_file.clone().or_else(|| {
        std::env::var("HARMONY_API_KEY_FILE")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
    }) {
        Some(read_api_key_file_sync(&path)?)
    } else {
        None
    };

    if cli_args.rotate_token || cli_args.rotate_all_secrets {
        let (_path, rotated) = rotate_api_token(&data_dir)?;
        let rotated_cluster = if cli_args.rotate_all_secrets {
            Some(rotate_cluster_secret(&data_dir)?.1)
        } else {
            resolve_cluster_secret_for_export(&data_dir)
        };
        if explicit_key.is_some() {
            eprintln!(
                "Note: HARMONY_API_KEY or --api-key is currently set and overrides the persisted token in node-profile.json."
            );
        }
        if cli_args.command.is_none() {
            let (peer_id, join_uri) =
                build_standalone_join_uri(&data_dir, rotated_cluster.as_deref())
                    .unwrap_or_else(|| (String::new(), None));
            let gateway_url = build_http_base_url("127.0.0.1:8787");
            if let Some(export_path) = cli_args.export_credentials.as_deref() {
                export_credentials_file(
                    export_path,
                    &rotated,
                    rotated_cluster.as_deref(),
                    join_uri.as_deref(),
                    &peer_id,
                    &gateway_url,
                )?;
                println!("Exported new credentials to {}", export_path.display());
            }
            if cli_args.print_token
                && !cli_args.rotate_all_secrets
                && cli_args.export_credentials.is_none()
            {
                println!("{rotated}");
            } else {
                println!("API Token: {rotated}");
                if cli_args.rotate_all_secrets {
                    if let Some(cs) = rotated_cluster.as_deref() {
                        println!("Cluster Secret: {cs}");
                    }
                }
                if let Some(uri) = join_uri.as_deref() {
                    println!("Join URI:  {uri}");
                }
                println!("{ONE_TIME_REVEAL_NOTICE}");
            }
            mark_credentials_revealed(&data_dir)?;
            return Ok(());
        }
    } else if let Some(export_path) = cli_args.export_credentials.as_deref() {
        let already_exists = load_api_token_from_profile(&data_dir)?.is_some();
        let already_revealed = load_credentials_revealed(&data_dir)?;
        if already_exists && already_revealed {
            bail!(
                "Credentials were already revealed and cannot be exported again. Run `harmony --rotate-token --export-credentials` to issue and save a new set."
            );
        }
        if cli_args.command.is_none() {
            let token = match explicit_key {
                Some(key) => key,
                None => load_or_create_api_token_state(&data_dir)?.token,
            };
            let (_, cluster_secret) = ensure_cluster_secret(&data_dir)?;
            let (peer_id, join_uri) = build_standalone_join_uri(&data_dir, Some(&cluster_secret))
                .unwrap_or_else(|| (String::new(), None));
            let gateway_url = build_http_base_url("127.0.0.1:8787");
            export_credentials_file(
                export_path,
                &token,
                Some(&cluster_secret),
                join_uri.as_deref(),
                &peer_id,
                &gateway_url,
            )?;
            mark_credentials_revealed(&data_dir)?;
            println!("Exported credentials to {}", export_path.display());
            println!("{ONE_TIME_REVEAL_NOTICE}");
            return Ok(());
        }
    } else if cli_args.print_token {
        if let Some(key) = explicit_key {
            println!("{key}");
            return Ok(());
        }
        let state = load_or_create_api_token_state(&data_dir)?;
        if state.credentials_revealed {
            let (masked, _) = mask_secret_last4(&state.token);
            bail!(
                "Dashboard API token ({masked}) was already revealed. Run `harmony --rotate-token` to generate and reveal a new token."
            );
        }
        println!("{}", state.token);
        mark_credentials_revealed(&data_dir)?;
        return Ok(());
    }

    let (config, join_uri, auto_open) = if cli_args.is_bare_invocation()
        && std::io::stdin().is_terminal()
        && std::io::stdout().is_terminal()
    {
        {
            let mut stdout = std::io::stdout().lock();
            let _ =
                render_harmony_animation(&mut stdout, HarmonyAnimOptions::detect(cli_args.no_anim));
        }
        let hw = detect_wizard_hardware(true).await;
        let opts = WizardRunOpts::from_args(&cli_args, hw);
        let wizard_res = {
            let mut stdin = std::io::stdin().lock();
            let mut stdout = std::io::stdout().lock();
            run_wizard_with_opts(&cli_args, opts, &mut stdin, &mut stdout)?
        };
        (wizard_res.runtime, wizard_res.join_uri, true)
    } else {
        let cfg = match &cli_args.command {
            Some(CliCommand::Scan {
                workload,
                preset,
                json,
                apply,
            }) => {
                let opts = ScanCommandOpts {
                    workload: *workload,
                    preset: *preset,
                    json: *json,
                    apply: *apply,
                    probe_hardware: true,
                    lan_discovery_timeout: if cli_args.no_lan_discovery
                        || cli_args.effective_air_gapped()
                    {
                        Duration::ZERO
                    } else {
                        Duration::from_millis(800)
                    },
                };
                let mut stdout = std::io::stdout().lock();
                run_scan_command(&cli_args, opts, &mut stdout).await?;
                return Ok(());
            }
            Some(CliCommand::Setup { detailed, start }) => {
                let saved_profile = {
                    let mut stdin = std::io::stdin().lock();
                    let mut stdout = std::io::stdout().lock();
                    let (saved, _) =
                        run_setup_wizard(&cli_args, *detailed, &mut stdin, &mut stdout).await?;
                    saved
                };
                if !*start {
                    return Ok(());
                }
                let Some(profile) = saved_profile else {
                    return Ok(());
                };
                if std::env::var_os("RAYON_NUM_THREADS").is_none() && profile.rayon_num_threads > 0
                {
                    std::env::set_var("RAYON_NUM_THREADS", profile.rayon_num_threads.to_string());
                }
                let saved_swarm = node_daemon::cli::swarm_config::load_swarm_config(&data_dir)?;
                Config::resolve_unified(cli_args, saved_swarm.as_ref(), Some(&profile))?
            }
            Some(CliCommand::Invite { ttl, host, port }) => {
                run_invite_command(&cli_args, &data_dir, ttl, host.as_deref(), *port)?;
                return Ok(());
            }
            _ => {
                let saved_swarm = node_daemon::cli::swarm_config::load_swarm_config(&data_dir)?;
                let legacy_profile = if saved_swarm.is_none() {
                    node_daemon::orchestrator::scanner::load_node_profile(&data_dir)
                        .ok()
                        .flatten()
                } else {
                    None
                };
                Config::resolve_unified(cli_args, saved_swarm.as_ref(), legacy_profile.as_ref())?
            }
        };
        let open = cfg.open_dashboard;
        (cfg, None, open)
    };

    if config.print_config {
        print!("{}", format_effective_config(&config));
        return Ok(());
    }

    if config.serve_http || matches!(config.mode, NodeMode::SwarmNode | NodeMode::Hybrid) {
        print!("{}", format_effective_config(&config));
    }

    let serve_http = config.serve_http;
    let http_listen_addr = config.http_listen_addr.clone();
    let export_credentials_path = config.export_credentials.clone();
    let explicit_api_key_set = config.api_key.is_some() && !config.api_key_was_placeholder;
    let rotate_all_secrets = config.rotate_all_secrets;
    let resolved_data_dir = resolve_data_dir(config.data_dir.as_deref());
    let mut config = config;
    if rotate_all_secrets {
        config.cluster_secret = None;
        config.cluster_secret_file = Some(resolved_data_dir.join(CLUSTER_SECRET_FILENAME));
        config.cluster_secret_auto_generated = true;
    }
    if node_daemon::supervisor::maybe_run_multi_gpu_supervisor(&config).await? {
        return Ok(());
    }
    let node = Orchestrator::start(config).await?;
    if let Some(export_path) = export_credentials_path.as_deref() {
        if let Some(api_key) = node.api_key() {
            let effective_join_uri = join_uri.clone().or_else(|| node.join_uri());
            let gateway_url =
                build_http_base_url_with_tls(&http_listen_addr, node.http_tls_enabled());
            export_credentials_file(
                export_path,
                api_key,
                node.cluster_secret(),
                effective_join_uri.as_deref(),
                node.peer_id(),
                &gateway_url,
            )?;
            eprintln!("Exported credentials to {}", export_path.display());
        }
    }
    let ready_watcher = if serve_http {
        let local_addr = node
            .local_addr()
            .map(|a| a.to_string())
            .unwrap_or_else(|_| "0.0.0.0:7777".to_string());
        let api_token = node.api_key().map(str::to_string);
        let reveal_secrets = node.initial_credentials_reveal();
        let effective_join_uri = join_uri.or_else(|| node.join_uri());
        let banner_cluster_secret = if reveal_secrets {
            node.cluster_secret().map(str::to_string)
        } else {
            None
        };
        let mark_revealed_dir =
            (reveal_secrets && !explicit_api_key_set).then_some(resolved_data_dir);
        Some(spawn_dashboard_ready_watcher_with_tls(
            http_listen_addr,
            local_addr,
            api_token,
            banner_cluster_secret,
            effective_join_uri,
            reveal_secrets,
            mark_revealed_dir,
            auto_open,
            node.http_tls_enabled(),
        ))
    } else {
        if node.initial_credentials_reveal() && node.bootstrap_peers().is_empty() {
            if let Some(cs) = node.cluster_secret() {
                println!("\n=== Harmony Sovereign Seed Credentials ===");
                println!("Cluster Secret: {cs}");
                if let Some(uri) = join_uri.or_else(|| node.join_uri()) {
                    println!("Join URI:  {uri}");
                }
                println!("{ONE_TIME_REVEAL_NOTICE}");
                let _ = mark_credentials_revealed(&resolved_data_dir);
            }
        }
        None
    };
    let outcome = node.run().await;
    if let Some(watcher) = ready_watcher {
        watcher.abort();
    }
    node.shutdown().await;
    outcome
}
