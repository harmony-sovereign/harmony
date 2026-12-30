//! Runtime execution loop (`Orchestrator::run`) and run-plan helpers.

use super::{session_seed, short, Orchestrator};
use crate::cli::NodeMode;
use crate::client::{synthetic_prompt, GenerationTarget};
use crate::rlm_dispatch;
use anyhow::{Context, Result};
use protocol::SessionId;
use std::time::Duration;
use tracing::info;

/// What `run` does once the node has joined the swarm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RunPlan {
    /// Run the synthetic speculative-decoding demo.
    pub(super) demo: bool,
    /// Keep serving until Ctrl-C instead of exiting.
    pub(super) serve: bool,
}

/// A client exits after its one-shot work (a query or the demo), but a node
/// that contributes knowledge must stay up: its peers dial the address that
/// gossip gave them, so exiting would leave them with a dead entry.
pub(super) fn run_plan(
    mode: NodeMode,
    has_query: bool,
    has_knowledge: bool,
    generate_tokens: u32,
) -> RunPlan {
    let demo = !has_query && !has_knowledge && mode.drives_queries() && generate_tokens > 0;
    let one_shot = mode == NodeMode::Client && (has_query || !has_knowledge);
    RunPlan {
        demo,
        serve: !one_shot,
    }
}

/// Format the advertised QUIC `HOST:PORT` for `join with:` banners, resolving
/// unspecified bind addresses (`0.0.0.0` / `[::]`) to the primary LAN IP.
pub(crate) fn format_advertised_quic_addr(
    local_addr: std::net::SocketAddr,
    advertise_addr: Option<&str>,
    lan_ip: std::net::IpAddr,
) -> String {
    if let Some(adv) = advertise_addr.map(str::trim).filter(|s| !s.is_empty()) {
        return adv.to_string();
    }
    if local_addr.ip().is_unspecified() {
        return match lan_ip {
            std::net::IpAddr::V4(v4) => format!("{v4}:{}", local_addr.port()),
            std::net::IpAddr::V6(v6) => format!("[{v6}]:{}", local_addr.port()),
        };
    }
    local_addr.to_string()
}

impl Orchestrator {
    /// Run until finished: client mode exits after its query or demo run;
    /// other modes serve until Ctrl-C.
    pub async fn run(&self) -> Result<()> {
        let local_addr = self.local_addr()?;
        let advertised_addr = format_advertised_quic_addr(
            local_addr,
            self.config.advertise_addr.as_deref(),
            crate::cli::swarm_config::detect_primary_lan_ip(),
        );
        println!("node id:   {}", self.peer_id());
        println!("listening: {local_addr}");
        if self.cluster_secret.is_some() {
            println!(
                "join with: harmony --join \"swarm://{}@{advertised_addr}?token=<CLUSTER_SECRET>\" contribute",
                self.peer_id(),
            );
        } else {
            println!(
                "join with: --bootstrap-peers {}@{advertised_addr}",
                self.peer_id(),
            );
        }
        if self.config.serve_http {
            let urls = crate::cli::launch::resolve_dashboard_urls(
                &self.config.http_listen_addr,
                Some(crate::cli::swarm_config::detect_primary_lan_ip()),
                self.http_tls_enabled,
            );
            let base = urls
                .lan_url
                .as_deref()
                .unwrap_or(&urls.loopback_url)
                .trim_end_matches("/dashboard");
            println!("http api:  {base}");
        }

        if self.config.run_bench {
            let report = self.run_benchmark().await?;
            Self::print_benchmark(&report)?;
            return Ok(());
        }

        let mut plan = run_plan(
            self.config.mode,
            self.config.query.is_some(),
            self.config.knowledge_dir.is_some() || self.local_chunk_count() > 0,
            self.config.generate_tokens,
        );
        if self.config.serve_http {
            plan.demo = false;
            plan.serve = true;
        }
        if let Some(query) = &self.config.query {
            let wait = Duration::from_secs(self.config.swarm_wait_secs);
            info!("retrieving context for the query (swarm wait up to {wait:?})");
            let report = self.answer_query(query).await?;
            println!("retrieved {} chunk(s):", report.chunks.len());
            if report.chunks.is_empty() {
                println!(
                    "  (no results: {} remote peer(s) advertise knowledge for embedder {})",
                    self.net.knowledge_peers(&self.embedder_id()).len(),
                    self.embedder_id()
                );
            }
            for c in &report.chunks {
                let preview: String = c.text.chars().take(100).collect();
                println!(
                    "  [{:.3}] {} from {}: {}",
                    c.score,
                    c.source_id,
                    short(&c.peer_id),
                    preview.replace('\n', " ")
                );
            }
            if let Some(deep) = &report.deep_research {
                println!(
                    "deep research: {} sub-queries in {} iteration(s) over {} peer(s); planner {} ticks in {:.1?}; \
                     fan-out {:.1?} wall vs {:.1?} sequential",
                    deep.sub_answers.len(),
                    deep.iterations.len(),
                    deep.peers_used(),
                    deep.plan_ticks,
                    deep.plan_time,
                    deep.fan_out_wall,
                    deep.fan_out_busy
                );
                for a in &deep.sub_answers {
                    let who = match &a.served_by {
                        rlm_dispatch::Served::Peer(p) => short(p).to_string(),
                        rlm_dispatch::Served::Local => "local".to_string(),
                    };
                    let preview: String = a.answer.chars().take(100).collect();
                    println!(
                        "  [{}.{}] {who}: {}",
                        a.iteration,
                        a.id,
                        preview.replace('\n', " ")
                    );
                }
            } else {
                println!(
                    "prompt: {} tokens in {} prefill chunk(s)",
                    report.prompt_tokens, report.prefill_chunks
                );
            }
            if let Some(generation) = &report.generation {
                println!("{}", generation.summary());
            }
            if let Some(answer) = &report.answer {
                println!("answer: {}", answer.trim());
            }
        } else if plan.demo {
            let client = self.client();
            let wait = Duration::from_secs(self.config.swarm_wait_secs);
            if self.total_layers > 0 {
                info!(
                    "waiting up to {wait:?} for a pipeline covering all {} layers",
                    self.total_layers
                );
            } else {
                info!("waiting up to {wait:?} for a routable pipeline");
            }
            let target = client.wait_for_target(wait).await?;
            match &target {
                GenerationTarget::Pipeline(route) => {
                    info!(stages = route.len(), "tensor pipeline ready")
                }
                GenerationTarget::WholeModel(peer) => {
                    info!(peer = %short(&peer.peer_id), "whole-model token peer ready")
                }
            }
            let report = client
                .generate(
                    &target,
                    SessionId(session_seed()),
                    &synthetic_prompt(16),
                    self.config.generate_tokens,
                    self.drafter.as_ref(),
                )
                .await
                .context("demo generation failed")?;
            println!("{}", report.summary());
        }

        if !plan.serve {
            return Ok(());
        }
        info!("serving; press Ctrl-C to stop");
        wait_for_shutdown_signal().await?;
        if let Some(ref lease) = self.resource_lease {
            lease.release();
        }
        Ok(())
    }
}

async fn wait_for_shutdown_signal() -> Result<()> {
    #[cfg(unix)]
    {
        let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .context("installing SIGTERM handler")?;
        tokio::select! {
            res = tokio::signal::ctrl_c() => {
                res.context("waiting for Ctrl-C")?;
            }
            _ = sigterm.recv() => {
                info!("received SIGTERM; shutting down");
            }
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        tokio::signal::ctrl_c()
            .await
            .context("waiting for Ctrl-C")?;
        Ok(())
    }
}
