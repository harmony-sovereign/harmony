//! Reproducible `harmony bench` runner, deterministic JSON report formatting,
//! and auto-spawned local 2-stage swarm fallback when no `--bootstrap-peers`
//! are provided.

use super::{session_seed, EngineKind, Orchestrator, DEFAULT_TOTAL_LAYERS};
use crate::cli::{Config, NodeMode};
use crate::client::synthetic_prompt;
use anyhow::{bail, Context, Result};
use compute_plane::MockBackend;
use protocol::SessionId;
use serde::Serialize;
use std::time::Duration;
use tracing::info;

#[derive(Debug, Clone, Serialize)]
pub(super) struct BenchSample {
    prompt_index: u32,
    ttft_ms: f64,
    decode_tokens_per_sec: f64,
    turn2_fresh_ms: f64,
    turn2_reused_ms: f64,
    turn2_speedup: f64,
    failovers: u32,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct BenchReport {
    prompts: u32,
    max_tokens: u32,
    avg_ttft_ms: f64,
    avg_decode_tokens_per_sec: f64,
    avg_turn2_speedup: f64,
    failovers_total: u32,
    samples: Vec<BenchSample>,
}
impl Orchestrator {
    fn bench_total_layers(&self) -> u16 {
        if self.total_layers > 0 {
            self.total_layers
        } else {
            DEFAULT_TOTAL_LAYERS
        }
    }

    fn benchmark_worker_config(&self, layers: (u16, u16), bootstrap: Vec<String>) -> Config {
        Config {
            mode: NodeMode::SwarmNode,
            layers: Some(layers),
            listen_addr: "127.0.0.1:0".to_string(),
            bootstrap_peers: bootstrap,
            auto_assign_layers: false,
            total_layers: Some(self.bench_total_layers()),
            generate_tokens: 0,
            query: None,
            serve_http: false,
            run_bench: false,
            bench_prompts: 8,
            bench_max_tokens: 64,
            local_runtime_url: None,
            model_path: None,
            candle_model: None,
            candle_draft_model: None,
            hf_model: None,
            hf_cache_dir: None,
            embedding_model: None,
            draft_model: None,
            knowledge_dir: None,
            rlm_script: None,
            api_key: None,
            rate_limit_rpm: None,
            audit_log_path: None,
            tokenizer_path: self.config.tokenizer_path.clone(),
            probe_environment: false,
            ..self.config.clone()
        }
    }

    async fn spawn_local_bench_swarm(&self) -> Result<Vec<Orchestrator>> {
        let total = self.bench_total_layers();
        let split = (total / 2).max(1);
        let first_cfg = self.benchmark_worker_config((0, split), Vec::new());
        let first = Orchestrator::start_with_engine(
            first_cfg,
            Box::new(MockBackend::new().with_reference_target()),
            EngineKind::Mock,
        )
        .await
        .context("starting local benchmark stage 1")?;

        let bootstrap = format!(
            "{}@{}",
            first.peer_id(),
            first.local_addr().context("benchmark stage 1 address")?
        );
        let second_cfg = self.benchmark_worker_config((split, total), vec![bootstrap]);
        let second = Orchestrator::start_with_engine(
            second_cfg,
            Box::new(MockBackend::new().with_reference_target()),
            EngineKind::Mock,
        )
        .await
        .context("starting local benchmark stage 2")?;

        for peer in [&first, &second] {
            let spec = format!(
                "{}@{}",
                peer.peer_id(),
                peer.local_addr().context("benchmark stage address")?
            );
            self.net
                .connect_bootstrap(&spec)
                .await
                .with_context(|| format!("connecting benchmark client to {spec}"))?;
        }
        let _ = self
            .net
            .register_with_bootstrap()
            .await
            .context("registering benchmark client with local stages")?;
        Ok(vec![second, first])
    }

    pub(super) async fn run_benchmark(&self) -> Result<BenchReport> {
        let mut local_peers = Vec::new();
        if self.config.bootstrap_peers.is_empty() {
            info!("no --bootstrap-peers provided; starting an in-process 2-stage benchmark swarm");
            local_peers = self.spawn_local_bench_swarm().await?;
        }

        let prompts = self.config.bench_prompts.max(1);
        let max_tokens = self.config.bench_max_tokens.max(1);
        let client = self.client();
        let bench = async {
            let wait = Duration::from_secs(self.config.swarm_wait_secs.max(5));
            let target = client
                .wait_for_target(wait)
                .await
                .context("benchmark requires a routable target")?;
            let mut samples = Vec::with_capacity(prompts as usize);

            for i in 0..prompts {
                let prompt = synthetic_prompt(20 + (i as usize % 6));
                let session = SessionId(session_seed().wrapping_add((i as u64) * 17));
                let report = client
                    .generate(&target, session, &prompt, max_tokens, self.drafter.as_ref())
                    .await
                    .with_context(|| format!("benchmark prompt {} generation failed", i + 1))?;

                let decode_secs = report
                    .elapsed
                    .saturating_sub(report.ttft)
                    .as_secs_f64()
                    .max(f64::EPSILON);
                let decode_tps = report.tokens.len() as f64 / decode_secs;

                let mut cached_prefix = prompt.clone();
                cached_prefix.extend(report.tokens.iter().copied());
                if cached_prefix.is_empty() {
                    bail!("benchmark prompt {} produced an empty cache prefix", i + 1);
                }
                let _ = cached_prefix.pop();
                if cached_prefix.is_empty() {
                    bail!("benchmark prompt {} cache prefix became empty", i + 1);
                }

                let mut turn2_prompt = cached_prefix.clone();
                turn2_prompt.push(4096 + i);
                let fresh = client
                    .generate(
                        &target,
                        SessionId(session.0.wrapping_add(0x10_000 + i as u64)),
                        &turn2_prompt,
                        max_tokens,
                        self.drafter.as_ref(),
                    )
                    .await
                    .with_context(|| {
                        format!("benchmark prompt {} turn-2 fresh run failed", i + 1)
                    })?;
                let reused = client
                    .generate_with_cached_prefix(
                        &target,
                        session,
                        &turn2_prompt,
                        cached_prefix.len(),
                        max_tokens,
                        self.drafter.as_ref(),
                    )
                    .await
                    .with_context(|| {
                        format!("benchmark prompt {} turn-2 reuse run failed", i + 1)
                    })?;

                let fresh_ms = fresh.elapsed.as_secs_f64() * 1000.0;
                let reused_ms = reused.elapsed.as_secs_f64() * 1000.0;
                let speedup = if reused_ms > 0.0 {
                    fresh_ms / reused_ms
                } else {
                    1.0
                };

                samples.push(BenchSample {
                    prompt_index: i + 1,
                    ttft_ms: report.ttft.as_secs_f64() * 1000.0,
                    decode_tokens_per_sec: decode_tps,
                    turn2_fresh_ms: fresh_ms,
                    turn2_reused_ms: reused_ms,
                    turn2_speedup: speedup,
                    failovers: report.failovers.len() as u32,
                });
            }

            let count = samples.len().max(1) as f64;
            let avg_ttft_ms = samples.iter().map(|s| s.ttft_ms).sum::<f64>() / count;
            let avg_decode_tokens_per_sec =
                samples.iter().map(|s| s.decode_tokens_per_sec).sum::<f64>() / count;
            let avg_turn2_speedup = samples.iter().map(|s| s.turn2_speedup).sum::<f64>() / count;
            let failovers_total = samples.iter().map(|s| s.failovers).sum::<u32>();

            Ok(BenchReport {
                prompts,
                max_tokens,
                avg_ttft_ms,
                avg_decode_tokens_per_sec,
                avg_turn2_speedup,
                failovers_total,
                samples,
            })
        }
        .await;

        for peer in local_peers {
            peer.shutdown().await;
        }

        bench
    }

    pub(super) fn print_benchmark(report: &BenchReport) -> Result<()> {
        println!("benchmark summary");
        println!(
            "prompts={} max_tokens={} avg_ttft_ms={:.1} avg_decode_tps={:.2} avg_turn2_speedup={:.2}x failovers_total={}",
            report.prompts,
            report.max_tokens,
            report.avg_ttft_ms,
            report.avg_decode_tokens_per_sec,
            report.avg_turn2_speedup,
            report.failovers_total
        );
        println!(
            "{:<8} {:>10} {:>12} {:>12} {:>12} {:>10}",
            "prompt", "ttft_ms", "decode_tps", "fresh_ms", "reuse_ms", "speedup"
        );
        for sample in &report.samples {
            println!(
                "{:<8} {:>10.1} {:>12.2} {:>12.1} {:>12.1} {:>9.2}x",
                sample.prompt_index,
                sample.ttft_ms,
                sample.decode_tokens_per_sec,
                sample.turn2_fresh_ms,
                sample.turn2_reused_ms,
                sample.turn2_speedup
            );
        }
        let json = serde_json::to_string_pretty(report).context("serializing benchmark report")?;
        println!("json report:\n{json}");
        Ok(())
    }
}
