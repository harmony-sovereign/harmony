//! Redacted effective-config summary and `--print-config` dry-run formatter.

use super::{
    compiled_backends_list, Config, NodeMode, HARMONY_BACKENDS, HARMONY_BUILD_PROFILE,
    HARMONY_GIT_SHA, HARMONY_TARGET,
};
use crate::orchestrator::scanner::mask_secret_last4;
use protocol::SpilloverPolicy;
use std::fmt::Write as _;

/// Fail-closed secret redaction helper.
///
/// Returns `"<none>"` when absent/empty, `"<redacted>"` for short secrets
/// (`<= 4` chars) so no full secret is ever echoed, and `••••••••<last4>`
/// for longer secrets.
pub fn redact_secret_value(raw: Option<&str>) -> String {
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return "<none>".to_string();
    };
    if trimmed.chars().count() <= 4 {
        return "<redacted>".to_string();
    }
    mask_secret_last4(trimmed).0
}

/// Redact credential query parameters (`token=`, `sig=`, `secret=`, `api_key=`,
/// `key=`, `password=`, `bearer=`) inside a `swarm://` join URI (fail-closed).
pub fn redact_swarm_uri(uri: &str) -> String {
    let trimmed = uri.trim();
    let Some((base, query)) = trimmed.split_once('?') else {
        return trimmed.to_string();
    };
    let mut redacted_params = Vec::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let Some((k, v)) = pair.split_once('=') else {
            // Fail closed on malformed query segments.
            redacted_params.push("token=<redacted>".to_string());
            continue;
        };
        let lower = k.trim().to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "token" | "sig" | "secret" | "api_key" | "key" | "password" | "bearer"
        ) {
            redacted_params.push(format!("{}={}", k.trim(), redact_secret_value(Some(v))));
        } else {
            redacted_params.push(pair.to_string());
        }
    }
    if redacted_params.is_empty() {
        base.to_string()
    } else {
        format!("{base}?{}", redacted_params.join("&"))
    }
}

/// Return `true` when `rev` is a 40-character lowercase hexadecimal commit SHA.
pub fn is_pinned_hf_revision(rev: Option<&str>) -> bool {
    rev.map(str::trim)
        .is_some_and(|s| s.len() == 40 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
}

/// Format `--layers` showing both half-open CLI syntax (`0-13`) and inclusive
/// human span (`layers 0..=12`).
pub fn format_layer_span(layers: Option<(u16, u16)>, auto_assign: bool) -> String {
    match layers {
        Some((start, end)) => {
            let inclusive_end = end.saturating_sub(1);
            format!("{start}-{end} (layers {start}..={inclusive_end})")
        }
        None if auto_assign => "auto".to_string(),
        None => "none".to_string(),
    }
}

/// Return `true` when this binary was compiled with a GPU backend (`cuda` or `metal`).
pub fn has_compiled_gpu_backend() -> bool {
    compiled_backends_list()
        .iter()
        .any(|b| b == "cuda" || b == "metal")
}

/// Format a concise, strictly redacted effective-config summary suitable for
/// both `--print-config` dry-run output and startup banners.
pub fn format_effective_config(config: &Config) -> String {
    let mut out = String::new();
    let role = if config.serve_http {
        "serve"
    } else {
        match config.mode {
            NodeMode::SwarmNode => "contribute",
            NodeMode::Client => "client",
            NodeMode::Hybrid => "hybrid",
        }
    };

    let _ = writeln!(out, "=== Harmony Effective Config (redacted) ===");
    let _ = writeln!(out, "  git_sha:               {HARMONY_GIT_SHA}");
    let _ = writeln!(out, "  backends:              [{HARMONY_BACKENDS}]");
    let _ = writeln!(
        out,
        "  profile:               {HARMONY_BUILD_PROFILE} ({HARMONY_TARGET})"
    );
    let _ = writeln!(out, "  role:                  {role}");
    if let Some(cfg_path) = &config.config_file {
        let _ = writeln!(out, "  config_file:           {}", cfg_path.display());
    }
    let _ = writeln!(out, "  listen_addr:           {}", config.listen_addr);
    if let Some(adv) = &config.advertise_addr {
        let _ = writeln!(out, "  advertise_addr:        {adv}");
    }
    if config.serve_http {
        let _ = writeln!(out, "  http_listen_addr:      {}", config.http_listen_addr);
    }
    if let Some(join_redacted) = &config.join_uri_redacted {
        let _ = writeln!(out, "  join:                  {join_redacted}");
    }
    if !config.bootstrap_peers.is_empty() {
        let _ = writeln!(
            out,
            "  bootstrap_peers:       {}",
            config.bootstrap_peers.join(", ")
        );
    }
    let _ = writeln!(
        out,
        "  hf_model:              {}",
        config.hf_model.as_deref().unwrap_or("<none>")
    );
    let rev_display = match config
        .hf_revision
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(rev) if is_pinned_hf_revision(Some(rev)) => rev.to_string(),
        Some(rev) => format!("{rev} (UNPINNED)"),
        None => "<none> (UNPINNED)".to_string(),
    };
    let _ = writeln!(out, "  hf_revision:           {rev_display}");
    if let Some(gguf) = &config.hf_gguf_file {
        let _ = writeln!(out, "  hf_gguf_file:          {gguf}");
    }
    let _ = writeln!(
        out,
        "  layers:                {}",
        format_layer_span(config.layers, config.auto_assign_layers)
    );
    let _ = writeln!(
        out,
        "  spillover_policy:      {}",
        config.spillover_policy.as_str()
    );
    let _ = writeln!(
        out,
        "  planner_objective:     {}",
        config.planner_objective.as_str()
    );
    let _ = writeln!(out, "  ram_offload_mb:        {}", config.ram_offload_mb);
    let _ = writeln!(
        out,
        "  contribute_ram_gb:     {}",
        config
            .contribute_ram_gb
            .map_or_else(|| "auto".to_string(), |v| format!("{v:.2}"))
    );
    let _ = writeln!(
        out,
        "  contribute_vram_gb:    {}",
        config
            .contribute_vram_gb
            .map_or_else(|| "0.00 (default)".to_string(), |v| format!("{v:.2}"))
    );
    let _ = writeln!(
        out,
        "  vram_budget_mb:        {}",
        config
            .vram_budget_mb
            .map_or_else(|| "auto".to_string(), |v| format!("{v} MB"))
    );
    let _ = writeln!(
        out,
        "  ram_page_cache_reserve_mb: {}",
        config
            .ram_page_cache_reserve_mb
            .map_or_else(|| "auto".to_string(), |v| format!("{v} MB"))
    );
    let _ = writeln!(
        out,
        "  wire_quant:            {}",
        config.wire_quant_mode.as_str()
    );
    let _ = writeln!(out, "  kv_quant:              {}", config.kv_quant.as_str());
    let _ = writeln!(out, "  offload_mode:          {:?}", config.offload_mode);
    let _ = writeln!(out, "  moe_split_mode:        {:?}", config.moe.split_mode);
    let _ = writeln!(out, "  moe_cpu_repack:        {:?}", config.moe.cpu_repack);
    let _ = writeln!(out, "  moe_vram_policy:       {}", config.moe_vram_policy);
    let _ = writeln!(
        out,
        "  moe_expert_replicas:   {}",
        config.moe.expert_replicas
    );
    let _ = writeln!(
        out,
        "  prefill_chunk_size:    {}",
        config
            .prefill_chunk_size
            .map_or_else(|| "auto".to_string(), |v| v.to_string())
    );
    let _ = writeln!(out, "  gpu_keepalive:         {}", config.gpu_keepalive);
    let _ = writeln!(out, "  calibrate_startup:     {}", config.calibrate_startup);
    let _ = writeln!(out, "  no_lan_discovery:      {}", !config.lan_discovery);
    let _ = writeln!(out, "  no_mmap:               {}", config.no_mmap);
    let _ = writeln!(
        out,
        "  require_model_checksums: {}",
        config.require_model_checksums
    );
    let _ = writeln!(
        out,
        "  dns_seed:              {}",
        if config.dns_seed.is_empty() {
            "<none>".to_string()
        } else {
            config.dns_seed.join(", ")
        }
    );
    let _ = writeln!(
        out,
        "  cluster_secret:        {}",
        redact_secret_value(config.cluster_secret.as_deref().map(String::as_str))
    );
    let _ = writeln!(
        out,
        "  cluster_secret_file:   {}",
        config
            .cluster_secret_file
            .as_ref()
            .map_or_else(|| "<none>".to_string(), |p| p.display().to_string())
    );
    let _ = writeln!(
        out,
        "  api_key:               {}",
        redact_secret_value(config.api_key.as_deref().map(String::as_str))
    );
    let _ = writeln!(
        out,
        "  api_key_file:          {}",
        config
            .api_key_file
            .as_ref()
            .map_or_else(|| "<none>".to_string(), |p| p.display().to_string())
    );
    let _ = writeln!(
        out,
        "  allowed_peers_file:    {}",
        config
            .allowed_peers_file
            .as_ref()
            .map_or_else(|| "<none>".to_string(), |p| p.display().to_string())
    );

    if !has_compiled_gpu_backend() {
        if config.contribute_vram_gb.is_some_and(|v| v > 0.0) {
            let _ = writeln!(
                out,
                "  WARNING: --contribute-vram-gb > 0 configured on a CPU-only build (backends: [{HARMONY_BACKENDS}])"
            );
        }
        if config.spillover_policy == SpilloverPolicy::GpuOnly {
            let _ = writeln!(
                out,
                "  WARNING: --spillover-policy gpu-only configured on a CPU-only build (backends: [{HARMONY_BACKENDS}])"
            );
        }
    }
    let _ = writeln!(
        out,
        "  inference_receipts:    {}",
        config.inference_receipts
    );
    let _ = writeln!(
        out,
        "  eu_ai_act_provenance:  {}",
        config.eu_ai_act_provenance
    );
    let _ = writeln!(
        out,
        "  a2a_grpc_url:          {}",
        config.a2a_grpc_url.as_deref().unwrap_or("(none)")
    );
    let _ = writeln!(out, "  a2a_compat_v03:        {}", config.a2a_compat_v03);
    let _ = writeln!(out, "  a2a_webhooks:          {}", config.a2a_webhooks);

    out
}

#[cfg(test)]
#[path = "print_config_tests.rs"]
mod tests;
