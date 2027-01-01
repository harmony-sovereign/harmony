//! HTTP onboarding recommendation and `node-profile.json` persistence endpoints
//! (`GET /v1/swarm/recommend`, `POST /v1/swarm/profile`).

use super::auth::{authorize_and_rate_limit, error_response};
use super::HttpApiState;
use crate::cli::{parse_layer_spec, LayerSpec};
use crate::orchestrator::model_catalog::{builtin_model_catalog, WorkloadKind};
use crate::orchestrator::model_providers::ProviderRegistry;
use crate::orchestrator::scanner::{
    load_node_profile, propose_setup, save_node_profile, AdvancedTuning, NodeCommandSpec,
    NodeProfile, ResourcePreset, SetupRecommendation, SwarmScanner,
};
use axum::body::Bytes;
use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use serde::Deserialize;
use std::net::SocketAddr;
use std::time::{SystemTime, UNIX_EPOCH};

/// Query parameters for `GET /v1/swarm/recommend`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct RecommendQuery {
    pub workload: Option<String>,
    pub preset: Option<String>,
}

impl RecommendQuery {
    pub(super) fn from_uri(uri: &Uri) -> Self {
        let mut out = Self::default();
        let Some(query) = uri.query() else {
            return out;
        };
        for pair in query.split('&') {
            if let Some((key, val)) = pair.split_once('=') {
                let decoded = val.trim();
                match key {
                    "workload" if !decoded.is_empty() => out.workload = Some(decoded.to_string()),
                    "preset" if !decoded.is_empty() => out.preset = Some(decoded.to_string()),
                    _ => {}
                }
            }
        }
        out
    }
}

/// Request payload for `POST /v1/swarm/profile`.
#[derive(Debug, Clone, Deserialize)]
pub struct SaveProfileRequest {
    pub workload: WorkloadKind,
    pub preset: ResourcePreset,
    pub selected_model_id: String,
    pub contribute_ram_gb: f64,
    pub contribute_vram_gb: f64,
    pub rayon_num_threads: Option<u32>,
    pub layers: Option<String>,
    pub rag_max_context_tokens: usize,
    pub max_knowledge_gb: Option<f64>,
    pub trusted_providers: Option<Vec<String>>,
    #[serde(default)]
    pub advanced_tuning: Option<AdvancedTuning>,
}

fn parse_preset_str(raw: &str) -> Option<ResourcePreset> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "light" => Some(ResourcePreset::Light),
        "balanced" => Some(ResourcePreset::Balanced),
        "dedicated" => Some(ResourcePreset::Dedicated),
        _ => None,
    }
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

fn customize_node_commands(
    rec: &SetupRecommendation,
    registry: &ProviderRegistry,
    model_id: &str,
    repo_id: &str,
    provider_id: &str,
    http_listen_addr: &str,
) -> Option<(Vec<NodeCommandSpec>, Vec<NodeCommandSpec>)> {
    let model = rec
        .recommended_models
        .iter()
        .find(|m| m.model_id == model_id)?;
    let split_threads = (rec.rayon_num_threads / 2).max(1);
    let plan = crate::orchestrator::advisor_commands::build_advisor_command_plan(
        registry,
        provider_id,
        repo_id,
        rec.contribute_ram_gb,
        rec.contribute_vram_gb,
        rec.rayon_num_threads,
        split_threads,
        rec.rag_max_context_tokens,
        &rec.suggested_layers,
        model.total_layers,
        model.weight_gb,
        &rec.scan,
        http_listen_addr,
        cfg!(windows),
    );
    Some((plan.node_commands, plan.replica_node_commands))
}

fn apply_saved_profile_overrides(
    rec: &mut SetupRecommendation,
    profile: &NodeProfile,
    registry: &ProviderRegistry,
    http_listen_addr: &str,
    apply_resource_overrides: bool,
    apply_workload_overrides: bool,
) {
    if apply_resource_overrides {
        rec.contribute_ram_gb = profile.contribute_ram_gb;
        rec.contribute_vram_gb = profile.contribute_vram_gb;
        rec.rayon_num_threads = profile.rayon_num_threads;
        if let Some(layers) = &profile.layers {
            rec.suggested_layers = layers.clone();
        }
        rec.max_knowledge_gb = profile.max_knowledge_gb;
    }
    if apply_workload_overrides {
        rec.rag_max_context_tokens = profile.rag_max_context_tokens;
    }
    if let Some((cmds, replica_cmds)) = customize_node_commands(
        rec,
        registry,
        &profile.selected_model_id,
        &profile.repo_id,
        &profile.provider_id,
        http_listen_addr,
    ) {
        if let Some(model) = rec
            .recommended_models
            .iter_mut()
            .find(|m| m.model_id == profile.selected_model_id)
        {
            model.node_commands = cmds;
            model.replica_node_commands = replica_cmds;
        }
    }
}

/// Handle `GET /v1/swarm/recommend?workload=...&preset=...`.
pub(super) async fn get_swarm_recommend(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    let peer_addr = connect_info.map(|Extension(c)| c.0);
    if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, false).await {
        return *resp;
    }
    let query = RecommendQuery::from_uri(&uri);

    let parsed_workload = match query.workload.as_deref() {
        Some(raw) => match WorkloadKind::parse_str(raw) {
            Some(w) => Some(w),
            None => {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "Unknown workload '{raw}'; expected coding, security, general, or all-rounder"
                    ),
                );
            }
        },
        None => None,
    };
    let parsed_preset = match query.preset.as_deref() {
        Some(raw) => match parse_preset_str(raw) {
            Some(p) => Some(p),
            None => {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    format!("Unknown preset '{raw}'; expected light, balanced, or dedicated"),
                );
            }
        },
        None => None,
    };

    let active_profile = match load_node_profile(&state.data_dir) {
        Ok(p) => p,
        Err(err) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Failed to load node profile: {err:#}"),
            );
        }
    };

    let workload = parsed_workload
        .or_else(|| active_profile.as_ref().map(|p| p.workload))
        .unwrap_or(WorkloadKind::AllRounder);
    let preset = parsed_preset
        .or_else(|| active_profile.as_ref().map(|p| p.preset))
        .unwrap_or(ResourcePreset::Balanced);
    let raw_providers = active_profile
        .as_ref()
        .map(|p| &p.trusted_providers)
        .filter(|v| !v.is_empty())
        .unwrap_or(&state.trusted_providers);
    let sanitized_providers;
    let provider_list = if state.air_gapped {
        sanitized_providers = crate::cli::config::sanitize_air_gapped_providers(raw_providers);
        &sanitized_providers
    } else {
        raw_providers
    };
    let registry = match ProviderRegistry::with_trusted_providers(provider_list) {
        Ok(reg) => reg,
        Err(err) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                format!("Invalid trusted provider configuration: {err:#}"),
            );
        }
    };

    let scan = SwarmScanner::scan_with_live_network(&state.net, &state.data_dir).await;
    let mut rec = propose_setup(
        &scan,
        &registry,
        workload,
        preset,
        active_profile.clone(),
        &state.http_listen_addr,
    );
    if let Some(profile) = active_profile.as_ref() {
        apply_saved_profile_overrides(
            &mut rec,
            profile,
            &registry,
            &state.http_listen_addr,
            parsed_preset.is_none(),
            parsed_workload.is_none(),
        );
    }
    if let Some(profile) = rec.active_profile.as_mut() {
        profile.api_token = None;
        profile.cluster_secret = None;
        profile.credentials_revealed = None;
    }

    (StatusCode::OK, Json(rec)).into_response()
}

/// Handle `POST /v1/swarm/profile` validating and persisting `node-profile.json`.
pub(super) async fn post_swarm_profile(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let peer_addr = connect_info.map(|Extension(c)| c.0);
    if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, false).await {
        return *resp;
    }
    let req: SaveProfileRequest = match serde_json::from_slice(&body) {
        Ok(parsed) => parsed,
        Err(err) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                format!("Invalid profile request JSON: {err}"),
            );
        }
    };

    if !req.contribute_ram_gb.is_finite() || req.contribute_ram_gb < 0.5 {
        return error_response(
            StatusCode::BAD_REQUEST,
            "contribute_ram_gb must be a finite number >= 0.5".to_string(),
        );
    }
    if !req.contribute_vram_gb.is_finite() || req.contribute_vram_gb < 0.0 {
        return error_response(
            StatusCode::BAD_REQUEST,
            "contribute_vram_gb must be a finite number >= 0.0".to_string(),
        );
    }
    if !(128..=32_768).contains(&req.rag_max_context_tokens) {
        return error_response(
            StatusCode::BAD_REQUEST,
            "rag_max_context_tokens must be between 128 and 32768".to_string(),
        );
    }
    if let Some(threads) = req.rayon_num_threads {
        if threads == 0 {
            return error_response(
                StatusCode::BAD_REQUEST,
                "rayon_num_threads must be >= 1".to_string(),
            );
        }
    }
    if let Some(kgb) = req.max_knowledge_gb {
        if !kgb.is_finite() || kgb <= 0.0 {
            return error_response(
                StatusCode::BAD_REQUEST,
                "max_knowledge_gb must be a finite positive number".to_string(),
            );
        }
    }

    let normalized_layers = match req
        .layers
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw) => match parse_layer_spec(raw) {
            Ok(LayerSpec::Auto) => Some("auto".to_string()),
            Ok(LayerSpec::Range(s, e)) => Some(format!("{s}-{e}")),
            Err(err) => {
                return error_response(StatusCode::BAD_REQUEST, format!("Invalid layers: {err}"));
            }
        },
        None => None,
    };

    let requested_providers = if state.air_gapped {
        if let Some(explicit) = req.trusted_providers.as_ref() {
            let sanitized = crate::cli::config::sanitize_air_gapped_providers(explicit);
            if sanitized.len() != explicit.iter().filter(|s| !s.trim().is_empty()).count() {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    "Remote model providers are blocked in --air-gapped mode".to_string(),
                );
            }
            sanitized
        } else {
            crate::cli::config::sanitize_air_gapped_providers(&state.trusted_providers)
        }
    } else {
        req.trusted_providers
            .clone()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| state.trusted_providers.clone())
    };
    let registry = match ProviderRegistry::with_trusted_providers(&requested_providers) {
        Ok(reg) => reg,
        Err(err) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                format!("Invalid trusted_providers: {err:#}"),
            );
        }
    };

    let catalog = builtin_model_catalog();
    let Some(blueprint) = catalog.iter().find(|bp| bp.id == req.selected_model_id) else {
        return error_response(
            StatusCode::BAD_REQUEST,
            format!("Unknown selected_model_id '{}'", req.selected_model_id),
        );
    };
    if !registry.is_enabled(&blueprint.provider_id) {
        return error_response(
            StatusCode::BAD_REQUEST,
            format!(
                "Model '{}' uses provider '{}' which is not enabled in trusted_providers",
                blueprint.id, blueprint.provider_id
            ),
        );
    }

    let scan = SwarmScanner::scan_with_live_network(&state.net, &state.data_dir).await;
    let baseline = propose_setup(
        &scan,
        &registry,
        req.workload,
        req.preset,
        None,
        &state.http_listen_addr,
    );

    let profile = NodeProfile {
        schema_version: 1,
        updated_at_unix_ms: now_unix_ms(),
        workload: req.workload,
        preset: req.preset,
        selected_model_id: blueprint.id.clone(),
        provider_id: blueprint.provider_id.clone(),
        repo_id: blueprint.repo_id.clone(),
        contribute_ram_gb: req.contribute_ram_gb,
        contribute_vram_gb: req.contribute_vram_gb,
        rayon_num_threads: req.rayon_num_threads.unwrap_or(baseline.rayon_num_threads),
        layers: normalized_layers.or_else(|| {
            (baseline.suggested_layers != "none").then(|| baseline.suggested_layers.clone())
        }),
        rag_max_context_tokens: req.rag_max_context_tokens,
        max_knowledge_gb: req.max_knowledge_gb.unwrap_or(baseline.max_knowledge_gb),
        trusted_providers: registry.enabled_ids(),
        advanced_tuning: req.advanced_tuning,
        api_token: None,
        cluster_secret: None,
        credentials_revealed: None,
    };

    if let Err(err) = save_node_profile(&state.data_dir, &profile) {
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Failed to persist node profile: {err:#}"),
        );
    }

    let mut rec = propose_setup(
        &scan,
        &registry,
        profile.workload,
        profile.preset,
        Some(profile.clone()),
        &state.http_listen_addr,
    );
    apply_saved_profile_overrides(
        &mut rec,
        &profile,
        &registry,
        &state.http_listen_addr,
        true,
        true,
    );
    if let Some(active) = rec.active_profile.as_mut() {
        active.api_token = None;
        active.cluster_secret = None;
        active.credentials_revealed = None;
    }

    (StatusCode::OK, Json(rec)).into_response()
}

#[cfg(test)]
#[path = "recommend_tests.rs"]
mod tests;
