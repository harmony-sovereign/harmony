//! HTML web UI, live telemetry dashboard (`/dashboard`, `/v1/swarm/status`),
//! `/v1/models`, and Prometheus `/metrics` endpoint with content negotiation.

use super::auth::authorize_and_rate_limit;
use super::{
    available_adapter_ids, available_model_ids, infer_total_layers, unix_now, HttpApiState,
};
use crate::cli::launch::build_http_base_url_with_tls;
use crate::orchestrator::scanner::{load_credentials_revealed, mask_secret_last4};
use axum::extract::{ConnectInfo, State};
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use control_plane::registry::PeerInfo;
use control_plane::PeerHealthState;
use protocol::{ExecutionMode, KvMemoryStats, KvQuantMode, PeerCapability};
use serde_json::{json, Value};
use std::net::SocketAddr;
use std::sync::atomic::Ordering;

pub(super) async fn root() -> Response {
    super::web_assets::chat_index().await
}

pub(super) async fn dashboard() -> Response {
    super::web_assets::dashboard_index().await
}

pub(super) async fn healthz() -> Response {
    (axum::http::StatusCode::OK, Json(json!({ "status": "ok" }))).into_response()
}

pub(super) async fn readyz(State(state): State<HttpApiState>) -> Response {
    let coord_snap = state.net.registry().coordinator_snapshot();
    let ready = if coord_snap.planner_state == protocol::PlannerState::Conflict {
        false
    } else if state.local_handler.is_some() {
        true
    } else {
        let peers = state.net.registry().registered();
        let total_layers = infer_total_layers(&peers)
            .ok()
            .flatten()
            .or(state.total_layers_hint);
        let (_, coverage_ratio) = layer_coverage(&peers, total_layers);
        coverage_ratio >= 1.0
            || peers
                .iter()
                .any(|p| p.execution_mode == ExecutionMode::WholeModelToken)
    };
    let (status_code, status_label) = if ready {
        (axum::http::StatusCode::OK, "ready")
    } else {
        (axum::http::StatusCode::SERVICE_UNAVAILABLE, "warming_up")
    };
    (
        status_code,
        Json(json!({
            "status": status_label,
            "ready": ready,
        })),
    )
        .into_response()
}

pub(super) async fn models(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    headers: HeaderMap,
) -> Response {
    let peer_addr = connect_info.map(|Extension(c)| c.0);
    if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, false).await {
        return *resp;
    }
    let data: Vec<Value> = available_model_ids(&state)
        .into_iter()
        .map(|id| json!({"id": id, "object": "model", "owned_by": "harmony"}))
        .collect();
    Json(json!({"object": "list", "data": data})).into_response()
}

pub(crate) fn aggregate_cluster_kv(
    local: KvMemoryStats,
    local_mode: KvQuantMode,
    peers: &[PeerInfo],
) -> (String, f64, u64) {
    let mut total_stored = local.stored_bytes;
    let mut total_fp16 = local.fp16_equivalent_bytes;
    let mut fallback_saved = 0u64;
    let mut fallback_weighted_stored = 0.0f64;
    let mut fallback_weighted_fp16 = 0.0f64;
    let mut has_turboquant = local_mode == KvQuantMode::TurboQuant;
    let mut has_fp16 = local_mode == KvQuantMode::Fp16;

    for peer in peers.iter().filter(|p| !p.provisional) {
        if peer.load.kv_fp16_equiv_bytes > 0 || peer.load.kv_compressed_bytes > 0 {
            total_stored = total_stored.saturating_add(peer.load.kv_compressed_bytes);
            total_fp16 = total_fp16.saturating_add(peer.load.kv_fp16_equiv_bytes);
        } else if peer.load.kv_saved_bytes > 0 {
            fallback_saved = fallback_saved.saturating_add(peer.load.kv_saved_bytes);
            if peer.load.kv_compression_ratio > 1.01 {
                let r = f64::from(peer.load.kv_compression_ratio);
                let s = (peer.load.kv_saved_bytes as f64) / (r - 1.0);
                fallback_weighted_stored += s;
                fallback_weighted_fp16 += s * r;
            }
        }
        match peer.load.kv_quant_mode {
            KvQuantMode::TurboQuant => has_turboquant = true,
            KvQuantMode::Fp16 => has_fp16 = true,
            KvQuantMode::Auto if peer.load.kv_compression_ratio > 1.2 => has_turboquant = true,
            KvQuantMode::Auto => {}
        }
    }

    let mode = if has_turboquant {
        "turboquant"
    } else if has_fp16 {
        "fp16"
    } else {
        local_mode.as_str()
    };

    if total_stored > 0 && total_fp16 >= total_stored {
        (
            mode.to_string(),
            (total_fp16 as f64) / (total_stored as f64),
            total_fp16.saturating_sub(total_stored),
        )
    } else if fallback_weighted_stored > 0.0 {
        (
            mode.to_string(),
            fallback_weighted_fp16 / fallback_weighted_stored,
            fallback_saved,
        )
    } else {
        (
            mode.to_string(),
            local.compression_ratio(),
            local.saved_bytes(),
        )
    }
}

fn is_local_or_wildcard_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => v4.is_unspecified() || v4.is_loopback(),
        std::net::IpAddr::V6(v6) => {
            v6.is_unspecified()
                || v6.is_loopback()
                || v6
                    .to_ipv4_mapped()
                    .is_some_and(|v4| v4.is_unspecified() || v4.is_loopback())
        }
    }
}

pub(super) fn extract_host_ip(listen_addr: &str) -> String {
    let trimmed = listen_addr.trim();
    if let Ok(addr) = trimmed.parse::<std::net::SocketAddr>() {
        let ip = addr.ip();
        return if is_local_or_wildcard_ip(ip) {
            "127.0.0.1".to_string()
        } else {
            ip.to_string()
        };
    }

    let host_part = if let Some(rest) = trimmed.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else if let Ok(ip) = trimmed.parse::<std::net::IpAddr>() {
        return if is_local_or_wildcard_ip(ip) {
            "127.0.0.1".to_string()
        } else {
            ip.to_string()
        };
    } else {
        trimmed.split(':').next().unwrap_or("")
    };

    if host_part.is_empty() {
        return "unknown".to_string();
    }
    if let Ok(ip) = host_part.parse::<std::net::IpAddr>() {
        return if is_local_or_wildcard_ip(ip) {
            "127.0.0.1".to_string()
        } else {
            ip.to_string()
        };
    }
    if host_part.eq_ignore_ascii_case("localhost") {
        "127.0.0.1".to_string()
    } else {
        host_part.to_string()
    }
}

fn health_state_label(state: PeerHealthState) -> &'static str {
    match state {
        PeerHealthState::Healthy => "HEALTHY",
        PeerHealthState::Degraded => "DEGRADED",
        PeerHealthState::Quarantined => "QUARANTINED",
    }
}

fn cluster_rag_counts(state: &HttpApiState, infos: &[PeerInfo]) -> (u64, u64, u64) {
    let mut silos = 0u64;
    let mut docs = 0u64;
    let mut chunks = 0u64;
    let mut local_info_knowledge = None;
    for info in infos.iter().filter(|i| !i.provisional) {
        if info.capability.peer_id == state.local_peer_id {
            local_info_knowledge = info.knowledge.as_ref();
            continue;
        }
        if let Some(k) = &info.knowledge {
            if k.num_chunks > 0 || k.num_documents > 0 {
                silos += 1;
                chunks += u64::from(k.num_chunks);
                docs += u64::from(k.num_documents);
            }
        }
    }
    if let Some(local) = &state.knowledge {
        let local_chunks = local.len() as u64;
        let local_docs = local.total_documents() as u64;
        if local_chunks > 0 || local_docs > 0 {
            silos += 1;
            chunks += local_chunks;
            docs += local_docs;
        }
    } else if let Some(k) = local_info_knowledge {
        if k.num_chunks > 0 || k.num_documents > 0 {
            silos += 1;
            chunks += u64::from(k.num_chunks);
            docs += u64::from(k.num_documents);
        }
    }
    (silos, docs, chunks)
}

fn effective_cluster_kv(
    state: &HttpApiState,
    local: KvMemoryStats,
    infos: &[PeerInfo],
) -> (String, f64, u64) {
    let (mut mode, mut ratio, mut saved) =
        aggregate_cluster_kv(local, state.client_cfg.kv_quant, infos);
    if saved == 0 {
        if let Some((stored, fp16)) = state.net.registry().gateway_kv_snapshot() {
            if stored > 0 && fp16 >= stored {
                ratio = (fp16 as f64) / (stored as f64);
                saved = fp16.saturating_sub(stored);
                if ratio > 1.2 && mode == "auto" {
                    mode = "turboquant".to_string();
                }
            }
        }
    }
    (mode, ratio, saved)
}

pub(super) async fn status(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    uri: axum::http::Uri,
    headers: HeaderMap,
) -> Response {
    let format = format_from_uri(&uri);
    if should_serve_dashboard(&headers, format.as_deref()) {
        return dashboard().await.into_response();
    }
    let peer_addr = connect_info.map(|Extension(c)| c.0);
    if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, false).await {
        return *resp;
    }

    let reg = state.net.registry();
    let coord_snap = reg.coordinator_snapshot();
    let peers = reg.registered();
    let infos: Vec<PeerInfo> = reg.infos().into_iter().filter(|i| !i.provisional).collect();
    let known_peers = peers.len();
    let inferred_total = infer_total_layers(&peers).ok().flatten();
    let total_layers = inferred_total.or(state.total_layers_hint);
    let verified_tokens_total = peers
        .iter()
        .map(|p| reg.verified_tokens(&p.peer_id).unwrap_or(0))
        .sum::<u64>();
    let tokens_per_second = state.update_tokens_per_second(verified_tokens_total).await;
    let local_sessions = if let Some(handler) = &state.local_handler {
        handler.active_sessions().await as u64
    } else {
        0
    };
    let worker_sessions = infos
        .iter()
        .map(|i| u64::from(i.load.active_sessions))
        .max()
        .unwrap_or(0);
    let active_kv_sessions = local_sessions.max(worker_sessions);
    let requests_total = state.requests_total.load(Ordering::Relaxed);
    let failovers_total = state.failovers_total.load(Ordering::Relaxed);

    let mut peer_details: Vec<Value> = infos
        .iter()
        .map(|info| {
            let p = &info.capability;
            let layer_count = p.layer_range.end.saturating_sub(p.layer_range.start);
            let health = reg.peer_health_state(&p.peer_id);
            let rep = reg.reputation_of(&p.peer_id);
            let audit_rate =
                rep.recommended_audit_rate(state.client_cfg.audit_min_sample_rate, 1000);
            let forward_steps = reg.forward_steps(&p.peer_id);
            let verified_tokens = reg.verified_tokens(&p.peer_id).unwrap_or(0);
            let queue_depth = reg.effective_queue_depth(&p.peer_id);
            let kv_ratio = if info.load.kv_compressed_bytes > 0
                && info.load.kv_fp16_equiv_bytes >= info.load.kv_compressed_bytes
            {
                (info.load.kv_fp16_equiv_bytes as f64) / (info.load.kv_compressed_bytes as f64)
            } else {
                f64::from(info.load.kv_compression_ratio).max(1.0)
            };
            let extracted_host = extract_host_ip(&p.listen_addr);
            let host_ip = if extracted_host == "unknown" && p.peer_id == state.local_peer_id {
                "127.0.0.1".to_string()
            } else {
                extracted_host
            };
            let path_snap = state.net.peer_path_snapshot(&p.peer_id);
            let (offload_h2d_ms, ram_offloaded_layers, outbound_wire_dtype, inbound_wire_dtype) =
                state
                    .stage_telemetry_totals
                    .lock()
                    .ok()
                    .and_then(|totals| {
                        totals.iter().find(|((pid, _), _)| pid == &p.peer_id).map(
                            |(_, t)| {
                                (
                                    t.offload_h2d_ms,
                                    t.ram_offloaded_layers,
                                    t.outbound_wire_dtype.clone(),
                                    t.inbound_wire_dtype.clone(),
                                )
                            },
                        )
                    })
                    .unwrap_or((0.0, 0, None, None));
            let mut entry = json!({
                "peer_id": p.peer_id,
                "is_local": p.peer_id == state.local_peer_id,
                "listen_addr": p.listen_addr,
                "host_ip": host_ip,
                "role": format!("{:?}", info.role),
                "health_status": health_state_label(health),
                "layer_range": {"start": p.layer_range.start, "end": p.layer_range.end},
                "rtt_ms": info.rtt_ms,
                "retransmits": path_snap.map_or(0, |s| s.lost_packets),
                "loss_rate": path_snap.map_or(0.0, |s| s.loss_rate),
                "effective_mtu": path_snap.map_or(0, |s| s.current_mtu),
                "offload_h2d_ms": offload_h2d_ms,
                "ram_offloaded_layers": ram_offloaded_layers,
                "forward_steps": forward_steps,
                "forwarded_tokens": rep.forwarded_tokens,
                "verified_tokens": verified_tokens,
                "active_sessions": info.load.active_sessions,
                "queue_depth": queue_depth,
                "cpu_load_pct": info.load.cpu_load_pct,
                "ram_used_mb": info.load.ram_used_mb,
                "kv_quant_mode": info.load.kv_quant_mode.as_str(),
                "kv_compression_ratio": kv_ratio,
                "kv_saved_bytes": info.load.kv_saved_bytes,
                "audit_rate": audit_rate,
                "rag_documents": info.knowledge.as_ref().map_or(0, |k| k.num_documents),
                "rag_chunks": info.knowledge.as_ref().map_or(0, |k| k.num_chunks),
                "layer_count": layer_count,
                "execution_mode": execution_mode_label(p.execution_mode),
                "token_input": p.token_input,
                "quantization_capable": p.quantization_capable,
                "available_ram_mb": p.available_ram_mb,
                "available_vram_mb": p.available_vram_mb,
                "compute_score": p.compute_score,
                "uptime_pct": p.uptime_pct,
                "answers_subqueries": p.answers_subqueries,
                "vocab_fingerprint": p.vocab_fingerprint,
                "total_layers": p.total_layers,
                "advertised_models": p.advertised_models,
                "specialization": format!("{:?}", p.specialization),
                "advertised_adapters": p.advertised_adapters.iter().map(|a| &a.adapter_id).collect::<Vec<_>>(),
            });
            if let Some(obj) = entry.as_object_mut() {
                obj.insert("process_rss_mb".to_string(), json!(info.load.process_rss_mb));
                obj.insert("process_commit_mb".to_string(), json!(info.load.process_commit_mb));
                obj.insert("host_ram_used_mb".to_string(), json!(info.load.host_ram_used_mb));
                obj.insert("outbound_wire_dtype".to_string(), json!(outbound_wire_dtype));
                obj.insert("inbound_wire_dtype".to_string(), json!(inbound_wire_dtype));
                obj.insert("build_sha".to_string(), json!(p.build_sha));
                obj.insert("compiled_backends".to_string(), json!(p.compiled_backends));
                let assign = coord_snap.assignments.get(&p.peer_id);
                let hw = coord_snap.hardware.get(&p.peer_id);
                let link_rtt = coord_snap.rtt_ms.get(&p.peer_id).copied();
                obj.insert(
                    "assignment_mode".to_string(),
                    json!(assign.map(|a| a.mode.as_str())),
                );
                obj.insert(
                    "assigned_range".to_string(),
                    json!(assign
                        .and_then(|a| a.range)
                        .map(|r| json!({"start": r.start, "end": r.end}))),
                );
                obj.insert("gpu_name".to_string(), json!(hw.and_then(|h| h.gpu_name.clone())));
                obj.insert("gpu_ordinal".to_string(), json!(hw.and_then(|h| h.gpu_ordinal)));
                obj.insert(
                    "recommended_spillover".to_string(),
                    json!(assign.map(|a| a.recommended_spillover.as_str())),
                );
                obj.insert(
                    "recommended_ram_offload_mb".to_string(),
                    json!(assign.map(|a| a.recommended_ram_offload_mb)),
                );
                obj.insert(
                    "standby_reason".to_string(),
                    json!(assign.and_then(|a| a.standby_reason.clone())),
                );
                obj.insert(
                    "standby_reason_code".to_string(),
                    json!(assign.and_then(|a| a.standby_reason_code.map(|r| r.as_str()))),
                );
                obj.insert(
                    "host_ram_total_mb".to_string(),
                    json!(hw.map(|h| h.ram_total_mb)),
                );
                obj.insert("link_rtt_ms".to_string(), json!(link_rtt.or_else(|| info.rtt_ms.map(|v| v as f32))));
            }
            entry
        })
        .collect();

    for q_id in reg.quarantined_peers() {
        if !infos.iter().any(|i| i.capability.peer_id == q_id) {
            let mut q_entry = json!({
                "peer_id": q_id,
                "is_local": false,
                "listen_addr": "",
                "host_ip": "quarantined",
                "role": "Quarantined",
                "health_status": "QUARANTINED",
                "layer_range": {"start": 0, "end": 0},
                "rtt_ms": Value::Null,
                "forward_steps": 0,
                "forwarded_tokens": 0,
                "verified_tokens": 0,
                "active_sessions": 0,
                "queue_depth": 0,
                "cpu_load_pct": 0.0,
                "ram_used_mb": 0,
                "kv_quant_mode": "auto",
                "kv_compression_ratio": 1.0,
                "kv_saved_bytes": 0,
                "audit_rate": 1.0,
                "rag_documents": 0,
                "rag_chunks": 0,
                "layer_count": 0,
                "execution_mode": "TensorSlice",
                "token_input": false,
                "quantization_capable": false,
                "available_ram_mb": 0,
                "available_vram_mb": 0,
                "compute_score": 0.0,
                "uptime_pct": 0.0,
                "answers_subqueries": false,
                "vocab_fingerprint": 0,
                "total_layers": Value::Null,
                "advertised_models": [],
                "specialization": "Balanced",
                "advertised_adapters": [],
                "build_sha": Value::Null,
                "compiled_backends": [],
            });
            if let Some(obj) = q_entry.as_object_mut() {
                obj.insert("process_rss_mb".to_string(), json!(0));
                obj.insert("process_commit_mb".to_string(), json!(0));
                obj.insert("host_ram_used_mb".to_string(), json!(0));
                obj.insert("host_ram_total_mb".to_string(), Value::Null);
                obj.insert("standby_reason_code".to_string(), Value::Null);
                obj.insert("outbound_wire_dtype".to_string(), Value::Null);
                obj.insert("inbound_wire_dtype".to_string(), Value::Null);
            }
            peer_details.push(q_entry);
        }
    }

    let (covered_layers, coverage_ratio) = layer_coverage(&peers, total_layers);
    let local_kv: KvMemoryStats = if let Some(handler) = &state.local_handler {
        handler.kv_memory_stats().await
    } else {
        KvMemoryStats::default()
    };
    let (kv_quant_mode, kv_compression_ratio, kv_saved_bytes) =
        effective_cluster_kv(&state, local_kv, &infos);
    let stages: Vec<Value> = reg
        .stage_health_snapshot(total_layers.unwrap_or(0))
        .into_iter()
        .map(|s| {
            json!({
                "stage_index": s.stage_index,
                "peer_id": s.peer_id,
                "listen_addr": s.listen_addr,
                "layer_range": s.layer_range,
                "status": health_state_label(s.status),
                "rtt_ms": s.rtt_ms,
                "forward_steps": s.forward_steps,
                "verified_tokens": s.verified_tokens,
                "forwarded_tokens": s.forwarded_tokens,
                "active_sessions": s.active_sessions,
                "queue_depth": s.queue_depth,
            })
        })
        .collect();
    let (rag_silos, indexed_documents, indexed_chunks) = cluster_rag_counts(&state, &infos);
    let allowed_peers_count = reg.allowed_peers().map_or(0, |s| s.len());
    let local_model = state.net.local_record().map(|record| {
        json!({
            "execution_mode": execution_mode_label(record.capability.execution_mode),
            "advertised_models": record.capability.advertised_models,
            "total_layers": record.capability.total_layers,
            "vocab_fingerprint": record.capability.vocab_fingerprint,
            "token_input": record.capability.token_input,
        })
    });

    let model_ids = available_model_ids(&state);
    let adapters = available_adapter_ids(&state);
    let cache_hit = state
        .last_cache_hit
        .lock()
        .map(|g| *g)
        .unwrap_or_default()
        .as_str();
    let early_exit_layer = state.last_early_exit_layer.lock().ok().and_then(|g| *g);
    let active_adapter = state
        .last_active_adapter
        .lock()
        .ok()
        .and_then(|g| g.clone());
    let rag_route_peers = state
        .last_rag_route_peers
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    let queue_tier = state
        .last_queue_tier
        .lock()
        .map(|g| *g)
        .unwrap_or_default()
        .as_str();

    let api_auth_enabled = state.has_api_key();
    let (masked_token, token_last4) = match state.current_api_key() {
        Some(key) => {
            let (masked, last4) = mask_secret_last4(&key);
            (Some(masked), Some(last4))
        }
        None => (None, None),
    };
    let (masked_cluster_secret, cluster_secret_last4) = match state.current_cluster_secret() {
        Some(secret) => {
            let (masked, last4) = mask_secret_last4(&secret);
            (Some(masked), Some(last4))
        }
        None => (None, None),
    };
    let credentials_revealed = if api_auth_enabled || state.has_cluster_secret() {
        load_credentials_revealed(&state.data_dir).unwrap_or(true)
    } else {
        true
    };
    let pending_ui_reveal = state.pending_ui_reveal.load(Ordering::SeqCst);

    let cache_hits_total = json!({
        "exact": state.cache_hits_exact.load(Ordering::Relaxed),
        "semantic": state.cache_hits_semantic.load(Ordering::Relaxed),
        "none": state.cache_hits_none.load(Ordering::Relaxed),
    });
    let credentials = json!({
        "api_auth_enabled": api_auth_enabled,
        "masked_token": masked_token,
        "token_last4": token_last4,
        "masked_cluster_secret": masked_cluster_secret,
        "cluster_secret_last4": cluster_secret_last4,
        "credentials_revealed": credentials_revealed,
        "pending_ui_reveal": pending_ui_reveal,
        "peer_id": state.local_peer_id,
        "join_host": state.join_host(),
        "has_cluster_secret": state.has_cluster_secret(),
        "gateway_url": build_http_base_url_with_tls(&state.http_listen_addr, state.http_tls_enabled),
    });

    let wire_snap = state.net.transport().wire_telemetry();
    let mut payload = json!({
        "peer_id": state.local_peer_id,
        "known_peers": known_peers,
        "mesh_peers": state.net.mesh_peers().len(),
        "model_count": model_ids.len(),
        "total_layers": total_layers,
        "models": model_ids,
        "verified_tokens_total": verified_tokens_total,
        "requests_total": requests_total,
        "failovers_total": failovers_total,
        "active_kv_sessions": active_kv_sessions,
        "tokens_per_second": tokens_per_second,
        "kv_quant_mode": kv_quant_mode,
        "kv_compression_ratio": kv_compression_ratio,
        "kv_saved_bytes": kv_saved_bytes,
        "activation_wire": {
            "bytes_sent_raw": wire_snap.bytes_sent_raw,
            "bytes_sent_wire": wire_snap.bytes_sent_wire,
            "frames_int8": wire_snap.frames_int8,
            "frames_fp16": wire_snap.frames_fp16,
            "wire_quant_mode": state.client_cfg.wire_quant_mode.as_str(),
        },
        "cache_hit": cache_hit,
        "cache_hits_total": cache_hits_total,
        "early_exit_layer": early_exit_layer,
        "early_exits_total": state.early_exits_total.load(Ordering::Relaxed),
        "active_adapter": active_adapter,
        "available_adapters": adapters,
        "rag_route_peers": rag_route_peers,
        "rag_silos": rag_silos,
        "indexed_documents": indexed_documents,
        "indexed_chunks": indexed_chunks,
        "rag_route_top_peers": state.rag_route_top_peers,
        "rag_max_context_tokens": state.rag_max_context_tokens,
        "cluster_auth_enabled": state.net.has_admission_control(),
        "api_auth_enabled": api_auth_enabled,
        "http_tls_enabled": state.http_tls_enabled,
        "air_gapped": state.air_gapped,
        "credentials": credentials,
        "allowed_peers_count": allowed_peers_count,
        "audit_rate": state.client_cfg.audit_rate,
        "queue_tier": queue_tier,
        "status_generated_unix_ms": unix_now() * 1000,
        "layer_coverage": {
            "covered_layers": covered_layers,
            "coverage_ratio": coverage_ratio,
        },
        "stages": stages,
        "local_model": local_model,
        "peers": peer_details,
    });
    if let Some(obj) = payload.as_object_mut() {
        obj.insert(
            "gateway_boot_id".to_string(),
            json!(coord_snap.gateway_boot_id),
        );
        obj.insert("plan_epoch".to_string(), json!(coord_snap.plan_epoch));
        obj.insert(
            "planner_state".to_string(),
            json!(coord_snap.planner_state.as_str()),
        );
        obj.insert(
            "planner_objective".to_string(),
            json!(coord_snap.objective.as_str()),
        );
        obj.insert(
            "overlapping_layer_count".to_string(),
            json!(coord_snap.overlapping_layer_count),
        );
        obj.insert(
            "layer_overlaps".to_string(),
            json!(coord_snap.layer_overlaps),
        );
        obj.insert("layer_gaps".to_string(), json!(coord_snap.layer_gaps));
    }
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("build_sha".to_string(), json!(crate::cli::HARMONY_GIT_SHA));
        obj.insert(
            "compiled_backends".to_string(),
            json!(crate::cli::compiled_backends_list()),
        );
    }
    Json(payload).into_response()
}
fn execution_mode_label(mode: ExecutionMode) -> &'static str {
    match mode {
        ExecutionMode::TensorSlice => "TensorSlice",
        ExecutionMode::WholeModelToken => "WholeModelToken",
    }
}

fn layer_coverage(peers: &[PeerCapability], total_layers: Option<u16>) -> (u16, f64) {
    let Some(total) = total_layers.filter(|v| *v > 0) else {
        return (0, 0.0);
    };
    let mut covered = vec![false; total as usize];
    for peer in peers {
        if peer.execution_mode != ExecutionMode::TensorSlice {
            continue;
        }
        let start = peer.layer_range.start.min(total) as usize;
        let end = peer.layer_range.end.min(total) as usize;
        for slot in covered.iter_mut().take(end).skip(start) {
            *slot = true;
        }
    }
    let covered_layers = covered.into_iter().filter(|v| *v).count() as u16;
    (covered_layers, f64::from(covered_layers) / f64::from(total))
}

fn prometheus_escape(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            _ => escaped.push(ch),
        }
    }
    escaped
}

pub(super) async fn metrics(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    uri: axum::http::Uri,
    headers: HeaderMap,
) -> Response {
    let format = format_from_uri(&uri);
    if should_serve_dashboard(&headers, format.as_deref()) {
        return dashboard().await.into_response();
    }
    let peer_addr = connect_info.map(|Extension(c)| c.0);
    if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, false).await {
        return *resp;
    }

    let reg = state.net.registry();
    let peers = reg.registered();
    let infos: Vec<PeerInfo> = reg.infos().into_iter().filter(|i| !i.provisional).collect();
    let active_peers = peers.len() as u64;
    let verified_tokens_total = peers
        .iter()
        .map(|p| reg.verified_tokens(&p.peer_id).unwrap_or(0))
        .sum::<u64>();
    let local_sessions = if let Some(handler) = &state.local_handler {
        handler.active_sessions().await as u64
    } else {
        0
    };
    let worker_sessions = infos
        .iter()
        .map(|i| u64::from(i.load.active_sessions))
        .max()
        .unwrap_or(0);
    let active_kv_sessions = local_sessions.max(worker_sessions);
    let local_kv: KvMemoryStats = if let Some(handler) = &state.local_handler {
        handler.kv_memory_stats().await
    } else {
        KvMemoryStats::default()
    };
    let (_, kv_compression_ratio, kv_saved_bytes) = effective_cluster_kv(&state, local_kv, &infos);
    let (rag_silos, indexed_documents, indexed_chunks) = cluster_rag_counts(&state, &infos);
    let tokens_per_second = state.update_tokens_per_second(verified_tokens_total).await;
    let requests_total = state.requests_total.load(Ordering::Relaxed);
    let failovers_total = state.failovers_total.load(Ordering::Relaxed);
    let inferred_total_layers = infer_total_layers(&peers)
        .ok()
        .flatten()
        .or(state.total_layers_hint)
        .unwrap_or(0);
    let stages = reg.stage_health_snapshot(inferred_total_layers);

    let mut out = String::new();
    out.push_str("# HELP harmony_active_peers Number of healthy registered peers.\n");
    out.push_str("# TYPE harmony_active_peers gauge\n");
    out.push_str(&format!("harmony_active_peers {active_peers}\n"));

    out.push_str(
        "# HELP harmony_verified_tokens_total Cumulative verified tokens credited across peers.\n",
    );
    out.push_str("# TYPE harmony_verified_tokens_total counter\n");
    out.push_str(&format!(
        "harmony_verified_tokens_total {verified_tokens_total}\n"
    ));

    out.push_str("# HELP harmony_active_kv_sessions Active KV cache sessions on this node.\n");
    out.push_str("# TYPE harmony_active_kv_sessions gauge\n");
    out.push_str(&format!(
        "harmony_active_kv_sessions {active_kv_sessions}\n"
    ));

    out.push_str(
        "# HELP harmony_tokens_per_second Rolling decoded throughput from verified token deltas.\n",
    );
    out.push_str("# TYPE harmony_tokens_per_second gauge\n");
    out.push_str(&format!(
        "harmony_tokens_per_second {:.6}\n",
        tokens_per_second
    ));

    out.push_str("# HELP harmony_peer_rtt_ms Latest measured RTT per peer in milliseconds.\n");
    out.push_str("# TYPE harmony_peer_rtt_ms gauge\n");
    for peer in &peers {
        if let Some(rtt_ms) = state.net.registry().rtt_ms(&peer.peer_id) {
            out.push_str(&format!(
                "harmony_peer_rtt_ms{{peer_id=\"{}\"}} {:.3}\n",
                prometheus_escape(&peer.peer_id),
                rtt_ms
            ));
        }
    }

    out.push_str("# HELP harmony_peer_loss_rate Latest QUIC packet-loss rate per peer (0..1).\n");
    out.push_str("# TYPE harmony_peer_loss_rate gauge\n");
    for peer in &peers {
        let loss_rate = state
            .net
            .peer_path_snapshot(&peer.peer_id)
            .map_or(0.0, |s| s.loss_rate);
        out.push_str(&format!(
            "harmony_peer_loss_rate{{peer_id=\"{}\"}} {:.6}\n",
            prometheus_escape(&peer.peer_id),
            loss_rate
        ));
    }

    out.push_str(
        "# HELP harmony_peer_retransmits_total Cumulative QUIC lost/retransmitted packets per peer.\n",
    );
    out.push_str("# TYPE harmony_peer_retransmits_total counter\n");
    for peer in &peers {
        let retransmits = state
            .net
            .peer_path_snapshot(&peer.peer_id)
            .map_or(0, |s| s.lost_packets);
        out.push_str(&format!(
            "harmony_peer_retransmits_total{{peer_id=\"{}\"}} {}\n",
            prometheus_escape(&peer.peer_id),
            retransmits
        ));
    }

    out.push_str("# HELP harmony_peer_effective_mtu Latest QUIC path effective MTU per peer.\n");
    out.push_str("# TYPE harmony_peer_effective_mtu gauge\n");
    for peer in &peers {
        let effective_mtu = state
            .net
            .peer_path_snapshot(&peer.peer_id)
            .map_or(0, |s| s.current_mtu);
        out.push_str(&format!(
            "harmony_peer_effective_mtu{{peer_id=\"{}\"}} {}\n",
            prometheus_escape(&peer.peer_id),
            effective_mtu
        ));
    }

    out.push_str(
        "# HELP harmony_requests_total Total authorized OpenAI-compatible API requests.\n",
    );
    out.push_str("# TYPE harmony_requests_total counter\n");
    out.push_str(&format!("harmony_requests_total {requests_total}\n"));

    out.push_str(
        "# HELP harmony_failovers_total Total failover events observed by chat generation calls.\n",
    );
    out.push_str("# TYPE harmony_failovers_total counter\n");
    out.push_str(&format!("harmony_failovers_total {failovers_total}\n"));

    out.push_str(
        "# HELP harmony_total_layers Inferred total model layers for active tensor pipeline.\n",
    );
    out.push_str("# TYPE harmony_total_layers gauge\n");
    out.push_str(&format!("harmony_total_layers {inferred_total_layers}\n"));

    out.push_str("# HELP harmony_model_info Local gateway model identifiers.\n");
    out.push_str("# TYPE harmony_model_info gauge\n");
    for model in available_model_ids(&state) {
        out.push_str(&format!(
            "harmony_model_info{{model_id=\"{}\"}} 1\n",
            prometheus_escape(&model)
        ));
    }

    out.push_str(
        "# HELP harmony_kv_compression_ratio Effective KV cache compression ratio relative to FP16.\n",
    );
    out.push_str("# TYPE harmony_kv_compression_ratio gauge\n");
    out.push_str(&format!(
        "harmony_kv_compression_ratio {:.4}\n",
        kv_compression_ratio
    ));

    out.push_str(
        "# HELP harmony_kv_saved_bytes Cumulative KV cache RAM bytes saved via TurboQuant compression.\n",
    );
    out.push_str("# TYPE harmony_kv_saved_bytes gauge\n");
    out.push_str(&format!("harmony_kv_saved_bytes {}\n", kv_saved_bytes));

    out.push_str(
        "# HELP harmony_cache_hits_total Gateway response lookups partitioned by cache tier.\n",
    );
    out.push_str("# TYPE harmony_cache_hits_total counter\n");
    out.push_str(&format!(
        "harmony_cache_hits_total{{tier=\"exact\"}} {}\n",
        state.cache_hits_exact.load(Ordering::Relaxed)
    ));
    out.push_str(&format!(
        "harmony_cache_hits_total{{tier=\"semantic\"}} {}\n",
        state.cache_hits_semantic.load(Ordering::Relaxed)
    ));
    out.push_str(&format!(
        "harmony_cache_hits_total{{tier=\"none\"}} {}\n",
        state.cache_hits_none.load(Ordering::Relaxed)
    ));

    out.push_str(
        "# HELP harmony_early_exits_total Cumulative tokens committed via confidence-gated early exit.\n",
    );
    out.push_str("# TYPE harmony_early_exits_total counter\n");
    out.push_str(&format!(
        "harmony_early_exits_total {}\n",
        state.early_exits_total.load(Ordering::Relaxed)
    ));

    let last_exit_layer = state
        .last_early_exit_layer
        .lock()
        .ok()
        .and_then(|g| *g)
        .unwrap_or(0);
    out.push_str(
        "# HELP harmony_last_early_exit_layer Most recent stage-boundary early-exit layer (0 when none).\n",
    );
    out.push_str("# TYPE harmony_last_early_exit_layer gauge\n");
    out.push_str(&format!(
        "harmony_last_early_exit_layer {last_exit_layer}\n"
    ));

    out.push_str("# HELP harmony_adapter_info Advertised hot-swappable LoRA / DoRA adapters.\n");
    out.push_str("# TYPE harmony_adapter_info gauge\n");
    for adapter in available_adapter_ids(&state) {
        out.push_str(&format!(
            "harmony_adapter_info{{adapter_id=\"{}\"}} 1\n",
            prometheus_escape(&adapter)
        ));
    }

    let rag_route_count = state
        .last_rag_route_peers
        .lock()
        .map(|g| g.len())
        .unwrap_or(0);
    out.push_str(
        "# HELP harmony_rag_route_peers_count Number of federated silos selected in the latest RAGRoute lookup.\n",
    );
    out.push_str("# TYPE harmony_rag_route_peers_count gauge\n");
    out.push_str(&format!(
        "harmony_rag_route_peers_count {rag_route_count}\n"
    ));

    out.push_str(
        "# HELP harmony_queue_requests_total Gateway requests admitted per tit-for-tat queue tier.\n",
    );
    out.push_str("# TYPE harmony_queue_requests_total counter\n");
    out.push_str(&format!(
        "harmony_queue_requests_total{{queue_tier=\"contributor\"}} {}\n",
        state.queue_requests_contributor.load(Ordering::Relaxed)
    ));
    out.push_str(&format!(
        "harmony_queue_requests_total{{queue_tier=\"consumer\"}} {}\n",
        state.queue_requests_consumer.load(Ordering::Relaxed)
    ));

    out.push_str(
        "# HELP harmony_stage_forward_steps_total Cumulative forward passes executed per pipeline stage.\n",
    );
    out.push_str("# TYPE harmony_stage_forward_steps_total counter\n");
    for stage in &stages {
        let lr = format!("[{}..{})", stage.layer_range.start, stage.layer_range.end);
        out.push_str(&format!(
            "harmony_stage_forward_steps_total{{peer_id=\"{}\",layer_range=\"{}\"}} {}\n",
            prometheus_escape(&stage.peer_id),
            prometheus_escape(&lr),
            stage.forward_steps
        ));
    }

    out.push_str("# HELP harmony_rag_silos Active federated RAG knowledge silos.\n");
    out.push_str("# TYPE harmony_rag_silos gauge\n");
    out.push_str(&format!("harmony_rag_silos {rag_silos}\n"));

    out.push_str(
        "# HELP harmony_rag_indexed_documents Total deduplicated documents indexed across silos.\n",
    );
    out.push_str("# TYPE harmony_rag_indexed_documents gauge\n");
    out.push_str(&format!(
        "harmony_rag_indexed_documents {indexed_documents}\n"
    ));

    out.push_str(
        "# HELP harmony_rag_indexed_chunks Total indexed knowledge chunks across silos.\n",
    );
    out.push_str("# TYPE harmony_rag_indexed_chunks gauge\n");
    out.push_str(&format!("harmony_rag_indexed_chunks {indexed_chunks}\n"));

    let wire_snap = state.net.transport().wire_telemetry();
    out.push_str(
        "# HELP harmony_aswt_bytes_sent_raw_total FP16-equivalent baseline bytes of outbound ASWT activation payloads.\n",
    );
    out.push_str("# TYPE harmony_aswt_bytes_sent_raw_total counter\n");
    out.push_str(&format!(
        "harmony_aswt_bytes_sent_raw_total {}\n",
        wire_snap.bytes_sent_raw
    ));
    out.push_str(
        "# HELP harmony_aswt_bytes_sent_wire_total Actual wire bytes sent in outbound ASWT activation payloads.\n",
    );
    out.push_str("# TYPE harmony_aswt_bytes_sent_wire_total counter\n");
    out.push_str(&format!(
        "harmony_aswt_bytes_sent_wire_total {}\n",
        wire_snap.bytes_sent_wire
    ));
    out.push_str(
        "# HELP harmony_aswt_frames_int8_total Outbound ASWT activation frames encoded with Int8PerToken.\n",
    );
    out.push_str("# TYPE harmony_aswt_frames_int8_total counter\n");
    out.push_str(&format!(
        "harmony_aswt_frames_int8_total {}\n",
        wire_snap.frames_int8
    ));
    out.push_str(
        "# HELP harmony_aswt_frames_fp16_total Outbound ASWT activation frames encoded with Fp16.\n",
    );
    out.push_str("# TYPE harmony_aswt_frames_fp16_total counter\n");
    out.push_str(&format!(
        "harmony_aswt_frames_fp16_total {}\n",
        wire_snap.frames_fp16
    ));
    out.push_str(
        "# HELP harmony_aswt_fp16_fallbacks_total Outbound ASWT hops that fell back to Fp16 due to peer capability downgrade.\n",
    );
    out.push_str("# TYPE harmony_aswt_fp16_fallbacks_total counter\n");
    out.push_str(&format!(
        "harmony_aswt_fp16_fallbacks_total {}\n",
        wire_snap.fp16_fallbacks
    ));

    let mut stage_totals: std::collections::BTreeMap<(String, String), super::StageTelemetryTotal> =
        state
            .stage_telemetry_totals
            .lock()
            .map(|g| g.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();
    for stage in &stages {
        let lr = format!("[{}..{})", stage.layer_range.start, stage.layer_range.end);
        stage_totals.entry((stage.peer_id.clone(), lr)).or_default();
    }
    out.push_str(
        "# HELP harmony_stage_compute_seconds_total Cumulative stage compute latency in seconds.\n",
    );
    out.push_str("# TYPE harmony_stage_compute_seconds_total counter\n");
    for ((peer_id, lr), t) in &stage_totals {
        out.push_str(&format!(
            "harmony_stage_compute_seconds_total{{peer_id=\"{}\",layer_range=\"{}\"}} {:.6}\n",
            prometheus_escape(peer_id),
            prometheus_escape(lr),
            t.compute_secs
        ));
    }
    out.push_str(
        "# HELP harmony_stage_network_rtt_seconds_total Cumulative stage network transit RTT in seconds.\n",
    );
    out.push_str("# TYPE harmony_stage_network_rtt_seconds_total counter\n");
    for ((peer_id, lr), t) in &stage_totals {
        out.push_str(&format!(
            "harmony_stage_network_rtt_seconds_total{{peer_id=\"{}\",layer_range=\"{}\"}} {:.6}\n",
            prometheus_escape(peer_id),
            prometheus_escape(lr),
            t.net_secs
        ));
    }
    out.push_str(
        "# HELP harmony_ram_offloaded_layers Number of layers staged in host system RAM per stage.\n",
    );
    out.push_str("# TYPE harmony_ram_offloaded_layers gauge\n");
    for ((peer_id, lr), t) in &stage_totals {
        out.push_str(&format!(
            "harmony_ram_offloaded_layers{{peer_id=\"{}\",layer_range=\"{}\"}} {}\n",
            prometheus_escape(peer_id),
            prometheus_escape(lr),
            t.ram_offloaded_layers
        ));
    }
    let cross_host_hops = state.last_cross_host_hops.load(Ordering::Relaxed);
    out.push_str(
        "# HELP harmony_pipeline_cross_host_hops Cross-host worker transitions in the latest completed pipeline run.\n",
    );
    out.push_str("# TYPE harmony_pipeline_cross_host_hops gauge\n");
    out.push_str(&format!(
        "harmony_pipeline_cross_host_hops {cross_host_hops}\n"
    ));

    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        out,
    )
        .into_response()
}

fn parse_dashboard_format(format: Option<&str>) -> Option<bool> {
    let value = format?.trim().to_ascii_lowercase();
    match value.as_str() {
        "html" | "dashboard" => Some(true),
        "json" | "raw" | "prom" | "prometheus" | "text" => Some(false),
        _ => None,
    }
}

fn accepts_html(headers: &HeaderMap) -> bool {
    headers
        .get(axum::http::header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.to_ascii_lowercase().contains("text/html"))
        .unwrap_or(false)
}

fn should_serve_dashboard(headers: &HeaderMap, format: Option<&str>) -> bool {
    match parse_dashboard_format(format) {
        Some(force_html) => force_html,
        None => accepts_html(headers),
    }
}

fn format_from_uri(uri: &axum::http::Uri) -> Option<String> {
    let query = uri.query()?;
    for pair in query.split('&') {
        let mut parts = pair.splitn(2, '=');
        let key = parts.next().unwrap_or_default();
        let value = parts.next().unwrap_or_default();
        if key == "format" {
            return Some(value.to_string());
        }
    }
    None
}
