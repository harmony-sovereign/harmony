use super::super::tests::test_state;
use super::{get_swarm_recommend, post_swarm_profile};
use crate::orchestrator::model_catalog::WorkloadKind;
use crate::orchestrator::scanner::{ResourcePreset, SetupRecommendation};
use axum::body::{to_bytes, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, Uri};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_data_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir =
        std::env::temp_dir().join(format!("harmony-rec-{tag}-{}-{nanos}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[tokio::test]
async fn test_get_recommend_parses_query_and_rejects_unknown_params() {
    let dir = temp_data_dir("query");
    let state = test_state(None).await.with_onboarding_options(
        dir.clone(),
        vec!["huggingface".into()],
        "127.0.0.1:8787".into(),
    );

    let bad_workload = get_swarm_recommend(
        State(state.clone()),
        None,
        "/v1/swarm/recommend?workload=unknown"
            .parse::<Uri>()
            .unwrap(),
        HeaderMap::new(),
    )
    .await;
    assert_eq!(bad_workload.status(), StatusCode::BAD_REQUEST);

    let bad_preset = get_swarm_recommend(
        State(state.clone()),
        None,
        "/v1/swarm/recommend?workload=coding&preset=turbo"
            .parse::<Uri>()
            .unwrap(),
        HeaderMap::new(),
    )
    .await;
    assert_eq!(bad_preset.status(), StatusCode::BAD_REQUEST);

    let ok = get_swarm_recommend(
        State(state),
        None,
        "/v1/swarm/recommend?workload=security&preset=dedicated"
            .parse::<Uri>()
            .unwrap(),
        HeaderMap::new(),
    )
    .await;
    assert_eq!(ok.status(), StatusCode::OK);
    let body = to_bytes(ok.into_body(), usize::MAX).await.unwrap();
    let rec: SetupRecommendation = serde_json::from_slice(&body).unwrap();
    assert!(!rec.is_configured);
    assert_eq!(rec.workload, WorkloadKind::Security);
    assert_eq!(rec.preset, ResourcePreset::Dedicated);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_post_profile_validates_bounds_and_enforces_auth() {
    let dir = temp_data_dir("auth");
    let state = test_state(Some("secret-token".to_string()))
        .await
        .with_onboarding_options(
            dir.clone(),
            vec!["huggingface".into()],
            "127.0.0.1:8787".into(),
        );

    let unauth = get_swarm_recommend(
        State(state.clone()),
        None,
        "/v1/swarm/recommend".parse::<Uri>().unwrap(),
        HeaderMap::new(),
    )
    .await;
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    let mut headers = HeaderMap::new();
    headers.insert(
        axum::http::header::AUTHORIZATION,
        HeaderValue::from_static("Bearer secret-token"),
    );

    let bad_ram = post_swarm_profile(
        State(state.clone()),
        None,
        headers.clone(),
        Bytes::from(
            serde_json::to_vec(&serde_json::json!({
                "workload": "coding",
                "preset": "balanced",
                "selected_model_id": "qwen2.5-coder-7b",
                "contribute_ram_gb": 0.1,
                "contribute_vram_gb": 0.0,
                "rayon_num_threads": 4,
                "layers": "auto",
                "rag_max_context_tokens": 2048,
                "max_knowledge_gb": 5.0
            }))
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(bad_ram.status(), StatusCode::BAD_REQUEST);

    let bad_rag = post_swarm_profile(
        State(state.clone()),
        None,
        headers.clone(),
        Bytes::from(
            serde_json::to_vec(&serde_json::json!({
                "workload": "coding",
                "preset": "balanced",
                "selected_model_id": "qwen2.5-coder-7b",
                "contribute_ram_gb": 4.0,
                "contribute_vram_gb": 0.0,
                "rayon_num_threads": 4,
                "layers": "auto",
                "rag_max_context_tokens": 64,
                "max_knowledge_gb": 5.0
            }))
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(bad_rag.status(), StatusCode::BAD_REQUEST);

    let ok = post_swarm_profile(
        State(state.clone()),
        None,
        headers.clone(),
        Bytes::from(
            serde_json::to_vec(&serde_json::json!({
                "workload": "coding",
                "preset": "balanced",
                "selected_model_id": "qwen2.5-coder-7b",
                "contribute_ram_gb": 6.0,
                "contribute_vram_gb": 0.0,
                "rayon_num_threads": 4,
                "layers": "0-8",
                "rag_max_context_tokens": 2560,
                "max_knowledge_gb": 5.0
            }))
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(ok.status(), StatusCode::OK);
    let body = to_bytes(ok.into_body(), usize::MAX).await.unwrap();
    let rec: SetupRecommendation = serde_json::from_slice(&body).unwrap();
    assert!(rec.is_configured);
    assert_eq!(
        rec.active_profile
            .as_ref()
            .and_then(|p| p.layers.as_deref()),
        Some("0-8")
    );
    assert!(
        rec.active_profile
            .as_ref()
            .and_then(|p| p.cluster_secret.as_ref())
            .is_none(),
        "cluster_secret must never be serialized in /v1/swarm/profile"
    );
    assert!(dir.join("node-profile.json").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_post_profile_wires_model_total_layers_and_weight_into_customized_commands() {
    let dir = temp_data_dir("customize");
    let state = test_state(None).await.with_onboarding_options(
        dir.clone(),
        vec!["huggingface".into()],
        "127.0.0.1:8787".into(),
    );

    let single_fit = post_swarm_profile(
        State(state.clone()),
        None,
        HeaderMap::new(),
        Bytes::from(
            serde_json::to_vec(&serde_json::json!({
                "workload": "coding",
                "preset": "balanced",
                "selected_model_id": "qwen2.5-coder-7b",
                "contribute_ram_gb": 8.0,
                "contribute_vram_gb": 0.0,
                "rayon_num_threads": 8,
                "layers": "auto",
                "rag_max_context_tokens": 2560,
                "max_knowledge_gb": 5.0
            }))
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(single_fit.status(), StatusCode::OK);
    let body = to_bytes(single_fit.into_body(), usize::MAX).await.unwrap();
    let rec: SetupRecommendation = serde_json::from_slice(&body).unwrap();
    let model = rec
        .recommended_models
        .iter()
        .find(|m| m.model_id == "qwen2.5-coder-7b")
        .unwrap();
    assert_eq!(model.node_commands.len(), 2);
    assert_eq!(model.replica_node_commands.len(), 3);

    let split_fit = post_swarm_profile(
        State(state),
        None,
        HeaderMap::new(),
        Bytes::from(
            serde_json::to_vec(&serde_json::json!({
                "workload": "coding",
                "preset": "balanced",
                "selected_model_id": "qwen2.5-coder-7b",
                "contribute_ram_gb": 3.5,
                "contribute_vram_gb": 0.0,
                "rayon_num_threads": 8,
                "layers": "auto",
                "rag_max_context_tokens": 2560,
                "max_knowledge_gb": 5.0
            }))
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(split_fit.status(), StatusCode::OK);
    let split_body = to_bytes(split_fit.into_body(), usize::MAX).await.unwrap();
    let split_rec: SetupRecommendation = serde_json::from_slice(&split_body).unwrap();
    let split_model = split_rec
        .recommended_models
        .iter()
        .find(|m| m.model_id == "qwen2.5-coder-7b")
        .unwrap();
    assert_eq!(split_model.node_commands.len(), 3);
    assert!(split_model.node_commands[0]
        .command
        .contains("--layers 0-14"));
    assert!(split_model.node_commands[1]
        .command
        .contains("--layers 14-28"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_air_gapped_recommend_and_profile_block_remote_providers() {
    let dir = temp_data_dir("airgap");
    let state = test_state(None)
        .await
        .with_onboarding_options(
            dir.clone(),
            vec!["huggingface".into()],
            "127.0.0.1:8787".into(),
        )
        .with_air_gapped(true);

    let rec_resp = get_swarm_recommend(
        State(state.clone()),
        None,
        "/v1/swarm/recommend?workload=coding"
            .parse::<Uri>()
            .unwrap(),
        HeaderMap::new(),
    )
    .await;
    assert_eq!(rec_resp.status(), StatusCode::OK);
    let rec_body = to_bytes(rec_resp.into_body(), usize::MAX).await.unwrap();
    let rec: SetupRecommendation = serde_json::from_slice(&rec_body).unwrap();
    assert!(
        rec.recommended_models.is_empty(),
        "air-gapped default state must not recommend huggingface models"
    );

    let save_hf = post_swarm_profile(
        State(state),
        None,
        HeaderMap::new(),
        Bytes::from(
            serde_json::to_vec(&serde_json::json!({
                "workload": "coding",
                "preset": "balanced",
                "selected_model_id": "qwen2.5-coder-7b",
                "contribute_ram_gb": 8.0,
                "contribute_vram_gb": 0.0,
                "rayon_num_threads": 4,
                "layers": "auto",
                "rag_max_context_tokens": 2048,
                "trusted_providers": ["huggingface"]
            }))
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(save_hf.status(), StatusCode::BAD_REQUEST);

    let _ = std::fs::remove_dir_all(&dir);
}
