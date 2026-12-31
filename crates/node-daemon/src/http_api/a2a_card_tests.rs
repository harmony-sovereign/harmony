//! Tests for signed A2A v1.0 `AgentCard` discovery (`/.well-known/agent-card.json` & `/.well-known/agent.json`).

use super::super::tests::test_state;
use super::{get_agent_card_legacy, get_agent_card_v1};
use axum::body::to_bytes;
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use protocol::signing::agent_card::verify_agent_card_raw_json;

#[tokio::test]
async fn agent_card_v1_emits_http_json_and_jsonrpc_and_verifies_offline() {
    let state = test_state(None).await;
    let mut headers = HeaderMap::new();
    headers.insert(header::HOST, HeaderValue::from_static("gateway.local:8787"));

    let resp = get_agent_card_v1(State(state.clone()), None, headers).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();

    let resolver = state.net.key_resolver();
    let (card, resolved) =
        verify_agent_card_raw_json(&body, &resolver, None).expect("card signature valid");
    assert!(!resolved.kid.is_empty());

    let bindings: Vec<&str> = card
        .supported_interfaces
        .iter()
        .map(|i| i.protocol_binding.as_str())
        .collect();
    assert_eq!(bindings, vec!["HTTP+JSON", "JSONRPC"]);
    assert!(card
        .supported_interfaces
        .iter()
        .all(|i| i.url.starts_with("http://gateway.local:8787/a2a/v1")));
}

#[tokio::test]
async fn agent_card_v1_includes_grpc_only_when_configured() {
    let state = test_state(None)
        .await
        .with_a2a_grpc_url(Some("https://grpc.gateway.local:9090".to_string()));
    let resp = get_agent_card_v1(State(state.clone()), None, HeaderMap::new()).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();

    let resolver = state.net.key_resolver();
    let (card, _) = verify_agent_card_raw_json(&body, &resolver, None).expect("verify with grpc");
    let bindings: Vec<&str> = card
        .supported_interfaces
        .iter()
        .map(|i| i.protocol_binding.as_str())
        .collect();
    assert_eq!(bindings, vec!["HTTP+JSON", "JSONRPC", "GRPC"]);
    assert_eq!(
        card.supported_interfaces[2].url,
        "https://grpc.gateway.local:9090"
    );
}

#[tokio::test]
async fn legacy_agent_json_emits_deprecation_and_successor_headers() {
    let state = test_state(None).await;
    let resp = get_agent_card_legacy(State(state.clone()), None, HeaderMap::new()).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("Deprecation")
            .and_then(|v| v.to_str().ok()),
        Some("true")
    );
    assert_eq!(
        resp.headers()
            .get(header::LINK)
            .and_then(|v| v.to_str().ok()),
        Some("</.well-known/agent-card.json>; rel=\"successor-version\"")
    );

    let body = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    let resolver = state.net.key_resolver();
    verify_agent_card_raw_json(&body, &resolver, None).expect("legacy body also signed v1 card");
}

#[tokio::test]
async fn both_agent_card_routes_enforce_bearer_auth_when_required() {
    let state = test_state(Some("secret-token".to_string()))
        .await
        .with_require_auth_agent_card(true);

    let unauth_v1 = get_agent_card_v1(State(state.clone()), None, HeaderMap::new()).await;
    assert_eq!(unauth_v1.status(), StatusCode::UNAUTHORIZED);

    let unauth_legacy = get_agent_card_legacy(State(state.clone()), None, HeaderMap::new()).await;
    assert_eq!(unauth_legacy.status(), StatusCode::UNAUTHORIZED);

    let mut auth_headers = HeaderMap::new();
    auth_headers.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("Bearer secret-token"),
    );
    let ok_v1 = get_agent_card_v1(State(state.clone()), None, auth_headers.clone()).await;
    assert_eq!(ok_v1.status(), StatusCode::OK);
    let ok_legacy = get_agent_card_legacy(State(state), None, auth_headers).await;
    assert_eq!(ok_legacy.status(), StatusCode::OK);
}

#[tokio::test]
async fn agent_card_uses_https_scheme_when_http_tls_enabled() {
    let mut state = test_state(None).await;
    state.http_tls_enabled = true;
    let mut headers = HeaderMap::new();
    headers.insert(header::HOST, HeaderValue::from_static("tls.local:8443"));

    let resp = get_agent_card_v1(State(state.clone()), None, headers).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    let resolver = state.net.key_resolver();
    let (card, _) = verify_agent_card_raw_json(&body, &resolver, None).expect("verify https card");
    assert!(card
        .supported_interfaces
        .iter()
        .all(|i| i.url.starts_with("https://tls.local:8443/a2a/v1")));
}
