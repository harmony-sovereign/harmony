//! Signed A2A v1.0 `AgentCard` discovery handlers (`/.well-known/agent-card.json` and deprecated `/.well-known/agent.json`).

use axum::extract::{ConnectInfo, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use protocol::signing::agent_card::{
    sign_agent_card, AgentCapabilities, AgentCard, AgentInterface, AgentSkill,
};
use std::net::SocketAddr;

use super::auth::authorize_and_rate_limit;
use super::HttpApiState;

fn build_signed_agent_card(state: &HttpApiState, headers: &HeaderMap) -> Result<AgentCard, String> {
    let host = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("127.0.0.1:8000");
    let scheme = if state.http_tls_enabled {
        "https"
    } else {
        "http"
    };

    let mut supported_interfaces = vec![
        AgentInterface {
            url: format!("{scheme}://{host}/a2a/v1"),
            protocol_binding: "HTTP+JSON".to_string(),
            tenant: None,
            protocol_version: Some("1.0".to_string()),
        },
        AgentInterface {
            url: format!("{scheme}://{host}/a2a/v1/rpc"),
            protocol_binding: "JSONRPC".to_string(),
            tenant: None,
            protocol_version: Some("1.0".to_string()),
        },
    ];
    if let Some(ref grpc_url) = state.a2a_grpc_url {
        supported_interfaces.push(AgentInterface {
            url: grpc_url.clone(),
            protocol_binding: "GRPC".to_string(),
            tenant: None,
            protocol_version: Some("1.0".to_string()),
        });
    }

    let mut card = AgentCard {
        name: "Harmony Sovereign Gateway".to_string(),
        description: "Decentralized speculative-decoding inference, federated RAG, and Starlark recursive deep-research gateway.".to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        supported_interfaces,
        capabilities: AgentCapabilities {
            streaming: Some(true),
            push_notifications: if state.webhook_guard.is_enabled() {
                Some(true)
            } else {
                None
            },
            state_transition_history: Some(true),
            extended_agent_card: None,
        },
        default_input_modes: vec!["text/plain".to_string(), "application/json".to_string()],
        default_output_modes: vec!["text/plain".to_string(), "application/json".to_string()],
        skills: vec![
            AgentSkill {
                id: "federated-rag".to_string(),
                name: "Federated RAG Retrieval".to_string(),
                description: "Hybrid BM25 + TurboQuant federated retrieval across mesh knowledge silos.".to_string(),
                tags: Vec::new(),
                examples: Vec::new(),
                input_modes: Vec::new(),
                output_modes: Vec::new(),
            },
            AgentSkill {
                id: "deep-research".to_string(),
                name: "Starlark Deep Research".to_string(),
                description: "Recursive sub-query decomposition and synthesis with sub-agent context isolation.".to_string(),
                tags: Vec::new(),
                examples: Vec::new(),
                input_modes: Vec::new(),
                output_modes: Vec::new(),
            },
            AgentSkill {
                id: "openai-chat-tools".to_string(),
                name: "OpenAI Chat & Grammar-Constrained Tool Calling".to_string(),
                description: "Grammar-masked JSON Schema outputs and OpenAI-compatible function calling.".to_string(),
                tags: Vec::new(),
                examples: Vec::new(),
                input_modes: Vec::new(),
                output_modes: Vec::new(),
            },
        ],
        tenant: None,
        signatures: Vec::new(),
    };

    let signer = state.net.jws_signer();
    sign_agent_card(&mut card, &signer).map_err(|e| format!("failed to sign AgentCard: {e}"))?;
    Ok(card)
}

async fn serve_agent_card(
    state: &HttpApiState,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    headers: &HeaderMap,
    deprecated: bool,
) -> Response {
    if state.air_gapped || state.require_auth_agent_card {
        let peer_addr = connect_info.map(|Extension(c)| c.0);
        if let Err(resp) = authorize_and_rate_limit(state, peer_addr, headers, false).await {
            return *resp;
        }
    }
    let card = match build_signed_agent_card(state, headers) {
        Ok(c) => c,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e).into_response(),
    };
    let mut resp = Json(card).into_response();
    if deprecated {
        resp.headers_mut()
            .insert("Deprecation", HeaderValue::from_static("true"));
        resp.headers_mut().insert(
            header::LINK,
            HeaderValue::from_static("</.well-known/agent-card.json>; rel=\"successor-version\""),
        );
    }
    resp
}

/// Serve the signed A2A v1.0 `AgentCard` at `GET /.well-known/agent-card.json`.
pub(super) async fn get_agent_card_v1(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    headers: HeaderMap,
) -> Response {
    serve_agent_card(&state, connect_info, &headers, false).await
}

/// Serve the deprecated `GET /.well-known/agent.json` endpoint with `Deprecation: true` and `Link` successor headers.
pub(super) async fn get_agent_card_legacy(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    headers: HeaderMap,
) -> Response {
    serve_agent_card(&state, connect_info, &headers, true).await
}

#[cfg(test)]
#[path = "a2a_card_tests.rs"]
mod tests;
