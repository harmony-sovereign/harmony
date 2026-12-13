//! One-time credential reveal, acknowledgement, and bearer-token rotation
//! HTTP endpoints (`/v1/swarm/credentials/reveal`, `/v1/swarm/credentials/ack`,
//! `/v1/swarm/token/rotate`).

use super::auth::{authorize_and_rate_limit, error_response, openai_error_response};
use super::HttpApiState;
use crate::cli::launch::build_http_base_url_with_tls;
use crate::orchestrator::scanner::{
    mark_credentials_revealed, mask_secret_last4, rotate_api_token,
};
use axum::extract::{ConnectInfo, Path, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use serde_json::json;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::Ordering;
use zeroize::Zeroizing;

fn no_store(mut resp: Response) -> Response {
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-store, no-cache, must-revalidate"),
    );
    resp.headers_mut()
        .insert(header::PRAGMA, HeaderValue::from_static("no-cache"));
    resp
}

pub(super) fn is_loopback_socket_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => {
            v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
    }
}

fn is_loopback_listen_addr(addr: &str) -> bool {
    let trimmed = addr.trim();
    if let Ok(sock) = trimmed.parse::<SocketAddr>() {
        return is_loopback_socket_ip(sock.ip());
    }
    trimmed
        .split_once(':')
        .is_some_and(|(host, _)| host.eq_ignore_ascii_case("localhost"))
}

fn peer_or_ip_label(peer_addr: Option<SocketAddr>) -> String {
    peer_addr
        .map(|sock| sock.ip().to_string())
        .unwrap_or_else(|| "local-unknown".to_string())
}

fn enforce_credential_transport_security(
    state: &HttpApiState,
    peer_addr: Option<SocketAddr>,
) -> Result<(), Box<Response>> {
    if state.http_tls_enabled || state.allow_remote_credential_reveal {
        return Ok(());
    }
    let is_loopback = match peer_addr {
        Some(sock) => is_loopback_socket_ip(sock.ip()),
        None => is_loopback_listen_addr(&state.http_listen_addr),
    };
    if !is_loopback {
        let peer_label = peer_or_ip_label(peer_addr);
        tracing::warn!(
            target: "harmony::security_audit",
            event = "credential_transport_rejected",
            peer_or_ip = %peer_label,
            "rejected cleartext non-loopback credential operation"
        );
        return Err(Box::new(openai_error_response(
            StatusCode::FORBIDDEN,
            "Credential reveal and token rotation are restricted to loopback or HTTPS unless --allow-remote-credential-reveal is set.".to_string(),
            "invalid_request_error",
            Some("remote_cleartext_reveal_forbidden"),
        )));
    }
    Ok(())
}

/// `POST /v1/swarm/credentials/reveal` — returns generated credentials once per
/// creation/rotation window (`Cache-Control: no-store`), or `410 Gone` once acked.
pub(super) async fn post_credentials_reveal(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    headers: HeaderMap,
) -> Response {
    let peer_addr = connect_info.map(|Extension(c)| c.0);
    let peer_label = peer_or_ip_label(peer_addr);
    if let Err(resp) = enforce_credential_transport_security(&state, peer_addr) {
        return no_store(*resp);
    }
    if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, false).await {
        return no_store(*resp);
    }
    if !state.pending_ui_reveal.load(Ordering::SeqCst) {
        tracing::warn!(
            target: "harmony::security_audit",
            event = "credentials_reveal_denied",
            peer_or_ip = %peer_label,
            reason = "already_revealed",
            "denied repeated gateway credential reveal"
        );
        return no_store(openai_error_response(
            StatusCode::GONE,
            "Credentials have already been acknowledged. Rotate keys to view new credentials."
                .to_string(),
            "invalid_request_error",
            Some("credentials_already_revealed"),
        ));
    }
    let Some(api_key) = state.current_api_key() else {
        return no_store(openai_error_response(
            StatusCode::GONE,
            "Bearer token authentication is not enabled on this gateway.".to_string(),
            "invalid_request_error",
            Some("api_auth_disabled"),
        ));
    };
    let (masked_token, token_last4) = mask_secret_last4(&api_key);
    tracing::warn!(
        target: "harmony::security_audit",
        event = "credentials_revealed",
        peer_or_ip = %peer_label,
        token_last4 = %token_last4,
        "one-time gateway credentials revealed"
    );
    let cluster_secret = state.current_cluster_secret();
    let join_uri = state.build_join_uri();
    let gateway_url = build_http_base_url_with_tls(&state.http_listen_addr, state.http_tls_enabled);
    no_store(
        (
            StatusCode::OK,
            Json(json!({
                "api_key": api_key.as_str(),
                "masked_token": masked_token,
                "token_last4": token_last4,
                "cluster_secret": cluster_secret.as_deref().map(String::as_str),
                "join_uri": join_uri,
                "peer_id": state.local_peer_id,
                "gateway_url": gateway_url,
                "pending_ui_reveal": true,
            })),
        )
            .into_response(),
    )
}

/// `POST /v1/swarm/credentials/ack` — marks the one-time reveal acknowledged and
/// clears `pending_ui_reveal` permanently for the current token.
pub(super) async fn post_credentials_ack(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    headers: HeaderMap,
) -> Response {
    let peer_addr = connect_info.map(|Extension(c)| c.0);
    if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, false).await {
        return no_store(*resp);
    }
    state.pending_ui_reveal.store(false, Ordering::SeqCst);
    if state.has_api_key() {
        if let Err(err) = mark_credentials_revealed(&state.data_dir) {
            return no_store(error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Failed to mark credentials revealed: {err:#}"),
            ));
        }
    }
    no_store(
        (
            StatusCode::OK,
            Json(json!({
                "acknowledged": true,
                "credentials_revealed": true,
                "pending_ui_reveal": false,
            })),
        )
            .into_response(),
    )
}

fn csrf_forbidden(message: &str) -> Box<Response> {
    Box::new(openai_error_response(
        StatusCode::FORBIDDEN,
        message.to_string(),
        "invalid_request_error",
        Some("csrf_validation_failed"),
    ))
}

fn default_port_for_scheme(scheme: &str) -> u16 {
    if scheme.eq_ignore_ascii_case("https") {
        443
    } else {
        80
    }
}

fn is_same_origin(origin_str: &str, headers: &HeaderMap, http_listen_addr: &str) -> bool {
    if origin_str.is_empty() || origin_str.eq_ignore_ascii_case("null") {
        return false;
    }
    let Some((scheme_part, rest)) = origin_str.split_once("://") else {
        return false;
    };
    if !(scheme_part.eq_ignore_ascii_case("http") || scheme_part.eq_ignore_ascii_case("https")) {
        return false;
    }
    if rest.is_empty()
        || rest.contains('/')
        || rest.contains('?')
        || rest.contains('#')
        || rest.contains('@')
        || rest.chars().any(char::is_whitespace)
    {
        return false;
    }
    let Ok(origin_uri) = origin_str.parse::<axum::http::Uri>() else {
        return false;
    };
    let (Some(origin_host), Some(origin_auth)) = (origin_uri.host(), origin_uri.authority()) else {
        return false;
    };
    let origin_port = origin_auth
        .port_u16()
        .unwrap_or_else(|| default_port_for_scheme(scheme_part));

    let expected_host_str = match headers.get(header::HOST) {
        Some(raw_host) => {
            let Ok(h) = raw_host.to_str() else {
                return false;
            };
            h.trim()
        }
        None => http_listen_addr.trim(),
    };
    if expected_host_str.is_empty()
        || expected_host_str.contains('/')
        || expected_host_str.contains('?')
        || expected_host_str.contains('#')
        || expected_host_str.contains('@')
        || expected_host_str.chars().any(char::is_whitespace)
    {
        return false;
    }
    let Ok(expected_uri) =
        format!("{scheme_part}://{expected_host_str}").parse::<axum::http::Uri>()
    else {
        return false;
    };
    let (Some(expected_host), Some(expected_auth)) =
        (expected_uri.host(), expected_uri.authority())
    else {
        return false;
    };
    let expected_port = expected_auth
        .port_u16()
        .unwrap_or_else(|| default_port_for_scheme(scheme_part));

    origin_host.eq_ignore_ascii_case(expected_host) && origin_port == expected_port
}

/// Validate same-origin fetch metadata / `Origin` and the custom `X-Harmony-Action`
/// header on state-changing token rotation requests.
fn validate_token_rotate_csrf(
    headers: &HeaderMap,
    http_listen_addr: &str,
) -> Result<(), Box<Response>> {
    let action = headers
        .get("x-harmony-action")
        .and_then(|v| v.to_str().ok())
        .map(str::trim);
    if action != Some("rotate-token") {
        return Err(csrf_forbidden(
            "Missing or invalid X-Harmony-Action header for token rotation.",
        ));
    }

    if let Some(raw_site) = headers.get("sec-fetch-site") {
        let Ok(site) = raw_site.to_str() else {
            return Err(csrf_forbidden("Invalid Sec-Fetch-Site header."));
        };
        if !site.trim().eq_ignore_ascii_case("same-origin") {
            return Err(csrf_forbidden(
                "Cross-site token rotation requests are forbidden.",
            ));
        }
    }

    if let Some(raw_origin) = headers.get(header::ORIGIN) {
        let Ok(origin_str) = raw_origin.to_str() else {
            return Err(csrf_forbidden("Invalid Origin header."));
        };
        if !is_same_origin(origin_str.trim(), headers, http_listen_addr) {
            return Err(csrf_forbidden(
                "Cross-origin token rotation requests are forbidden.",
            ));
        }
    }

    Ok(())
}

/// `POST /v1/swarm/token/rotate` — rotates the 256-bit CSPRNG bearer token in
/// `<data_dir>/node-profile.json`, immediately invalidating the previous token,
/// and opens the one-time UI reveal window (`Cache-Control: no-store`).
pub(super) async fn post_token_rotate(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    headers: HeaderMap,
) -> Response {
    let peer_addr = connect_info.map(|Extension(c)| c.0);
    let peer_label = peer_or_ip_label(peer_addr);
    if let Err(resp) = enforce_credential_transport_security(&state, peer_addr) {
        return no_store(*resp);
    }
    if !state.has_api_key() {
        tracing::warn!(
            target: "harmony::security_audit",
            event = "token_rotate_denied",
            peer_or_ip = %peer_label,
            reason = "api_auth_disabled",
            "denied token rotation while API auth is disabled"
        );
        return no_store(openai_error_response(
            StatusCode::FORBIDDEN,
            "Bearer token rotation requires API authentication to be enabled.".to_string(),
            "invalid_request_error",
            Some("api_auth_disabled"),
        ));
    }
    if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, false).await {
        return no_store(*resp);
    }
    if let Err(resp) = validate_token_rotate_csrf(&headers, &state.http_listen_addr) {
        tracing::warn!(
            target: "harmony::security_audit",
            event = "token_rotate_csrf_rejected",
            peer_or_ip = %peer_label,
            "rejected token rotation CSRF validation failure"
        );
        return no_store(*resp);
    }
    let new_token = match rotate_api_token(&state.data_dir) {
        Ok((_, token)) => Zeroizing::new(token),
        Err(err) => {
            return no_store(error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Failed to rotate API token: {err:#}"),
            ));
        }
    };
    if let Err(err) = mark_credentials_revealed(&state.data_dir) {
        return no_store(error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Failed to persist credentials reveal state: {err:#}"),
        ));
    }
    state.set_api_key((*new_token).clone());
    state.pending_ui_reveal.store(true, Ordering::SeqCst);

    let (masked_token, token_last4) = mask_secret_last4(&new_token);
    tracing::warn!(
        target: "harmony::security_audit",
        event = "token_rotated",
        peer_or_ip = %peer_label,
        token_last4 = %token_last4,
        "rotated gateway Bearer API token"
    );
    let gateway_url = build_http_base_url_with_tls(&state.http_listen_addr, state.http_tls_enabled);

    no_store(
        (
            StatusCode::OK,
            Json(json!({
                "api_key": new_token.as_str(),
                "masked_token": masked_token,
                "token_last4": token_last4,
                "cluster_secret": null,
                "join_uri": null,
                "peer_id": state.local_peer_id,
                "gateway_url": gateway_url,
                "credentials_revealed": true,
                "pending_ui_reveal": true,
            })),
        )
            .into_response(),
    )
}

/// `POST /v1/swarm/peers/{peer_id}/revoke` — permanently revokes a peer ID across
/// TLS handshakes, active QUIC sessions, routing registry, and `<data_dir>/revoked-peers.txt`.
pub(super) async fn post_revoke_peer(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    Path(peer_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let peer_addr = connect_info.map(|Extension(c)| c.0);
    if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, false).await {
        return no_store(*resp);
    }
    let Some(normalized) = control_plane::parse_allowed_peer_id(&peer_id) else {
        return no_store(openai_error_response(
            StatusCode::BAD_REQUEST,
            "Invalid peer_id: expected a 64-character SHA-256 hex digest.".to_string(),
            "invalid_request_error",
            Some("invalid_peer_id"),
        ));
    };
    match state.net.revoke_peer(&normalized) {
        Ok(newly_revoked) => {
            tracing::warn!(
                target: "harmony::security_audit",
                event = "peer_revoked",
                peer_or_ip = %normalized,
                peer_id = %normalized,
                newly_revoked,
                "revoked peer identity and disconnected active QUIC sessions"
            );
            let revoked_peers_count = state.net.registry().revoked_peers().len();
            no_store(
                (
                    StatusCode::OK,
                    Json(json!({
                        "revoked": true,
                        "already_revoked": !newly_revoked,
                        "peer_id": normalized,
                        "revoked_peers_count": revoked_peers_count,
                    })),
                )
                    .into_response(),
            )
        }
        Err(control_plane::DiscoveryError::Rejected(msg)) => no_store(openai_error_response(
            StatusCode::BAD_REQUEST,
            msg,
            "invalid_request_error",
            Some("peer_revoke_rejected"),
        )),
        Err(err) => no_store(error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Failed to persist peer revocation: {err}"),
        )),
    }
}
