//! Restrictive CORS middleware for the Harmony Sovereign HTTP gateway.
//!
//! Denies cross-origin browser reads and preflight requests by default,
//! permitting only explicitly configured `--cors-allow-origins` entries.

use super::auth::openai_error_response;
use super::HttpApiState;
use anyhow::{bail, Result};
use axum::body::Body;
use axum::extract::State;
use axum::http::header::{
    HeaderName, HeaderValue, ACCESS_CONTROL_ALLOW_HEADERS, ACCESS_CONTROL_ALLOW_METHODS,
    ACCESS_CONTROL_ALLOW_ORIGIN, ACCESS_CONTROL_EXPOSE_HEADERS, ACCESS_CONTROL_MAX_AGE, ORIGIN,
    VARY,
};
use axum::http::{Method, Request, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

/// Canonicalized browser origin (`http://` or `https://` scheme, lowercase host, explicit port).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedOrigin {
    scheme: String,
    host: String,
    port: u16,
}

fn default_port(scheme: &str) -> u16 {
    if scheme == "https" {
        443
    } else {
        80
    }
}

/// Validate and canonicalize a single CORS origin string (e.g. `https://app.example.com`).
pub fn parse_cors_origin(raw: &str) -> Result<ParsedOrigin> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("CORS origin must not be empty");
    }
    if trimmed == "*" {
        bail!("wildcard '*' is not permitted in --cors-allow-origins");
    }
    if trimmed.eq_ignore_ascii_case("null") {
        bail!("'null' origin is not permitted in --cors-allow-origins");
    }
    let Some((scheme_part, authority_part)) = trimmed.split_once("://") else {
        bail!("invalid CORS origin '{trimmed}': expected http:// or https:// scheme");
    };
    let scheme = scheme_part.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        bail!("invalid CORS origin '{trimmed}': only http:// and https:// schemes are allowed");
    }
    if authority_part.is_empty()
        || authority_part.contains('/')
        || authority_part.contains('?')
        || authority_part.contains('#')
        || authority_part.contains('@')
        || authority_part.chars().any(char::is_whitespace)
    {
        bail!("invalid CORS origin '{trimmed}': origin must not contain path, query, fragment, userinfo, or whitespace");
    }
    let uri = format!("{scheme}://{authority_part}")
        .parse::<axum::http::Uri>()
        .map_err(|e| anyhow::anyhow!("invalid CORS origin '{trimmed}': {e}"))?;
    let (Some(host), Some(auth)) = (uri.host(), uri.authority()) else {
        bail!("invalid CORS origin '{trimmed}': missing host");
    };
    if host.is_empty() || host == "*" {
        bail!("invalid CORS origin '{trimmed}': invalid host");
    }
    let port = auth.port_u16().unwrap_or_else(|| default_port(&scheme));
    Ok(ParsedOrigin {
        scheme,
        host: host.to_ascii_lowercase(),
        port,
    })
}

/// Parse and validate a list of configured `--cors-allow-origins` entries.
pub fn parse_cors_origins(raw: &[String]) -> Result<Vec<ParsedOrigin>> {
    let mut parsed = Vec::new();
    for entry in raw {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        let origin = parse_cors_origin(trimmed)?;
        if !parsed.contains(&origin) {
            parsed.push(origin);
        }
    }
    Ok(parsed)
}

fn match_allowed_origin(raw_origin: &str, allowed: &[ParsedOrigin]) -> Option<HeaderValue> {
    if allowed.is_empty() {
        return None;
    }
    let candidate = parse_cors_origin(raw_origin).ok()?;
    if allowed.contains(&candidate) {
        HeaderValue::from_str(raw_origin.trim()).ok()
    } else {
        None
    }
}

fn ensure_vary_origin(resp: &mut Response) {
    let already_has_origin = resp
        .headers()
        .get_all(VARY)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .any(|val| {
            val.split(',')
                .any(|part| part.trim().eq_ignore_ascii_case("origin"))
        });
    if !already_has_origin {
        resp.headers_mut()
            .append(VARY, HeaderValue::from_static("Origin"));
    }
}

fn cors_preflight_denied() -> Response {
    let mut resp = openai_error_response(
        StatusCode::FORBIDDEN,
        "Cross-origin preflight request denied; configure --cors-allow-origins to permit this origin."
            .to_string(),
        "invalid_request_error",
        Some("cors_origin_denied"),
    );
    ensure_vary_origin(&mut resp);
    resp
}

/// Enforce restrictive default CORS policy and `--cors-allow-origins` opt-in allowlisting.
pub(super) async fn cors_middleware(
    State(state): State<HttpApiState>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let origin_raw = req
        .headers()
        .get(ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string());
    let has_origin_header = req.headers().contains_key(ORIGIN);

    if req.method() == Method::OPTIONS && has_origin_header {
        let Some(origin_str) = origin_raw.as_deref() else {
            return cors_preflight_denied();
        };
        let Some(allowed_val) = match_allowed_origin(origin_str, &state.cors_allow_origins) else {
            return cors_preflight_denied();
        };
        let mut resp = StatusCode::NO_CONTENT.into_response();
        let headers = resp.headers_mut();
        headers.insert(ACCESS_CONTROL_ALLOW_ORIGIN, allowed_val);
        headers.insert(
            ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static("GET, POST, DELETE, OPTIONS"),
        );
        headers.insert(
            ACCESS_CONTROL_ALLOW_HEADERS,
            HeaderValue::from_static(
                "Authorization, Content-Type, X-Harmony-Action, X-Swarm-Peer-Id",
            ),
        );
        headers.insert(ACCESS_CONTROL_MAX_AGE, HeaderValue::from_static("600"));
        headers.insert(
            HeaderName::from_static("vary"),
            HeaderValue::from_static("Origin"),
        );
        return resp;
    }

    let matched_origin = origin_raw
        .as_deref()
        .and_then(|o| match_allowed_origin(o, &state.cors_allow_origins));

    let mut resp = next.run(req).await;
    ensure_vary_origin(&mut resp);
    if let Some(allowed_val) = matched_origin {
        resp.headers_mut()
            .insert(ACCESS_CONTROL_ALLOW_ORIGIN, allowed_val);
        resp.headers_mut().insert(
            ACCESS_CONTROL_EXPOSE_HEADERS,
            HeaderValue::from_static("Content-Type"),
        );
    }
    resp
}
