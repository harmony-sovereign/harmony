//! A2A v1.0 (`H-02`) protocol types, `A2A-Version` negotiation, unified `Part`,
//! RFC 9562 UUIDv4 generation, and `google.rpc.Status` error envelopes.

use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Generate an RFC 9562 UUIDv4 string (`8-4-4-4-12` lowercase hex) using OS CSPRNG.
pub(super) fn generate_uuid_v4() -> Result<String, &'static str> {
    let mut b = [0u8; 16];
    getrandom::getrandom(&mut b).map_err(|_| "OS CSPRNG failure")?;
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    Ok(format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]
    ))
}

/// A2A v1.0 `TaskState` enum (`SCREAMING_SNAKE_CASE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum A2aV1TaskState {
    #[serde(rename = "TASK_STATE_UNSPECIFIED")]
    Unspecified,
    #[serde(rename = "TASK_STATE_SUBMITTED")]
    Submitted,
    #[serde(rename = "TASK_STATE_WORKING")]
    Working,
    #[serde(rename = "TASK_STATE_COMPLETED")]
    Completed,
    #[serde(rename = "TASK_STATE_FAILED")]
    Failed,
    #[serde(rename = "TASK_STATE_CANCELED")]
    Canceled,
    #[serde(rename = "TASK_STATE_INPUT_REQUIRED")]
    InputRequired,
    #[serde(rename = "TASK_STATE_REJECTED")]
    Rejected,
    #[serde(rename = "TASK_STATE_AUTH_REQUIRED")]
    AuthRequired,
}

impl A2aV1TaskState {
    /// Convert legacy internal `A2aTaskState` to A2A v1.0 `TASK_STATE_*`.
    pub(super) fn from_legacy(state: super::a2a::A2aTaskState) -> Self {
        match state {
            super::a2a::A2aTaskState::Submitted => Self::Submitted,
            super::a2a::A2aTaskState::Working => Self::Working,
            super::a2a::A2aTaskState::Completed => Self::Completed,
            super::a2a::A2aTaskState::Failed => Self::Failed,
        }
    }
}

/// A2A v1.0 `Role` enum (`SCREAMING_SNAKE_CASE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum A2aRole {
    #[serde(rename = "ROLE_UNSPECIFIED")]
    Unspecified,
    #[serde(rename = "ROLE_USER")]
    User,
    #[serde(rename = "ROLE_AGENT")]
    Agent,
}

/// A2A v1.0 unified `Part` (`text`, `raw`, `url`, or `data` with optional media metadata).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct A2aPart {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filename: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
}

/// A2A v1.0 `Message`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct A2aMessage {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message_id: Option<String>,
    pub role: A2aRole,
    pub parts: Vec<A2aPart>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
}

/// A2A v1.0 `TaskStatus`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct A2aV1TaskStatus {
    pub state: A2aV1TaskState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<A2aMessage>,
    pub timestamp: String,
}

/// A2A v1.0 `Artifact`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct A2aV1Artifact {
    pub artifact_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub parts: Vec<A2aPart>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
}

/// A2A v1.0 `Task`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct A2aV1Task {
    pub id: String,
    pub context_id: String,
    pub status: A2aV1TaskStatus,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub artifacts: Vec<A2aV1Artifact>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub history: Vec<A2aMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tenant: Option<String>,
}

/// Push notification webhook configuration attached to an A2A v1.0 `SendMessage` request.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PushNotificationConfig {
    pub url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token: Option<String>,
}

/// Extract `configuration.pushNotificationConfig` from a `SendMessage` request if present.
pub fn extract_push_notification_config(
    configuration: Option<&Value>,
) -> Result<Option<PushNotificationConfig>, A2aProtocolError> {
    let Some(cfg) = configuration else {
        return Ok(None);
    };
    let Some(raw_push) = cfg
        .get("pushNotificationConfig")
        .or_else(|| cfg.get("pushNotification"))
    else {
        return Ok(None);
    };
    if raw_push.is_null() {
        return Ok(None);
    }
    serde_json::from_value::<PushNotificationConfig>(raw_push.clone())
        .map(Some)
        .map_err(|e| A2aProtocolError::InvalidRequest {
            message: format!("invalid pushNotificationConfig: {e}"),
        })
}

/// Request payload for `SendMessage` / `SendStreamingMessage`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SendMessageRequest {
    pub message: A2aMessage,
    #[serde(default)]
    pub tenant: Option<String>,
    #[serde(default)]
    pub configuration: Option<Value>,
    #[serde(default)]
    #[allow(dead_code)]
    pub metadata: Option<Value>,
}

/// Response payload for `SendMessage` (`HTTP+JSON` and `JSONRPC`).
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SendMessageResponse {
    pub task: A2aV1Task,
}

/// Query / JSON-RPC params for `GetTask`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GetTaskParams {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub tenant: Option<String>,
    #[serde(default)]
    pub history_length: Option<usize>,
}

/// Query / JSON-RPC params for `ListTasks`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ListTasksParams {
    #[serde(default)]
    pub tenant: Option<String>,
    #[serde(default)]
    pub context_id: Option<String>,
    #[serde(default)]
    pub status: Option<A2aV1TaskState>,
    #[serde(default)]
    pub page_size: Option<usize>,
    #[serde(default)]
    pub page_token: Option<String>,
    #[serde(default)]
    pub history_length: Option<usize>,
    #[serde(default)]
    pub include_artifacts: Option<bool>,
}

/// Response payload for `ListTasks`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ListTasksResponse {
    pub tasks: Vec<A2aV1Task>,
    pub next_page_token: String,
    pub page_size: usize,
    pub total_size: usize,
}

/// Standard `google.rpc.Status` error envelope for A2A v1.0.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoogleRpcStatus {
    pub code: i32,
    pub message: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub details: Vec<Value>,
}

/// Structured A2A v1.0 protocol error mapping to both HTTP status + `google.rpc.Status`
/// and JSON-RPC 2.0 error codes.
#[derive(Debug, Clone)]
pub enum A2aProtocolError {
    VersionNotSupported {
        requested: String,
        explicitly_supplied: bool,
    },
    TaskNotFound {
        id: String,
    },
    InvalidRequest {
        message: String,
    },
    Conflict {
        message: String,
    },
    MethodNotFound {
        method: String,
    },
    Internal {
        message: String,
    },
}

impl A2aProtocolError {
    /// HTTP status code for `HTTP+JSON` binding.
    pub fn http_status(&self) -> StatusCode {
        match self {
            Self::VersionNotSupported { .. } | Self::InvalidRequest { .. } => {
                StatusCode::BAD_REQUEST
            }
            Self::TaskNotFound { .. } | Self::MethodNotFound { .. } => StatusCode::NOT_FOUND,
            Self::Conflict { .. } => StatusCode::CONFLICT,
            Self::Internal { .. } => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    /// JSON-RPC 2.0 error code (`-32009` for `VersionNotSupported`, `-32001` for `TaskNotFound`).
    pub fn jsonrpc_code(&self) -> i32 {
        match self {
            Self::VersionNotSupported { .. } => -32009,
            Self::TaskNotFound { .. } => -32001,
            Self::InvalidRequest { .. } => -32602,
            Self::MethodNotFound { .. } => -32601,
            Self::Conflict { .. } => -32000,
            Self::Internal { .. } => -32603,
        }
    }

    /// Convert to `google.rpc.Status` with `google.rpc.ErrorInfo` detail.
    pub fn to_google_rpc_status(&self) -> GoogleRpcStatus {
        match self {
            Self::VersionNotSupported {
                requested,
                explicitly_supplied,
            } => {
                let message = if *explicitly_supplied {
                    format!("A2A-Version '{requested}' is not supported; expected '1.0'")
                } else {
                    format!(
                        "A2A-Version '{requested}' is not supported (neither A2A-Version header nor ?A2A-Version= query parameter was supplied; expected '1.0')"
                    )
                };
                GoogleRpcStatus {
                    code: 3,
                    message,
                    details: vec![json!({
                        "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                        "reason": "VERSION_NOT_SUPPORTED",
                        "domain": "a2a-protocol.org",
                        "metadata": {
                            "requestedVersion": requested,
                            "supportedVersions": "1.0",
                            "explicitlySupplied": explicitly_supplied.to_string(),
                        }
                    })],
                }
            }
            Self::TaskNotFound { id } => GoogleRpcStatus {
                code: 5,
                message: format!("A2A task '{id}' not found"),
                details: vec![json!({
                    "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                    "reason": "TASK_NOT_FOUND",
                    "domain": "a2a-protocol.org",
                    "metadata": { "taskId": id }
                })],
            },
            Self::InvalidRequest { message } => GoogleRpcStatus {
                code: 3,
                message: message.clone(),
                details: vec![json!({
                    "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                    "reason": "INVALID_ARGUMENT",
                    "domain": "a2a-protocol.org"
                })],
            },
            Self::Conflict { message } => GoogleRpcStatus {
                code: 6,
                message: message.clone(),
                details: vec![json!({
                    "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                    "reason": "ALREADY_EXISTS",
                    "domain": "a2a-protocol.org"
                })],
            },
            Self::MethodNotFound { method } => GoogleRpcStatus {
                code: 12,
                message: format!("JSON-RPC method '{method}' not found"),
                details: vec![json!({
                    "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                    "reason": "METHOD_NOT_FOUND",
                    "domain": "a2a-protocol.org",
                    "metadata": { "method": method }
                })],
            },
            Self::Internal { message } => GoogleRpcStatus {
                code: 13,
                message: message.clone(),
                details: vec![json!({
                    "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                    "reason": "INTERNAL",
                    "domain": "a2a-protocol.org"
                })],
            },
        }
    }

    /// Render as an `HTTP+JSON` `google.rpc.Status` response.
    pub fn into_http_response(self) -> Response {
        (self.http_status(), Json(self.to_google_rpc_status())).into_response()
    }

    /// Render as a JSON-RPC 2.0 error response with `google.rpc.Status` in `error.data`.
    pub fn into_jsonrpc_response(self, id: Value) -> Response {
        let rpc_status = self.to_google_rpc_status();
        let body = JsonRpcResponse {
            jsonrpc: "2.0".to_string(),
            id,
            result: None,
            error: Some(JsonRpcError {
                code: self.jsonrpc_code(),
                message: rpc_status.message.clone(),
                data: Some(serde_json::to_value(rpc_status).unwrap_or(Value::Null)),
            }),
        };
        (StatusCode::OK, Json(body)).into_response()
    }
}

/// JSON-RPC 2.0 request envelope.
#[derive(Debug, Clone, Deserialize)]
pub struct JsonRpcRequest {
    #[serde(default)]
    pub jsonrpc: String,
    #[serde(default)]
    pub id: Value,
    pub method: String,
    #[serde(default)]
    pub params: Option<Value>,
}

/// JSON-RPC 2.0 error object.
#[derive(Debug, Clone, Serialize)]
pub struct JsonRpcError {
    pub code: i32,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

/// JSON-RPC 2.0 response envelope.
#[derive(Debug, Clone, Serialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

/// Resolve `A2A-Version` per A2A v1.0 §3.6.1:
/// 1. `A2A-Version` HTTP header (if present and non-empty)
/// 2. `?A2A-Version=` query parameter fallback
/// 3. Defaults to `"0.3"` when neither is supplied
///
/// Accepts `"1.0"`, or `"0.3"` when `compat_v03` is true; otherwise returns
/// `A2aProtocolError::VersionNotSupported`.
pub(super) fn negotiate_a2a_version(
    headers: &HeaderMap,
    uri: Option<&Uri>,
    compat_v03: bool,
) -> Result<String, A2aProtocolError> {
    let header_ver = headers
        .get("a2a-version")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);

    let query_ver = uri.and_then(|u| u.query()).and_then(|q| {
        q.split('&').find_map(|pair| {
            let (k, v) = pair.split_once('=')?;
            if k.eq_ignore_ascii_case("A2A-Version") {
                let trimmed = v.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
            None
        })
    });

    let (resolved, explicitly_supplied) = match header_ver.or(query_ver) {
        Some(v) => (v, true),
        None => ("0.3".to_string(), false),
    };

    if resolved == "1.0" || (compat_v03 && resolved == "0.3") {
        Ok(resolved)
    } else {
        Err(A2aProtocolError::VersionNotSupported {
            requested: resolved,
            explicitly_supplied,
        })
    }
}

/// Format Unix epoch milliseconds as an RFC 3339 UTC timestamp (`YYYY-MM-DDTHH:MM:SS.mmmZ`).
pub(super) fn format_unix_ms_rfc3339(ms: u64) -> String {
    let secs = (ms / 1000) as i64;
    let millis = ms % 1000;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

    // Howard Hinnant's civil-from-days algorithm (UTC).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

#[cfg(test)]
#[path = "a2a_types_tests.rs"]
mod tests;
