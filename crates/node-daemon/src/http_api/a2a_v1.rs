//! A2A v1.0 (`H-02`) `HTTP+JSON` and `JSONRPC` handlers (`SendMessage`,
//! `SendStreamingMessage`, `GetTask`, and `ListTasks`).

use super::a2a::{spawn_a2a_research_task, A2aTaskEntry};
use super::a2a_types::{
    extract_push_notification_config, generate_uuid_v4, negotiate_a2a_version, A2aProtocolError,
    A2aV1TaskState, GetTaskParams, JsonRpcRequest, JsonRpcResponse, ListTasksParams,
    SendMessageRequest, SendMessageResponse,
};
use super::auth::{authorize_and_rate_limit, resolve_caller_queue_tier};
use super::receipts::extract_receipt_context;
use super::HttpApiState;
use axum::extract::{ConnectInfo, Path, State};
use axum::http::{header, HeaderMap, StatusCode, Uri};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use serde_json::Value;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{broadcast, mpsc};
use tokio_stream as stream;

fn format_v1_sse_payload(raw_event: &str, rpc_id: Option<&Value>) -> String {
    match rpc_id {
        Some(id) => {
            let result_val: Value = serde_json::from_str(raw_event).unwrap_or(Value::Null);
            serde_json::to_string(&JsonRpcResponse {
                jsonrpc: "2.0".to_string(),
                id: id.clone(),
                result: Some(result_val),
                error: None,
            })
            .unwrap_or_else(|_| raw_event.to_string())
        }
        None => raw_event.to_string(),
    }
}

pub(super) fn sse_stream_v1(entry: Arc<A2aTaskEntry>, rpc_id: Option<Value>) -> Response {
    let (tx, rx) = mpsc::unbounded_channel::<std::result::Result<Event, Infallible>>();
    tokio::spawn(async move {
        let (backlog, mut closed, mut rx_ev) = entry.subscribe_v1();
        let mut next_idx = backlog.len();
        for ev in backlog {
            let data = format_v1_sse_payload(&ev, rpc_id.as_ref());
            let _ = tx.send(Ok(Event::default().data(data)));
        }
        while !closed {
            match rx_ev.recv().await {
                Ok((idx, payload)) => {
                    if idx >= next_idx {
                        let data = format_v1_sse_payload(&payload, rpc_id.as_ref());
                        let _ = tx.send(Ok(Event::default().data(data)));
                        next_idx = idx + 1;
                    }
                    if entry.is_finished() {
                        for ev in entry.v1_events_since(next_idx) {
                            let data = format_v1_sse_payload(&ev, rpc_id.as_ref());
                            let _ = tx.send(Ok(Event::default().data(data)));
                        }
                        closed = true;
                    }
                }
                Err(broadcast::error::RecvError::Lagged(_)) => {
                    let missed = entry.v1_events_since(next_idx);
                    next_idx += missed.len();
                    for ev in missed {
                        let data = format_v1_sse_payload(&ev, rpc_id.as_ref());
                        let _ = tx.send(Ok(Event::default().data(data)));
                    }
                    closed = entry.is_finished();
                }
                Err(broadcast::error::RecvError::Closed) => {
                    closed = true;
                }
            }
        }
    });
    Sse::new(stream::wrappers::UnboundedReceiverStream::new(rx))
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("keep-alive"),
        )
        .into_response()
}

fn extract_v1_query(req: &SendMessageRequest) -> Option<String> {
    let joined: Vec<&str> = req
        .message
        .parts
        .iter()
        .filter_map(|p| p.text.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if !joined.is_empty() {
        return Some(joined.join("\n"));
    }
    req.message.parts.iter().find_map(|p| {
        p.data
            .as_ref()
            .and_then(|d| serde_json::to_string(d).ok())
            .filter(|s| !s.trim().is_empty())
    })
}

async fn create_v1_task_entry(
    state: &HttpApiState,
    headers: &HeaderMap,
    req: SendMessageRequest,
) -> Result<Arc<A2aTaskEntry>, A2aProtocolError> {
    let Some(query) = extract_v1_query(&req) else {
        return Err(A2aProtocolError::InvalidRequest {
            message: "message.parts must contain at least one non-empty text or data part"
                .to_string(),
        });
    };

    let task_id = match req
        .message
        .task_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(id) => {
            if id.len() > 128 || id.chars().any(|c| c.is_control() || c == '/' || c == '\\') {
                return Err(A2aProtocolError::InvalidRequest {
                    message: "taskId must be <= 128 chars without control chars or path separators"
                        .to_string(),
                });
            }
            id.to_string()
        }
        None => generate_uuid_v4().map_err(|e| A2aProtocolError::Internal {
            message: e.to_string(),
        })?,
    };

    let context_id = match req
        .message
        .context_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(cid) => cid.to_string(),
        None => generate_uuid_v4().map_err(|e| A2aProtocolError::Internal {
            message: e.to_string(),
        })?,
    };

    let mut receipt_ctx = extract_receipt_context(state, headers);
    let tenant = req
        .tenant
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| receipt_ctx.caller_tenant.clone());
    if receipt_ctx.caller_tenant.is_none() {
        receipt_ctx.caller_tenant = tenant.clone();
    }

    let push_cfg = extract_push_notification_config(req.configuration.as_ref())?;
    if let Some(ref cfg) = push_cfg {
        state
            .webhook_guard
            .validate_url(&cfg.url)
            .await
            .map_err(|e| A2aProtocolError::InvalidRequest {
                message: e.to_string(),
            })?;
    }

    let entry = state
        .a2a_tasks
        .create_scoped(task_id.clone(), context_id, tenant, Some(req.message))
        .await
        .ok_or_else(|| A2aProtocolError::Conflict {
            message: format!("A2A task '{task_id}' already exists"),
        })?;
    if let Some(cfg) = push_cfg {
        entry.set_push_notification(cfg);
    }

    let queue_tier = resolve_caller_queue_tier(state, headers);
    state.record_queue_tier(queue_tier);
    let max_iterations = state.default_max_iterations.clamp(1, 5) as usize;
    let top_k = super::rag_research::resolve_deep_research_top_k(None);

    spawn_a2a_research_task(
        state.clone(),
        entry.clone(),
        query,
        top_k,
        max_iterations,
        queue_tier,
        receipt_ctx,
    );
    Ok(entry)
}

/// A2A v1.0 `HTTP+JSON` `POST /a2a/v1/message:send`.
pub(super) async fn send_message_v1(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    uri: Uri,
    headers: HeaderMap,
    Json(req): Json<SendMessageRequest>,
) -> Response {
    let peer_addr = connect_info.map(|Extension(c)| c.0);
    if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, true).await {
        return *resp;
    }
    if let Err(err) = negotiate_a2a_version(&headers, Some(&uri), state.a2a_compat_v03) {
        return err.into_http_response();
    }
    match create_v1_task_entry(&state, &headers, req).await {
        Ok(entry) => {
            let task = entry.to_v1_task(None, true);
            (StatusCode::OK, Json(SendMessageResponse { task })).into_response()
        }
        Err(err) => err.into_http_response(),
    }
}

/// A2A v1.0 `HTTP+JSON` `POST /a2a/v1/message:stream`.
pub(super) async fn send_streaming_message_v1(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    uri: Uri,
    headers: HeaderMap,
    Json(req): Json<SendMessageRequest>,
) -> Response {
    let peer_addr = connect_info.map(|Extension(c)| c.0);
    if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, true).await {
        return *resp;
    }
    if let Err(err) = negotiate_a2a_version(&headers, Some(&uri), state.a2a_compat_v03) {
        return err.into_http_response();
    }
    match create_v1_task_entry(&state, &headers, req).await {
        Ok(entry) => sse_stream_v1(entry, None),
        Err(err) => err.into_http_response(),
    }
}

fn parse_query_pairs(uri: &Uri) -> Vec<(&str, &str)> {
    uri.query()
        .map(|q| {
            q.split('&')
                .filter_map(|pair| pair.split_once('='))
                .collect()
        })
        .unwrap_or_default()
}

fn parse_get_task_query(uri: &Uri) -> GetTaskParams {
    let mut out = GetTaskParams::default();
    for (k, v) in parse_query_pairs(uri) {
        let v = v.trim();
        if v.is_empty() {
            continue;
        }
        match k {
            "tenant" => out.tenant = Some(v.to_string()),
            "historyLength" => out.history_length = v.parse::<usize>().ok(),
            _ => {}
        }
    }
    out
}

fn parse_list_tasks_query(uri: &Uri) -> ListTasksParams {
    let mut out = ListTasksParams::default();
    for (k, v) in parse_query_pairs(uri) {
        let v = v.trim();
        if v.is_empty() {
            continue;
        }
        match k {
            "tenant" => out.tenant = Some(v.to_string()),
            "contextId" => out.context_id = Some(v.to_string()),
            "pageSize" => out.page_size = v.parse::<usize>().ok(),
            "pageToken" => out.page_token = Some(v.to_string()),
            "historyLength" => out.history_length = v.parse::<usize>().ok(),
            "includeArtifacts" => out.include_artifacts = Some(v == "true" || v == "1"),
            "status" => {
                out.status =
                    serde_json::from_value::<A2aV1TaskState>(Value::String(v.to_string())).ok();
            }
            _ => {}
        }
    }
    out
}

/// A2A v1.0 `HTTP+JSON` `GET /a2a/v1/tasks/{id}`.
pub(super) async fn get_task_v1(
    State(state): State<HttpApiState>,
    Path(id): Path<String>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    let peer_addr = connect_info.map(|Extension(c)| c.0);
    if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, false).await {
        return *resp;
    }
    if let Err(err) = negotiate_a2a_version(&headers, Some(&uri), state.a2a_compat_v03) {
        return err.into_http_response();
    }
    let params = parse_get_task_query(&uri);
    let Some(entry) = state
        .a2a_tasks
        .get_for_tenant(&id, params.tenant.as_deref())
        .await
    else {
        return A2aProtocolError::TaskNotFound { id }.into_http_response();
    };
    let wants_stream = headers
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| s.to_ascii_lowercase().contains("text/event-stream"));
    if wants_stream {
        sse_stream_v1(entry, None)
    } else {
        Json(entry.to_v1_task(params.history_length, true)).into_response()
    }
}

/// A2A v1.0 `HTTP+JSON` `GET /a2a/v1/tasks`.
pub(super) async fn list_tasks_v1(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    let peer_addr = connect_info.map(|Extension(c)| c.0);
    if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, false).await {
        return *resp;
    }
    if let Err(err) = negotiate_a2a_version(&headers, Some(&uri), state.a2a_compat_v03) {
        return err.into_http_response();
    }
    let params = parse_list_tasks_query(&uri);
    Json(state.a2a_tasks.list_for_tenant(&params).await).into_response()
}

/// A2A v1.0 `JSONRPC` `POST /a2a/v1/rpc` (`SendMessage`, `SendStreamingMessage`, `GetTask`, `ListTasks`).
pub(super) async fn rpc_v1(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    uri: Uri,
    headers: HeaderMap,
    Json(rpc): Json<JsonRpcRequest>,
) -> Response {
    let peer_addr = connect_info.map(|Extension(c)| c.0);
    let is_write = matches!(rpc.method.as_str(), "SendMessage" | "SendStreamingMessage");
    if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, is_write).await {
        return *resp;
    }
    let req_id = rpc.id.clone();
    if let Err(err) = negotiate_a2a_version(&headers, Some(&uri), state.a2a_compat_v03) {
        return err.into_jsonrpc_response(req_id);
    }
    if rpc.jsonrpc != "2.0" {
        return A2aProtocolError::InvalidRequest {
            message: "jsonrpc must equal '2.0'".to_string(),
        }
        .into_jsonrpc_response(req_id);
    }
    let params_val = rpc
        .params
        .unwrap_or_else(|| Value::Object(Default::default()));

    match rpc.method.as_str() {
        "SendMessage" => {
            let req: SendMessageRequest = match serde_json::from_value(params_val) {
                Ok(r) => r,
                Err(e) => {
                    return A2aProtocolError::InvalidRequest {
                        message: format!("invalid SendMessage params: {e}"),
                    }
                    .into_jsonrpc_response(req_id);
                }
            };
            match create_v1_task_entry(&state, &headers, req).await {
                Ok(entry) => {
                    let task = entry.to_v1_task(None, true);
                    let result = serde_json::to_value(SendMessageResponse { task }).ok();
                    Json(JsonRpcResponse {
                        jsonrpc: "2.0".to_string(),
                        id: req_id,
                        result,
                        error: None,
                    })
                    .into_response()
                }
                Err(err) => err.into_jsonrpc_response(req_id),
            }
        }
        "SendStreamingMessage" => {
            let req: SendMessageRequest = match serde_json::from_value(params_val) {
                Ok(r) => r,
                Err(e) => {
                    return A2aProtocolError::InvalidRequest {
                        message: format!("invalid SendStreamingMessage params: {e}"),
                    }
                    .into_jsonrpc_response(req_id);
                }
            };
            match create_v1_task_entry(&state, &headers, req).await {
                Ok(entry) => sse_stream_v1(entry, Some(req_id)),
                Err(err) => err.into_jsonrpc_response(req_id),
            }
        }
        "GetTask" => {
            let params: GetTaskParams = match serde_json::from_value(params_val) {
                Ok(p) => p,
                Err(e) => {
                    return A2aProtocolError::InvalidRequest {
                        message: format!("invalid GetTask params: {e}"),
                    }
                    .into_jsonrpc_response(req_id);
                }
            };
            let Some(entry) = state
                .a2a_tasks
                .get_for_tenant(&params.id, params.tenant.as_deref())
                .await
            else {
                return A2aProtocolError::TaskNotFound { id: params.id }
                    .into_jsonrpc_response(req_id);
            };
            let result = serde_json::to_value(entry.to_v1_task(params.history_length, true)).ok();
            Json(JsonRpcResponse {
                jsonrpc: "2.0".to_string(),
                id: req_id,
                result,
                error: None,
            })
            .into_response()
        }
        "ListTasks" => {
            let params: ListTasksParams = match serde_json::from_value(params_val) {
                Ok(p) => p,
                Err(e) => {
                    return A2aProtocolError::InvalidRequest {
                        message: format!("invalid ListTasks params: {e}"),
                    }
                    .into_jsonrpc_response(req_id);
                }
            };
            let result = serde_json::to_value(state.a2a_tasks.list_for_tenant(&params).await).ok();
            Json(JsonRpcResponse {
                jsonrpc: "2.0".to_string(),
                id: req_id,
                result,
                error: None,
            })
            .into_response()
        }
        other => A2aProtocolError::MethodNotFound {
            method: other.to_string(),
        }
        .into_jsonrpc_response(req_id),
    }
}
