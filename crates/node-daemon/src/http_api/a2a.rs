//! Agent-to-Agent (A2A) interoperability endpoints:
//! `GET /.well-known/agent.json`, `POST /v1/a2a/tasks`, and `GET /v1/a2a/tasks/{id}`
//! with live & replayed SSE `status_update` / `artifact_update` streaming.

use super::a2a_types::{
    format_unix_ms_rfc3339, generate_uuid_v4, A2aMessage, A2aPart, A2aRole, A2aV1Artifact,
    A2aV1Task, A2aV1TaskState, A2aV1TaskStatus, ListTasksParams, ListTasksResponse,
    PushNotificationConfig,
};
use super::auth::{authorize_and_rate_limit, error_response, resolve_caller_queue_tier};
use super::rag_research::run_research_for_a2a;
use super::receipts::{build_research_receipt, extract_receipt_context, ReceiptRequestContext};
use super::scheduler::QueueTier;
use super::{random_hex_128, unix_now, HttpApiState};
use crate::rlm_dispatch::ResearchStreamEvent;
use axum::extract::{ConnectInfo, Path, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode, Uri};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;
use tokio::sync::{broadcast, mpsc, Mutex};
use tokio_stream as stream;

pub(super) const MAX_A2A_TASKS: usize = 1_024;
const MAX_A2A_EVENTS_PER_TASK: usize = 512;
const MAX_A2A_ARTIFACT_TEXT_BYTES: usize = 256 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum A2aTaskState {
    Submitted,
    Working,
    Completed,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct A2aTaskStatusRecord {
    pub state: A2aTaskState,
    pub timestamp_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct A2aArtifact {
    pub name: String,
    pub index: usize,
    pub parts: Vec<Value>,
    pub metadata: Value,
}

#[derive(Debug, Clone, Serialize)]
pub struct A2aTaskSnapshot {
    pub id: String,
    pub status: A2aTaskStatusRecord,
    pub state_history: Vec<A2aTaskState>,
    pub artifacts: Vec<A2aArtifact>,
    #[serde(skip)]
    pub context_id: String,
    #[serde(skip)]
    pub tenant: Option<String>,
    #[serde(skip)]
    pub history: Vec<A2aMessage>,
    #[serde(skip)]
    pub v1_artifacts: Vec<A2aV1Artifact>,
}

pub(super) struct A2aTaskEntry {
    snapshot: StdMutex<A2aTaskSnapshot>,
    events: StdMutex<Vec<String>>,
    v1_events: StdMutex<Vec<String>>,
    push_notification: StdMutex<Option<PushNotificationConfig>>,
    closed: AtomicBool,
    tx: broadcast::Sender<(usize, String)>,
    v1_tx: broadcast::Sender<(usize, String)>,
}

impl A2aTaskEntry {
    fn new_with_context(
        id: String,
        context_id: String,
        tenant: Option<String>,
        initial_message: Option<A2aMessage>,
    ) -> Arc<Self> {
        let now_ms = unix_now().saturating_mul(1000);
        let status = A2aTaskStatusRecord {
            state: A2aTaskState::Submitted,
            timestamp_ms: now_ms,
            message: Some("Task accepted".to_string()),
        };
        let init_event = json!({
            "type": "status_update",
            "id": id,
            "status": status,
        })
        .to_string();
        let v1_status = A2aV1TaskStatus {
            state: A2aV1TaskState::Submitted,
            message: Some(A2aMessage {
                message_id: generate_uuid_v4().ok(),
                role: A2aRole::Agent,
                parts: vec![A2aPart {
                    text: Some("Task accepted".to_string()),
                    raw: None,
                    url: None,
                    data: None,
                    media_type: None,
                    filename: None,
                    metadata: None,
                }],
                context_id: Some(context_id.clone()),
                task_id: Some(id.clone()),
                metadata: None,
            }),
            timestamp: format_unix_ms_rfc3339(now_ms),
        };
        let init_v1_event = json!({
            "statusUpdate": {
                "taskId": id,
                "contextId": context_id,
                "status": v1_status,
                "final": false,
            }
        })
        .to_string();
        let history = initial_message.into_iter().collect();
        let snapshot = A2aTaskSnapshot {
            id,
            status,
            state_history: vec![A2aTaskState::Submitted],
            artifacts: Vec::new(),
            context_id,
            tenant,
            history,
            v1_artifacts: Vec::new(),
        };
        let (tx, _) = broadcast::channel(256);
        let (v1_tx, _) = broadcast::channel(256);
        Arc::new(Self {
            snapshot: StdMutex::new(snapshot),
            events: StdMutex::new(vec![init_event]),
            v1_events: StdMutex::new(vec![init_v1_event]),
            push_notification: StdMutex::new(None),
            closed: AtomicBool::new(false),
            tx,
            v1_tx,
        })
    }

    pub(super) fn set_push_notification(&self, cfg: PushNotificationConfig) {
        *self
            .push_notification
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(cfg);
    }

    fn take_push_notification(&self) -> Option<PushNotificationConfig> {
        self.push_notification
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }

    fn push_event(&self, payload: String, v1_payload: String) {
        let idx = {
            let mut log = self
                .events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if log.len() >= MAX_A2A_EVENTS_PER_TASK {
                if log.len() > 1 {
                    log.remove(1);
                } else {
                    log.remove(0);
                }
            }
            let idx = log.len();
            log.push(payload.clone());
            idx
        };
        let _ = self.tx.send((idx, payload));

        let v1_idx = {
            let mut log = self
                .v1_events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if log.len() >= MAX_A2A_EVENTS_PER_TASK {
                if log.len() > 1 {
                    log.remove(1);
                } else {
                    log.remove(0);
                }
            }
            let idx = log.len();
            log.push(v1_payload.clone());
            idx
        };
        let _ = self.v1_tx.send((v1_idx, v1_payload));
    }

    pub(super) fn is_finished(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    fn transition(&self, state: A2aTaskState, message: Option<String>) {
        let now_ms = unix_now().saturating_mul(1000);
        let status = A2aTaskStatusRecord {
            state,
            timestamp_ms: now_ms,
            message: message.clone(),
        };
        let (id, context_id) = {
            let mut snap = self
                .snapshot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            snap.status = status.clone();
            snap.state_history.push(state);
            (snap.id.clone(), snap.context_id.clone())
        };
        let ev = json!({
            "type": "status_update",
            "id": id,
            "status": status,
        })
        .to_string();
        let is_final = matches!(state, A2aTaskState::Completed | A2aTaskState::Failed);
        let v1_status = A2aV1TaskStatus {
            state: A2aV1TaskState::from_legacy(state),
            message: message.map(|text| A2aMessage {
                message_id: generate_uuid_v4().ok(),
                role: A2aRole::Agent,
                parts: vec![A2aPart {
                    text: Some(text),
                    raw: None,
                    url: None,
                    data: None,
                    media_type: None,
                    filename: None,
                    metadata: None,
                }],
                context_id: Some(context_id.clone()),
                task_id: Some(id.clone()),
                metadata: None,
            }),
            timestamp: format_unix_ms_rfc3339(now_ms),
        };
        let v1_ev = json!({
            "statusUpdate": {
                "taskId": id,
                "contextId": context_id,
                "status": v1_status,
                "final": is_final,
            }
        })
        .to_string();
        self.push_event(ev, v1_ev);
        if is_final {
            self.closed.store(true, Ordering::Release);
        }
    }

    pub(super) fn append_artifact(&self, name: &str, mut parts: Vec<Value>, metadata: Value) {
        for part in &mut parts {
            if let Some(obj) = part.as_object_mut() {
                if let Some(text) = obj.get("text").and_then(Value::as_str) {
                    if text.len() > MAX_A2A_ARTIFACT_TEXT_BYTES {
                        let mut cut = MAX_A2A_ARTIFACT_TEXT_BYTES;
                        while cut > 0 && !text.is_char_boundary(cut) {
                            cut -= 1;
                        }
                        let truncated = format!("{}...[truncated]", &text[..cut]);
                        obj.insert("text".to_string(), Value::String(truncated));
                    }
                }
            }
        }
        let (id, context_id, artifact, v1_artifact) = {
            let mut snap = self
                .snapshot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let index = snap.artifacts.len();
            let v1_parts: Vec<A2aPart> = parts
                .iter()
                .map(|p| A2aPart {
                    text: p.get("text").and_then(Value::as_str).map(ToOwned::to_owned),
                    raw: p.get("raw").and_then(Value::as_str).map(ToOwned::to_owned),
                    url: p.get("url").and_then(Value::as_str).map(ToOwned::to_owned),
                    data: p.get("data").cloned(),
                    media_type: p
                        .get("mediaType")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned),
                    filename: p
                        .get("filename")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned),
                    metadata: p.get("metadata").cloned(),
                })
                .collect();
            let artifact = A2aArtifact {
                name: name.to_string(),
                index,
                parts,
                metadata: metadata.clone(),
            };
            let v1_artifact = A2aV1Artifact {
                artifact_id: generate_uuid_v4()
                    .unwrap_or_else(|_| format!("art-{}-{}", snap.id, index)),
                name: Some(name.to_string()),
                description: None,
                parts: v1_parts,
                metadata: if metadata.is_null() {
                    None
                } else {
                    Some(metadata)
                },
            };
            snap.artifacts.push(artifact.clone());
            snap.v1_artifacts.push(v1_artifact.clone());
            (
                snap.id.clone(),
                snap.context_id.clone(),
                artifact,
                v1_artifact,
            )
        };
        let ev = json!({
            "type": "artifact_update",
            "id": id,
            "artifact": artifact,
        })
        .to_string();
        let v1_ev = json!({
            "artifactUpdate": {
                "taskId": id,
                "contextId": context_id,
                "artifact": v1_artifact,
                "append": false,
                "lastChunk": true,
            }
        })
        .to_string();
        self.push_event(ev, v1_ev);
    }

    pub(super) fn snapshot(&self) -> A2aTaskSnapshot {
        self.snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    pub(super) fn to_v1_task(
        &self,
        history_length: Option<usize>,
        include_artifacts: bool,
    ) -> A2aV1Task {
        let snap = self
            .snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let history = match history_length {
            Some(0) => Vec::new(),
            Some(n) if n < snap.history.len() => snap.history[snap.history.len() - n..].to_vec(),
            _ => snap.history.clone(),
        };
        let artifacts = if include_artifacts {
            snap.v1_artifacts.clone()
        } else {
            Vec::new()
        };
        A2aV1Task {
            id: snap.id.clone(),
            context_id: snap.context_id.clone(),
            status: A2aV1TaskStatus {
                state: A2aV1TaskState::from_legacy(snap.status.state),
                message: snap.status.message.as_ref().map(|text| A2aMessage {
                    message_id: None,
                    role: A2aRole::Agent,
                    parts: vec![A2aPart {
                        text: Some(text.clone()),
                        raw: None,
                        url: None,
                        data: None,
                        media_type: None,
                        filename: None,
                        metadata: None,
                    }],
                    context_id: Some(snap.context_id.clone()),
                    task_id: Some(snap.id.clone()),
                    metadata: None,
                }),
                timestamp: format_unix_ms_rfc3339(snap.status.timestamp_ms),
            },
            artifacts,
            history,
            metadata: None,
            tenant: snap.tenant.clone(),
        }
    }

    fn subscribe(&self) -> (Vec<String>, bool, broadcast::Receiver<(usize, String)>) {
        let log = self
            .events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let closed = self.closed.load(Ordering::Acquire);
        (log.clone(), closed, self.tx.subscribe())
    }

    pub(super) fn subscribe_v1(&self) -> (Vec<String>, bool, broadcast::Receiver<(usize, String)>) {
        let log = self
            .v1_events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let closed = self.closed.load(Ordering::Acquire);
        (log.clone(), closed, self.v1_tx.subscribe())
    }

    pub(super) fn v1_events_since(&self, start_idx: usize) -> Vec<String> {
        let log = self
            .v1_events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        log.get(start_idx..)
            .map(<[String]>::to_vec)
            .unwrap_or_default()
    }
}

#[derive(Default)]
pub struct A2aTaskStore {
    order: Mutex<VecDeque<String>>,
    tasks: Mutex<HashMap<String, Arc<A2aTaskEntry>>>,
}

impl A2aTaskStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub(super) async fn create(&self, id: String) -> Option<Arc<A2aTaskEntry>> {
        let context_id = generate_uuid_v4().unwrap_or_else(|_| format!("ctx-{}", random_hex_128()));
        self.create_scoped(id, context_id, None, None).await
    }

    pub(super) async fn create_scoped(
        &self,
        id: String,
        context_id: String,
        tenant: Option<String>,
        initial_message: Option<A2aMessage>,
    ) -> Option<Arc<A2aTaskEntry>> {
        let mut order = self.order.lock().await;
        let mut tasks = self.tasks.lock().await;
        if tasks.contains_key(&id) {
            return None;
        }
        let entry = A2aTaskEntry::new_with_context(id.clone(), context_id, tenant, initial_message);
        while tasks.len() >= MAX_A2A_TASKS {
            let victim = if let Some(completed_pos) = order.iter().position(|existing_id| {
                tasks
                    .get(existing_id)
                    .is_some_and(|existing| existing.is_finished())
            }) {
                order.remove(completed_pos)
            } else {
                order.pop_front()
            };
            let Some(oldest) = victim else {
                break;
            };
            tasks.remove(&oldest);
        }
        order.push_back(id.clone());
        tasks.insert(id, entry.clone());
        Some(entry)
    }

    pub(super) async fn get(&self, id: &str) -> Option<Arc<A2aTaskEntry>> {
        self.tasks.lock().await.get(id).cloned()
    }

    pub(super) async fn get_for_tenant(
        &self,
        id: &str,
        tenant: Option<&str>,
    ) -> Option<Arc<A2aTaskEntry>> {
        let entry = self.tasks.lock().await.get(id).cloned()?;
        let task_tenant = entry
            .snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .tenant
            .clone();
        if task_tenant.as_deref() == tenant {
            Some(entry)
        } else {
            None
        }
    }

    pub(super) async fn list_for_tenant(&self, params: &ListTasksParams) -> ListTasksResponse {
        let page_size = params.page_size.unwrap_or(50).clamp(1, 100);
        let offset = params
            .page_token
            .as_deref()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let include_artifacts = params.include_artifacts.unwrap_or(false);
        let order = self.order.lock().await;
        let tasks = self.tasks.lock().await;

        let mut matched: Vec<A2aV1Task> = Vec::new();
        for id in order.iter().rev() {
            let Some(entry) = tasks.get(id) else {
                continue;
            };
            let v1 = entry.to_v1_task(params.history_length, include_artifacts);
            if v1.tenant.as_deref() != params.tenant.as_deref() {
                continue;
            }
            if let Some(ref ctx) = params.context_id {
                if &v1.context_id != ctx {
                    continue;
                }
            }
            if let Some(status) = params.status {
                if v1.status.state != status {
                    continue;
                }
            }
            matched.push(v1);
        }

        let total_size = matched.len();
        let start = offset.min(total_size);
        let end = (start + page_size).min(total_size);
        let next_page_token = if end < total_size {
            end.to_string()
        } else {
            String::new()
        };
        ListTasksResponse {
            tasks: matched[start..end].to_vec(),
            next_page_token,
            page_size,
            total_size,
        }
    }

    #[cfg(test)]
    pub(super) async fn len(&self) -> usize {
        self.tasks.lock().await.len()
    }

    #[cfg(test)]
    pub(super) async fn mark_completed_for_test(&self, id: &str) {
        if let Some(entry) = self.tasks.lock().await.get(id) {
            entry.transition(A2aTaskState::Completed, Some("done".to_string()));
        }
    }
}

#[derive(Debug, Deserialize)]
pub(super) struct A2aCreateTaskRequest {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    query: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    message: Option<Value>,
    #[serde(default)]
    max_iterations: Option<u32>,
    #[serde(default)]
    top_k: Option<u32>,
    #[serde(default)]
    stream: Option<bool>,
}

fn extract_task_query(req: &A2aCreateTaskRequest) -> Option<String> {
    if let Some(q) = req
        .query
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(q.to_string());
    }
    if let Some(p) = req
        .prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(p.to_string());
    }
    let msg = req.message.as_ref()?;
    if let Some(parts) = msg.get("parts").and_then(Value::as_array) {
        let joined: Vec<&str> = parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if !joined.is_empty() {
            return Some(joined.join("\n"));
        }
    }
    msg.get("text")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn wants_sse(headers: &HeaderMap, uri: Option<&Uri>, stream_flag: Option<bool>) -> bool {
    if stream_flag == Some(true) {
        return true;
    }
    if uri.and_then(|u| u.query()).is_some_and(|q| {
        q.split('&')
            .any(|pair| pair == "stream=true" || pair == "stream=1")
    }) {
        return true;
    }
    headers
        .get(axum::http::header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| s.to_ascii_lowercase().contains("text/event-stream"))
}

fn sse_stream_for_entry(entry: Arc<A2aTaskEntry>) -> Response {
    let (tx, rx) = mpsc::unbounded_channel::<std::result::Result<Event, Infallible>>();
    tokio::spawn(async move {
        let (backlog, mut closed, mut rx_ev) = entry.subscribe();
        let mut next_idx = backlog.len();
        for ev in backlog {
            let _ = tx.send(Ok(Event::default().data(ev)));
        }
        while !closed {
            match rx_ev.recv().await {
                Ok((idx, payload)) => {
                    if idx >= next_idx {
                        let _ = tx.send(Ok(Event::default().data(payload)));
                        next_idx = idx + 1;
                    }
                    if entry.closed.load(Ordering::Acquire) {
                        let (tail, _) = {
                            let log = entry
                                .events
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            (
                                log.get(next_idx..)
                                    .map(<[String]>::to_vec)
                                    .unwrap_or_default(),
                                true,
                            )
                        };
                        for ev in tail {
                            let _ = tx.send(Ok(Event::default().data(ev)));
                        }
                        closed = true;
                    }
                }
                Err(broadcast::error::RecvError::Lagged(_)) => {
                    let (missed, is_closed) = {
                        let log = entry
                            .events
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        (
                            log.get(next_idx..)
                                .map(<[String]>::to_vec)
                                .unwrap_or_default(),
                            entry.closed.load(Ordering::Acquire),
                        )
                    };
                    next_idx += missed.len();
                    for ev in missed {
                        let _ = tx.send(Ok(Event::default().data(ev)));
                    }
                    closed = is_closed;
                }
                Err(broadcast::error::RecvError::Closed) => {
                    closed = true;
                }
            }
        }
        let _ = tx.send(Ok(Event::default().data("[DONE]")));
    });
    Sse::new(stream::wrappers::UnboundedReceiverStream::new(rx))
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("keep-alive"),
        )
        .into_response()
}

fn with_legacy_deprecation_headers(mut resp: Response) -> Response {
    resp.headers_mut()
        .insert("Deprecation", HeaderValue::from_static("true"));
    resp.headers_mut().insert(
        header::LINK,
        HeaderValue::from_static("</a2a/v1/message:send>; rel=\"successor-version\""),
    );
    resp
}

pub(super) fn spawn_a2a_research_task(
    state: HttpApiState,
    entry: Arc<A2aTaskEntry>,
    query: String,
    top_k: u32,
    max_iterations: usize,
    queue_tier: QueueTier,
    receipt_ctx: ReceiptRequestContext,
) {
    tokio::spawn(async move {
        let _permit = state
            .scheduler
            .acquire(queue_tier == QueueTier::Contributor)
            .await;
        entry.transition(
            A2aTaskState::Working,
            Some("Running federated deep research".to_string()),
        );
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<ResearchStreamEvent>();
        let ev_entry = entry.clone();
        let forwarder = tokio::spawn(async move {
            while let Some(ev) = ev_rx.recv().await {
                if let ResearchStreamEvent::SubQueryCompleted {
                    iteration,
                    sub_query_id,
                    answer,
                    served_by,
                    ..
                } = ev
                {
                    ev_entry.append_artifact(
                        "sub_query_finding",
                        vec![json!({ "type": "text", "text": answer })],
                        json!({
                            "iteration": iteration,
                            "sub_query_id": sub_query_id,
                            "served_by": served_by,
                        }),
                    );
                }
            }
        });

        let result = run_research_for_a2a(&state, &query, top_k, max_iterations, Some(ev_tx)).await;
        let _ = forwarder.await;
        let terminal_state = match result {
            Ok((report, rag_route_peers, rag_chunk_blake3)) => {
                let task_id = entry.snapshot().id;
                let model = state
                    .model_ids
                    .first()
                    .map(String::as_str)
                    .unwrap_or("harmony-default");
                let mut metadata = json!({
                    "peers_used": report.peers_used(),
                    "sub_queries": report.sub_answers.len(),
                    "parametric_fallback": report.parametric_fallback,
                    "rag_route_peers": rag_route_peers,
                });
                if let Some(signed) = build_research_receipt(
                    &state,
                    &receipt_ctx,
                    model,
                    &task_id,
                    &report.answer,
                    rag_chunk_blake3,
                    &rag_route_peers,
                ) {
                    if let (Some(obj), Ok(val)) =
                        (metadata.as_object_mut(), serde_json::to_value(signed))
                    {
                        obj.insert("inference_receipt".to_string(), val);
                    }
                }
                entry.append_artifact(
                    "deep_research_report",
                    vec![json!({ "type": "text", "text": report.answer })],
                    metadata,
                );
                entry.transition(
                    A2aTaskState::Completed,
                    Some("Deep research completed".to_string()),
                );
                A2aV1TaskState::Completed
            }
            Err(e) => {
                entry.transition(A2aTaskState::Failed, Some(format!("{e:#}")));
                A2aV1TaskState::Failed
            }
        };
        if let Some(cfg) = entry.take_push_notification() {
            if state.webhook_guard.is_enabled() {
                let task_id = entry.snapshot().id;
                let signer = state.net.jws_signer();
                if let Err(err) = state
                    .webhook_guard
                    .deliver_task_update(
                        &signer,
                        &cfg.url,
                        &task_id,
                        terminal_state,
                        cfg.token.as_deref(),
                    )
                    .await
                {
                    tracing::warn!(task_id = %task_id, error = %err, "A2A push-notification webhook delivery failed");
                }
            }
        }
    });
}

pub(super) async fn create_a2a_task(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    headers: HeaderMap,
    Json(req): Json<A2aCreateTaskRequest>,
) -> Response {
    let peer_addr = connect_info.map(|Extension(c)| c.0);
    if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, true).await {
        return *resp;
    }
    let queue_tier = resolve_caller_queue_tier(&state, &headers);
    state.record_queue_tier(queue_tier);
    let Some(query) = extract_task_query(&req) else {
        return error_response(
            StatusCode::BAD_REQUEST,
            "A2A task request must provide a non-empty query or message.parts[].text".to_string(),
        );
    };
    let caller_id = req
        .id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    if let Some(ref id) = caller_id {
        if id.len() > 128 || id.chars().any(|c| c.is_control() || c == '/' || c == '\\') {
            return error_response(
                StatusCode::BAD_REQUEST,
                "A2A task id must be <= 128 chars without control characters or path separators"
                    .to_string(),
            );
        }
    }
    let entry = if let Some(id) = caller_id {
        let Some(entry) = state.a2a_tasks.create(id.clone()).await else {
            return error_response(
                StatusCode::CONFLICT,
                format!("A2A task '{id}' already exists"),
            );
        };
        entry
    } else {
        let mut created = None;
        for _ in 0..4 {
            let candidate = format!("a2a-{}", random_hex_128());
            if let Some(entry) = state.a2a_tasks.create(candidate).await {
                created = Some(entry);
                break;
            }
        }
        let Some(entry) = created else {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "failed to allocate unique A2A task id".to_string(),
            );
        };
        entry
    };
    let stream_now = wants_sse(&headers, None, req.stream);
    let max_iterations = req
        .max_iterations
        .unwrap_or(state.default_max_iterations)
        .clamp(1, 5) as usize;
    let top_k = super::rag_research::resolve_deep_research_top_k(req.top_k);
    let receipt_ctx = extract_receipt_context(&state, &headers);

    spawn_a2a_research_task(
        state,
        entry.clone(),
        query,
        top_k,
        max_iterations,
        queue_tier,
        receipt_ctx,
    );

    let resp = if stream_now {
        sse_stream_for_entry(entry)
    } else {
        (StatusCode::ACCEPTED, Json(entry.snapshot())).into_response()
    };
    with_legacy_deprecation_headers(resp)
}

pub(super) async fn get_a2a_task(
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
    let Some(entry) = state.a2a_tasks.get(&id).await else {
        return error_response(StatusCode::NOT_FOUND, format!("A2A task '{id}' not found"));
    };
    let resp = if wants_sse(&headers, Some(&uri), None) {
        sse_stream_for_entry(entry)
    } else {
        Json(entry.snapshot()).into_response()
    };
    with_legacy_deprecation_headers(resp)
}
