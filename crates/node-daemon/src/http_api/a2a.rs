//! Agent-to-Agent (A2A) interoperability endpoints:
//! `GET /.well-known/agent.json`, `POST /v1/a2a/tasks`, and `GET /v1/a2a/tasks/{id}`
//! with live & replayed SSE `status_update` / `artifact_update` streaming.

use super::auth::{authorize_and_rate_limit, error_response, resolve_caller_queue_tier};
use super::rag_research::run_research_for_a2a;
use super::scheduler::QueueTier;
use super::{random_hex_128, unix_now, HttpApiState};
use crate::rlm_dispatch::ResearchStreamEvent;
use axum::extract::{ConnectInfo, Path, State};
use axum::http::{HeaderMap, StatusCode, Uri};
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
}

pub(super) struct A2aTaskEntry {
    snapshot: StdMutex<A2aTaskSnapshot>,
    events: StdMutex<Vec<String>>,
    closed: AtomicBool,
    tx: broadcast::Sender<(usize, String)>,
}

impl A2aTaskEntry {
    fn new(id: String) -> Arc<Self> {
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
        let snapshot = A2aTaskSnapshot {
            id,
            status,
            state_history: vec![A2aTaskState::Submitted],
            artifacts: Vec::new(),
        };
        let (tx, _) = broadcast::channel(256);
        Arc::new(Self {
            snapshot: StdMutex::new(snapshot),
            events: StdMutex::new(vec![init_event]),
            closed: AtomicBool::new(false),
            tx,
        })
    }

    fn push_event(&self, payload: String) {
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
    }

    fn is_finished(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    fn transition(&self, state: A2aTaskState, message: Option<String>) {
        let status = A2aTaskStatusRecord {
            state,
            timestamp_ms: unix_now().saturating_mul(1000),
            message,
        };
        let id = {
            let mut snap = self
                .snapshot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            snap.status = status.clone();
            snap.state_history.push(state);
            snap.id.clone()
        };
        let ev = json!({
            "type": "status_update",
            "id": id,
            "status": status,
        })
        .to_string();
        self.push_event(ev);
        if matches!(state, A2aTaskState::Completed | A2aTaskState::Failed) {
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
        let (id, artifact) = {
            let mut snap = self
                .snapshot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let index = snap.artifacts.len();
            let artifact = A2aArtifact {
                name: name.to_string(),
                index,
                parts,
                metadata,
            };
            snap.artifacts.push(artifact.clone());
            (snap.id.clone(), artifact)
        };
        let ev = json!({
            "type": "artifact_update",
            "id": id,
            "artifact": artifact,
        })
        .to_string();
        self.push_event(ev);
    }

    pub(super) fn snapshot(&self) -> A2aTaskSnapshot {
        self.snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn subscribe(&self) -> (Vec<String>, bool, broadcast::Receiver<(usize, String)>) {
        let log = self
            .events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let closed = self.closed.load(Ordering::Acquire);
        (log.clone(), closed, self.tx.subscribe())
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
        let mut order = self.order.lock().await;
        let mut tasks = self.tasks.lock().await;
        if tasks.contains_key(&id) {
            return None;
        }
        let entry = A2aTaskEntry::new(id.clone());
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

pub(super) async fn get_agent_card(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    headers: HeaderMap,
) -> Response {
    if state.air_gapped || state.require_auth_agent_card {
        let peer_addr = connect_info.map(|Extension(c)| c.0);
        if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, false).await {
            return *resp;
        }
    }
    let host = headers
        .get(axum::http::header::HOST)
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("127.0.0.1:8000");
    let auth_schemes = if state.has_api_key() {
        vec!["Bearer"]
    } else {
        Vec::new()
    };
    let scheme = if state.http_tls_enabled {
        "https"
    } else {
        "http"
    };
    Json(json!({
        "name": "Harmony Sovereign Gateway",
        "description": "Decentralized speculative-decoding inference, federated RAG, and Starlark recursive deep-research gateway.",
        "version": env!("CARGO_PKG_VERSION"),
        "url": format!("{scheme}://{host}"),
        "capabilities": {
            "streaming": true,
            "stateTransitionHistory": true
        },
        "authentication": {
            "schemes": auth_schemes
        },
        "defaultInputModes": ["text"],
        "defaultOutputModes": ["text", "application/json"],
        "skills": [
            {
                "id": "federated-rag",
                "name": "Federated RAG Retrieval",
                "description": "Hybrid BM25 + TurboQuant federated retrieval across mesh knowledge silos."
            },
            {
                "id": "deep-research",
                "name": "Starlark Deep Research",
                "description": "Recursive sub-query decomposition and synthesis with sub-agent context isolation."
            },
            {
                "id": "openai-chat-tools",
                "name": "OpenAI Chat & Grammar-Constrained Tool Calling",
                "description": "Grammar-masked JSON Schema outputs and OpenAI-compatible function calling."
            }
        ]
    }))
    .into_response()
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

    let bg_state = state.clone();
    let bg_entry = entry.clone();
    tokio::spawn(async move {
        let _permit = bg_state
            .scheduler
            .acquire(queue_tier == QueueTier::Contributor)
            .await;
        bg_entry.transition(
            A2aTaskState::Working,
            Some("Running federated deep research".to_string()),
        );
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<ResearchStreamEvent>();
        let ev_entry = bg_entry.clone();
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

        let result =
            run_research_for_a2a(&bg_state, &query, top_k, max_iterations, Some(ev_tx)).await;
        let _ = forwarder.await;
        match result {
            Ok((report, rag_route_peers)) => {
                bg_entry.append_artifact(
                    "deep_research_report",
                    vec![json!({ "type": "text", "text": report.answer })],
                    json!({
                        "peers_used": report.peers_used(),
                        "sub_queries": report.sub_answers.len(),
                        "parametric_fallback": report.parametric_fallback,
                        "rag_route_peers": rag_route_peers,
                    }),
                );
                bg_entry.transition(
                    A2aTaskState::Completed,
                    Some("Deep research completed".to_string()),
                );
            }
            Err(e) => {
                bg_entry.transition(A2aTaskState::Failed, Some(format!("{e:#}")));
            }
        }
    });

    if stream_now {
        sse_stream_for_entry(entry)
    } else {
        (StatusCode::ACCEPTED, Json(entry.snapshot())).into_response()
    }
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
    if wants_sse(&headers, Some(&uri), None) {
        sse_stream_for_entry(entry)
    } else {
        Json(entry.snapshot()).into_response()
    }
}
