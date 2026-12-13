//! Runtime RAG corpus ingestion, deduplication, listing, and deletion
//! endpoints (`/v1/rag/documents`, `/v1/rag/documents/{id}`).

use super::auth::{authorize_and_rate_limit, error_response};
use super::{unix_now, HttpApiState};
use axum::body::Bytes;
use axum::extract::{ConnectInfo, Path, State};
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use knowledge_plane::{
    compress_payload_zstd, compute_normalized_blake3, hrw_select_owners, normalize_document_text,
};
use protocol::{
    Message, NodeRole, RagDocDeleteRequest, RagDocListRequest, RagDocumentMetadata,
    RagIngestRequest,
};
use serde::Deserialize;
use serde_json::json;
use std::collections::HashSet;
use std::net::SocketAddr;
use std::time::Duration;
use tokio::task::JoinSet;

const DOC_RPC_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Debug, Deserialize)]
struct JsonIngestPayload {
    filename: String,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    content_base64: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
}

struct ParsedDocumentInput {
    filename: String,
    raw_bytes: Vec<u8>,
    mime_type: Option<String>,
    tags: Vec<String>,
}

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !clean.len().is_multiple_of(4) {
        return Err("invalid base64 length".to_string());
    }
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for quad in clean.as_chunks::<4>().0 {
        let a = val(quad[0]).ok_or_else(|| "invalid base64 byte".to_string())?;
        let b = val(quad[1]).ok_or_else(|| "invalid base64 byte".to_string())?;
        out.push((a << 2) | (b >> 4));
        if quad[2] != b'=' {
            let c = val(quad[2]).ok_or_else(|| "invalid base64 byte".to_string())?;
            out.push((b << 4) | (c >> 2));
            if quad[3] != b'=' {
                let d = val(quad[3]).ok_or_else(|| "invalid base64 byte".to_string())?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

fn parse_query_param(uri: &Uri, key: &str) -> Option<String> {
    let q = uri.query()?;
    for pair in q.split('&') {
        let (k, v) = pair.split_once('=')?;
        if k == key && !v.is_empty() {
            return Some(percent_decode(v));
        }
    }
    None
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(v) = u8::from_str_radix(hex, 16) {
                    out.push(v);
                    i += 3;
                    continue;
                }
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_tags_field(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.starts_with('[') {
        if let Ok(parsed) = serde_json::from_str::<Vec<String>>(trimmed) {
            return parsed
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
        }
    }
    trimmed
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn extract_boundary(content_type: &str) -> Option<String> {
    for param in content_type.split(';').skip(1) {
        let trimmed = param.trim();
        if let Some((k, v)) = trimmed.split_once('=') {
            if k.trim().eq_ignore_ascii_case("boundary") {
                let b = v.trim().trim_matches('"').trim();
                if !b.is_empty() {
                    return Some(b.to_string());
                }
            }
        }
    }
    None
}

fn find_subslice(haystack: &[u8], needle: &[u8], start: usize) -> Option<usize> {
    if needle.is_empty() || start + needle.len() > haystack.len() {
        return None;
    }
    haystack[start..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|pos| start + pos)
}

fn parse_content_disposition(header_val: &str) -> (Option<String>, Option<String>) {
    let mut name = None;
    let mut filename = None;
    for part in header_val.split(';') {
        if let Some((k, v)) = part.trim().split_once('=') {
            let key = k.trim();
            let val = v.trim().trim_matches('"').to_string();
            if key.eq_ignore_ascii_case("name") {
                name = Some(val);
            } else if key.eq_ignore_ascii_case("filename") {
                filename = Some(val);
            }
        }
    }
    (name, filename)
}

fn parse_multipart_input(content_type: &str, body: &[u8]) -> Result<ParsedDocumentInput, String> {
    let boundary =
        extract_boundary(content_type).ok_or_else(|| "missing multipart boundary".to_string())?;
    let delim = format!("--{boundary}").into_bytes();
    let mut pos =
        find_subslice(body, &delim, 0).ok_or_else(|| "invalid multipart body".to_string())?;

    let mut file_bytes: Option<Vec<u8>> = None;
    let mut file_name: Option<String> = None;
    let mut explicit_name: Option<String> = None;
    let mut text_content: Option<Vec<u8>> = None;
    let mut mime_type: Option<String> = None;
    let mut tags = Vec::new();

    loop {
        pos += delim.len();
        if body.get(pos..pos + 2) == Some(b"--") {
            break;
        }
        if body.get(pos..pos + 2) == Some(b"\r\n") {
            pos += 2;
        } else if body.get(pos..pos + 1) == Some(b"\n") {
            pos += 1;
        }
        let next = find_subslice(body, &delim, pos)
            .ok_or_else(|| "unterminated multipart part".to_string())?;
        let mut part = &body[pos..next];
        if part.ends_with(b"\r\n") {
            part = &part[..part.len() - 2];
        } else if part.ends_with(b"\n") {
            part = &part[..part.len() - 1];
        }

        let (hdr_bytes, payload) = if let Some(idx) = find_subslice(part, b"\r\n\r\n", 0) {
            (&part[..idx], &part[idx + 4..])
        } else if let Some(idx) = find_subslice(part, b"\n\n", 0) {
            (&part[..idx], &part[idx + 2..])
        } else {
            return Err("malformed multipart headers".to_string());
        };
        let headers_str = std::str::from_utf8(hdr_bytes)
            .map_err(|_| "invalid UTF-8 in multipart headers".to_string())?;
        let mut field_name = None;
        let mut part_filename = None;
        let mut part_mime = None;
        for line in headers_str.lines() {
            if let Some((k, v)) = line.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-disposition") {
                    let (n, f) = parse_content_disposition(v);
                    field_name = n;
                    part_filename = f;
                } else if k.trim().eq_ignore_ascii_case("content-type") {
                    part_mime = Some(v.trim().to_string());
                }
            }
        }
        match field_name.as_deref() {
            Some("file") => {
                if file_name.is_none() {
                    file_name = part_filename;
                }
                if mime_type.is_none() {
                    mime_type = part_mime;
                }
                file_bytes = Some(payload.to_vec());
            }
            Some("filename") => {
                let s = String::from_utf8_lossy(payload).trim().to_string();
                if !s.is_empty() {
                    explicit_name = Some(s);
                }
            }
            Some("content") => {
                text_content = Some(payload.to_vec());
            }
            Some("tags") => {
                tags.extend(parse_tags_field(&String::from_utf8_lossy(payload)));
            }
            _ if part_filename.is_some() && file_bytes.is_none() => {
                file_name = part_filename;
                mime_type = part_mime;
                file_bytes = Some(payload.to_vec());
            }
            _ => {}
        }
        pos = next;
    }

    let raw_bytes = file_bytes
        .or(text_content)
        .ok_or_else(|| "multipart payload missing 'file' or 'content' part".to_string())?;
    let filename = explicit_name
        .or(file_name)
        .unwrap_or_else(|| "uploaded-document.txt".to_string());
    Ok(ParsedDocumentInput {
        filename,
        raw_bytes,
        mime_type,
        tags,
    })
}
fn parse_document_request(headers: &HeaderMap, body: &[u8]) -> Result<ParsedDocumentInput, String> {
    let ct = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json");
    if ct.to_ascii_lowercase().contains("multipart/form-data") {
        return parse_multipart_input(ct, body);
    }
    let payload: JsonIngestPayload =
        serde_json::from_slice(body).map_err(|e| format!("invalid JSON payload: {e}"))?;
    let filename = payload.filename.trim().to_string();
    if filename.is_empty() {
        return Err("filename must not be empty".to_string());
    }
    let raw_bytes = if let Some(b64) = payload.content_base64 {
        decode_base64(&b64)?
    } else if let Some(text) = payload.content {
        text.into_bytes()
    } else {
        return Err("either 'content' or 'content_base64' must be provided".to_string());
    };
    Ok(ParsedDocumentInput {
        filename,
        raw_bytes,
        mime_type: None,
        tags: payload.tags,
    })
}

fn eligible_knowledge_silos(state: &HttpApiState) -> Vec<String> {
    let mut candidates: Vec<String> = if state.rag_private || state.air_gapped {
        Vec::new()
    } else {
        state
            .net
            .registry()
            .healthy_infos()
            .into_iter()
            .filter(|info| {
                info.capability.peer_id != state.local_peer_id
                    && (matches!(info.role, NodeRole::Hybrid | NodeRole::KnowledgeContributor)
                        || info
                            .knowledge
                            .as_ref()
                            .is_some_and(|k| k.embedder_id == state.embedder.id()))
            })
            .map(|info| info.capability.peer_id)
            .collect()
    };
    if state.knowledge.is_some() {
        candidates.push(state.local_peer_id.clone());
    }
    candidates.sort();
    candidates.dedup();
    candidates
}

async fn invalidate_response_caches(state: &HttpApiState) {
    state.exact_cache.lock().await.clear();
    state.semantic_cache.lock().await.clear();
}

pub(super) async fn post_rag_document(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let peer_addr = connect_info.map(|Extension(c)| c.0);
    if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, true).await {
        return *resp;
    }
    let parsed = match parse_document_request(&headers, &body) {
        Ok(p) => p,
        Err(msg) => return error_response(StatusCode::BAD_REQUEST, msg),
    };
    let extracted = match knowledge_plane::ModalityRegistry::with_defaults(None)
        .extract(
            &parsed.filename,
            parsed.mime_type.as_deref(),
            &parsed.raw_bytes,
        )
        .await
    {
        Ok(doc) => doc,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let normalized = normalize_document_text(&extracted.normalized_text);
    if normalized.is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "document content must not be empty".to_string(),
        );
    }
    let (_, _, doc_blake3) = compute_normalized_blake3(&normalized);
    let candidates = eligible_knowledge_silos(&state);
    let owners = hrw_select_owners(&doc_blake3, &candidates, 1);
    let timestamp_ms = unix_now().saturating_mul(1000);

    if let Some(primary) = owners.first() {
        if primary != &state.local_peer_id {
            let norm_bytes = normalized.as_bytes().to_vec();
            let compressed =
                tokio::task::spawn_blocking(move || compress_payload_zstd(&norm_bytes))
                    .await
                    .ok()
                    .and_then(Result::ok);
            if let Some((compressed_body, uncompressed_len)) = compressed {
                let req = Message::RagIngestRequest(RagIngestRequest {
                    filename: parsed.filename.clone(),
                    compressed_body: bytes::Bytes::from(compressed_body),
                    uncompressed_len,
                    tags: parsed.tags.clone(),
                    timestamp_ms,
                });
                if let Ok(Message::RagIngestResponse(resp)) = state
                    .net
                    .transport()
                    .request_with_timeout(primary, &req, DOC_RPC_TIMEOUT)
                    .await
                {
                    if !resp.deduplicated {
                        invalidate_response_caches(&state).await;
                    }
                    return Json(json!({
                        "document_id": resp.document_id,
                        "blake3": resp.blake3_hex,
                        "deduplicated": resp.deduplicated,
                        "filename": resp.filename,
                        "chunks_indexed": resp.chunks_indexed,
                        "total_documents": resp.total_documents,
                    }))
                    .into_response();
                }
            }
        }
    }

    let Some(local) = &state.knowledge else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "no knowledge silo is available to host this document".to_string(),
        );
    };
    match local
        .ingest_two_speed(
            state.net.clone(),
            state.embedder.clone(),
            parsed.filename,
            &parsed.raw_bytes,
            parsed.mime_type.as_deref(),
            parsed.tags,
            timestamp_ms,
        )
        .await
    {
        Ok(out) => {
            if !out.deduplicated {
                invalidate_response_caches(&state).await;
            }
            Json(json!({
                "document_id": out.document_id,
                "blake3": out.blake3_hex,
                "deduplicated": out.deduplicated,
                "filename": out.filename,
                "chunks_indexed": out.chunks_indexed,
                "total_documents": out.total_documents,
            }))
            .into_response()
        }
        Err(e) => error_response(StatusCode::BAD_REQUEST, format!("{e:#}")),
    }
}

pub(super) async fn get_rag_documents(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    let peer_addr = connect_info.map(|Extension(c)| c.0);
    if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, false).await {
        return *resp;
    }
    let tag_filter = parse_query_param(&uri, "tag");
    let mut all_docs: Vec<RagDocumentMetadata> = Vec::new();
    if let Some(local) = &state.knowledge {
        if let Ok(local_docs) = local.list_local_documents(tag_filter.clone()).await {
            all_docs.extend(local_docs);
        }
    }

    let remote_peers: Vec<String> = eligible_knowledge_silos(&state)
        .into_iter()
        .filter(|p| p != &state.local_peer_id)
        .collect();
    let mut joins = JoinSet::new();
    for peer in remote_peers {
        let net = state.net.clone();
        let filter = tag_filter.clone();
        joins.spawn(async move {
            let req = Message::RagDocListRequest(RagDocListRequest { tag_filter: filter });
            match net
                .transport()
                .request_with_timeout(&peer, &req, DOC_RPC_TIMEOUT)
                .await
            {
                Ok(Message::RagDocListResponse(resp)) => resp.documents,
                _ => Vec::new(),
            }
        });
    }
    while let Some(res) = joins.join_next().await {
        if let Ok(docs) = res {
            all_docs.extend(docs);
        }
    }

    let mut seen = HashSet::new();
    all_docs.retain(|doc| seen.insert((doc.document_id.clone(), doc.source_peer.clone())));
    all_docs.sort_by(|a, b| {
        b.timestamp_ms
            .cmp(&a.timestamp_ms)
            .then_with(|| a.document_id.cmp(&b.document_id))
    });

    let items: Vec<serde_json::Value> = all_docs
        .iter()
        .map(|doc| {
            json!({
                "document_id": doc.document_id,
                "blake3": doc.blake3_hex,
                "filename": doc.filename,
                "chunks": doc.chunks,
                "compressed_bytes": doc.compressed_bytes,
                "source_peer": doc.source_peer,
                "timestamp": doc.timestamp_ms,
                "tags": doc.tags,
                "vectors_ready": doc.vectors_ready,
            })
        })
        .collect();
    let total_documents = items.len();
    Json(json!({
        "documents": items,
        "total_documents": total_documents,
    }))
    .into_response()
}

pub(super) async fn delete_rag_document(
    State(state): State<HttpApiState>,
    Path(id): Path<String>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    let peer_addr = connect_info.map(|Extension(c)| c.0);
    if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, true).await {
        return *resp;
    }
    let tag = parse_query_param(&uri, "tag");
    let mut any_deleted = false;
    let mut tag_detached_only = false;
    let mut chunks_removed = 0u64;
    let mut remaining_total = 0u64;

    if let Some(local) = &state.knowledge {
        if let Ok(out) = local
            .delete_local_document(&state.net, id.clone(), tag.clone())
            .await
        {
            if out.deleted {
                any_deleted = true;
                tag_detached_only |= out.tag_detached_only;
                chunks_removed = chunks_removed.saturating_add(out.chunks_removed as u64);
            }
            remaining_total = remaining_total.saturating_add(out.total_documents as u64);
        }
    }

    let remote_peers: Vec<String> = eligible_knowledge_silos(&state)
        .into_iter()
        .filter(|p| p != &state.local_peer_id)
        .collect();
    let mut joins = JoinSet::new();
    for peer in remote_peers {
        let net = state.net.clone();
        let doc_id = id.clone();
        let tag_clone = tag.clone();
        joins.spawn(async move {
            let req = Message::RagDocDeleteRequest(RagDocDeleteRequest {
                document_id: doc_id,
                tag: tag_clone,
            });
            net.transport()
                .request_with_timeout(&peer, &req, DOC_RPC_TIMEOUT)
                .await
        });
    }
    while let Some(res) = joins.join_next().await {
        if let Ok(Ok(Message::RagDocDeleteResponse(resp))) = res {
            if resp.deleted {
                any_deleted = true;
                tag_detached_only |= resp.tag_detached_only;
                chunks_removed = chunks_removed.saturating_add(u64::from(resp.chunks_removed));
            }
            remaining_total = remaining_total.saturating_add(u64::from(resp.total_documents));
        }
    }

    if !any_deleted {
        return error_response(StatusCode::NOT_FOUND, format!("document '{id}' not found"));
    }
    invalidate_response_caches(&state).await;
    Json(json!({
        "document_id": id,
        "deleted": true,
        "tag_detached_only": tag_detached_only,
        "chunks_removed": chunks_removed,
        "total_documents": remaining_total,
    }))
    .into_response()
}
