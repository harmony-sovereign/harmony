//! Hot-swappable LoRA / DoRA Safetensors adapter directory loader, byte-bounded
//! peer cache, and BLAKE3-verified QUIC streaming (`AdapterManifestRequest` /
//! `AdapterChunkRequest`).

use crate::handler::{protocol_error, NodeHandler};
use anyhow::{bail, Context, Result};
use bytes::Bytes;
use compute_plane::{
    is_valid_safetensors_filename, load_sha256sums_from_dir, validate_contained_file_with_security,
    validate_relative_filename, verify_file_checksum_against_manifest, ModelLoadSecurity,
};
use control_plane::ControlPlaneNetwork;
use protocol::{
    AdapterChunkRequest, AdapterChunkResponse, AdapterDescriptor, AdapterManifestRequest,
    AdapterManifestResponse, Message, RpcErrorCode,
};
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, RwLock};
use tracing::debug;

/// Default chunk size when streaming Safetensors adapter payloads over QUIC (256 KiB).
pub const ADAPTER_CHUNK_BYTES: u32 = 256 * 1024;
/// Upper bound on a single streamed adapter payload (512 MiB).
const MAX_ADAPTER_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Debug, Clone)]
struct StoredAdapter {
    descriptor: AdapterDescriptor,
    bytes: Bytes,
}

#[derive(Debug, Default)]
struct AdapterCacheInner {
    max_bytes: usize,
    used_bytes: usize,
    order: VecDeque<String>,
    entries: HashMap<String, StoredAdapter>,
}

/// Thread-safe byte-bounded store of hosted and QUIC-fetched LoRA / DoRA adapters.
#[derive(Debug)]
pub struct AdapterStore {
    inner: RwLock<AdapterCacheInner>,
    fetch_locks: tokio::sync::Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
}

impl Default for AdapterStore {
    fn default() -> Self {
        Self::new(512 * 1024 * 1024)
    }
}

impl AdapterStore {
    /// Create a new [`AdapterStore`] bounded by `max_bytes` (`0` = unbounded).
    pub fn new(max_bytes: usize) -> Self {
        Self {
            inner: RwLock::new(AdapterCacheInner {
                max_bytes,
                used_bytes: 0,
                order: VecDeque::new(),
                entries: HashMap::new(),
            }),
            fetch_locks: tokio::sync::Mutex::new(HashMap::new()),
        }
    }

    async fn adapter_fetch_lock(&self, adapter_id: &str) -> Arc<tokio::sync::Mutex<()>> {
        let mut locks = self.fetch_locks.lock().await;
        locks
            .entry(adapter_id.to_string())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone()
    }

    /// Insert an adapter payload into the store, evicting older entries if needed.
    pub fn insert(&self, descriptor: AdapterDescriptor, bytes: Bytes) {
        let mut guard = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = descriptor.adapter_id.clone();
        let incoming = bytes.len().max(1);
        if let Some(prev) = guard.entries.remove(&id) {
            guard.used_bytes = guard.used_bytes.saturating_sub(prev.bytes.len().max(1));
            if let Some(pos) = guard.order.iter().position(|k| k == &id) {
                guard.order.remove(pos);
            }
        }
        if guard.max_bytes > 0 {
            while guard.used_bytes.saturating_add(incoming) > guard.max_bytes {
                let Some(oldest) = guard.order.pop_front() else {
                    break;
                };
                if let Some(removed) = guard.entries.remove(&oldest) {
                    guard.used_bytes = guard.used_bytes.saturating_sub(removed.bytes.len().max(1));
                }
            }
        }
        guard.used_bytes = guard.used_bytes.saturating_add(incoming);
        guard.order.push_back(id.clone());
        guard
            .entries
            .insert(id, StoredAdapter { descriptor, bytes });
    }

    /// Return descriptors of all adapters currently stored locally.
    pub fn descriptors(&self) -> Vec<AdapterDescriptor> {
        let guard = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .order
            .iter()
            .filter_map(|id| guard.entries.get(id).map(|s| s.descriptor.clone()))
            .collect()
    }

    /// Fetch descriptor + raw bytes for `adapter_id`, if present.
    pub fn get(&self, adapter_id: &str) -> Option<(AdapterDescriptor, Bytes)> {
        let guard = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .entries
            .get(adapter_id)
            .map(|s| (s.descriptor.clone(), s.bytes.clone()))
    }
}

fn parse_adapter_config(config_path: &Path) -> (String, u16, f32, bool) {
    let raw = match std::fs::read_to_string(config_path) {
        Ok(s) => s,
        Err(_) => return ("swarm-auto".to_string(), 8, 16.0, false),
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return ("swarm-auto".to_string(), 8, 16.0, false);
    };
    let rank = v["r"]
        .as_u64()
        .and_then(|r| u16::try_from(r).ok())
        .filter(|&r| r > 0)
        .unwrap_or(8);
    let alpha = v["lora_alpha"]
        .as_f64()
        .map(|a| a as f32)
        .filter(|a| a.is_finite() && *a > 0.0)
        .unwrap_or(f32::from(rank) * 2.0);
    let is_dora = v["use_dora"].as_bool().unwrap_or(false);
    let base_model = v["base_model_name_or_path"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("swarm-auto")
        .to_string();
    (base_model, rank, alpha, is_dora)
}

fn load_adapter_subdir(
    dir_security: &ModelLoadSecurity,
    path: &Path,
    adapter_id: &str,
) -> Result<Option<(AdapterDescriptor, Bytes)>> {
    validate_relative_filename(adapter_id).map_err(|e| anyhow::anyhow!(e.to_string()))?;
    let canon_sub = std::fs::canonicalize(path)
        .with_context(|| format!("canonicalizing {}", path.display()))?;
    if let Some(root) = dir_security.containment_root.as_deref() {
        let canon_root = std::fs::canonicalize(root)?;
        if !canon_sub.starts_with(&canon_root) {
            bail!(
                "LoRA adapter directory {} escapes --lora-dir root {}",
                path.display(),
                canon_root.display()
            );
        }
    }
    if std::fs::symlink_metadata(path.join("adapter_model.safetensors")).is_err() {
        return Ok(None);
    }
    let verified_weights =
        validate_contained_file_with_security(path, "adapter_model.safetensors", dir_security)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    let sub_manifest =
        load_sha256sums_from_dir(path, dir_security).map_err(|e| anyhow::anyhow!(e.to_string()))?;
    verify_file_checksum_against_manifest(
        "adapter_model.safetensors",
        &verified_weights,
        sub_manifest.as_ref(),
        dir_security.require_checksums,
        true,
    )
    .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    let raw = std::fs::read(&verified_weights)
        .with_context(|| format!("reading {}", verified_weights.display()))?;
    let (base_model, rank, alpha, is_dora) =
        if std::fs::symlink_metadata(path.join("adapter_config.json")).is_ok() {
            let verified_cfg =
                validate_contained_file_with_security(path, "adapter_config.json", dir_security)
                    .map_err(|e| anyhow::anyhow!(e.to_string()))?;
            parse_adapter_config(&verified_cfg)
        } else {
            ("swarm-auto".to_string(), 8, 16.0, false)
        };
    Ok(Some((
        AdapterDescriptor {
            adapter_id: adapter_id.to_string(),
            base_model,
            rank,
            alpha,
            is_dora,
            blake3_hex: blake3::hash(&raw).to_hex().to_string(),
            byte_len: raw.len() as u64,
        },
        Bytes::from(raw),
    )))
}

fn load_adapter_flat_file(
    dir: &Path,
    dir_security: &ModelLoadSecurity,
    dir_manifest: Option<&HashMap<String, String>>,
    path: &Path,
) -> Result<Option<(AdapterDescriptor, Bytes)>> {
    let (Some(file_name), Some(adapter_id)) = (
        path.file_name().and_then(|n| n.to_str()),
        path.file_stem().and_then(|n| n.to_str()),
    ) else {
        return Ok(None);
    };
    if !is_valid_safetensors_filename(file_name) {
        bail!("unsafe LoRA adapter filename '{file_name}'");
    }
    let verified = validate_contained_file_with_security(dir, file_name, dir_security)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    verify_file_checksum_against_manifest(
        file_name,
        &verified,
        dir_manifest,
        dir_security.require_checksums,
        true,
    )
    .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    let raw =
        std::fs::read(&verified).with_context(|| format!("reading {}", verified.display()))?;
    let json_name = format!("{adapter_id}.json");
    let (base_model, rank, alpha, is_dora) =
        if std::fs::symlink_metadata(dir.join(&json_name)).is_ok() {
            let verified_cfg = validate_contained_file_with_security(dir, &json_name, dir_security)
                .map_err(|e| anyhow::anyhow!(e.to_string()))?;
            parse_adapter_config(&verified_cfg)
        } else {
            ("swarm-auto".to_string(), 8, 16.0, false)
        };
    Ok(Some((
        AdapterDescriptor {
            adapter_id: adapter_id.to_string(),
            base_model,
            rank,
            alpha,
            is_dora,
            blake3_hex: blake3::hash(&raw).to_hex().to_string(),
            byte_len: raw.len() as u64,
        },
        Bytes::from(raw),
    )))
}

/// Scan `dir` for LoRA / DoRA Safetensors adapters (either `<dir>/<name>/adapter_model.safetensors`
/// or `<dir>/<name>.safetensors`) and compute BLAKE3 digests.
pub fn load_adapters_from_dir(dir: &Path) -> Result<Vec<(AdapterDescriptor, Bytes)>> {
    load_adapters_from_dir_with_security(dir, &ModelLoadSecurity::default())
}

/// Scan `dir` for LoRA / DoRA Safetensors adapters while enforcing [`ModelLoadSecurity`].
pub fn load_adapters_from_dir_with_security(
    dir: &Path,
    security: &ModelLoadSecurity,
) -> Result<Vec<(AdapterDescriptor, Bytes)>> {
    if !dir.exists() {
        bail!("--lora-dir {} does not exist", dir.display());
    }
    if std::fs::symlink_metadata(dir)?.file_type().is_symlink() && !security.allow_symlinks {
        bail!(
            "refusing symlinked --lora-dir {} (pass --allow-model-symlinks to permit contained symlinks)",
            dir.display()
        );
    }
    let canon_dir = std::fs::canonicalize(dir)
        .with_context(|| format!("canonicalizing --lora-dir {}", dir.display()))?;
    let dir_security = ModelLoadSecurity {
        allow_symlinks: security.allow_symlinks,
        containment_root: Some(security.containment_root.clone().unwrap_or(canon_dir)),
        require_checksums: security.require_checksums,
        gguf_storage_mode: security.gguf_storage_mode,
    };
    let dir_manifest =
        load_sha256sums_from_dir(dir, &dir_security).map_err(|e| anyhow::anyhow!(e.to_string()))?;
    let mut loaded = Vec::new();
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("reading --lora-dir {}", dir.display()))?
        .filter_map(std::result::Result::ok)
        .collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        let path = entry.path();
        if ft.is_symlink() && !dir_security.allow_symlinks {
            bail!(
                "refusing symlinked LoRA entry {} (pass --allow-model-symlinks to permit contained symlinks)",
                path.display()
            );
        }
        if path.is_dir() {
            if let Some(id) = path.file_name().and_then(|n| n.to_str()) {
                if let Some(item) = load_adapter_subdir(&dir_security, &path, id)? {
                    loaded.push(item);
                }
            }
        } else if path.extension().is_some_and(|ext| ext == "safetensors") {
            if let Some(item) =
                load_adapter_flat_file(dir, &dir_security, dir_manifest.as_ref(), &path)?
            {
                loaded.push(item);
            }
        }
    }
    Ok(loaded)
}

/// Answer an [`AdapterManifestRequest`] from this node's [`AdapterStore`].
pub(crate) fn handle_manifest_request(
    handler: &NodeHandler,
    req: AdapterManifestRequest,
) -> Message {
    let descriptor = handler
        .adapter_store()
        .get(&req.adapter_id)
        .map(|(desc, _)| desc);
    Message::AdapterManifestResponse(AdapterManifestResponse {
        descriptor,
        chunk_size: ADAPTER_CHUNK_BYTES,
    })
}

/// Answer an [`AdapterChunkRequest`] from this node's [`AdapterStore`].
pub(crate) fn handle_chunk_request(handler: &NodeHandler, req: AdapterChunkRequest) -> Message {
    let Some((_, bytes)) = handler.adapter_store().get(&req.adapter_id) else {
        return Message::error(
            RpcErrorCode::BadRequest,
            format!("adapter '{}' is not hosted on this peer", req.adapter_id),
        );
    };
    let total = bytes.len();
    let start = usize::try_from(req.offset).unwrap_or(usize::MAX);
    if start > total {
        return Message::error(
            RpcErrorCode::BadRequest,
            format!(
                "adapter '{}' chunk offset {} exceeds size {}",
                req.adapter_id, req.offset, total
            ),
        );
    }
    let max_bytes = req.max_bytes.clamp(1, ADAPTER_CHUNK_BYTES * 4) as usize;
    let end = start.saturating_add(max_bytes).min(total);
    let eof = end >= total;
    Message::AdapterChunkResponse(AdapterChunkResponse {
        adapter_id: req.adapter_id,
        offset: req.offset,
        data: bytes.slice(start..end),
        eof,
    })
}

async fn fetch_adapter_from_peer(
    net: &ControlPlaneNetwork,
    peer_id: &str,
    adapter_id: &str,
) -> Result<(AdapterDescriptor, Bytes)> {
    let manifest_req = Message::AdapterManifestRequest(AdapterManifestRequest {
        adapter_id: adapter_id.to_string(),
    });
    let reply = net
        .transport()
        .request(peer_id, &manifest_req)
        .await
        .with_context(|| format!("fetching adapter '{adapter_id}' manifest from {peer_id}"))?;
    let Message::AdapterManifestResponse(manifest) = reply else {
        bail!(
            "unexpected reply {:?} to AdapterManifestRequest",
            reply.message_type()
        );
    };
    let Some(descriptor) = manifest.descriptor else {
        bail!("peer {peer_id} does not host adapter '{adapter_id}'");
    };
    if descriptor.adapter_id != adapter_id {
        bail!(
            "peer {peer_id} returned mismatched adapter_id '{}'",
            descriptor.adapter_id
        );
    }
    if descriptor.byte_len > MAX_ADAPTER_BYTES {
        bail!(
            "adapter '{adapter_id}' size {} exceeds max {MAX_ADAPTER_BYTES}",
            descriptor.byte_len
        );
    }
    let chunk_size = manifest.chunk_size.clamp(1024, ADAPTER_CHUNK_BYTES * 4);
    let mut assembled = Vec::with_capacity(descriptor.byte_len as usize);
    let mut offset = 0u64;
    loop {
        let chunk_req = Message::AdapterChunkRequest(AdapterChunkRequest {
            adapter_id: adapter_id.to_string(),
            offset,
            max_bytes: chunk_size,
        });
        let chunk_reply = net
            .transport()
            .request(peer_id, &chunk_req)
            .await
            .with_context(|| format!("fetching adapter '{adapter_id}' chunk at {offset}"))?;
        let Message::AdapterChunkResponse(chunk) = chunk_reply else {
            bail!(
                "unexpected reply {:?} to AdapterChunkRequest",
                chunk_reply.message_type()
            );
        };
        if chunk.offset != offset {
            bail!(
                "adapter '{adapter_id}' chunk offset mismatch: expected {offset}, got {}",
                chunk.offset
            );
        }
        if (assembled.len() as u64).saturating_add(chunk.data.len() as u64) > descriptor.byte_len {
            bail!("adapter '{adapter_id}' stream exceeded declared byte_len");
        }
        assembled.extend_from_slice(&chunk.data);
        offset = assembled.len() as u64;
        if chunk.eof {
            break;
        }
        if chunk.data.is_empty() {
            bail!("adapter '{adapter_id}' stream stalled before EOF");
        }
    }
    if assembled.len() as u64 != descriptor.byte_len {
        bail!(
            "adapter '{adapter_id}' truncated: expected {} B, got {} B",
            descriptor.byte_len,
            assembled.len()
        );
    }
    let actual_blake3 = blake3::hash(&assembled).to_hex().to_string();
    if actual_blake3 != descriptor.blake3_hex {
        bail!(
            "adapter '{adapter_id}' BLAKE3 mismatch: expected {}, got {actual_blake3}",
            descriptor.blake3_hex
        );
    }
    Ok((descriptor, Bytes::from(assembled)))
}

/// Ensure `adapter_id` is resident in the local engine's LoRA registry,
/// streaming and BLAKE3-verifying it over QUIC from an advertising peer if missing.
pub(crate) async fn ensure_adapter_loaded(
    handler: &NodeHandler,
    adapter_id: &str,
) -> std::result::Result<(), Box<Message>> {
    {
        let state = handler.state().lock().await;
        let engine = state.engine.lock().await;
        if engine.has_lora_adapter(adapter_id) {
            return Ok(());
        }
    }

    let fetch_guard = handler.adapter_store().adapter_fetch_lock(adapter_id).await;
    let _lock = fetch_guard.lock().await;

    {
        let state = handler.state().lock().await;
        let engine = state.engine.lock().await;
        if engine.has_lora_adapter(adapter_id) {
            return Ok(());
        }
    }

    let (descriptor, bytes) = if let Some(cached) = handler.adapter_store().get(adapter_id) {
        cached
    } else {
        let Some(net) = handler.network_arc() else {
            return Err(Box::new(Message::error(
                RpcErrorCode::BadRequest,
                format!("adapter '{adapter_id}' is not loaded and network is unavailable"),
            )));
        };
        let providers: Vec<String> = net
            .registry()
            .registered()
            .into_iter()
            .filter(|p| {
                p.peer_id != *net.local_peer_id()
                    && p.advertised_adapters
                        .iter()
                        .any(|a| a.adapter_id == adapter_id)
            })
            .map(|p| p.peer_id)
            .collect();
        if providers.is_empty() {
            return Err(Box::new(Message::error(
                RpcErrorCode::BadRequest,
                format!("no peer advertises LoRA adapter '{adapter_id}'"),
            )));
        }
        let mut fetched = None;
        let mut last_err = String::new();
        for peer_id in providers {
            match fetch_adapter_from_peer(&net, &peer_id, adapter_id).await {
                Ok(pair) => {
                    debug!(
                        adapter = %adapter_id,
                        peer = %peer_id,
                        bytes = pair.1.len(),
                        "streamed and BLAKE3-verified LoRA adapter over QUIC"
                    );
                    fetched = Some(pair);
                    break;
                }
                Err(e) => {
                    last_err = format!("{e:#}");
                }
            }
        }
        let Some((desc, raw)) = fetched else {
            return Err(Box::new(Message::error(
                RpcErrorCode::Internal,
                format!("failed to stream LoRA adapter '{adapter_id}': {last_err}"),
            )));
        };
        handler.adapter_store().insert(desc.clone(), raw.clone());
        (desc, raw)
    };

    let state = handler.state().lock().await;
    let mut engine = state.engine.lock().await;
    engine
        .register_lora_adapter_bytes(descriptor, &bytes)
        .map_err(|e| Box::new(protocol_error(e)))
}

#[cfg(test)]
#[path = "lora_sync_tests.rs"]
mod tests;
