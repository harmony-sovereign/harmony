//! HTTP client, redirect allowlisting, streaming `.part` downloads, and
//! SHA-256 verification helpers for [`hf_fetch`](super).

use super::shard_lock::{acquire_artifact_lock_async, sweep_orphaned_parts, PartFileGuard};
use super::{
    is_allowed_artifact_rel_path, needed_shards_for_range, validate_hf_revision, validate_repo_id,
    HfModelMetadata,
};
use anyhow::{anyhow, bail, Context, Result};
use compute_plane::{
    is_sha256_hex, is_valid_safetensors_filename, load_sha256sums_from_dir,
    parse_sha256sums_manifest, validate_contained_file_with_security,
    verify_file_checksum_against_manifest, ModelLoadSecurity, SHA256SUMS_FILENAMES,
};
use protocol::LayerRange;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::{ErrorKind, Write};
use std::path::Path;
use tokio::io::{AsyncWriteExt, BufWriter};

/// Return `true` when `url` is an HTTPS Hugging Face Hub or CDN/LFS/Xet redirect target.
pub(crate) fn is_allowed_hf_redirect_url(url: &reqwest::Url) -> bool {
    if url.scheme() != "https" || !url.username().is_empty() || url.password().is_some() {
        return false;
    }
    let Some(raw_host) = url.host_str() else {
        return false;
    };
    let host = raw_host
        .trim_matches(['[', ']'])
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if host.is_empty() || host.parse::<std::net::IpAddr>().is_ok() {
        return false;
    }
    host == "huggingface.co"
        || host.ends_with(".huggingface.co")
        || host == "hf.co"
        || host.ends_with(".hf.co")
}

pub(crate) fn build_hf_client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .context("building Hugging Face HTTP client")
}

const VERIFIED_LOCK_FILENAME: &str = ".harmony-sha256.lock";

pub(super) async fn load_manifest_async(
    cache_dir: &Path,
    security: &ModelLoadSecurity,
) -> Result<Option<HashMap<String, String>>> {
    let dir = cache_dir.to_path_buf();
    let sec = security.clone();
    tokio::task::spawn_blocking(move || {
        if let Some(sums) = load_sha256sums_from_dir(&dir, &sec)? {
            return Ok(Some(sums));
        }
        let lock_candidate = dir.join(VERIFIED_LOCK_FILENAME);
        match std::fs::symlink_metadata(&lock_candidate) {
            Ok(_) => {
                let verified_lock =
                    validate_contained_file_with_security(&dir, VERIFIED_LOCK_FILENAME, &sec)?;
                let text = std::fs::read_to_string(&verified_lock).map_err(|e| {
                    compute_plane::CandleError::Weights(format!(
                        "reading {}: {e}",
                        verified_lock.display()
                    ))
                })?;
                Ok(Some(parse_sha256sums_manifest(&text)?))
            }
            Err(err) if err.kind() == ErrorKind::NotFound => Ok(None),
            Err(err) => Err(compute_plane::CandleError::Weights(format!(
                "inspecting {}: {err}",
                lock_candidate.display()
            ))),
        }
    })
    .await
    .context("loading SHA256SUMS task panicked")?
    .map_err(|e| anyhow!(e.to_string()))
}

async fn record_verified_lock_entry(
    cache_dir: &Path,
    rel_path: &str,
    sha256_hex: &str,
    security: &ModelLoadSecurity,
) -> Result<()> {
    let _manifest_lock =
        acquire_artifact_lock_async(cache_dir, VERIFIED_LOCK_FILENAME, security.allow_symlinks)
            .await?;
    let dir = cache_dir.to_path_buf();
    let name = rel_path.to_string();
    let digest = sha256_hex.to_ascii_lowercase();
    let sec = security.clone();
    tokio::task::spawn_blocking(move || {
        let mut entries = match std::fs::symlink_metadata(dir.join(VERIFIED_LOCK_FILENAME)) {
            Ok(_) => {
                let verified =
                    validate_contained_file_with_security(&dir, VERIFIED_LOCK_FILENAME, &sec)
                        .map_err(|e| anyhow!(e.to_string()))?;
                let text = std::fs::read_to_string(&verified)
                    .with_context(|| format!("reading {}", verified.display()))?;
                parse_sha256sums_manifest(&text).map_err(|e| anyhow!(e.to_string()))?
            }
            Err(err) if err.kind() == ErrorKind::NotFound => HashMap::new(),
            Err(err) => return Err(err.into()),
        };
        entries.insert(name, digest);
        let mut sorted: Vec<(&String, &String)> = entries.iter().collect();
        sorted.sort_by(|a, b| a.0.cmp(b.0));
        let mut out = String::new();
        for (file, hash) in sorted {
            out.push_str(&format!("{hash}  {file}\n"));
        }
        let target = dir.join(VERIFIED_LOCK_FILENAME);
        let mut part_guard = PartFileGuard::new(&target);
        {
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(part_guard.path())
                .with_context(|| format!("creating {}", part_guard.path().display()))?;
            f.write_all(out.as_bytes())
                .with_context(|| format!("writing {}", part_guard.path().display()))?;
            f.sync_all()
                .with_context(|| format!("syncing {}", part_guard.path().display()))?;
        }
        part_guard.commit_rename(&target).with_context(|| {
            format!(
                "renaming {} -> {}",
                part_guard.path().display(),
                target.display()
            )
        })?;
        Ok::<(), anyhow::Error>(())
    })
    .await
    .context("recording verified SHA-256 lock entry panicked")?
}

pub(super) async fn resolve_needed_shards(
    metadata: &HfModelMetadata,
    security: &ModelLoadSecurity,
    range: LayerRange,
    total_layers: u16,
    include_exit_head: bool,
) -> Result<Vec<String>> {
    if let Some(ref gguf) = metadata.gguf_file {
        return Ok(vec![gguf.clone()]);
    }
    if !metadata.has_index {
        return Ok(vec!["model.safetensors".to_string()]);
    }
    let dir = metadata.cache_dir.clone();
    let sec = security.clone();
    let index_path = tokio::task::spawn_blocking(move || {
        validate_contained_file_with_security(&dir, "model.safetensors.index.json", &sec)
    })
    .await
    .context("index validation task panicked")?
    .map_err(|e| anyhow!(e.to_string()))?;
    let index_text = tokio::fs::read_to_string(&index_path)
        .await
        .with_context(|| format!("reading {}", index_path.display()))?;
    needed_shards_for_range(&index_text, range, total_layers, include_exit_head)
}

pub(super) async fn verify_cached_artifact(
    cache_dir: &Path,
    rel_path: &str,
    security: &ModelLoadSecurity,
    manifest: Option<&HashMap<String, String>>,
    require_checksums: bool,
    is_weight_or_index: bool,
) -> Result<()> {
    let dir = cache_dir.to_path_buf();
    let sec = security.clone();
    let name = rel_path.to_string();
    let verified = tokio::task::spawn_blocking(move || {
        validate_contained_file_with_security(&dir, &name, &sec)
    })
    .await
    .context("artifact containment validation task panicked")?
    .map_err(|e| anyhow!(e.to_string()))?;
    if !SHA256SUMS_FILENAMES.contains(&rel_path) && (manifest.is_some() || require_checksums) {
        let name = rel_path.to_string();
        let manifest_owned = manifest.cloned();
        tokio::task::spawn_blocking(move || {
            verify_file_checksum_against_manifest(
                &name,
                &verified,
                manifest_owned.as_ref(),
                require_checksums,
                is_weight_or_index,
            )
        })
        .await
        .context("artifact checksum verification task panicked")?
        .map_err(|e| anyhow!(e.to_string()))?;
    }
    Ok(())
}

fn merge_manifests(
    caller_manifest: Option<&HashMap<String, String>>,
    disk_manifest: Option<HashMap<String, String>>,
) -> Option<HashMap<String, String>> {
    match (caller_manifest, disk_manifest) {
        (None, None) => None,
        (Some(c), None) => Some(c.clone()),
        (None, Some(d)) => Some(d),
        (Some(c), Some(mut d)) => {
            for (k, v) in c {
                d.insert(k.clone(), v.clone());
            }
            Some(d)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn ensure_shard_downloaded(
    p2p_net: Option<&control_plane::ControlPlaneNetwork>,
    client: Option<&reqwest::Client>,
    base_url: &str,
    repo_id: &str,
    revision: Option<&str>,
    shard: &str,
    cache_dir: &Path,
    target: &Path,
    security: &ModelLoadSecurity,
    manifest: Option<&HashMap<String, String>>,
) -> Result<()> {
    validate_repo_id(repo_id)?;
    if let Some(rev) = revision {
        validate_hf_revision(rev)?;
    }
    if !is_allowed_artifact_rel_path(shard) {
        bail!("refusing unsafe Hugging Face artifact path '{shard}'");
    }
    tokio::fs::create_dir_all(cache_dir)
        .await
        .with_context(|| format!("creating {}", cache_dir.display()))?;
    let _shard_lock =
        acquire_artifact_lock_async(cache_dir, shard, security.allow_symlinks).await?;

    let fresh_manifest = load_manifest_async(cache_dir, security).await?;
    let effective_manifest = merge_manifests(manifest, fresh_manifest);
    match tokio::fs::symlink_metadata(target).await {
        Ok(_) => {
            verify_cached_artifact(
                cache_dir,
                shard,
                security,
                effective_manifest.as_ref(),
                security.require_checksums,
                true,
            )
            .await?;
            tracing::info!(
                artifact = %shard,
                "reusing Hugging Face artifact downloaded by co-located worker"
            );
            return Ok(());
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        Err(err) => {
            return Err(err).with_context(|| format!("checking {}", target.display()));
        }
    }

    let fetched_p2p = match p2p_net {
        // Hugging Face artifacts are anchored by the `.harmony-sha256.lock` /
        // `SHA256SUMS` manifest verified below, so this path stays unpinned here.
        Some(net) => match net.fetch_shard_p2p(repo_id, shard, target, &[]).await {
            Ok(hit) => hit,
            Err(e) => {
                tracing::debug!(shard = %shard, error = %e, "P2P shard fetch missed; falling back to HF HTTP");
                false
            }
        },
        None => false,
    };
    if fetched_p2p {
        if let Some(m) = effective_manifest.as_ref() {
            let shard_clone = shard.to_string();
            let target_clone = target.to_path_buf();
            let m_clone = m.clone();
            if let Err(e) = tokio::task::spawn_blocking(move || {
                verify_file_checksum_against_manifest(
                    &shard_clone,
                    &target_clone,
                    Some(&m_clone),
                    true,
                    true,
                )
            })
            .await
            .context("P2P shard SHA-256 verification panicked")?
            {
                let _ = tokio::fs::remove_file(target).await;
                return Err(anyhow!(e.to_string()));
            }
        }
        return Ok(());
    }
    download_if_missing_holding_lock(
        client,
        base_url,
        repo_id,
        revision,
        shard,
        cache_dir,
        false,
        security,
        effective_manifest.as_ref(),
    )
    .await
    .with_context(|| format!("downloading required shard {shard}"))?;
    Ok(())
}

pub(super) fn hf_url(base: &str, repo_id: &str, revision: Option<&str>, rel_path: &str) -> String {
    let rev = revision.unwrap_or("main");
    format!(
        "{}/{}/resolve/{}/{}",
        base.trim_end_matches('/'),
        repo_id.trim_matches('/'),
        rev,
        rel_path
    )
}

const MAX_HF_REDIRECTS: usize = 10;
const PROGRESS_MIN_BYTES: u64 = 16 * 1024 * 1024;
const PROGRESS_LOG_INTERVAL: std::time::Duration = std::time::Duration::from_secs(30);

pub(super) fn extract_header_sha256(
    headers: &reqwest::header::HeaderMap,
    allow_generic_etag: bool,
) -> Option<String> {
    let candidates: &[&str] = if allow_generic_etag {
        &["x-linked-etag", "x-checksum-sha256", "etag"]
    } else {
        &["x-linked-etag", "x-checksum-sha256"]
    };
    for header_name in candidates {
        let Some(raw_val) = headers.get(*header_name).and_then(|v| v.to_str().ok()) else {
            continue;
        };
        let cleaned = raw_val
            .trim()
            .strip_prefix("W/")
            .unwrap_or(raw_val.trim())
            .trim_matches('"')
            .trim();
        if is_sha256_hex(cleaned) {
            return Some(cleaned.to_ascii_lowercase());
        }
    }
    None
}

async fn send_hf_get_following_redirects(
    client: &reqwest::Client,
    initial_url: &str,
) -> Result<(reqwest::Response, usize, Option<String>)> {
    let mut current_url =
        reqwest::Url::parse(initial_url).with_context(|| format!("parsing {initial_url}"))?;
    let mut hops = 0usize;
    let mut redirect_sha: Option<String> = None;

    loop {
        let resp = client
            .get(current_url.clone())
            .send()
            .await
            .with_context(|| format!("requesting {initial_url}"))?;
        match resp.status().as_u16() {
            301 | 302 | 303 | 307 | 308 => {
                if hops >= MAX_HF_REDIRECTS {
                    bail!(
                        "too many Hugging Face redirects (max {MAX_HF_REDIRECTS}) for {initial_url}"
                    );
                }
                if redirect_sha.is_none() {
                    redirect_sha = extract_header_sha256(resp.headers(), false);
                }
                let loc_str = resp
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .and_then(|v| v.to_str().ok())
                    .ok_or_else(|| {
                        anyhow!("Hugging Face redirect missing Location header for {initial_url}")
                    })?;
                let next_url = current_url.join(loc_str).with_context(|| {
                    format!("resolving Hugging Face redirect location for {initial_url}")
                })?;
                if !is_allowed_hf_redirect_url(&next_url) {
                    bail!(
                        "blocked Hugging Face redirect to disallowed target {}://{}",
                        next_url.scheme(),
                        next_url.host_str().unwrap_or("<unknown>")
                    );
                }
                hops += 1;
                current_url = next_url;
            }
            _ => return Ok((resp, hops, redirect_sha)),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn download_if_missing_with_options(
    client: Option<&reqwest::Client>,
    base_url: &str,
    repo_id: &str,
    revision: Option<&str>,
    rel_path: &str,
    cache_dir: &Path,
    optional: bool,
    security: &ModelLoadSecurity,
    manifest: Option<&HashMap<String, String>>,
) -> Result<bool> {
    validate_repo_id(repo_id)?;
    if let Some(rev) = revision {
        validate_hf_revision(rev)?;
    }
    if !is_allowed_artifact_rel_path(rel_path) {
        bail!("refusing unsafe Hugging Face artifact path '{rel_path}'");
    }
    let target = cache_dir.join(rel_path);
    match tokio::fs::symlink_metadata(&target).await {
        Ok(_) => {
            let is_weight = is_valid_safetensors_filename(rel_path)
                || rel_path == "model.safetensors.index.json";
            verify_cached_artifact(
                cache_dir,
                rel_path,
                security,
                manifest,
                security.require_checksums,
                is_weight,
            )
            .await?;
            return Ok(true);
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        Err(err) => {
            return Err(err).with_context(|| format!("checking {}", target.display()));
        }
    }

    tokio::fs::create_dir_all(cache_dir)
        .await
        .with_context(|| format!("creating {}", cache_dir.display()))?;
    let _artifact_lock =
        acquire_artifact_lock_async(cache_dir, rel_path, security.allow_symlinks).await?;
    let fresh_manifest = load_manifest_async(cache_dir, security).await?;
    let effective_manifest = merge_manifests(manifest, fresh_manifest);

    match tokio::fs::symlink_metadata(&target).await {
        Ok(_) => {
            let is_weight = is_valid_safetensors_filename(rel_path)
                || rel_path == "model.safetensors.index.json";
            verify_cached_artifact(
                cache_dir,
                rel_path,
                security,
                effective_manifest.as_ref(),
                security.require_checksums,
                is_weight,
            )
            .await?;
            tracing::info!(
                artifact = %rel_path,
                "reusing Hugging Face artifact downloaded by co-located worker"
            );
            return Ok(true);
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        Err(err) => {
            return Err(err).with_context(|| format!("checking {}", target.display()));
        }
    }

    download_if_missing_holding_lock(
        client,
        base_url,
        repo_id,
        revision,
        rel_path,
        cache_dir,
        optional,
        security,
        effective_manifest.as_ref(),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn download_if_missing_holding_lock(
    client: Option<&reqwest::Client>,
    base_url: &str,
    repo_id: &str,
    revision: Option<&str>,
    rel_path: &str,
    cache_dir: &Path,
    optional: bool,
    security: &ModelLoadSecurity,
    manifest: Option<&HashMap<String, String>>,
) -> Result<bool> {
    let dir_for_sweep = cache_dir.to_path_buf();
    let name_for_sweep = rel_path.to_string();
    let _ = tokio::task::spawn_blocking(move || {
        sweep_orphaned_parts(&dir_for_sweep, &name_for_sweep, std::time::Duration::ZERO)
    })
    .await;

    let target = cache_dir.join(rel_path);
    let Some(client) = client else {
        if optional
            && rel_path == "model.safetensors.index.json"
            && tokio::fs::symlink_metadata(cache_dir.join("model.safetensors"))
                .await
                .is_ok()
        {
            return Ok(false);
        }
        bail!(
            "--air-gapped mode blocks outbound Hugging Face HTTP download for '{repo_id}/{rel_path}'; pre-populate --hf-cache-dir or pass --candle-model"
        );
    };

    let url = hf_url(base_url, repo_id, revision, rel_path);
    let (mut response, hops, redirect_sha) = send_hf_get_following_redirects(client, &url).await?;

    if response.status() == reqwest::StatusCode::NOT_FOUND && optional {
        return Ok(false);
    }
    if !response.status().is_success() {
        bail!("{} returned HTTP {}", url, response.status());
    }

    let manifest_sha = manifest.and_then(|m| m.get(rel_path)).cloned();
    let header_sha = redirect_sha.or_else(|| extract_header_sha256(response.headers(), hops == 0));
    let expected_sha = match (manifest_sha, header_sha) {
        (Some(m), Some(h)) => {
            if m != h {
                bail!("conflicting SHA-256 digests for '{rel_path}': manifest={m}, header={h}");
            }
            Some(m)
        }
        (Some(m), None) => Some(m),
        (None, Some(h)) => Some(h),
        (None, None) => None,
    };

    if security.require_checksums
        && !SHA256SUMS_FILENAMES.contains(&rel_path)
        && expected_sha.is_none()
    {
        bail!(
            "refusing '{rel_path}' without SHA-256 digest (--require-model-checksums is active; missing X-Linked-Etag SHA-256 header and SHA256SUMS entry)"
        );
    }

    stream_verified_to_part(&mut response, &target, rel_path, expected_sha.as_deref()).await?;
    if let Some(sha) = expected_sha.as_deref() {
        if !SHA256SUMS_FILENAMES.contains(&rel_path)
            && manifest.and_then(|m| m.get(rel_path)).is_none()
        {
            record_verified_lock_entry(cache_dir, rel_path, sha, security).await?;
        }
    }
    Ok(true)
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

async fn stream_verified_to_part(
    response: &mut reqwest::Response,
    target: &Path,
    rel_path: &str,
    expected_sha256: Option<&str>,
) -> Result<()> {
    let parent = target
        .parent()
        .ok_or_else(|| anyhow!("no parent directory for {}", target.display()))?;
    tokio::fs::create_dir_all(parent)
        .await
        .with_context(|| format!("creating {}", parent.display()))?;
    let mut part_guard = PartFileGuard::new(target);
    let part = part_guard.path().to_path_buf();
    let file = tokio::fs::File::create(&part)
        .await
        .with_context(|| format!("creating {}", part.display()))?;
    let mut writer = BufWriter::new(file);
    let mut hasher = Sha256::new();
    let total_bytes = response.content_length();
    let mut downloaded_bytes: u64 = 0;
    let started = std::time::Instant::now();
    let mut last_log = started;
    let mut last_pct_bucket: u64 = 0;

    let stream_res: Result<()> = async {
        while let Some(chunk) = response
            .chunk()
            .await
            .with_context(|| format!("reading response chunk for {rel_path}"))?
        {
            hasher.update(&chunk);
            writer
                .write_all(&chunk)
                .await
                .with_context(|| format!("writing {}", part.display()))?;
            downloaded_bytes = downloaded_bytes.saturating_add(chunk.len() as u64);
            if let Some(total) = total_bytes.filter(|&t| t >= PROGRESS_MIN_BYTES) {
                let pct = (downloaded_bytes.saturating_mul(100)) / total;
                let pct_bucket = pct.min(100) / 10;
                if pct_bucket > last_pct_bucket || last_log.elapsed() >= PROGRESS_LOG_INTERVAL {
                    last_pct_bucket = pct_bucket;
                    last_log = std::time::Instant::now();
                    tracing::info!(
                        artifact = %rel_path,
                        downloaded_mb = downloaded_bytes / (1024 * 1024),
                        total_mb = total / (1024 * 1024),
                        progress_pct = pct,
                        elapsed_secs = started.elapsed().as_secs(),
                        "downloading Hugging Face artifact"
                    );
                }
            } else if last_log.elapsed() >= PROGRESS_LOG_INTERVAL {
                last_log = std::time::Instant::now();
                tracing::info!(
                    artifact = %rel_path,
                    downloaded_mb = downloaded_bytes / (1024 * 1024),
                    elapsed_secs = started.elapsed().as_secs(),
                    "downloading Hugging Face artifact"
                );
            }
        }
        writer
            .flush()
            .await
            .with_context(|| format!("flushing {}", part.display()))?;
        writer
            .get_ref()
            .sync_all()
            .await
            .with_context(|| format!("syncing {}", part.display()))?;
        Ok(())
    }
    .await;
    drop(writer);

    stream_res?;

    let actual_sha256 = encode_hex_lower(&hasher.finalize());
    if let Some(expected) = expected_sha256 {
        if actual_sha256 != expected {
            bail!("SHA-256 mismatch for '{rel_path}': expected {expected}, got {actual_sha256}");
        }
    }

    part_guard
        .commit_rename_async(target)
        .await
        .with_context(|| format!("renaming {} -> {}", part.display(), target.display()))?;
    Ok(())
}
