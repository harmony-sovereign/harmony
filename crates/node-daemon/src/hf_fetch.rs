//! Selective HuggingFace Hub weight downloader (`--hf-model`) that fetches
//! `config.json`, `tokenizer.json`, and only the `.safetensors` shards
//! required for this node's assigned [`LayerRange`].

#[path = "hf_fetch_io.rs"]
mod io;
#[path = "shard_lock.rs"]
pub(crate) mod shard_lock;

use anyhow::{anyhow, bail, Context, Result};
use compute_plane::{
    is_valid_gguf_filename, is_valid_safetensors_filename, validate_contained_file_with_security,
    CandleConfig, GgufShardedWeights, ModelLoadSecurity, SHA256SUMS_FILENAMES,
};
#[cfg(test)]
pub(crate) use io::is_allowed_hf_redirect_url;
use io::{
    build_hf_client, download_if_missing_with_options, ensure_shard_downloaded,
    load_manifest_async, resolve_needed_shards, verify_cached_artifact,
};
use protocol::LayerRange;
use serde_json::Value;
use std::collections::BTreeSet;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

const HF_BASE_URL: &str = "https://huggingface.co";

/// Options controlling Hugging Face artifact downloads, revision pinning, and security checks.
#[derive(Debug, Clone, Default)]
pub struct HfFetchOptions<'a> {
    pub revision: Option<&'a str>,
    pub allow_symlinks: bool,
    pub require_checksums: bool,
    pub air_gapped: bool,
    pub gguf_file: Option<&'a str>,
}

#[derive(Debug, Clone)]
pub struct HfModelMetadata {
    pub cache_dir: PathBuf,
    pub total_layers: u16,
    pub layer_mem_mb: u32,
    pub vocab_size: usize,
    pub has_index: bool,
    pub gguf_file: Option<String>,
}

pub async fn prepare_model_metadata(
    repo_id: &str,
    cache_root: Option<&Path>,
) -> Result<HfModelMetadata> {
    prepare_model_metadata_with_options(
        repo_id,
        cache_root,
        HfFetchOptions {
            air_gapped: crate::cli::config::env_flag_is_true("HARMONY_AIR_GAPPED"),
            ..HfFetchOptions::default()
        },
    )
    .await
}

/// Prepare model metadata while explicitly enforcing `--air-gapped` offline mode.
pub async fn prepare_model_metadata_with_air_gapped(
    repo_id: &str,
    cache_root: Option<&Path>,
    air_gapped: bool,
) -> Result<HfModelMetadata> {
    prepare_model_metadata_with_options(
        repo_id,
        cache_root,
        HfFetchOptions {
            air_gapped,
            ..HfFetchOptions::default()
        },
    )
    .await
}

/// Prepare model metadata with explicit revision pinning, symlink containment, and checksum options.
pub async fn prepare_model_metadata_with_options(
    repo_id: &str,
    cache_root: Option<&Path>,
    opts: HfFetchOptions<'_>,
) -> Result<HfModelMetadata> {
    prepare_model_metadata_with_base_and_options(repo_id, cache_root, HF_BASE_URL, opts).await
}

pub async fn fetch_slice_artifacts(
    repo_id: &str,
    cache_root: Option<&Path>,
    range: LayerRange,
    total_layers: u16,
) -> Result<PathBuf> {
    fetch_slice_artifacts_with_options(
        repo_id,
        cache_root,
        range,
        total_layers,
        false,
        None,
        HfFetchOptions {
            air_gapped: crate::cli::config::env_flag_is_true("HARMONY_AIR_GAPPED"),
            ..HfFetchOptions::default()
        },
    )
    .await
}

/// Fetch slice artifacts, also downloading `model.norm.weight` / `lm_head.weight`
/// on non-terminal slices when confidence-gated early exit is enabled.
pub async fn fetch_slice_artifacts_for_early_exit(
    repo_id: &str,
    cache_root: Option<&Path>,
    range: LayerRange,
    total_layers: u16,
    early_exit_enabled: bool,
) -> Result<PathBuf> {
    fetch_slice_artifacts_with_options(
        repo_id,
        cache_root,
        range,
        total_layers,
        early_exit_enabled,
        None,
        HfFetchOptions {
            air_gapped: crate::cli::config::env_flag_is_true("HARMONY_AIR_GAPPED"),
            ..HfFetchOptions::default()
        },
    )
    .await
}

/// Fetch slice artifacts, trying BLAKE3-verified P2P shard swarming over QUIC first
/// when `p2p_net` is supplied (`--p2p-weights`), falling back transparently to Hugging Face HTTP.
pub async fn fetch_slice_artifacts_with_p2p(
    repo_id: &str,
    cache_root: Option<&Path>,
    range: LayerRange,
    total_layers: u16,
    early_exit_enabled: bool,
    p2p_net: Option<&control_plane::ControlPlaneNetwork>,
) -> Result<PathBuf> {
    fetch_slice_artifacts_with_options(
        repo_id,
        cache_root,
        range,
        total_layers,
        early_exit_enabled,
        p2p_net,
        HfFetchOptions {
            air_gapped: crate::cli::config::env_flag_is_true("HARMONY_AIR_GAPPED"),
            ..HfFetchOptions::default()
        },
    )
    .await
}

/// Fetch slice artifacts with P2P weight swarming and explicit `--air-gapped` enforcement.
pub async fn fetch_slice_artifacts_with_p2p_and_air_gapped(
    repo_id: &str,
    cache_root: Option<&Path>,
    range: LayerRange,
    total_layers: u16,
    early_exit_enabled: bool,
    p2p_net: Option<&control_plane::ControlPlaneNetwork>,
    air_gapped: bool,
) -> Result<PathBuf> {
    fetch_slice_artifacts_with_options(
        repo_id,
        cache_root,
        range,
        total_layers,
        early_exit_enabled,
        p2p_net,
        HfFetchOptions {
            air_gapped,
            ..HfFetchOptions::default()
        },
    )
    .await
}

/// Fetch slice artifacts with P2P weight swarming, revision pinning, symlink policy, and SHA-256 verification.
pub async fn fetch_slice_artifacts_with_options(
    repo_id: &str,
    cache_root: Option<&Path>,
    range: LayerRange,
    total_layers: u16,
    early_exit_enabled: bool,
    p2p_net: Option<&control_plane::ControlPlaneNetwork>,
    opts: HfFetchOptions<'_>,
) -> Result<PathBuf> {
    fetch_slice_artifacts_with_p2p_and_base_and_options(
        repo_id,
        cache_root,
        range,
        total_layers,
        HF_BASE_URL,
        early_exit_enabled,
        p2p_net,
        opts,
    )
    .await
}

#[cfg(test)]
async fn prepare_model_metadata_with_base(
    repo_id: &str,
    cache_root: Option<&Path>,
    base_url: &str,
) -> Result<HfModelMetadata> {
    prepare_model_metadata_with_base_and_options(
        repo_id,
        cache_root,
        base_url,
        HfFetchOptions::default(),
    )
    .await
}

#[cfg(test)]
async fn prepare_model_metadata_with_base_and_air_gapped(
    repo_id: &str,
    cache_root: Option<&Path>,
    base_url: &str,
    air_gapped: bool,
) -> Result<HfModelMetadata> {
    prepare_model_metadata_with_base_and_options(
        repo_id,
        cache_root,
        base_url,
        HfFetchOptions {
            air_gapped,
            ..HfFetchOptions::default()
        },
    )
    .await
}

fn cache_security(
    cache_dir: &Path,
    cache_root: Option<&Path>,
    opts: &HfFetchOptions<'_>,
) -> ModelLoadSecurity {
    ModelLoadSecurity {
        allow_symlinks: opts.allow_symlinks,
        containment_root: Some(cache_root.unwrap_or(cache_dir).to_path_buf()),
        require_checksums: opts.require_checksums,
        gguf_storage_mode: compute_plane::GgufStorageMode::default(),
    }
}

async fn prepare_model_metadata_with_base_and_options(
    repo_id: &str,
    cache_root: Option<&Path>,
    base_url: &str,
    opts: HfFetchOptions<'_>,
) -> Result<HfModelMetadata> {
    let (clean_repo, resolved_rev) = parse_hf_model_spec(repo_id, opts.revision)?;
    let cache_dir = model_cache_dir_for_revision(&clean_repo, resolved_rev.as_deref(), cache_root)?;
    let security = cache_security(&cache_dir, cache_root, &opts);
    let client = if opts.air_gapped {
        None
    } else {
        if resolved_rev
            .as_deref()
            .is_none_or(|rev| !is_commit_sha_hex(rev))
        {
            tracing::warn!(
                repo = %clean_repo,
                revision = resolved_rev.as_deref().unwrap_or("main"),
                "fetching Hugging Face model without a 40-char commit SHA; pass --hf-revision <SHA> or --hf-model org/repo@<SHA> to pin immutable weights"
            );
        }
        Some(build_hf_client()?)
    };

    if opts.require_checksums && client.is_some() {
        let mut has_local_sums = false;
        for name in SHA256SUMS_FILENAMES {
            if tokio::fs::symlink_metadata(cache_dir.join(name))
                .await
                .is_ok()
            {
                has_local_sums = true;
                break;
            }
        }
        if !has_local_sums {
            let fetched_primary = download_if_missing_with_options(
                client.as_ref(),
                base_url,
                &clean_repo,
                resolved_rev.as_deref(),
                "SHA256SUMS",
                &cache_dir,
                true,
                &security,
                None,
            )
            .await
            .context("probing SHA256SUMS")?;
            if !fetched_primary {
                let _ = download_if_missing_with_options(
                    client.as_ref(),
                    base_url,
                    &clean_repo,
                    resolved_rev.as_deref(),
                    "SHA256SUMS.txt",
                    &cache_dir,
                    true,
                    &security,
                    None,
                )
                .await
                .context("probing SHA256SUMS.txt")?;
            }
        }
    }

    let manifest = if tokio::fs::try_exists(&cache_dir).await.unwrap_or(false) {
        load_manifest_async(&cache_dir, &security).await?
    } else {
        None
    };

    if let Some(gguf_name) = opts.gguf_file {
        if !is_valid_gguf_filename(gguf_name) {
            bail!("invalid --hf-gguf-file '{gguf_name}'");
        }
        let _ = download_if_missing_with_options(
            client.as_ref(),
            base_url,
            &clean_repo,
            resolved_rev.as_deref(),
            "tokenizer.json",
            &cache_dir,
            true,
            &security,
            manifest.as_ref(),
        )
        .await
        .context("probing tokenizer.json for GGUF repo")?;
        download_if_missing_with_options(
            client.as_ref(),
            base_url,
            &clean_repo,
            resolved_rev.as_deref(),
            gguf_name,
            &cache_dir,
            false,
            &security,
            manifest.as_ref(),
        )
        .await
        .with_context(|| format!("downloading GGUF artifact {gguf_name}"))?;

        let dir_for_gguf = cache_dir.clone();
        let gguf_rel = gguf_name.to_string();
        let sec_for_gguf = security.clone();
        let (cfg, layer_mem_mb) = tokio::task::spawn_blocking(move || {
            let verified =
                validate_contained_file_with_security(&dir_for_gguf, &gguf_rel, &sec_for_gguf)?;
            let (weights, cfg) = GgufShardedWeights::open_with_security(&verified, &sec_for_gguf)?;
            let profile = weights.memory_profile(&cfg);
            let mb = profile.estimated_layer_mb(cfg.max_positions);
            Ok::<_, compute_plane::CandleError>((cfg, mb))
        })
        .await
        .context("GGUF metadata inspection task panicked")?
        .map_err(|e| anyhow!(e.to_string()))?;

        return Ok(HfModelMetadata {
            cache_dir,
            total_layers: cfg.n_layers,
            layer_mem_mb,
            vocab_size: cfg.vocab_size,
            has_index: false,
            gguf_file: Some(gguf_name.to_string()),
        });
    }

    download_if_missing_with_options(
        client.as_ref(),
        base_url,
        &clean_repo,
        resolved_rev.as_deref(),
        "config.json",
        &cache_dir,
        false,
        &security,
        manifest.as_ref(),
    )
    .await
    .context("downloading config.json")?;
    download_if_missing_with_options(
        client.as_ref(),
        base_url,
        &clean_repo,
        resolved_rev.as_deref(),
        "tokenizer.json",
        &cache_dir,
        false,
        &security,
        manifest.as_ref(),
    )
    .await
    .context("downloading tokenizer.json")?;
    let has_index = download_if_missing_with_options(
        client.as_ref(),
        base_url,
        &clean_repo,
        resolved_rev.as_deref(),
        "model.safetensors.index.json",
        &cache_dir,
        true,
        &security,
        manifest.as_ref(),
    )
    .await
    .context("probing model.safetensors.index.json")?;

    let dir_for_cfg = cache_dir.clone();
    let sec_for_cfg = security.clone();
    let verified_cfg = tokio::task::spawn_blocking(move || {
        validate_contained_file_with_security(&dir_for_cfg, "config.json", &sec_for_cfg)
    })
    .await
    .context("config validation task panicked")?
    .map_err(|e| anyhow!(e.to_string()))?;

    let cfg_text = tokio::fs::read_to_string(&verified_cfg)
        .await
        .context("reading cached config.json")?;
    let cfg = CandleConfig::from_hf_json(&cfg_text).map_err(|e| anyhow!(e.to_string()))?;

    Ok(HfModelMetadata {
        cache_dir,
        total_layers: cfg.n_layers,
        layer_mem_mb: cfg.estimated_layer_mb(),
        vocab_size: cfg.vocab_size,
        has_index,
        gguf_file: None,
    })
}

#[cfg(test)]
async fn fetch_slice_artifacts_with_base(
    repo_id: &str,
    cache_root: Option<&Path>,
    range: LayerRange,
    total_layers: u16,
    base_url: &str,
    include_exit_head: bool,
) -> Result<PathBuf> {
    fetch_slice_artifacts_with_p2p_and_base_and_options(
        repo_id,
        cache_root,
        range,
        total_layers,
        base_url,
        include_exit_head,
        None,
        HfFetchOptions::default(),
    )
    .await
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
async fn fetch_slice_artifacts_with_p2p_and_base_and_air_gapped(
    repo_id: &str,
    cache_root: Option<&Path>,
    range: LayerRange,
    total_layers: u16,
    base_url: &str,
    include_exit_head: bool,
    p2p_net: Option<&control_plane::ControlPlaneNetwork>,
    air_gapped: bool,
) -> Result<PathBuf> {
    fetch_slice_artifacts_with_p2p_and_base_and_options(
        repo_id,
        cache_root,
        range,
        total_layers,
        base_url,
        include_exit_head,
        p2p_net,
        HfFetchOptions {
            air_gapped,
            ..HfFetchOptions::default()
        },
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn fetch_slice_artifacts_with_p2p_and_base_and_options(
    repo_id: &str,
    cache_root: Option<&Path>,
    range: LayerRange,
    total_layers: u16,
    base_url: &str,
    include_exit_head: bool,
    p2p_net: Option<&control_plane::ControlPlaneNetwork>,
    opts: HfFetchOptions<'_>,
) -> Result<PathBuf> {
    let (clean_repo, resolved_rev) = parse_hf_model_spec(repo_id, opts.revision)?;
    if !range.is_valid() {
        bail!("invalid layer range {}..{}", range.start, range.end);
    }
    let metadata =
        prepare_model_metadata_with_base_and_options(repo_id, cache_root, base_url, opts.clone())
            .await?;
    let security = cache_security(&metadata.cache_dir, cache_root, &opts);
    let client = (!opts.air_gapped).then(build_hf_client).transpose()?;
    let manifest = load_manifest_async(&metadata.cache_dir, &security).await?;
    let shards =
        resolve_needed_shards(&metadata, &security, range, total_layers, include_exit_head).await?;

    for shard in shards {
        if !control_plane::is_valid_shard_name(&shard)
            || (!is_valid_safetensors_filename(&shard) && !is_valid_gguf_filename(&shard))
        {
            bail!("invalid shard filename '{shard}'");
        }
        let target = metadata.cache_dir.join(&shard);
        match tokio::fs::symlink_metadata(&target).await {
            Ok(_) => {
                verify_cached_artifact(
                    &metadata.cache_dir,
                    &shard,
                    &security,
                    manifest.as_ref(),
                    opts.require_checksums,
                    true,
                )
                .await?;
            }
            Err(err) if err.kind() == ErrorKind::NotFound => {
                ensure_shard_downloaded(
                    p2p_net,
                    client.as_ref(),
                    base_url,
                    &clean_repo,
                    resolved_rev.as_deref(),
                    &shard,
                    &metadata.cache_dir,
                    &target,
                    &security,
                    manifest.as_ref(),
                )
                .await?;
            }
            Err(err) => return Err(err).with_context(|| format!("checking {}", target.display())),
        }
        if let Some(net) = p2p_net {
            let catalog = net.shard_catalog().clone();
            let repo = clean_repo.clone();
            let shard_name = shard.clone();
            let path = target.clone();
            let _ = tokio::task::spawn_blocking(move || {
                catalog.register_shard(&repo, &shard_name, path)
            })
            .await;
        }
    }

    Ok(metadata.cache_dir)
}

pub(crate) fn needed_shards_for_range(
    index_text: &str,
    range: LayerRange,
    total_layers: u16,
    include_exit_head: bool,
) -> Result<Vec<String>> {
    let json: Value = serde_json::from_str(index_text).context("index json is invalid")?;
    let map = json["weight_map"]
        .as_object()
        .ok_or_else(|| anyhow!("index json is missing weight_map"))?;

    let has_lm_head = map.contains_key("lm_head.weight");
    let mut shards = BTreeSet::new();

    for (tensor, shard) in map {
        let Some(shard_name) = shard.as_str() else {
            continue;
        };
        if !control_plane::is_valid_shard_name(shard_name)
            || !is_valid_safetensors_filename(shard_name)
        {
            bail!(
                "invalid shard filename '{shard_name}' for tensor '{tensor}' in model.safetensors.index.json"
            );
        }
        if is_needed_tensor(tensor, range, total_layers, has_lm_head, include_exit_head) {
            shards.insert(shard_name.to_string());
        }
    }

    if shards.is_empty() {
        bail!(
            "no shard files cover requested layer range {}..{}",
            range.start,
            range.end
        );
    }

    Ok(shards.into_iter().collect())
}

fn is_needed_tensor(
    name: &str,
    range: LayerRange,
    total_layers: u16,
    has_lm_head: bool,
    include_exit_head: bool,
) -> bool {
    if let Some(rest) = name.strip_prefix("model.layers.") {
        let idx = rest.split('.').next().and_then(|n| n.parse::<u16>().ok());
        if let Some(layer) = idx {
            return layer >= range.start && layer < range.end;
        }
    }

    if range.start == 0 && name == "model.embed_tokens.weight" {
        return true;
    }

    let needs_head = range.end == total_layers
        || (include_exit_head
            && range.end < total_layers
            && u32::from(range.end) * 2 >= u32::from(total_layers));

    if needs_head && (name == "model.norm.weight" || name == "lm_head.weight") {
        return true;
    }

    // Tied embeddings on terminal (or early-exit) stages with no explicit lm_head.
    needs_head && !has_lm_head && name == "model.embed_tokens.weight"
}

pub(crate) fn validate_repo_id(repo_id: &str) -> Result<&str> {
    if repo_id.trim().is_empty() {
        bail!("--hf-model must not be empty");
    }
    let segments: Vec<&str> = repo_id.split('/').collect();
    if segments.is_empty() || segments.len() > 2 {
        bail!("invalid Hugging Face repo_id '{repo_id}': expected 1 or 2 path segments");
    }
    for seg in segments {
        if seg.is_empty()
            || seg == "."
            || seg == ".."
            || !seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        {
            bail!("invalid Hugging Face repo_id '{repo_id}': disallowed segment '{seg}'");
        }
    }
    Ok(repo_id)
}

pub(crate) fn validate_hf_revision(rev: &str) -> Result<&str> {
    if rev.is_empty()
        || rev == "."
        || rev == ".."
        || rev.contains("..")
        || rev.len() > 128
        || !rev
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        bail!("invalid Hugging Face revision '{rev}': expected commit SHA, tag, or branch");
    }
    Ok(rev)
}

pub(crate) fn is_commit_sha_hex(rev: &str) -> bool {
    rev.len() == 40 && rev.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(crate) fn parse_hf_model_spec(
    raw: &str,
    explicit_revision: Option<&str>,
) -> Result<(String, Option<String>)> {
    if raw.trim().is_empty() {
        bail!("--hf-model must not be empty");
    }
    let (repo_part, inline_rev) = match raw.split_once('@') {
        Some((repo, rev)) => {
            validate_hf_revision(rev)?;
            (repo, Some(rev))
        }
        None => (raw, None),
    };
    validate_repo_id(repo_part)?;
    let resolved_rev = match (inline_rev, explicit_revision) {
        (Some(inl), Some(exp)) => {
            validate_hf_revision(exp)?;
            if inl != exp {
                bail!(
                    "conflicting Hugging Face revisions: '{inl}' in --hf-model vs '{exp}' in --hf-revision"
                );
            }
            Some(inl.to_string())
        }
        (Some(inl), None) => Some(inl.to_string()),
        (None, Some(exp)) => {
            validate_hf_revision(exp)?;
            Some(exp.to_string())
        }
        (None, None) => None,
    };
    Ok((repo_part.to_string(), resolved_rev))
}

#[cfg(test)]
fn model_cache_dir(repo_id: &str, cache_root: Option<&Path>) -> Result<PathBuf> {
    model_cache_dir_for_revision(repo_id, None, cache_root)
}

fn model_cache_dir_for_revision(
    repo_id: &str,
    revision: Option<&str>,
    cache_root: Option<&Path>,
) -> Result<PathBuf> {
    let root = cache_root
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(".hf-cache"));
    let base = sanitize_repo_id(repo_id)?;
    let dir_name = match revision {
        Some(rev) => {
            validate_hf_revision(rev)?;
            format!("{base}-{rev}")
        }
        None => base,
    };
    Ok(root.join(dir_name))
}

fn sanitize_repo_id(repo_id: &str) -> Result<String> {
    let valid = validate_repo_id(repo_id)?;
    let sanitized: String = valid
        .chars()
        .map(|c| if c == '/' { '-' } else { c })
        .collect();
    if sanitized.is_empty() || sanitized == "." || sanitized == ".." {
        bail!("invalid Hugging Face repo_id '{repo_id}'");
    }
    Ok(sanitized)
}

fn is_allowed_artifact_rel_path(rel_path: &str) -> bool {
    matches!(
        rel_path,
        "config.json"
            | "tokenizer.json"
            | "model.safetensors.index.json"
            | "SHA256SUMS"
            | "SHA256SUMS.txt"
    ) || (control_plane::is_valid_shard_name(rel_path)
        && (is_valid_safetensors_filename(rel_path) || is_valid_gguf_filename(rel_path)))
}

#[cfg(test)]
#[path = "hf_fetch_tests.rs"]
mod tests;
