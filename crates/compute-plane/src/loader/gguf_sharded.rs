//! Single-file and split-shard GGUF discovery, cached `mmap` backing, and on-demand embedding lookup.

use super::gguf_safe::{SafeGgufHeaderParser, ValidatedGgufHeader, ValidatedGgufTensor};
use super::{ModelArtifactFormat, ModelMemoryProfile};
use crate::candle_backend::{CResult, CandleConfig, CandleError, Layout, WeightSource};
use crate::path_safety::{
    is_valid_gguf_filename, load_sha256sums_from_dir, validate_contained_file_with_security,
    validate_single_model_file, verify_file_checksum_against_manifest, GgufStorageMode,
    ModelLoadSecurity,
};
use candle_core::quantized::{gguf_file, QMatMul};
use candle_core::{Device, Shape, Tensor};
use memmap2::Mmap;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

enum GgufBacking {
    Mmap(Arc<Mmap>),
    SafeFile(Arc<Mutex<File>>),
}

struct GgufShard {
    backing: GgufBacking,
    header: ValidatedGgufHeader,
    content: gguf_file::Content,
}

/// Memory-mapped GGUF weight source supporting both single files and split shards
/// (`*-00001-of-0000N.gguf`).
pub struct GgufShardedWeights {
    shards: Vec<GgufShard>,
    tensor_to_shard: HashMap<String, usize>,
    format: ModelArtifactFormat,
    storage_mode: GgufStorageMode,
}

/// Parse a llama.cpp split-shard filename like `model-00001-of-00003.gguf` into
/// `(prefix, shard_index_1_based, total_shards)`.
fn parse_split_shard_stem(file_name: &str) -> Option<(&str, u32, u32)> {
    let stem = file_name.strip_suffix(".gguf")?;
    let (rest, total_str) = stem.rsplit_once("-of-")?;
    let (prefix, idx_str) = rest.rsplit_once('-')?;
    if idx_str.len() != 5 || total_str.len() != 5 {
        return None;
    }
    let idx: u32 = idx_str.parse().ok()?;
    let total: u32 = total_str.parse().ok()?;
    if idx == 0 || total == 0 || idx > total {
        return None;
    }
    Some((prefix, idx, total))
}

/// Discover and security-validate single or split-shard `.gguf` files at `path`.
pub fn discover_gguf_shards(
    path: &Path,
    security: &ModelLoadSecurity,
) -> CResult<(Vec<PathBuf>, ModelArtifactFormat)> {
    if path.is_dir() {
        let manifest = load_sha256sums_from_dir(path, security)?;
        if security.require_checksums && manifest.is_none() {
            return Err(CandleError::Weights(format!(
                "missing SHA256SUMS manifest in {} (--require-model-checksums is active)",
                path.display()
            )));
        }
        let mut shards = Vec::new();
        for entry in std::fs::read_dir(path)? {
            let entry = entry?;
            let file_name = entry.file_name();
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            if !name_str.ends_with(".gguf") {
                continue;
            }
            if !is_valid_gguf_filename(name_str) {
                return Err(CandleError::Weights(format!(
                    "{}: unsafe gguf filename '{name_str}'",
                    path.display()
                )));
            }
            let verified = validate_contained_file_with_security(path, name_str, security)?;
            verify_file_checksum_against_manifest(
                name_str,
                &verified,
                manifest.as_ref(),
                security.require_checksums,
                true,
            )?;
            shards.push((name_str.to_string(), verified));
        }
        shards.sort_by(|a, b| a.0.cmp(&b.0));
        if shards.is_empty() {
            return Err(CandleError::Weights(format!(
                "no .gguf files in {}",
                path.display()
            )));
        }
        validate_split_shard_completeness(&shards, path)?;
        let format = if shards.len() > 1 {
            ModelArtifactFormat::GgufSharded
        } else {
            ModelArtifactFormat::GgufSingle
        };
        return Ok((shards.into_iter().map(|(_, p)| p).collect(), format));
    }

    let verified_path = validate_single_model_file(path, security)?;
    if let Some(parent) = path.parent() {
        let manifest = load_sha256sums_from_dir(parent, security)?;
        if security.require_checksums && manifest.is_none() {
            return Err(CandleError::Weights(format!(
                "missing SHA256SUMS manifest in {} (--require-model-checksums is active)",
                parent.display()
            )));
        }
        if let Some(name_str) = path.file_name().and_then(|n| n.to_str()) {
            verify_file_checksum_against_manifest(
                name_str,
                &verified_path,
                manifest.as_ref(),
                security.require_checksums,
                true,
            )?;
            if let Some((prefix, _idx, total)) = parse_split_shard_stem(name_str) {
                if total > 1 {
                    let mut group = Vec::with_capacity(total as usize);
                    for i in 1..=total {
                        let expected = format!("{prefix}-{i:05}-of-{total:05}.gguf");
                        let shard_path =
                            validate_contained_file_with_security(parent, &expected, security)?;
                        verify_file_checksum_against_manifest(
                            &expected,
                            &shard_path,
                            manifest.as_ref(),
                            security.require_checksums,
                            true,
                        )?;
                        group.push(shard_path);
                    }
                    return Ok((group, ModelArtifactFormat::GgufSharded));
                }
            }
        }
    } else if security.require_checksums {
        return Err(CandleError::Weights(format!(
            "cannot verify SHA256SUMS for {} without parent directory",
            path.display()
        )));
    }

    Ok((vec![verified_path], ModelArtifactFormat::GgufSingle))
}

fn validate_split_shard_completeness(shards: &[(String, PathBuf)], dir: &Path) -> CResult<()> {
    let mut split_groups: BTreeMap<(String, u32), Vec<u32>> = BTreeMap::new();
    for (name, _) in shards {
        if let Some((prefix, idx, total)) = parse_split_shard_stem(name) {
            split_groups
                .entry((prefix.to_string(), total))
                .or_default()
                .push(idx);
        }
    }
    for ((prefix, total), mut indices) in split_groups {
        indices.sort_unstable();
        indices.dedup();
        if indices.len() != total as usize {
            return Err(CandleError::Weights(format!(
                "{}: incomplete split GGUF shard set for '{prefix}' (found {} of {total} shards)",
                dir.display(),
                indices.len()
            )));
        }
    }
    Ok(())
}

impl GgufShardedWeights {
    /// Open one or more GGUF shards, pre-validating every header before `mmap` and `Content::read`.
    pub fn open_with_security(
        path: &Path,
        security: &ModelLoadSecurity,
    ) -> CResult<(Self, CandleConfig)> {
        let (shard_paths, format) = discover_gguf_shards(path, security)?;
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut tensor_to_shard = HashMap::new();

        for (shard_idx, shard_path) in shard_paths.iter().enumerate() {
            let mut file = File::open(shard_path)?;
            let file_len = file.metadata()?.len();
            let header = SafeGgufHeaderParser::validate_reader(&mut file, file_len)?;
            let (backing, content) = match security.gguf_storage_mode {
                GgufStorageMode::AuditedMmap => {
                    // SAFETY: read-only mapping of an immutable, header-validated GGUF shard.
                    let mmap = Arc::new(unsafe { Mmap::map(&file)? });
                    let mut cursor = Cursor::new(&mmap[..]);
                    let content = gguf_file::Content::read(&mut cursor)?;
                    (GgufBacking::Mmap(mmap), content)
                }
                GgufStorageMode::PureSafeReader => {
                    file.seek(SeekFrom::Start(0))?;
                    let mut reader = BufReader::new(file);
                    let content = gguf_file::Content::read(&mut reader)?;
                    let file = reader.into_inner();
                    (GgufBacking::SafeFile(Arc::new(Mutex::new(file))), content)
                }
            };
            for name in content.tensor_infos.keys() {
                tensor_to_shard.entry(name.clone()).or_insert(shard_idx);
            }
            shards.push(GgufShard {
                backing,
                header,
                content,
            });
        }

        let first = shards
            .first()
            .ok_or_else(|| CandleError::Weights("no GGUF shards loaded".into()))?;
        let cfg = CandleConfig::from_gguf(&first.content)?;
        Ok((
            Self {
                shards,
                tensor_to_shard,
                format,
                storage_mode: security.gguf_storage_mode,
            },
            cfg,
        ))
    }

    /// Compute a format-accurate [`ModelMemoryProfile`] from the validated GGUF tensor table.
    pub fn memory_profile(&self, cfg: &CandleConfig) -> ModelMemoryProfile {
        let mut layer_totals: BTreeMap<u16, u64> = BTreeMap::new();
        let mut dtype_bytes: BTreeMap<String, u64> = BTreeMap::new();
        let mut stage0_embedding_bytes = 0u64;
        let mut tail_head_bytes = 0u64;

        let mut all_tensors = Vec::new();
        for shard in &self.shards {
            for t in &shard.header.tensors {
                all_tensors.push(t.clone());
                if let Some(layer_idx) = parse_blk_layer_index(&t.name) {
                    let entry = layer_totals.entry(layer_idx).or_insert(0);
                    *entry = entry.saturating_add(t.byte_len);
                    let tag = format!("{:?}", t.ggml_dtype);
                    let dtype_entry = dtype_bytes.entry(tag).or_insert(0);
                    *dtype_entry = dtype_entry.saturating_add(t.byte_len);
                } else if t.name == "token_embd.weight" {
                    stage0_embedding_bytes = t.byte_len;
                } else if t.name == "output.weight" || t.name == "output_norm.weight" {
                    tail_head_bytes = tail_head_bytes.saturating_add(t.byte_len);
                }
            }
        }
        if tail_head_bytes == 0 {
            tail_head_bytes = stage0_embedding_bytes;
        }
        let mut per_layer_weight_bytes_exact = Vec::with_capacity(usize::from(cfg.n_layers));
        if !layer_totals.is_empty() {
            let fallback_layer = layer_totals.values().copied().max().unwrap_or(0);
            for idx in 0..cfg.n_layers {
                per_layer_weight_bytes_exact
                    .push(layer_totals.get(&idx).copied().unwrap_or(fallback_layer));
            }
        }
        let per_layer_bytes = if !per_layer_weight_bytes_exact.is_empty() {
            per_layer_weight_bytes_exact
                .iter()
                .copied()
                .max()
                .unwrap_or(0)
        } else {
            u64::try_from(cfg.layer_params())
                .unwrap_or(u64::MAX)
                .saturating_mul(2)
        };
        let quant_tag = dtype_bytes
            .into_iter()
            .max_by_key(|(_, bytes)| *bytes)
            .map(|(tag, _)| tag)
            .unwrap_or_else(|| "GGUF".to_string());

        let kv_bytes_per_token_per_layer = 2u64
            .saturating_mul(u64::try_from(cfg.n_kv_heads).unwrap_or(u64::MAX))
            .saturating_mul(u64::try_from(cfg.head_dim).unwrap_or(u64::MAX))
            .saturating_mul(2);

        let moe_layers = crate::moe::geometry::extract_gguf_moe_geometries(cfg, &all_tensors)
            .unwrap_or_default();

        ModelMemoryProfile {
            format: self.format,
            per_layer_weight_bytes: per_layer_bytes,
            stage0_embedding_bytes,
            tail_head_bytes,
            kv_bytes_per_token_per_layer,
            quantization_tag: quant_tag,
            per_layer_weight_bytes_exact,
            moe_layers,
        }
    }

    fn find_tensor(&self, name: &str) -> CResult<(&GgufShard, &ValidatedGgufTensor)> {
        let &idx = self
            .tensor_to_shard
            .get(name)
            .ok_or_else(|| CandleError::Weights(format!("no tensor named {name}")))?;
        let shard = &self.shards[idx];
        let info = shard
            .header
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| CandleError::Weights(format!("missing validated tensor {name}")))?;
        Ok((shard, info))
    }

    /// Slice a single expert's quantized bytes `[out_dim, in_dim]` from a 3D stacked GGUF tensor
    /// (`[num_experts, out_dim, in_dim]` in Candle dim order), or read a 2D split expert tensor.
    fn read_expert_raw(
        &self,
        stacked_name: &str,
        split_name: &str,
        expert_idx: usize,
        num_experts: usize,
    ) -> CResult<Option<crate::candle_backend::weights::RawQuantizedExpert>> {
        if self.contains(stacked_name) {
            let (shard, info) = self.find_tensor(stacked_name)?;
            if info.dims.len() != 3 {
                return Err(CandleError::Weights(format!(
                    "stacked expert tensor '{stacked_name}' expected 3 dims, got {:?}",
                    info.dims
                )));
            }
            let (stacked_experts, out_dim, in_dim) = (info.dims[0], info.dims[1], info.dims[2]);
            if stacked_experts != num_experts || expert_idx >= num_experts {
                return Err(CandleError::Weights(format!(
                    "expert index {expert_idx} out of bounds for '{stacked_name}' (stacked_experts={stacked_experts}, expected={num_experts})"
                )));
            }
            let block_size = info.ggml_dtype.block_size();
            let type_size = info.ggml_dtype.type_size();
            if block_size == 0 || !in_dim.is_multiple_of(block_size) {
                return Err(CandleError::Weights(format!(
                    "expert tensor '{stacked_name}' in_dim {in_dim} not divisible by block_size {block_size}"
                )));
            }
            let row_bytes = (in_dim / block_size)
                .checked_mul(type_size)
                .ok_or_else(|| CandleError::Weights("expert row_bytes overflow".into()))?;
            let expert_bytes = out_dim
                .checked_mul(row_bytes)
                .ok_or_else(|| CandleError::Weights("expert byte size overflow".into()))?;
            let expected_total = (num_experts as u64)
                .checked_mul(expert_bytes as u64)
                .ok_or_else(|| CandleError::Weights("stacked expert total bytes overflow".into()))?;
            if info.byte_len != expected_total {
                return Err(CandleError::Weights(format!(
                    "stacked expert tensor '{stacked_name}' byte_len {} != num_experts({num_experts}) * expert_bytes({expert_bytes})",
                    info.byte_len
                )));
            }
            let expert_offset = (expert_idx as u64)
                .checked_mul(expert_bytes as u64)
                .ok_or_else(|| CandleError::Weights("expert byte offset overflow".into()))?;
            let abs_start = shard
                .header
                .data_start
                .checked_add(info.offset)
                .and_then(|v| v.checked_add(expert_offset))
                .ok_or_else(|| CandleError::Weights("expert absolute offset overflow".into()))?;
            let bytes = read_shard_bytes(shard, abs_start, expert_bytes)?;
            return Ok(Some(
                crate::candle_backend::weights::RawQuantizedExpert {
                    ggml_dtype: info.ggml_dtype,
                    rows: out_dim,
                    cols: in_dim,
                    bytes,
                },
            ));
        }

        if self.contains(split_name) {
            let (shard, info) = self.find_tensor(split_name)?;
            if info.dims.len() != 2 {
                return Err(CandleError::Weights(format!(
                    "split expert tensor '{split_name}' expected 2 dims, got {:?}",
                    info.dims
                )));
            }
            let (out_dim, in_dim) = (info.dims[0], info.dims[1]);
            let byte_len = usize::try_from(info.byte_len)
                .map_err(|_| CandleError::Weights("split expert byte_len overflows usize".into()))?;
            let abs_start = shard
                .header
                .data_start
                .checked_add(info.offset)
                .ok_or_else(|| CandleError::Weights("split expert offset overflow".into()))?;
            let bytes = read_shard_bytes(shard, abs_start, byte_len)?;
            return Ok(Some(
                crate::candle_backend::weights::RawQuantizedExpert {
                    ggml_dtype: info.ggml_dtype,
                    rows: out_dim,
                    cols: in_dim,
                    bytes,
                },
            ));
        }

        Ok(None)
    }
}

fn parse_blk_layer_index(name: &str) -> Option<u16> {
    let rest = name.strip_prefix("blk.")?;
    let (idx_str, _) = rest.split_once('.')?;
    idx_str.parse::<u16>().ok()
}

fn read_qtensor_from_shard(
    shard: &GgufShard,
    name: &str,
    device: &Device,
) -> CResult<candle_core::quantized::QTensor> {
    match &shard.backing {
        GgufBacking::Mmap(mmap) => {
            let mut cursor = Cursor::new(&mmap[..]);
            Ok(shard.content.tensor(&mut cursor, name, device)?)
        }
        GgufBacking::SafeFile(file_mutex) => {
            let mut file = file_mutex
                .lock()
                .map_err(|_| CandleError::Weights("gguf safe file mutex poisoned".into()))?;
            let mut reader = BufReader::new(&mut *file);
            Ok(shard.content.tensor(&mut reader, name, device)?)
        }
    }
}

fn read_shard_bytes(shard: &GgufShard, start: u64, len: usize) -> CResult<Vec<u8>> {
    match &shard.backing {
        GgufBacking::Mmap(mmap) => {
            let start_usize = usize::try_from(start)
                .map_err(|_| CandleError::Weights("gguf offset overflows usize".into()))?;
            let end_usize = start_usize
                .checked_add(len)
                .ok_or_else(|| CandleError::Weights("gguf end offset overflows usize".into()))?;
            let slice = mmap.get(start_usize..end_usize).ok_or_else(|| {
                CandleError::Weights(format!(
                    "extent [{start_usize}..{end_usize}) out of mmap bounds"
                ))
            })?;
            Ok(slice.to_vec())
        }
        GgufBacking::SafeFile(file_mutex) => {
            let end = start
                .checked_add(len as u64)
                .ok_or_else(|| CandleError::Weights("gguf end offset overflows u64".into()))?;
            if end > shard.header.file_len {
                return Err(CandleError::Weights(format!(
                    "extent [{start}..{end}) out of file bounds {}",
                    shard.header.file_len
                )));
            }
            let mut file = file_mutex
                .lock()
                .map_err(|_| CandleError::Weights("gguf safe file mutex poisoned".into()))?;
            file.seek(SeekFrom::Start(start))?;
            let mut buf = vec![0u8; len];
            file.read_exact(&mut buf)?;
            Ok(buf)
        }
    }
}

impl WeightSource for GgufShardedWeights {
    fn layout(&self) -> Layout {
        Layout::Gguf
    }

    fn contains(&self, name: &str) -> bool {
        self.tensor_to_shard.contains_key(name)
    }

    fn load(&self, name: &str, device: &Device) -> CResult<Tensor> {
        let &idx = self
            .tensor_to_shard
            .get(name)
            .ok_or_else(|| CandleError::Weights(format!("no tensor named {name}")))?;
        let shard = &self.shards[idx];
        let q = read_qtensor_from_shard(shard, name, device)?;
        Ok(q.dequantize(device)?)
    }

    fn load_qmatmul(&self, name: &str, device: &Device) -> CResult<Option<QMatMul>> {
        let Some(&idx) = self.tensor_to_shard.get(name) else {
            return Ok(None);
        };
        let shard = &self.shards[idx];
        let q = read_qtensor_from_shard(shard, name, device)?;
        Ok(Some(QMatMul::from_qtensor(q)?))
    }

    fn load_embedding_rows(
        &self,
        name: &str,
        token_ids: &[u32],
        device: &Device,
    ) -> CResult<Option<Tensor>> {
        let (shard, info) = self.find_tensor(name)?;
        if info.dims.len() != 2 {
            return Ok(None);
        }
        let vocab_size = info.dims[0];
        let hidden_size = info.dims[1];
        let block_size = info.ggml_dtype.block_size();
        let type_size = info.ggml_dtype.type_size();
        if block_size == 0 || !hidden_size.is_multiple_of(block_size) {
            return Ok(None);
        }
        if token_ids.is_empty() {
            return Ok(Some(Tensor::zeros(
                (0, hidden_size),
                candle_core::DType::F32,
                device,
            )?));
        }

        let row_bytes = (hidden_size / block_size)
            .checked_mul(type_size)
            .ok_or_else(|| CandleError::Weights("embedding row byte size overflow".into()))?;
        let base_start = shard
            .header
            .data_start
            .checked_add(info.offset)
            .ok_or_else(|| CandleError::Weights("embedding base offset overflow".into()))?;

        let total_bytes = row_bytes
            .checked_mul(token_ids.len())
            .ok_or_else(|| CandleError::Weights("embedding lookup buffer overflow".into()))?;
        let mut packed = Vec::with_capacity(total_bytes);

        for &tok in token_ids {
            let row = usize::try_from(tok).map_err(|_| {
                CandleError::InvalidActivation(format!("token id {tok} overflows usize"))
            })?;
            if row >= vocab_size {
                return Err(CandleError::InvalidActivation(format!(
                    "token id {tok} out of bounds for vocab_size {vocab_size}"
                )));
            }
            let row_offset = (row as u64)
                .checked_mul(row_bytes as u64)
                .ok_or_else(|| CandleError::Weights("embedding row offset overflow".into()))?;
            let row_start = base_start
                .checked_add(row_offset)
                .ok_or_else(|| CandleError::Weights("embedding row start overflow".into()))?;
            let bytes = read_shard_bytes(shard, row_start, row_bytes)?;
            packed.extend_from_slice(&bytes);
        }

        let synth = gguf_file::TensorInfo {
            ggml_dtype: info.ggml_dtype,
            shape: Shape::from_dims(&[token_ids.len(), hidden_size]),
            offset: 0,
        };
        let mut cursor = Cursor::new(&packed[..]);
        let q = synth.read(&mut cursor, 0, device)?;
        Ok(Some(q.dequantize(device)?))
    }

    fn gguf_storage_mode(&self) -> Option<GgufStorageMode> {
        Some(self.storage_mode)
    }

    fn load_expert_raw(
        &self,
        stacked_name: &str,
        split_name: &str,
        expert_idx: usize,
        num_experts: usize,
    ) -> CResult<Option<crate::candle_backend::weights::RawQuantizedExpert>> {
        self.read_expert_raw(stacked_name, split_name, expert_idx, num_experts)
    }

    fn load_expert_qmatmul(
        &self,
        stacked_name: &str,
        split_name: &str,
        expert_idx: usize,
        num_experts: usize,
        device: &Device,
    ) -> CResult<Option<QMatMul>> {
        let Some(raw) = self.read_expert_raw(stacked_name, split_name, expert_idx, num_experts)?
        else {
            return Ok(None);
        };
        let synth = gguf_file::TensorInfo {
            ggml_dtype: raw.ggml_dtype,
            shape: Shape::from_dims(&[raw.rows, raw.cols]),
            offset: 0,
        };
        let mut cursor = Cursor::new(&raw.bytes[..]);
        let q = synth.read(&mut cursor, 0, device)?;
        Ok(Some(QMatMul::from_qtensor(q)?))
    }
}
