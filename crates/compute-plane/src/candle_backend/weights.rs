//! On-demand tensor weight sources for [`CandleSliceBackend`](super::CandleSliceBackend):
//! selective header + shard-only mmap [`SafetensorsWeights`], quantized
//! [`GgufWeights`], and deterministic seeded [`TinyWeights`].

use super::config::CandleConfig;
use super::{lock, CResult, CandleError};
use crate::path_safety::{
    is_valid_safetensors_filename, load_sha256sums_from_dir, validate_contained_file_with_security,
    validate_single_model_file, verify_file_checksum_against_manifest, ModelLoadSecurity,
};
use candle_core::quantized::QMatMul;
use candle_core::{DType, Device, Tensor};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Largest safetensors header accepted (they are a few KB to a few MB).
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// Which tensor naming scheme a source uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// HuggingFace (`model.layers.3.self_attn.q_proj.weight`).
    Hf,
    /// GGUF (`blk.3.attn_q.weight`).
    Gguf,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Part {
    AttnNorm,
    Q,
    K,
    V,
    QNorm,
    KNorm,
    QBias,
    KBias,
    VBias,
    O,
    MlpNorm,
    Gate,
    Up,
    Down,
    MoeGate,
    MoeGateBias,
    ExpertGate(usize),
    ExpertUp(usize),
    ExpertDown(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertProj {
    Gate,
    Up,
    Down,
}

/// Raw quantized bytes + shape for a single routed MoE expert matrix `[rows, cols]`.
#[derive(Debug, Clone)]
pub struct RawQuantizedExpert {
    pub ggml_dtype: candle_core::quantized::GgmlDType,
    pub rows: usize,
    pub cols: usize,
    pub bytes: Vec<u8>,
}

impl Layout {
    pub(super) fn embed(self) -> &'static str {
        match self {
            Layout::Hf => "model.embed_tokens.weight",
            Layout::Gguf => "token_embd.weight",
        }
    }

    pub(super) fn final_norm(self) -> &'static str {
        match self {
            Layout::Hf => "model.norm.weight",
            Layout::Gguf => "output_norm.weight",
        }
    }

    pub(super) fn lm_head(self) -> &'static str {
        match self {
            Layout::Hf => "lm_head.weight",
            Layout::Gguf => "output.weight",
        }
    }

    pub(super) fn layer_stacked_expert(self, i: usize, proj: ExpertProj) -> Option<String> {
        match self {
            Layout::Hf => None,
            Layout::Gguf => {
                let tail = match proj {
                    ExpertProj::Gate => "ffn_gate_exps.weight",
                    ExpertProj::Up => "ffn_up_exps.weight",
                    ExpertProj::Down => "ffn_down_exps.weight",
                };
                Some(format!("blk.{i}.{tail}"))
            }
        }
    }

    pub(super) fn layer(self, i: usize, part: Part) -> String {
        match self {
            Layout::Hf => {
                let tail = match part {
                    Part::AttnNorm => "input_layernorm.weight",
                    Part::Q => "self_attn.q_proj.weight",
                    Part::K => "self_attn.k_proj.weight",
                    Part::V => "self_attn.v_proj.weight",
                    Part::QNorm => "self_attn.q_norm.weight",
                    Part::KNorm => "self_attn.k_norm.weight",
                    Part::QBias => "self_attn.q_proj.bias",
                    Part::KBias => "self_attn.k_proj.bias",
                    Part::VBias => "self_attn.v_proj.bias",
                    Part::O => "self_attn.o_proj.weight",
                    Part::MlpNorm => "post_attention_layernorm.weight",
                    Part::Gate => "mlp.gate_proj.weight",
                    Part::Up => "mlp.up_proj.weight",
                    Part::Down => "mlp.down_proj.weight",
                    Part::MoeGate => "mlp.gate.weight",
                    Part::MoeGateBias => "mlp.gate.bias",
                    Part::ExpertGate(e) => {
                        return format!("model.layers.{i}.mlp.experts.{e}.gate_proj.weight");
                    }
                    Part::ExpertUp(e) => {
                        return format!("model.layers.{i}.mlp.experts.{e}.up_proj.weight");
                    }
                    Part::ExpertDown(e) => {
                        return format!("model.layers.{i}.mlp.experts.{e}.down_proj.weight");
                    }
                };
                format!("model.layers.{i}.{tail}")
            }
            Layout::Gguf => {
                let tail = match part {
                    Part::AttnNorm => "attn_norm.weight",
                    Part::Q => "attn_q.weight",
                    Part::K => "attn_k.weight",
                    Part::V => "attn_v.weight",
                    Part::QNorm => "attn_q_norm.weight",
                    Part::KNorm => "attn_k_norm.weight",
                    Part::QBias => "attn_q.bias",
                    Part::KBias => "attn_k.bias",
                    Part::VBias => "attn_v.bias",
                    Part::O => "attn_output.weight",
                    Part::MlpNorm => "ffn_norm.weight",
                    Part::Gate => "ffn_gate.weight",
                    Part::Up => "ffn_up.weight",
                    Part::Down => "ffn_down.weight",
                    Part::MoeGate => "ffn_gate_inp.weight",
                    Part::MoeGateBias => "ffn_gate_inp.bias",
                    Part::ExpertGate(e) => return format!("blk.{i}.ffn_gate.{e}.weight"),
                    Part::ExpertUp(e) => return format!("blk.{i}.ffn_up.{e}.weight"),
                    Part::ExpertDown(e) => return format!("blk.{i}.ffn_down.{e}.weight"),
                };
                format!("blk.{i}.{tail}")
            }
        }
    }
}

/// Supplies named weight tensors as `f32` (or native `f16`/`bf16` on CUDA), one at a time.
pub trait WeightSource: Send + Sync {
    fn layout(&self) -> Layout;
    fn contains(&self, name: &str) -> bool;
    fn load(&self, name: &str, device: &Device) -> CResult<Tensor>;
    fn load_qmatmul(&self, _name: &str, _device: &Device) -> CResult<Option<QMatMul>> {
        Ok(None)
    }
    /// Load only the requested `token_ids` rows from an embedding matrix when supported.
    fn load_embedding_rows(
        &self,
        _name: &str,
        _token_ids: &[u32],
        _device: &Device,
    ) -> CResult<Option<Tensor>> {
        Ok(None)
    }
    /// Format-accurate memory profile for slice placement and KV budgeting.
    fn memory_profile(&self, cfg: &CandleConfig) -> crate::loader::ModelMemoryProfile {
        crate::loader::ModelMemoryProfile::from_fp16_config(
            cfg,
            match self.layout() {
                Layout::Hf => crate::loader::ModelArtifactFormat::SafetensorsSharded,
                Layout::Gguf => crate::loader::ModelArtifactFormat::GgufSingle,
            },
        )
    }

    /// Underlying GGUF storage mode (`AuditedMmap` vs `PureSafeReader`) when applicable.
    fn gguf_storage_mode(&self) -> Option<crate::path_safety::GgufStorageMode> {
        None
    }

    /// Load a single routed expert matrix as quantized `QMatMul` (slicing 3D stacked GGUF tensors
    /// or loading 2D split tensors without dequantizing the whole expert bank).
    fn load_expert_qmatmul(
        &self,
        _stacked_name: &str,
        split_name: &str,
        _expert_idx: usize,
        _num_experts: usize,
        device: &Device,
    ) -> CResult<Option<QMatMul>> {
        if self.contains(split_name) {
            return self.load_qmatmul(split_name, device);
        }
        Ok(None)
    }

    /// Load raw quantized bytes for a single routed expert matrix `[rows, cols]`.
    fn load_expert_raw(
        &self,
        _stacked_name: &str,
        _split_name: &str,
        _expert_idx: usize,
        _num_experts: usize,
    ) -> CResult<Option<RawQuantizedExpert>> {
        Ok(None)
    }
}
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Seeded in-memory weights. Every tensor is generated from `(seed, name)`
/// alone, so stages of the same model agree exactly without sharing anything,
/// and a stage only ever generates what it asks for.
pub(crate) struct TinyWeights {
    pub(crate) cfg: CandleConfig,
    pub(crate) seed: u64,
}

impl TinyWeights {
    /// `(shape, std)`; norms are handled separately.
    fn describe(&self, name: &str) -> Option<(Vec<usize>, f32)> {
        let c = &self.cfg;
        let (h, q, kv, i) = (
            c.hidden_size,
            c.n_heads * c.head_dim,
            c.n_kv_heads * c.head_dim,
            c.intermediate_size,
        );
        let fan = |n: usize, gain: f32| gain / (n as f32).sqrt();
        let tail = name.rsplit('.').nth(1).unwrap_or("");
        let is_bias = name.ends_with(".bias");
        let is_expert = name.contains(".mlp.experts.");
        let expert_inter = c.moe_intermediate_size.unwrap_or(i);
        Some(match (tail, is_bias) {
            ("embed_tokens", _) => (vec![c.vocab_size, h], 1.0),
            ("lm_head", _) => (vec![c.vocab_size, h], fan(h, 3.0)),
            ("q_proj", false) => (vec![q, h], fan(h, 1.0)),
            ("k_proj", false) => (vec![kv, h], fan(h, 1.0)),
            ("v_proj", false) => (vec![kv, h], fan(h, 1.0)),
            ("q_proj", true) => (vec![q], 0.1),
            ("k_proj", true) => (vec![kv], 0.1),
            ("v_proj", true) => (vec![kv], 0.1),
            ("o_proj", _) => (vec![h, q], fan(q, 0.5)),
            ("gate", false) if c.is_moe() && name.contains(".mlp.gate.") => {
                (vec![c.num_experts as usize, h], fan(h, 0.5))
            }
            ("gate_proj", _) | ("up_proj", _) => {
                let rows = if is_expert { expert_inter } else { i };
                (vec![rows, h], fan(h, 1.0))
            }
            ("down_proj", _) => {
                let cols = if is_expert { expert_inter } else { i };
                (vec![h, cols], fan(cols, 0.5))
            }
            _ => return None,
        })
    }

    fn is_norm(name: &str) -> bool {
        name.ends_with("layernorm.weight")
            || name == "model.norm.weight"
            || name.ends_with("q_norm.weight")
            || name.ends_with("k_norm.weight")
    }

    fn values(&self, name: &str, len: usize, std: f32, mean: f32) -> Vec<f32> {
        let mut state = self.seed ^ protocol::fnv1a64(name.as_bytes());
        (0..len)
            .map(|_| {
                let unit = (splitmix64(&mut state) >> 40) as f32 / (1u64 << 24) as f32; // [0, 1)
                mean + (unit * 2.0 - 1.0) * 3f32.sqrt() * std
            })
            .collect()
    }
}

impl WeightSource for TinyWeights {
    fn layout(&self) -> Layout {
        Layout::Hf
    }

    fn contains(&self, name: &str) -> bool {
        if name.ends_with("q_norm.weight") || name.ends_with("k_norm.weight") {
            return self.cfg.is_moe();
        }
        Self::is_norm(name)
            || self.describe(name).is_some_and(|_| {
                // Only Qwen2-style models have projection biases.
                !name.ends_with(".bias") || self.cfg.attn_bias
            })
    }

    fn load(&self, name: &str, device: &Device) -> CResult<Tensor> {
        if !self.contains(name) {
            return Err(CandleError::Weights(format!("no tensor named {name}")));
        }
        if Self::is_norm(name) {
            let dim = if name.ends_with("q_norm.weight") || name.ends_with("k_norm.weight") {
                self.cfg.head_dim
            } else {
                self.cfg.hidden_size
            };
            return Ok(Tensor::from_vec(
                self.values(name, dim, 0.05, 1.0),
                dim,
                device,
            )?);
        }
        let (shape, std) = self
            .describe(name)
            .ok_or_else(|| CandleError::Weights(format!("no tensor named {name}")))?;
        let len = shape.iter().product();
        Ok(Tensor::from_vec(
            self.values(name, len, std, 0.0),
            shape,
            device,
        )?)
    }
}
#[derive(Debug, Clone)]
struct StEntry {
    shard: usize,
    dtype: DType,
    shape: Vec<usize>,
    /// Absolute byte range in the shard file.
    start: u64,
    end: u64,
}

/// A `.safetensors` file, or every `*.safetensors` shard in a directory.
/// Only headers are read up front; tensor bytes are read on demand.
pub struct SafetensorsWeights {
    shards: Vec<PathBuf>,
    entries: HashMap<String, StEntry>,
    maps: Mutex<HashMap<usize, Mmap>>,
}

impl SafetensorsWeights {
    pub fn open(path: &Path) -> CResult<Self> {
        Self::open_with_security(path, &ModelLoadSecurity::default())
    }

    pub fn open_with_security(path: &Path, security: &ModelLoadSecurity) -> CResult<Self> {
        let mut shards: Vec<PathBuf> = if path.is_dir() {
            let manifest = load_sha256sums_from_dir(path, security)?;
            if security.require_checksums && manifest.is_none() {
                return Err(CandleError::Weights(format!(
                    "missing SHA256SUMS manifest in {} (--require-model-checksums is active)",
                    path.display()
                )));
            }
            let index_candidate = path.join("model.safetensors.index.json");
            match std::fs::symlink_metadata(&index_candidate) {
                Ok(_) => {
                    let verified_index = validate_contained_file_with_security(
                        path,
                        "model.safetensors.index.json",
                        security,
                    )?;
                    verify_file_checksum_against_manifest(
                        "model.safetensors.index.json",
                        &verified_index,
                        manifest.as_ref(),
                        security.require_checksums,
                        true,
                    )?;
                    Self::shards_from_index_with_security(
                        path,
                        &verified_index,
                        security,
                        manifest.as_ref(),
                    )?
                }
                Err(err) if err.kind() == ErrorKind::NotFound => {
                    let mut dir_shards = Vec::new();
                    for entry in std::fs::read_dir(path)? {
                        let entry = entry?;
                        let file_name = entry.file_name();
                        let Some(name_str) = file_name.to_str() else {
                            continue;
                        };
                        if !name_str.ends_with(".safetensors") {
                            continue;
                        }
                        if !is_valid_safetensors_filename(name_str) {
                            return Err(CandleError::Weights(format!(
                                "{}: unsafe safetensors filename '{name_str}'",
                                path.display()
                            )));
                        }
                        let verified_shard =
                            validate_contained_file_with_security(path, name_str, security)?;
                        verify_file_checksum_against_manifest(
                            name_str,
                            &verified_shard,
                            manifest.as_ref(),
                            security.require_checksums,
                            true,
                        )?;
                        dir_shards.push(verified_shard);
                    }
                    dir_shards
                }
                Err(err) => {
                    return Err(CandleError::Weights(format!(
                        "inspecting {}: {err}",
                        index_candidate.display()
                    )));
                }
            }
        } else {
            let verified_file = validate_single_model_file(path, security)?;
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
                        &verified_file,
                        manifest.as_ref(),
                        security.require_checksums,
                        true,
                    )?;
                }
            } else if security.require_checksums {
                return Err(CandleError::Weights(format!(
                    "cannot verify SHA256SUMS for {} without parent directory",
                    path.display()
                )));
            }
            vec![verified_file]
        };
        shards.sort();
        if shards.is_empty() {
            return Err(CandleError::Weights(format!(
                "no .safetensors files in {}",
                path.display()
            )));
        }
        let mut entries = HashMap::new();
        for (shard, file) in shards.iter().enumerate() {
            Self::read_header(shard, file, &mut entries)?;
        }
        Ok(Self {
            shards,
            entries,
            maps: Mutex::new(HashMap::new()),
        })
    }

    fn shards_from_index_with_security(
        dir: &Path,
        index_path: &Path,
        security: &ModelLoadSecurity,
        manifest: Option<&HashMap<String, String>>,
    ) -> CResult<Vec<PathBuf>> {
        let text = std::fs::read_to_string(index_path)?;
        let json: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
            CandleError::Weights(format!("{}: invalid index json: {e}", index_path.display()))
        })?;
        let weight_map = json["weight_map"].as_object().ok_or_else(|| {
            CandleError::Weights(format!(
                "{}: missing weight_map object",
                index_path.display()
            ))
        })?;

        let mut names: Vec<String> = Vec::with_capacity(weight_map.len());
        for (tensor, val) in weight_map {
            let shard_name = val.as_str().ok_or_else(|| {
                CandleError::Weights(format!(
                    "{}: weight_map entry for '{tensor}' is not a string",
                    index_path.display()
                ))
            })?;
            if !is_valid_safetensors_filename(shard_name) {
                return Err(CandleError::Weights(format!(
                    "{}: unsafe shard filename '{shard_name}' for tensor '{tensor}'",
                    index_path.display()
                )));
            }
            names.push(shard_name.to_string());
        }
        names.sort();
        names.dedup();

        let mut shards = Vec::new();
        for name in names {
            let candidate = dir.join(&name);
            match std::fs::symlink_metadata(&candidate) {
                Ok(_) => {
                    let verified_shard =
                        validate_contained_file_with_security(dir, &name, security)?;
                    verify_file_checksum_against_manifest(
                        &name,
                        &verified_shard,
                        manifest,
                        security.require_checksums,
                        true,
                    )?;
                    shards.push(verified_shard);
                }
                Err(err) if err.kind() == ErrorKind::NotFound => continue,
                Err(err) => {
                    return Err(CandleError::Weights(format!(
                        "inspecting shard {}: {err}",
                        candidate.display()
                    )));
                }
            }
        }
        Ok(shards)
    }
    fn read_header(
        shard: usize,
        path: &Path,
        entries: &mut HashMap<String, StEntry>,
    ) -> CResult<()> {
        let weights_err = |m: String| CandleError::Weights(format!("{}: {m}", path.display()));
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut len_bytes = [0u8; 8];
        file.read_exact(&mut len_bytes)?;
        let header_len = u64::from_le_bytes(len_bytes);
        let Some(data_start) = 8u64.checked_add(header_len) else {
            return Err(weights_err(format!(
                "implausible header length {header_len}"
            )));
        };
        if header_len > MAX_HEADER_BYTES || data_start > file_len {
            return Err(weights_err(format!(
                "implausible header length {header_len}"
            )));
        }
        let header_len_usize = usize::try_from(header_len)
            .map_err(|_| weights_err(format!("implausible header length {header_len}")))?;
        let mut header = vec![0u8; header_len_usize];
        file.read_exact(&mut header)?;
        let json: serde_json::Value = serde_json::from_slice(&header)
            .map_err(|e| weights_err(format!("bad safetensors header: {e}")))?;
        let object = json
            .as_object()
            .ok_or_else(|| weights_err("header is not an object".into()))?;
        for (name, info) in object.iter().filter(|(k, _)| *k != "__metadata__") {
            let (dtype, width) = match info["dtype"].as_str() {
                Some("F32") => (DType::F32, 4u64),
                Some("F16") => (DType::F16, 2),
                Some("BF16") => (DType::BF16, 2),
                other => {
                    return Err(weights_err(format!(
                        "tensor {name} has unsupported dtype {other:?} (F32, F16, BF16 only)"
                    )))
                }
            };
            let shape: Vec<usize> = info["shape"]
                .as_array()
                .ok_or_else(|| weights_err(format!("tensor {name} has no shape")))?
                .iter()
                .map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()))
                .collect::<Option<_>>()
                .ok_or_else(|| weights_err(format!("tensor {name} has a bad shape")))?;
            let offsets = info["data_offsets"]
                .as_array()
                .filter(|o| o.len() == 2)
                .and_then(|o| Some((o[0].as_u64()?, o[1].as_u64()?)))
                .ok_or_else(|| weights_err(format!("tensor {name} has bad data_offsets")))?;
            let elements = shape
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
                .ok_or_else(|| {
                    weights_err(format!("tensor {name} shape element count overflow"))
                })?;
            let expected_bytes = elements
                .checked_mul(width)
                .ok_or_else(|| weights_err(format!("tensor {name} byte size overflow")))?;
            let start = data_start
                .checked_add(offsets.0)
                .ok_or_else(|| weights_err(format!("tensor {name} start offset overflow")))?;
            let end = data_start
                .checked_add(offsets.1)
                .ok_or_else(|| weights_err(format!("tensor {name} end offset overflow")))?;
            if offsets.1 < offsets.0
                || end > file_len
                || usize::try_from(end).is_err()
                || end - start != expected_bytes
            {
                return Err(weights_err(format!(
                    "tensor {name} has inconsistent size or offsets"
                )));
            }
            entries.insert(
                name.clone(),
                StEntry {
                    shard,
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }
        Ok(())
    }
}

/// Select the target tensor [`DType`] for a loaded Safetensors weight.
///
/// - On CPU/Metal: always converts to `DType::F32`.
/// - On CUDA:
///   - `DType::F16` is supported across all supported SM targets (`sm_61+`).
///   - `DType::BF16` is only kept natively when `ptx_min_cc` is `Some(cc)` with `cc >= 80`
///     (meaning `candle-kernels` PTX includes `#if __CUDA_ARCH__ >= 800` kernels such as
///     `ucopy_bf16` and `copy2d_bf16`). When `ptx_min_cc` is `< 80` (e.g., multi-arch
///     `sm_61,75,86,89` builds where PTX is compiled at `compute_61`, or `sm_75` Turing
///     builds), `DType::BF16` is converted to `DType::F16` so VRAM stays 2 bytes/param
///     without invoking missing `bf16` PTX symbols.
///   - All other dtypes are converted to `DType::F32`.
pub(crate) fn target_safetensors_dtype(
    entry_dtype: DType,
    is_cuda: bool,
    ptx_min_cc: Option<u32>,
) -> DType {
    if !is_cuda {
        return DType::F32;
    }
    match entry_dtype {
        DType::F16 => DType::F16,
        DType::BF16 => {
            if ptx_min_cc.is_some_and(|cc| cc >= 80) {
                DType::BF16
            } else {
                DType::F16
            }
        }
        _ => DType::F32,
    }
}

impl WeightSource for SafetensorsWeights {
    fn layout(&self) -> Layout {
        Layout::Hf
    }

    fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    fn load(&self, name: &str, device: &Device) -> CResult<Tensor> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| CandleError::Weights(format!("no tensor named {name}")))?;
        let mut maps = lock(&self.maps);
        if let std::collections::hash_map::Entry::Vacant(slot) = maps.entry(entry.shard) {
            let file = File::open(&self.shards[entry.shard])?;
            // SAFETY: read-only mapping of an immutable safetensors file.
            let map = unsafe { Mmap::map(&file)? };
            slot.insert(map);
        }
        let map = maps
            .get(&entry.shard)
            .ok_or_else(|| CandleError::Weights("missing shard mmap".into()))?;
        let slice = &map[entry.start as usize..entry.end as usize];
        let tensor = Tensor::from_raw_buffer(slice, entry.dtype, &entry.shape, device)?;
        let target_dtype = target_safetensors_dtype(
            entry.dtype,
            device.is_cuda(),
            crate::cuda_arch::HARMONY_CUDA_MIN_CC,
        );
        if target_dtype == entry.dtype {
            Ok(tensor)
        } else {
            Ok(tensor.to_dtype(target_dtype)?)
        }
    }

    fn memory_profile(&self, cfg: &CandleConfig) -> crate::loader::ModelMemoryProfile {
        self.memory_profile(cfg)
    }
}

impl SafetensorsWeights {
    /// Compute a format-accurate [`ModelMemoryProfile`](crate::loader::ModelMemoryProfile)
    /// from the parsed Safetensors header entries.
    pub fn memory_profile(&self, cfg: &CandleConfig) -> crate::loader::ModelMemoryProfile {
        let mut per_layer_bytes = 0u64;
        let mut stage0_embedding_bytes = 0u64;
        let mut tail_head_bytes = 0u64;
        let mut dominant_dtype = DType::F16;

        for (name, entry) in &self.entries {
            let byte_len = entry.end.saturating_sub(entry.start);
            if name.starts_with("model.layers.0.") {
                per_layer_bytes = per_layer_bytes.saturating_add(byte_len);
                if name.ends_with("q_proj.weight") {
                    dominant_dtype = entry.dtype;
                }
            } else if name == "model.embed_tokens.weight" {
                stage0_embedding_bytes = byte_len;
            } else if name == "lm_head.weight" || name == "model.norm.weight" {
                tail_head_bytes = tail_head_bytes.saturating_add(byte_len);
            }
        }
        if tail_head_bytes == 0 {
            tail_head_bytes = stage0_embedding_bytes;
        }
        if per_layer_bytes == 0 {
            return crate::loader::ModelMemoryProfile::from_safetensors_config(
                cfg,
                dominant_dtype,
                true,
            );
        }
        let kv_bytes_per_token_per_layer = 2u64
            .saturating_mul(u64::try_from(cfg.n_kv_heads).unwrap_or(u64::MAX))
            .saturating_mul(u64::try_from(cfg.head_dim).unwrap_or(u64::MAX))
            .saturating_mul(2);

        let moe_layers = crate::moe::geometry::extract_hf_moe_geometries(
            cfg,
            self.entries
                .iter()
                .map(|(n, e)| (n.as_str(), e.end.saturating_sub(e.start))),
        )
        .unwrap_or_default();

        crate::loader::ModelMemoryProfile {
            format: crate::loader::ModelArtifactFormat::SafetensorsSharded,
            per_layer_weight_bytes: per_layer_bytes,
            stage0_embedding_bytes,
            tail_head_bytes,
            kv_bytes_per_token_per_layer,
            quantization_tag: format!("{dominant_dtype:?}"),
            per_layer_weight_bytes_exact: Vec::new(),
            moe_layers,
        }
    }
}

/// A `.gguf` file or split-shard directory; linear projection tensors are kept quantized.
pub struct GgufWeights(crate::loader::GgufShardedWeights);

impl GgufWeights {
    pub fn open(path: &Path) -> CResult<(Self, CandleConfig)> {
        Self::open_with_security(path, &ModelLoadSecurity::default())
    }

    pub fn open_with_security(
        path: &Path,
        security: &ModelLoadSecurity,
    ) -> CResult<(Self, CandleConfig)> {
        let (inner, cfg) = crate::loader::GgufShardedWeights::open_with_security(path, security)?;
        Ok((Self(inner), cfg))
    }
}

impl WeightSource for GgufWeights {
    fn layout(&self) -> Layout {
        self.0.layout()
    }

    fn contains(&self, name: &str) -> bool {
        self.0.contains(name)
    }

    fn load(&self, name: &str, device: &Device) -> CResult<Tensor> {
        self.0.load(name, device)
    }

    fn load_qmatmul(&self, name: &str, device: &Device) -> CResult<Option<QMatMul>> {
        self.0.load_qmatmul(name, device)
    }

    fn load_embedding_rows(
        &self,
        name: &str,
        token_ids: &[u32],
        device: &Device,
    ) -> CResult<Option<Tensor>> {
        self.0.load_embedding_rows(name, token_ids, device)
    }

    fn memory_profile(&self, cfg: &CandleConfig) -> crate::loader::ModelMemoryProfile {
        self.0.memory_profile(cfg)
    }

    fn gguf_storage_mode(&self) -> Option<crate::path_safety::GgufStorageMode> {
        self.0.gguf_storage_mode()
    }

    fn load_expert_qmatmul(
        &self,
        stacked_name: &str,
        split_name: &str,
        expert_idx: usize,
        num_experts: usize,
        device: &Device,
    ) -> CResult<Option<QMatMul>> {
        self.0
            .load_expert_qmatmul(stacked_name, split_name, expert_idx, num_experts, device)
    }

    fn load_expert_raw(
        &self,
        stacked_name: &str,
        split_name: &str,
        expert_idx: usize,
        num_experts: usize,
    ) -> CResult<Option<RawQuantizedExpert>> {
        self.0
            .load_expert_raw(stacked_name, split_name, expert_idx, num_experts)
    }
}
