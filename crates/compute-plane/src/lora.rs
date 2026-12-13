//! Hot-swappable LoRA & DoRA low-rank Safetensors registry ($W x + \frac{\alpha}{r} B(A x)$).
//!
//! Only tensors belonging to the node's assigned [`LayerRange`] are decoded
//! onto the target [`Device`], keeping frozen base weights untouched and
//! bounding adapter memory via a byte-capped LRU cache.

use crate::candle_backend::{CandleError, CandleErrorResult};
use crate::path_safety::{
    is_valid_safetensors_filename, load_sha256sums_from_dir, validate_contained_file_with_security,
    verify_file_checksum_against_manifest, ModelLoadSecurity,
};
use candle_core::{DType, Device, Tensor};
use protocol::{AdapterDescriptor, LayerRange};
use std::collections::{HashMap, VecDeque};
use std::path::Path;

const MAX_SAFETENSORS_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// Target linear projection inside a transformer decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoraTarget {
    Q,
    K,
    V,
    O,
    Gate,
    Up,
    Down,
}

/// Pre-transposed low-rank LoRA / DoRA linear delta for a single projection.
#[derive(Debug, Clone)]
pub struct LoraLinearDelta {
    /// Transposed `[in_features, rank]`
    pub a_t: Tensor,
    /// Transposed `[rank, out_features]`
    pub b_t: Tensor,
    /// `alpha / rank`
    pub scaling: f32,
    /// Optional DoRA magnitude vector `[1, 1, out_features]`
    pub dora_magnitude: Option<Tensor>,
}

impl LoraLinearDelta {
    /// Compute `base_out + scaling * ((x @ a_t) @ b_t)` (plus DoRA column-norm rescaling when `dora_magnitude` is `Some`).
    pub fn apply(
        &self,
        x: &Tensor,
        base_weight_norm: Option<&Tensor>,
        base_out: Tensor,
    ) -> candle_core::Result<Tensor> {
        let low_rank = x.broadcast_matmul(&self.a_t)?.broadcast_matmul(&self.b_t)?;
        let delta = (low_rank * f64::from(self.scaling))?;
        let combined = base_out.add(&delta)?;
        match (&self.dora_magnitude, base_weight_norm) {
            (Some(mag), Some(norm)) => {
                let safe_norm = norm.clamp(1e-6f64, f64::INFINITY)?;
                let scale = mag.broadcast_div(&safe_norm)?;
                combined.broadcast_mul(&scale)
            }
            (Some(mag), None) => combined.broadcast_mul(mag),
            (None, _) => Ok(combined),
        }
    }

    fn byte_len(&self) -> usize {
        let a_bytes = self.a_t.elem_count() * 4;
        let b_bytes = self.b_t.elem_count() * 4;
        let m_bytes = self
            .dora_magnitude
            .as_ref()
            .map_or(0, |m| m.elem_count() * 4);
        a_bytes + b_bytes + m_bytes
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoraTensorRole {
    A,
    B,
    Magnitude,
}

struct LoadedAdapter {
    descriptor: AdapterDescriptor,
    deltas: HashMap<(u16, LoraTarget), LoraLinearDelta>,
    resident_bytes: usize,
}

fn parse_lora_tensor_key(name: &str) -> Option<(u16, LoraTarget, LoraTensorRole)> {
    let (_, after_layers) = name.split_once("layers.")?;
    let (idx_str, rest) = after_layers.split_once('.')?;
    let layer_idx: u16 = idx_str.parse().ok()?;

    let target = if rest.contains(".q_proj.") {
        LoraTarget::Q
    } else if rest.contains(".k_proj.") {
        LoraTarget::K
    } else if rest.contains(".v_proj.") {
        LoraTarget::V
    } else if rest.contains(".o_proj.") {
        LoraTarget::O
    } else if rest.contains(".gate_proj.") {
        LoraTarget::Gate
    } else if rest.contains(".up_proj.") {
        LoraTarget::Up
    } else if rest.contains(".down_proj.") {
        LoraTarget::Down
    } else {
        return None;
    };

    let role = if rest.contains("lora_A") {
        LoraTensorRole::A
    } else if rest.contains("lora_B") {
        LoraTensorRole::B
    } else if rest.contains("lora_magnitude_vector") {
        LoraTensorRole::Magnitude
    } else {
        return None;
    };

    Some((layer_idx, target, role))
}

type GroupedLoraTensors =
    HashMap<(u16, LoraTarget), (Option<Tensor>, Option<Tensor>, Option<Tensor>)>;

fn parse_safetensors_slice(
    bytes: &[u8],
    slice_range: LayerRange,
    device: &Device,
) -> CandleErrorResult<GroupedLoraTensors> {
    if bytes.len() < 8 {
        return Err(CandleError::Weights(
            "safetensors payload shorter than 8-byte header length".into(),
        ));
    }
    let len_bytes: [u8; 8] = bytes[..8]
        .try_into()
        .map_err(|_| CandleError::Weights("invalid safetensors header prefix".into()))?;
    let header_len = u64::from_le_bytes(len_bytes);
    let total_len = bytes.len() as u64;
    let Some(data_start_u64) = 8u64.checked_add(header_len) else {
        return Err(CandleError::Weights(format!(
            "implausible adapter safetensors header length {header_len}"
        )));
    };
    if header_len > MAX_SAFETENSORS_HEADER_BYTES || data_start_u64 > total_len {
        return Err(CandleError::Weights(format!(
            "implausible adapter safetensors header length {header_len}"
        )));
    }
    let data_start_usize = usize::try_from(data_start_u64).map_err(|_| {
        CandleError::Weights(format!(
            "implausible adapter safetensors header length {header_len}"
        ))
    })?;
    let header_slice = &bytes[8..data_start_usize];
    let json: serde_json::Value = serde_json::from_slice(header_slice)
        .map_err(|e| CandleError::Weights(format!("bad adapter safetensors header: {e}")))?;
    let object = json.as_object().ok_or_else(|| {
        CandleError::Weights("adapter safetensors header is not an object".into())
    })?;

    let mut grouped: GroupedLoraTensors = HashMap::new();

    for (name, info) in object.iter().filter(|(k, _)| *k != "__metadata__") {
        let Some((layer_idx, target, role)) = parse_lora_tensor_key(name) else {
            continue;
        };
        if !slice_range.contains(layer_idx) {
            continue;
        }
        let (dtype, width) = match info["dtype"].as_str() {
            Some("F32") => (DType::F32, 4u64),
            Some("F16") => (DType::F16, 2u64),
            Some("BF16") => (DType::BF16, 2u64),
            other => {
                return Err(CandleError::Weights(format!(
                    "adapter tensor {name} has unsupported dtype {other:?}"
                )))
            }
        };
        let shape: Vec<usize> = info["shape"]
            .as_array()
            .ok_or_else(|| CandleError::Weights(format!("adapter tensor {name} has no shape")))?
            .iter()
            .map(|d| d.as_u64().and_then(|v| usize::try_from(v).ok()))
            .collect::<Option<_>>()
            .ok_or_else(|| CandleError::Weights(format!("adapter tensor {name} has bad shape")))?;
        let offsets = info["data_offsets"]
            .as_array()
            .filter(|o| o.len() == 2)
            .and_then(|o| Some((o[0].as_u64()?, o[1].as_u64()?)))
            .ok_or_else(|| {
                CandleError::Weights(format!("adapter tensor {name} has bad data_offsets"))
            })?;
        let elements = shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
            .ok_or_else(|| {
                CandleError::Weights(format!(
                    "adapter tensor {name} shape element count overflow"
                ))
            })?;
        let expected_bytes = elements.checked_mul(width).ok_or_else(|| {
            CandleError::Weights(format!("adapter tensor {name} byte size overflow"))
        })?;
        let start_u64 = data_start_u64.checked_add(offsets.0).ok_or_else(|| {
            CandleError::Weights(format!("adapter tensor {name} start offset overflow"))
        })?;
        let end_u64 = data_start_u64.checked_add(offsets.1).ok_or_else(|| {
            CandleError::Weights(format!("adapter tensor {name} end offset overflow"))
        })?;
        if offsets.1 < offsets.0 || end_u64 > total_len || end_u64 - start_u64 != expected_bytes {
            return Err(CandleError::Weights(format!(
                "adapter tensor {name} has inconsistent offsets"
            )));
        }
        let start = usize::try_from(start_u64).map_err(|_| {
            CandleError::Weights(format!("adapter tensor {name} start offset out of range"))
        })?;
        let end = usize::try_from(end_u64).map_err(|_| {
            CandleError::Weights(format!("adapter tensor {name} end offset out of range"))
        })?;
        let tensor = Tensor::from_raw_buffer(&bytes[start..end], dtype, &shape, device)?
            .to_dtype(DType::F32)?;
        let entry = grouped
            .entry((layer_idx, target))
            .or_insert((None, None, None));
        match role {
            LoraTensorRole::A => entry.0 = Some(tensor),
            LoraTensorRole::B => entry.1 = Some(tensor),
            LoraTensorRole::Magnitude => entry.2 = Some(tensor),
        }
    }
    Ok(grouped)
}

/// Byte-bounded LRU cache of hot-swappable LoRA / DoRA adapters for a slice.
pub struct LoraAdapterRegistry {
    max_bytes: usize,
    used_bytes: usize,
    order: VecDeque<String>,
    entries: HashMap<String, LoadedAdapter>,
}

impl LoraAdapterRegistry {
    /// Create a new byte-bounded LoRA adapter registry.
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            order: VecDeque::new(),
            entries: HashMap::new(),
        }
    }

    /// Update the maximum resident byte budget (`0` = unbounded).
    pub fn set_max_bytes(&mut self, max_bytes: usize) {
        self.max_bytes = max_bytes;
        self.evict_to_budget(0);
    }

    /// Current resident tensor bytes held in this registry.
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Whether `adapter_id` is currently loaded.
    pub fn has_adapter(&self, adapter_id: &str) -> bool {
        self.entries.contains_key(adapter_id)
    }

    fn evict_to_budget(&mut self, incoming_bytes: usize) {
        if self.max_bytes == 0 {
            return;
        }
        while self.used_bytes.saturating_add(incoming_bytes) > self.max_bytes {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(removed) = self.entries.remove(&oldest) {
                self.used_bytes = self.used_bytes.saturating_sub(removed.resident_bytes);
            }
        }
    }

    /// Parse and register Safetensors LoRA/DoRA bytes restricted to `slice_range`.
    pub fn register_safetensors_bytes(
        &mut self,
        descriptor: AdapterDescriptor,
        bytes: &[u8],
        slice_range: LayerRange,
        device: &Device,
    ) -> CandleErrorResult<()> {
        let grouped = parse_safetensors_slice(bytes, slice_range, device)?;
        let mut deltas = HashMap::with_capacity(grouped.len());
        let mut resident_bytes = 0usize;

        for ((layer_idx, target), (maybe_a, maybe_b, maybe_mag)) in grouped {
            let (Some(a), Some(b)) = (maybe_a, maybe_b) else {
                return Err(CandleError::Weights(format!(
                    "adapter {} layer {layer_idx} {target:?} missing lora_A or lora_B",
                    descriptor.adapter_id
                )));
            };
            let (r_a, _in_dim) = a.dims2().map_err(|_| {
                CandleError::Weights(format!(
                    "adapter {} lora_A must be 2D [rank, in_features]",
                    descriptor.adapter_id
                ))
            })?;
            let (out_dim, r_b) = b.dims2().map_err(|_| {
                CandleError::Weights(format!(
                    "adapter {} lora_B must be 2D [out_features, rank]",
                    descriptor.adapter_id
                ))
            })?;
            if r_a == 0 || r_a != r_b {
                return Err(CandleError::Weights(format!(
                    "adapter {} rank mismatch: lora_A={r_a}, lora_B={r_b}",
                    descriptor.adapter_id
                )));
            }
            let effective_rank = if descriptor.rank > 0 {
                f32::from(descriptor.rank)
            } else {
                r_a as f32
            };
            let scaling = descriptor.alpha / effective_rank.max(1.0);
            let a_t = a.t()?.contiguous()?;
            let b_t = b.t()?.contiguous()?;
            let dora_magnitude = match maybe_mag {
                Some(mag) => Some(mag.reshape((1, 1, out_dim))?.contiguous()?),
                None => None,
            };
            let delta = LoraLinearDelta {
                a_t,
                b_t,
                scaling,
                dora_magnitude,
            };
            resident_bytes = resident_bytes.saturating_add(delta.byte_len());
            deltas.insert((layer_idx, target), delta);
        }

        let adapter_id = descriptor.adapter_id.clone();
        if let Some(prev) = self.entries.remove(&adapter_id) {
            self.used_bytes = self.used_bytes.saturating_sub(prev.resident_bytes);
            if let Some(pos) = self.order.iter().position(|id| id == &adapter_id) {
                self.order.remove(pos);
            }
        }
        let resident_bytes = resident_bytes.max(1);
        self.evict_to_budget(resident_bytes);
        self.used_bytes = self.used_bytes.saturating_add(resident_bytes);
        self.order.push_back(adapter_id.clone());
        self.entries.insert(
            adapter_id,
            LoadedAdapter {
                descriptor,
                deltas,
                resident_bytes,
            },
        );
        Ok(())
    }

    /// Validate path containment, symlink policy, and optional `SHA256SUMS` for a
    /// Safetensors LoRA/DoRA adapter file inside `base_dir`, then load and register it.
    pub fn register_safetensors_file(
        &mut self,
        base_dir: &Path,
        relative_name: &str,
        descriptor: AdapterDescriptor,
        slice_range: LayerRange,
        device: &Device,
        security: &ModelLoadSecurity,
    ) -> CandleErrorResult<()> {
        if !is_valid_safetensors_filename(relative_name) {
            return Err(CandleError::Weights(format!(
                "unsafe LoRA adapter filename '{relative_name}'"
            )));
        }
        let verified_path =
            validate_contained_file_with_security(base_dir, relative_name, security)?;
        let manifest = load_sha256sums_from_dir(base_dir, security)?;
        verify_file_checksum_against_manifest(
            relative_name,
            &verified_path,
            manifest.as_ref(),
            security.require_checksums,
            true,
        )?;
        let bytes = std::fs::read(&verified_path)?;
        self.register_safetensors_bytes(descriptor, &bytes, slice_range, device)
    }

    /// Touch `adapter_id` as most recently used without looking up a single delta.
    pub fn touch(&mut self, adapter_id: &str) {
        if self.entries.contains_key(adapter_id) {
            if let Some(pos) = self.order.iter().position(|id| id == adapter_id) {
                self.order.remove(pos);
            }
            self.order.push_back(adapter_id.to_string());
        }
    }

    /// Look up a delta without mutating LRU order.
    pub fn peek_delta(
        &self,
        adapter_id: &str,
        layer_idx: u16,
        target: LoraTarget,
    ) -> Option<&LoraLinearDelta> {
        self.entries
            .get(adapter_id)
            .and_then(|entry| entry.deltas.get(&(layer_idx, target)))
    }

    /// Look up a delta and promote `adapter_id` in the LRU cache.
    pub fn get_delta(
        &mut self,
        adapter_id: &str,
        layer_idx: u16,
        target: LoraTarget,
    ) -> Option<&LoraLinearDelta> {
        if !self.entries.contains_key(adapter_id) {
            return None;
        }
        self.touch(adapter_id);
        self.entries
            .get(adapter_id)
            .and_then(|entry| entry.deltas.get(&(layer_idx, target)))
    }

    /// Return metadata descriptors for all currently resident adapters.
    pub fn active_adapters(&self) -> Vec<AdapterDescriptor> {
        self.order
            .iter()
            .filter_map(|id| self.entries.get(id).map(|e| e.descriptor.clone()))
            .collect()
    }
}

#[cfg(test)]
#[path = "lora_tests.rs"]
mod tests;
