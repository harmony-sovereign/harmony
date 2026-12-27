//! Architecture-agnostic MoE tensor-role classification and byte-accurate layer geometry.

use crate::candle_backend::CandleConfig;
use crate::loader::ValidatedGgufTensor;
use crate::moe::MoeError;
use protocol::moe::{
    MoeConfigError, MoeLayerGeometry, TensorRole, MAX_EXPERTS_PER_LAYER, MAX_TOP_K_EXPERTS,
};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Default)]
struct LayerAccum {
    has_router: bool,
    packed_3d_experts: bool,
    attention_and_norm_bytes: u64,
    router_gate_bytes: u64,
    shared_expert_bytes: u64,
    dense_ffn_bytes: u64,
    routed_experts_total_bytes: u64,
    split_expert_bytes: BTreeMap<u16, u64>,
}

/// Classify a GGUF or HuggingFace Safetensors tensor name into its functional [`TensorRole`].
///
/// Classification is purely structural and model-name-agnostic.
pub fn classify_tensor_role(tensor_name: &str, _layer_has_router: bool) -> TensorRole {
    if tensor_name == "token_embd.weight" || tensor_name.ends_with("embed_tokens.weight") {
        return TensorRole::Embedding;
    }
    if matches!(
        tensor_name,
        "output_norm.weight" | "output.weight" | "lm_head.weight" | "model.norm.weight"
    ) {
        return TensorRole::OutputHead;
    }

    let suffix = strip_layer_prefix(tensor_name);

    // Always-active shared experts (GGUF `*_shexp.*` or HF `shared_expert*`).
    if [
        "_shexp.",
        "shared_expert.",
        "shared_experts.",
        "shared_expert_gate.",
    ]
    .iter()
    .any(|pat| suffix.contains(pat))
    {
        return TensorRole::SharedExpert;
    }

    // Router gating projection (GGUF `ffn_gate_inp*` or HF `*.gate.{weight,bias}`).
    if suffix.starts_with("ffn_gate_inp.")
        || [".gate.weight", ".gate.bias"]
            .iter()
            .any(|pat| suffix.ends_with(pat))
        || matches!(suffix, "gate.weight" | "gate.bias")
    {
        return TensorRole::RouterGate;
    }

    // Packed 3D routed expert tensors.
    if [
        "ffn_gate_exps.",
        "ffn_up_exps.",
        "ffn_down_exps.",
        "ffn_gate_up_exps.",
    ]
    .iter()
    .any(|p| suffix.starts_with(p))
        || ["experts.gate_up_proj", "experts.down_proj"]
            .iter()
            .any(|pat| suffix.contains(pat))
    {
        return TensorRole::RoutedExpert { expert_idx: None };
    }

    // Split per-expert tensors (`ffn_{gate,up,down}.<E>.*` or `*.experts.<E>.*`).
    if let Some(expert_idx) = parse_split_expert_index(suffix) {
        return TensorRole::RoutedExpert {
            expert_idx: Some(expert_idx),
        };
    }

    // Standard dense SwiGLU / MLP projections.
    if ["ffn_gate.", "ffn_up.", "ffn_down."]
        .iter()
        .any(|p| suffix.starts_with(p))
        || [
            "mlp.gate_proj.",
            "mlp.up_proj.",
            "mlp.down_proj.",
            "mlp.w1.",
            "mlp.w2.",
            "mlp.w3.",
        ]
        .iter()
        .any(|pat| suffix.contains(pat))
    {
        return TensorRole::DenseFfn;
    }

    TensorRole::AttentionAndNorm
}

fn strip_layer_prefix(name: &str) -> &str {
    if let Some(rest) = name.strip_prefix("blk.") {
        if let Some((_, suffix)) = rest.split_once('.') {
            return suffix;
        }
    }
    if let Some(rest) = name.strip_prefix("model.layers.") {
        if let Some((_, suffix)) = rest.split_once('.') {
            return suffix;
        }
    }
    name
}

fn parse_layer_index(name: &str) -> Option<u16> {
    if let Some(rest) = name.strip_prefix("blk.") {
        let (idx_str, _) = rest.split_once('.')?;
        return idx_str.parse::<u16>().ok();
    }
    if let Some(rest) = name.strip_prefix("model.layers.") {
        let (idx_str, _) = rest.split_once('.')?;
        return idx_str.parse::<u16>().ok();
    }
    None
}

fn parse_split_expert_index(suffix: &str) -> Option<u16> {
    for prefix in ["ffn_gate.", "ffn_up.", "ffn_down."] {
        if let Some(rest) = suffix.strip_prefix(prefix) {
            if let Some((idx_str, _)) = rest.split_once('.') {
                if let Ok(idx) = idx_str.parse::<u16>() {
                    return Some(idx);
                }
            }
        }
    }
    if let Some((_, after_experts)) = suffix.split_once("experts.") {
        if let Some((idx_str, _)) = after_experts.split_once('.') {
            if let Ok(idx) = idx_str.parse::<u16>() {
                return Some(idx);
            }
        }
    }
    None
}

fn checked_add_bytes(acc: &mut u64, delta: u64, layer_idx: u16) -> Result<(), MoeError> {
    *acc = acc
        .checked_add(delta)
        .ok_or(MoeConfigError::GeometryOverflow { layer_idx })?;
    Ok(())
}

/// Extract per-layer [`MoeLayerGeometry`] from validated GGUF tensor headers.
///
/// Returns an empty `Vec` for pure dense models (`!cfg.is_moe()` and no MoE tensors).
pub fn extract_gguf_moe_geometries(
    cfg: &CandleConfig,
    tensors: &[ValidatedGgufTensor],
) -> Result<Vec<MoeLayerGeometry>, MoeError> {
    let entries: Vec<(&str, u64)> = tensors
        .iter()
        .map(|t| (t.name.as_str(), t.byte_len))
        .collect();
    extract_from_descriptors(cfg, &entries)
}

/// Extract per-layer [`MoeLayerGeometry`] from HuggingFace Safetensors tensor descriptors.
///
/// Returns an empty `Vec` for pure dense models (`!cfg.is_moe()` and no MoE tensors).
pub fn extract_hf_moe_geometries<'a, I>(
    cfg: &CandleConfig,
    entries: I,
) -> Result<Vec<MoeLayerGeometry>, MoeError>
where
    I: IntoIterator<Item = (&'a str, u64)>,
{
    let entries: Vec<(&str, u64)> = entries.into_iter().collect();
    extract_from_descriptors(cfg, &entries)
}

fn extract_from_descriptors(
    cfg: &CandleConfig,
    entries: &[(&str, u64)],
) -> Result<Vec<MoeLayerGeometry>, MoeError> {
    if cfg.num_experts > MAX_EXPERTS_PER_LAYER {
        return Err(MoeConfigError::TooManyExperts {
            count: cfg.num_experts,
        }
        .into());
    }
    if cfg.num_experts > 0
        && (cfg.num_experts_per_tok == 0
            || cfg.num_experts_per_tok > cfg.num_experts
            || cfg.num_experts_per_tok > MAX_TOP_K_EXPERTS)
    {
        return Err(MoeConfigError::InvalidTopK {
            top_k: cfg.num_experts_per_tok,
            num_experts: cfg.num_experts,
        }
        .into());
    }

    let mut per_layer: BTreeMap<u16, LayerAccum> = BTreeMap::new();
    let mut router_layers: BTreeSet<u16> = BTreeSet::new();
    let mut raw_entries: Vec<(u16, &str, u64)> = Vec::new();

    for &(name, byte_len) in entries {
        if let Some(layer_idx) = parse_layer_index(name) {
            if matches!(classify_tensor_role(name, false), TensorRole::RouterGate) {
                router_layers.insert(layer_idx);
            }
            raw_entries.push((layer_idx, name, byte_len));
        }
    }

    for (layer_idx, name, byte_len) in raw_entries {
        let has_router = router_layers.contains(&layer_idx);
        let acc = per_layer.entry(layer_idx).or_default();
        acc.has_router = has_router;

        match classify_tensor_role(name, has_router) {
            TensorRole::RouterGate => {
                checked_add_bytes(&mut acc.router_gate_bytes, byte_len, layer_idx)?;
            }
            TensorRole::SharedExpert => {
                checked_add_bytes(&mut acc.shared_expert_bytes, byte_len, layer_idx)?;
            }
            TensorRole::RoutedExpert { expert_idx } => {
                if cfg.num_experts == 0 {
                    return Err(MoeConfigError::MalformedGeometry {
                        layer_idx,
                        reason: format!(
                            "routed expert tensor '{name}' present while expert_count == 0"
                        ),
                    }
                    .into());
                }
                if let Some(exp) = expert_idx {
                    if exp >= cfg.num_experts {
                        return Err(MoeConfigError::InvalidExpertIndex {
                            layer_idx,
                            expert_idx: exp,
                            num_experts: cfg.num_experts,
                        }
                        .into());
                    }
                    let exp_entry = acc.split_expert_bytes.entry(exp).or_insert(0);
                    checked_add_bytes(exp_entry, byte_len, layer_idx)?;
                } else {
                    acc.packed_3d_experts = true;
                }
                checked_add_bytes(&mut acc.routed_experts_total_bytes, byte_len, layer_idx)?;
            }
            TensorRole::DenseFfn => {
                checked_add_bytes(&mut acc.dense_ffn_bytes, byte_len, layer_idx)?;
            }
            TensorRole::AttentionAndNorm | TensorRole::Embedding | TensorRole::OutputHead => {
                checked_add_bytes(&mut acc.attention_and_norm_bytes, byte_len, layer_idx)?;
            }
        }
    }

    if !cfg.is_moe() && router_layers.is_empty() {
        return Ok(Vec::new());
    }

    let mut out = Vec::with_capacity(usize::from(cfg.n_layers));
    for layer_idx in 0..cfg.n_layers {
        let acc = per_layer.remove(&layer_idx).unwrap_or_default();
        let is_moe_layer = cfg.is_moe() && (acc.has_router || acc.routed_experts_total_bytes > 0);

        let mut hot_trunk_bytes = acc
            .attention_and_norm_bytes
            .checked_add(acc.router_gate_bytes)
            .and_then(|v| v.checked_add(acc.shared_expert_bytes))
            .and_then(|v| v.checked_add(acc.dense_ffn_bytes))
            .ok_or(MoeConfigError::GeometryOverflow { layer_idx })?;

        let geom = if is_moe_layer {
            let single_expert_bytes = if !acc.split_expert_bytes.is_empty() {
                acc.split_expert_bytes.values().copied().max().unwrap_or(0)
            } else {
                acc.routed_experts_total_bytes
                    .div_ceil(u64::from(cfg.num_experts))
            };
            MoeLayerGeometry {
                layer_idx,
                num_experts: cfg.num_experts,
                top_k: cfg.num_experts_per_tok,
                num_shared_experts: cfg.num_shared_experts,
                expert_intermediate_size: cfg
                    .moe_intermediate_size
                    .unwrap_or(cfg.intermediate_size),
                hot_trunk_bytes,
                router_gate_bytes: acc.router_gate_bytes,
                shared_expert_bytes: acc.shared_expert_bytes,
                routed_experts_total_bytes: acc.routed_experts_total_bytes,
                single_expert_bytes,
                packed_3d_experts: acc.packed_3d_experts,
            }
        } else {
            hot_trunk_bytes = hot_trunk_bytes
                .checked_add(acc.routed_experts_total_bytes)
                .ok_or(MoeConfigError::GeometryOverflow { layer_idx })?;
            MoeLayerGeometry {
                layer_idx,
                num_experts: 0,
                top_k: 0,
                num_shared_experts: 0,
                expert_intermediate_size: 0,
                hot_trunk_bytes,
                router_gate_bytes: 0,
                shared_expert_bytes: 0,
                routed_experts_total_bytes: 0,
                single_expert_bytes: 0,
                packed_3d_experts: false,
            }
        };
        geom.validate()?;
        out.push(geom);
    }

    Ok(out)
}
