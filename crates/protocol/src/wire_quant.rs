//! Wire activation quantization policy (`--wire-quant <fp16|int8|auto>`)
//! and per-hop precision resolution.

use crate::{DataType, PeerCapability, WireDType, ACTIVATION_WIRE_VERSION};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// Single source of truth for the default activation wire quantization policy.
///
/// Kept at `Fp16` initially for zero-regression compatibility; can be promoted to
/// `Auto` or `Int8` in a single-line change once network benchmarks confirm.
pub const DEFAULT_WIRE_QUANT: WireQuantMode = WireQuantMode::Fp16;

/// Policy governing how activation hidden states are quantized across pipeline hops.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WireQuantMode {
    /// IEEE-754 half-precision (`f16`, 2 bytes/element).
    Fp16,
    /// Per-token symmetric INT8 (`4` bytes `f32` scale + `1` byte/`elem` per row).
    Int8,
    /// Adaptive selection: `Fp16` on sub-1ms loopback links, `Int8` on `>= 1.0 ms` RTT or non-loopback links.
    Auto,
}

impl Default for WireQuantMode {
    fn default() -> Self {
        DEFAULT_WIRE_QUANT
    }
}

impl WireQuantMode {
    /// Canonical lowercase identifier (`"fp16"`, `"int8"`, or `"auto"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
            Self::Auto => "auto",
        }
    }

    /// Canonical wire-quant label for telemetry and CLI reporting (`"fp16"`, `"aswt-int8"`, or `"auto"`).
    pub fn canonical_wire_label(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Int8 => "aswt-int8",
            Self::Auto => "auto",
        }
    }

    /// Resolve this policy into a concrete wire precision for a hop with `peer_rtt_ms`
    /// and socket `is_loopback` status.
    pub fn resolve(self, peer_rtt_ms: Option<f64>, is_loopback: bool) -> ResolvedWirePrecision {
        match self {
            Self::Fp16 => ResolvedWirePrecision::Fp16,
            Self::Int8 => ResolvedWirePrecision::Int8,
            Self::Auto => {
                if !is_loopback || peer_rtt_ms.is_some_and(|rtt| rtt >= 1.0) {
                    ResolvedWirePrecision::Int8
                } else {
                    ResolvedWirePrecision::Fp16
                }
            }
        }
    }
}

impl fmt::Display for WireQuantMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for WireQuantMode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fp16" | "f16" => Ok(Self::Fp16),
            "int8" | "i8" | "aswt-int8" | "aswt_int8" => Ok(Self::Int8),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "invalid --wire-quant '{other}'; expected fp16, int8, aswt-int8, or auto"
            )),
        }
    }
}

/// Concrete activation wire precision selected for a pipeline hop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResolvedWirePrecision {
    /// IEEE-754 `f16` (2 bytes/element).
    Fp16,
    /// Interleaved per-token symmetric `int8` (`[f32 scale LE][i8; hidden_dim]` per row).
    Int8,
}

impl ResolvedWirePrecision {
    /// Canonical lowercase identifier (`"fp16"` or `"int8"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
        }
    }

    /// Map to [`WireDType`].
    pub fn to_wire_dtype(self) -> WireDType {
        match self {
            Self::Fp16 => WireDType::F16,
            Self::Int8 => WireDType::Int8PerToken,
        }
    }

    /// Map to [`DataType`].
    pub fn to_data_type(self) -> DataType {
        match self {
            Self::Fp16 => DataType::Fp16,
            Self::Int8 => DataType::Int8PerToken,
        }
    }
}

/// Outcome of negotiating the activation wire dtype for a single downstream hop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NegotiatedHopWire {
    /// Concrete wire dtype selected for the hop.
    pub dtype: WireDType,
    /// `true` when `Int8PerToken` was requested/selected but the peer lacked ASWT INT8 support,
    /// triggering an automatic fallback to `WireDType::F16`.
    pub fell_back_to_fp16: bool,
}

/// Negotiate the concrete [`WireDType`] for a pipeline hop against the target peer's capability.
pub fn negotiate_hop_wire_dtype(
    mode: WireQuantMode,
    explicit_dtype: Option<WireDType>,
    target_capability: Option<&PeerCapability>,
    peer_rtt_ms: Option<f64>,
    is_loopback_or_same_host: bool,
) -> NegotiatedHopWire {
    if let Some(dtype @ (WireDType::F32 | WireDType::Bf16 | WireDType::F16)) = explicit_dtype {
        return NegotiatedHopWire {
            dtype,
            fell_back_to_fp16: false,
        };
    }

    let wants_int8 = matches!(explicit_dtype, Some(WireDType::Int8PerToken))
        || matches!(
            mode.resolve(peer_rtt_ms, is_loopback_or_same_host),
            ResolvedWirePrecision::Int8
        );

    if !wants_int8 {
        return NegotiatedHopWire {
            dtype: WireDType::F16,
            fell_back_to_fp16: false,
        };
    }

    if let Some(cap) = target_capability {
        if cap.activation_wire_version < ACTIVATION_WIRE_VERSION || !cap.quantization_capable {
            return NegotiatedHopWire {
                dtype: WireDType::F16,
                fell_back_to_fp16: true,
            };
        }
    }

    NegotiatedHopWire {
        dtype: WireDType::Int8PerToken,
        fell_back_to_fp16: false,
    }
}

/// Wire quantization directive carried by a hop or request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireQuantDirective {
    /// Defer to the receiving/forwarding peer's local `WireQuantMode` policy.
    InheritPeerPolicy,
    /// Advisory preference from an upstream node (e.g. gateway `HARMONY_WIRE_QUANT`);
    /// does not override a downstream worker's `local_mode`.
    PreferMode(WireQuantMode),
    /// Explicit `--wire-dtype` override forced across all hops.
    ForceDType(WireDType),
}

/// Target peer capabilities and link context used by [`WireCodecNegotiator`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeerWireCapabilities {
    pub activation_wire_version: u8,
    pub quantization_capable: bool,
    pub peer_rtt_ms: Option<f64>,
    pub is_loopback_or_same_host: bool,
}

impl Default for PeerWireCapabilities {
    fn default() -> Self {
        Self {
            activation_wire_version: ACTIVATION_WIRE_VERSION,
            quantization_capable: true,
            peer_rtt_ms: None,
            is_loopback_or_same_host: false,
        }
    }
}

impl PeerWireCapabilities {
    /// Build [`PeerWireCapabilities`] from an optional [`PeerCapability`] and link measurements.
    pub fn from_capability(
        cap: Option<&PeerCapability>,
        peer_rtt_ms: Option<f64>,
        is_loopback_or_same_host: bool,
    ) -> Self {
        match cap {
            Some(c) => Self {
                activation_wire_version: c.activation_wire_version,
                quantization_capable: c.quantization_capable,
                peer_rtt_ms,
                is_loopback_or_same_host,
            },
            None => Self {
                peer_rtt_ms,
                is_loopback_or_same_host,
                ..Self::default()
            },
        }
    }

    fn supports_int8(&self) -> bool {
        self.activation_wire_version >= ACTIVATION_WIRE_VERSION && self.quantization_capable
    }
}

/// Per-hop activation wire codec negotiator.
pub struct WireCodecNegotiator;

impl WireCodecNegotiator {
    /// Resolve the concrete [`NegotiatedHopWire`] for a pipeline hop, separating
    /// [`WireQuantDirective::ForceDType`] (`--wire-dtype`) from advisory
    /// [`WireQuantDirective::PreferMode`] (`--wire-quant` / `HARMONY_WIRE_QUANT`).
    pub fn resolve_hop_detailed(
        directive: WireQuantDirective,
        local_mode: WireQuantMode,
        peer_caps: &PeerWireCapabilities,
        link_loss_rate: f32,
    ) -> NegotiatedHopWire {
        let explicit_dtype = match directive {
            WireQuantDirective::ForceDType(dtype) => Some(dtype),
            WireQuantDirective::InheritPeerPolicy | WireQuantDirective::PreferMode(_) => None,
        };

        if let Some(dtype @ (WireDType::F32 | WireDType::Bf16 | WireDType::F16)) = explicit_dtype {
            return NegotiatedHopWire {
                dtype,
                fell_back_to_fp16: false,
            };
        }

        let effective_mode = match local_mode {
            WireQuantMode::Auto if link_loss_rate > 0.0 => WireQuantMode::Int8,
            other => other,
        };

        let wants_int8 = matches!(explicit_dtype, Some(WireDType::Int8PerToken))
            || matches!(
                effective_mode.resolve(peer_caps.peer_rtt_ms, peer_caps.is_loopback_or_same_host),
                ResolvedWirePrecision::Int8
            );

        if !wants_int8 {
            return NegotiatedHopWire {
                dtype: WireDType::F16,
                fell_back_to_fp16: false,
            };
        }

        if !peer_caps.supports_int8() {
            return NegotiatedHopWire {
                dtype: WireDType::F16,
                fell_back_to_fp16: true,
            };
        }

        NegotiatedHopWire {
            dtype: WireDType::Int8PerToken,
            fell_back_to_fp16: false,
        }
    }

    /// Resolve the concrete [`WireDType`] for a pipeline hop.
    pub fn resolve_hop(
        directive: WireQuantDirective,
        local_mode: WireQuantMode,
        peer_caps: &PeerWireCapabilities,
        link_loss_rate: f32,
    ) -> WireDType {
        Self::resolve_hop_detailed(directive, local_mode, peer_caps, link_loss_rate).dtype
    }
}

#[cfg(test)]
#[path = "wire_quant_tests.rs"]
mod tests;
