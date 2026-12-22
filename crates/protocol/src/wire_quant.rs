//! Wire activation quantization policy (`--wire-quant <fp16|int8|auto>`)
//! and per-hop precision resolution.

use crate::{DataType, WireDType};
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
            "int8" | "i8" => Ok(Self::Int8),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "invalid --wire-quant '{other}'; expected fp16, int8, or auto"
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

#[cfg(test)]
#[path = "wire_quant_tests.rs"]
mod tests;
