use super::*;
use crate::WireDType;

#[test]
fn test_default_wire_quant_matches_constant() {
    assert_eq!(WireQuantMode::default(), DEFAULT_WIRE_QUANT);
    assert_eq!(DEFAULT_WIRE_QUANT, WireQuantMode::Fp16);
}

#[test]
fn test_wire_quant_parse_and_display() {
    for (input, expected, canonical) in [
        ("fp16", WireQuantMode::Fp16, "fp16"),
        ("F16", WireQuantMode::Fp16, "fp16"),
        ("  Fp16  ", WireQuantMode::Fp16, "fp16"),
        ("int8", WireQuantMode::Int8, "int8"),
        ("I8", WireQuantMode::Int8, "int8"),
        ("INT8", WireQuantMode::Int8, "int8"),
        ("auto", WireQuantMode::Auto, "auto"),
        ("AUTO", WireQuantMode::Auto, "auto"),
    ] {
        let parsed: WireQuantMode = input.parse().expect("valid wire quant mode");
        assert_eq!(parsed, expected);
        assert_eq!(parsed.to_string(), canonical);
        assert_eq!(parsed.as_str(), canonical);
    }

    assert!("bf16".parse::<WireQuantMode>().is_err());
    assert!("invalid".parse::<WireQuantMode>().is_err());
    assert!("".parse::<WireQuantMode>().is_err());

    // Bincode serialize/deserialize round-trip
    for mode in [
        WireQuantMode::Fp16,
        WireQuantMode::Int8,
        WireQuantMode::Auto,
    ] {
        let encoded = bincode::serialize(&mode).expect("serialize WireQuantMode");
        let back: WireQuantMode =
            bincode::deserialize(&encoded).expect("deserialize WireQuantMode");
        assert_eq!(back, mode);
    }
}

#[test]
fn test_auto_mode_resolution() {
    // Explicit modes ignore RTT and loopback status
    for rtt in [None, Some(0.0), Some(0.4), Some(1.0), Some(25.0)] {
        for is_loopback in [true, false] {
            assert_eq!(
                WireQuantMode::Fp16.resolve(rtt, is_loopback),
                ResolvedWirePrecision::Fp16
            );
            assert_eq!(
                WireQuantMode::Int8.resolve(rtt, is_loopback),
                ResolvedWirePrecision::Int8
            );
        }
    }

    // Auto stays Fp16 on sub-millisecond or unmeasured loopback
    assert_eq!(
        WireQuantMode::Auto.resolve(None, true),
        ResolvedWirePrecision::Fp16
    );
    assert_eq!(
        WireQuantMode::Auto.resolve(Some(0.0), true),
        ResolvedWirePrecision::Fp16
    );
    assert_eq!(
        WireQuantMode::Auto.resolve(Some(0.99), true),
        ResolvedWirePrecision::Fp16
    );

    // Auto promotes to Int8 on >= 1.0 ms RTT (even on loopback/wan-sim) or any non-loopback NIC
    assert_eq!(
        WireQuantMode::Auto.resolve(Some(1.0), true),
        ResolvedWirePrecision::Int8
    );
    assert_eq!(
        WireQuantMode::Auto.resolve(Some(2.5), true),
        ResolvedWirePrecision::Int8
    );
    assert_eq!(
        WireQuantMode::Auto.resolve(None, false),
        ResolvedWirePrecision::Int8
    );
    assert_eq!(
        WireQuantMode::Auto.resolve(Some(0.3), false),
        ResolvedWirePrecision::Int8
    );

    assert_eq!(ResolvedWirePrecision::Fp16.as_str(), "fp16");
    assert_eq!(ResolvedWirePrecision::Int8.as_str(), "int8");
    assert_eq!(ResolvedWirePrecision::Fp16.to_wire_dtype(), WireDType::F16);
    assert_eq!(
        ResolvedWirePrecision::Int8.to_wire_dtype(),
        WireDType::Int8PerToken
    );
    assert_eq!(
        ResolvedWirePrecision::Fp16.to_data_type(),
        crate::DataType::Fp16
    );
    assert_eq!(
        ResolvedWirePrecision::Int8.to_data_type(),
        crate::DataType::Int8PerToken
    );
}

fn cap_with_wire(activation_wire_version: u8, quantization_capable: bool) -> crate::PeerCapability {
    crate::PeerCapability {
        peer_id: "peer-target".to_string(),
        available_ram_mb: 8192,
        available_vram_mb: 6144,
        compute_score: 10.0,
        rtt_bucket_ms: 2,
        layer_range: crate::LayerRange { start: 12, end: 28 },
        quantization_capable,
        uptime_pct: 100.0,
        execution_mode: crate::ExecutionMode::TensorSlice,
        listen_addr: "192.168.0.179:4002".to_string(),
        vocab_fingerprint: 1,
        answers_subqueries: false,
        token_input: false,
        total_layers: Some(28),
        advertised_models: vec!["qwen2.5-coder-1.5b".to_string()],
        specialization: crate::ComputeSpecialization::Balanced,
        advertised_adapters: Vec::new(),
        activation_wire_version,
        build_sha: None,
        compiled_backends: Vec::new(),
    }
}

#[test]
fn wire_quant_parses_aswt_int8_and_fp16_aliases_case_insensitively() {
    for (input, expected_mode, expected_label) in [
        ("aswt-int8", WireQuantMode::Int8, "aswt-int8"),
        ("ASWT-INT8", WireQuantMode::Int8, "aswt-int8"),
        ("  aswt_int8 ", WireQuantMode::Int8, "aswt-int8"),
        ("int8", WireQuantMode::Int8, "aswt-int8"),
        ("fp16", WireQuantMode::Fp16, "fp16"),
        ("F16", WireQuantMode::Fp16, "fp16"),
        ("auto", WireQuantMode::Auto, "auto"),
    ] {
        let mode: WireQuantMode = input.parse().expect("valid wire quant");
        assert_eq!(mode, expected_mode);
        assert_eq!(mode.canonical_wire_label(), expected_label);
    }
}

#[test]
fn negotiate_hop_wire_dtype_falls_back_to_fp16_for_legacy_or_non_quant_peer() {
    let legacy_wire = cap_with_wire(0, true);
    let no_quant = cap_with_wire(1, false);
    let modern = cap_with_wire(1, true);

    assert_eq!(
        negotiate_hop_wire_dtype(
            WireQuantMode::Int8,
            None,
            Some(&legacy_wire),
            Some(2.0),
            false
        ),
        NegotiatedHopWire {
            dtype: WireDType::F16,
            fell_back_to_fp16: true,
        }
    );
    assert_eq!(
        negotiate_hop_wire_dtype(WireQuantMode::Int8, None, Some(&no_quant), Some(2.0), false),
        NegotiatedHopWire {
            dtype: WireDType::F16,
            fell_back_to_fp16: true,
        }
    );
    assert_eq!(
        negotiate_hop_wire_dtype(
            WireQuantMode::Fp16,
            Some(WireDType::Int8PerToken),
            Some(&legacy_wire),
            Some(0.2),
            true,
        ),
        NegotiatedHopWire {
            dtype: WireDType::F16,
            fell_back_to_fp16: true,
        }
    );
    assert_eq!(
        negotiate_hop_wire_dtype(WireQuantMode::Int8, None, Some(&modern), Some(2.0), false),
        NegotiatedHopWire {
            dtype: WireDType::Int8PerToken,
            fell_back_to_fp16: false,
        }
    );
    assert_eq!(
        negotiate_hop_wire_dtype(WireQuantMode::Int8, None, None, Some(2.0), false),
        NegotiatedHopWire {
            dtype: WireDType::Int8PerToken,
            fell_back_to_fp16: false,
        }
    );
}

#[test]
fn negotiate_hop_wire_dtype_auto_keeps_fp16_on_same_host_and_selects_int8_on_lan_wan() {
    let modern = cap_with_wire(1, true);

    // Explicit non-Int8 dtype always wins without fallback
    for explicit in [WireDType::F32, WireDType::Bf16, WireDType::F16] {
        assert_eq!(
            negotiate_hop_wire_dtype(
                WireQuantMode::Int8,
                Some(explicit),
                Some(&modern),
                Some(5.0),
                false
            ),
            NegotiatedHopWire {
                dtype: explicit,
                fell_back_to_fp16: false,
            }
        );
    }

    // Auto on same-host loopback with sub-1ms RTT keeps Fp16
    assert_eq!(
        negotiate_hop_wire_dtype(WireQuantMode::Auto, None, Some(&modern), Some(0.2), true),
        NegotiatedHopWire {
            dtype: WireDType::F16,
            fell_back_to_fp16: false,
        }
    );

    // Auto on LAN/WAN (non-loopback or >= 1ms RTT) selects Int8PerToken
    assert_eq!(
        negotiate_hop_wire_dtype(WireQuantMode::Auto, None, Some(&modern), Some(0.4), false),
        NegotiatedHopWire {
            dtype: WireDType::Int8PerToken,
            fell_back_to_fp16: false,
        }
    );
    assert_eq!(
        negotiate_hop_wire_dtype(WireQuantMode::Auto, None, Some(&modern), Some(1.5), true),
        NegotiatedHopWire {
            dtype: WireDType::Int8PerToken,
            fell_back_to_fp16: false,
        }
    );
}

#[test]
fn wire_codec_negotiator_separates_prefer_mode_from_force_dtype() {
    let modern = cap_with_wire(1, true);
    let legacy = cap_with_wire(0, true);
    let modern_caps = PeerWireCapabilities::from_capability(Some(&modern), Some(2.0), false);
    let loopback_caps = PeerWireCapabilities::from_capability(Some(&modern), Some(0.2), true);
    let legacy_caps = PeerWireCapabilities::from_capability(Some(&legacy), Some(2.0), false);

    // Gateway PreferMode(Fp16) does NOT override a worker's local_mode = Int8.
    assert_eq!(
        WireCodecNegotiator::resolve_hop(
            WireQuantDirective::PreferMode(WireQuantMode::Fp16),
            WireQuantMode::Int8,
            &modern_caps,
            0.0,
        ),
        WireDType::Int8PerToken
    );

    // InheritPeerPolicy defers to local_mode.
    assert_eq!(
        WireCodecNegotiator::resolve_hop(
            WireQuantDirective::InheritPeerPolicy,
            WireQuantMode::Int8,
            &modern_caps,
            0.0,
        ),
        WireDType::Int8PerToken
    );
    assert_eq!(
        WireCodecNegotiator::resolve_hop(
            WireQuantDirective::InheritPeerPolicy,
            WireQuantMode::Fp16,
            &modern_caps,
            0.0,
        ),
        WireDType::F16
    );

    // ForceDType(--wire-dtype) overrides local_mode unconditionally for F16/F32/Bf16.
    assert_eq!(
        WireCodecNegotiator::resolve_hop(
            WireQuantDirective::ForceDType(WireDType::F16),
            WireQuantMode::Int8,
            &modern_caps,
            0.0,
        ),
        WireDType::F16
    );
    assert_eq!(
        WireCodecNegotiator::resolve_hop(
            WireQuantDirective::ForceDType(WireDType::Int8PerToken),
            WireQuantMode::Fp16,
            &modern_caps,
            0.0,
        ),
        WireDType::Int8PerToken
    );

    // Legacy peer without ASWT v1 falls back to F16 even when Int8 is desired.
    assert_eq!(
        WireCodecNegotiator::resolve_hop(
            WireQuantDirective::InheritPeerPolicy,
            WireQuantMode::Int8,
            &legacy_caps,
            0.0,
        ),
        WireDType::F16
    );

    // Auto on sub-1ms loopback stays F16 when loss_rate is 0, but promotes to Int8 on packet loss.
    assert_eq!(
        WireCodecNegotiator::resolve_hop(
            WireQuantDirective::InheritPeerPolicy,
            WireQuantMode::Auto,
            &loopback_caps,
            0.0,
        ),
        WireDType::F16
    );
    assert_eq!(
        WireCodecNegotiator::resolve_hop(
            WireQuantDirective::InheritPeerPolicy,
            WireQuantMode::Auto,
            &loopback_caps,
            0.05,
        ),
        WireDType::Int8PerToken
    );
}

#[test]
fn peer_wire_capabilities_none_defaults_to_modern_aswt() {
    let caps = PeerWireCapabilities::from_capability(None, Some(1.5), false);
    assert_eq!(caps.activation_wire_version, ACTIVATION_WIRE_VERSION);
    assert!(caps.quantization_capable);
    assert_eq!(
        WireCodecNegotiator::resolve_hop(
            WireQuantDirective::PreferMode(WireQuantMode::Int8),
            WireQuantMode::Fp16,
            &caps,
            0.0,
        ),
        WireDType::F16
    );
    assert_eq!(
        WireCodecNegotiator::resolve_hop(
            WireQuantDirective::InheritPeerPolicy,
            WireQuantMode::Int8,
            &caps,
            0.0,
        ),
        WireDType::Int8PerToken
    );
}
