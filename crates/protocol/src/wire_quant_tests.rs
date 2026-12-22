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

    assert_eq!(ResolvedWirePrecision::Fp16.to_wire_dtype(), WireDType::F16);
    assert_eq!(
        ResolvedWirePrecision::Int8.to_wire_dtype(),
        WireDType::Int8PerToken
    );
}
