//! Unit and adversarial tests for `protocol::moe`.

use super::*;

#[test]
fn moe_split_mode_parse_and_display_roundtrip() {
    for (mode, text) in [
        (MoeSplitMode::Layer, "layer"),
        (MoeSplitMode::RoleAware, "role-aware"),
        (MoeSplitMode::Auto, "auto"),
    ] {
        assert_eq!(mode.to_string(), text);
        assert_eq!(text.parse::<MoeSplitMode>().unwrap(), mode);
    }
    assert_eq!(
        "ROLE_AWARE".parse::<MoeSplitMode>().unwrap(),
        MoeSplitMode::RoleAware
    );
    assert_eq!(
        "roleaware".parse::<MoeSplitMode>().unwrap(),
        MoeSplitMode::RoleAware
    );
    assert_eq!(MoeSplitMode::default(), MoeSplitMode::Auto);

    let err = "bogus".parse::<MoeSplitMode>().unwrap_err();
    assert_eq!(err, MoeConfigError::InvalidSplitMode("bogus".to_string()));
    assert!(err.to_string().contains("bogus"));
}

#[test]
fn cpu_repack_mode_parse_and_display_roundtrip() {
    for (mode, text) in [
        (CpuRepackMode::Off, "off"),
        (CpuRepackMode::Auto, "auto"),
        (CpuRepackMode::Force, "force"),
    ] {
        assert_eq!(mode.to_string(), text);
        assert_eq!(text.parse::<CpuRepackMode>().unwrap(), mode);
    }
    assert_eq!(
        "FORCE".parse::<CpuRepackMode>().unwrap(),
        CpuRepackMode::Force
    );
    assert_eq!(CpuRepackMode::default(), CpuRepackMode::Auto);

    let err = "nope".parse::<CpuRepackMode>().unwrap_err();
    assert_eq!(
        err,
        MoeConfigError::InvalidCpuRepackMode("nope".to_string())
    );
    assert!(err.to_string().contains("nope"));
}

#[test]
fn dense_layer_geometry_validates_and_computes_totals() {
    let dense = MoeLayerGeometry {
        layer_idx: 0,
        hot_trunk_bytes: 1_000_000,
        ..Default::default()
    };
    assert!(!dense.is_moe_layer());
    assert!(dense.validate().is_ok());
    assert_eq!(dense.total_layer_bytes().unwrap(), 1_000_000);
    assert_eq!(dense.active_bytes_per_token().unwrap(), 1_000_000);
}

#[test]
fn moe_layer_geometry_validates_and_rejects_invalid_configs() {
    let valid = MoeLayerGeometry {
        layer_idx: 3,
        num_experts: 64,
        top_k: 8,
        num_shared_experts: 1,
        expert_intermediate_size: 1408,
        hot_trunk_bytes: 20_000_000,
        router_gate_bytes: 64 * 2048 * 4,
        shared_expert_bytes: 12_000_000,
        routed_experts_total_bytes: 64 * 8_000_000,
        single_expert_bytes: 8_000_000,
        packed_3d_experts: true,
    };
    assert!(valid.is_moe_layer());
    assert!(valid.validate().is_ok());
    assert_eq!(
        valid.total_layer_bytes().unwrap(),
        20_000_000 + 64 * 8_000_000
    );
    assert_eq!(
        valid.active_bytes_per_token().unwrap(),
        20_000_000 + 8 * 8_000_000
    );

    let bad_dense_topk = MoeLayerGeometry {
        num_experts: 0,
        top_k: 2,
        ..Default::default()
    };
    assert_eq!(
        bad_dense_topk.validate().unwrap_err(),
        MoeConfigError::InvalidTopK {
            top_k: 2,
            num_experts: 0
        }
    );

    let bad_dense_bytes = MoeLayerGeometry {
        num_experts: 0,
        routed_experts_total_bytes: 1024,
        ..Default::default()
    };
    assert!(matches!(
        bad_dense_bytes.validate().unwrap_err(),
        MoeConfigError::MalformedGeometry { .. }
    ));

    let bad_dense_packed = MoeLayerGeometry {
        num_experts: 0,
        packed_3d_experts: true,
        ..Default::default()
    };
    assert!(matches!(
        bad_dense_packed.validate().unwrap_err(),
        MoeConfigError::MalformedGeometry { .. }
    ));

    let too_many = MoeLayerGeometry {
        num_experts: MAX_EXPERTS_PER_LAYER + 1,
        top_k: 2,
        ..Default::default()
    };
    assert_eq!(
        too_many.validate().unwrap_err(),
        MoeConfigError::TooManyExperts {
            count: MAX_EXPERTS_PER_LAYER + 1
        }
    );

    assert!(matches!(
        MoeLayerGeometry {
            num_experts: 8,
            top_k: 0,
            ..Default::default()
        }
        .validate()
        .unwrap_err(),
        MoeConfigError::InvalidTopK { .. }
    ));
    assert!(matches!(
        MoeLayerGeometry {
            num_experts: 4,
            top_k: 5,
            ..Default::default()
        }
        .validate()
        .unwrap_err(),
        MoeConfigError::InvalidTopK { .. }
    ));
    assert!(matches!(
        MoeLayerGeometry {
            num_experts: 64,
            top_k: MAX_TOP_K_EXPERTS + 1,
            ..Default::default()
        }
        .validate()
        .unwrap_err(),
        MoeConfigError::InvalidTopK { .. }
    ));
}

#[test]
fn moe_layer_geometry_overflow_guards() {
    let overflow_total = MoeLayerGeometry {
        layer_idx: 2,
        num_experts: 8,
        top_k: 2,
        hot_trunk_bytes: u64::MAX,
        routed_experts_total_bytes: 1,
        ..Default::default()
    };
    assert_eq!(
        overflow_total.validate().unwrap_err(),
        MoeConfigError::GeometryOverflow { layer_idx: 2 }
    );

    let overflow_dense = MoeLayerGeometry {
        layer_idx: 1,
        num_experts: 0,
        hot_trunk_bytes: u64::MAX,
        routed_experts_total_bytes: 0,
        ..Default::default()
    };
    assert!(overflow_dense.validate().is_ok());

    let overflow_active_mul = MoeLayerGeometry {
        layer_idx: 4,
        num_experts: 8,
        top_k: 2,
        hot_trunk_bytes: 0,
        single_expert_bytes: u64::MAX,
        ..Default::default()
    };
    assert_eq!(
        overflow_active_mul.active_bytes_per_token().unwrap_err(),
        MoeConfigError::GeometryOverflow { layer_idx: 4 }
    );

    let overflow_active_add = MoeLayerGeometry {
        layer_idx: 5,
        num_experts: 8,
        top_k: 2,
        hot_trunk_bytes: u64::MAX,
        single_expert_bytes: 1,
        ..Default::default()
    };
    assert_eq!(
        overflow_active_add.active_bytes_per_token().unwrap_err(),
        MoeConfigError::GeometryOverflow { layer_idx: 5 }
    );
}
