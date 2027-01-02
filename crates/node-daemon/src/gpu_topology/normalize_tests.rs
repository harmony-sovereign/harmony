use super::*;

fn sample_dual_t1_t2_gpus() -> Vec<RawGpuDevice> {
    vec![
        RawGpuDevice {
            pci_ordinal: 0,
            pci_bus_id: "0000:01:00.0".to_string(),
            uuid: "GPU-1660-aaaa-1111".to_string(),
            name: "NVIDIA GeForce GTX 1660".to_string(),
            sm_arch: 75,
            total_vram_mb: 6144,
            free_vram_mb: 5024,
        },
        RawGpuDevice {
            pci_ordinal: 1,
            pci_bus_id: "0000:02:00.0".to_string(),
            uuid: "GPU-1070-bbbb-2222".to_string(),
            name: "NVIDIA GeForce GTX 1070".to_string(),
            sm_arch: 61,
            total_vram_mb: 8192,
            free_vram_mb: 7900,
        },
    ]
}

#[test]
fn t1_t2_incident_cuda_visible_devices_0_hides_gpu_1_with_actionable_error() {
    let devices = sample_dual_t1_t2_gpus();
    let normalized = normalize_topology(&devices, Some("0"), None).expect("normalize succeeds");
    assert_eq!(normalized.len(), 2);
    assert_eq!(normalized[0].pci_ordinal, 0);
    assert_eq!(normalized[0].visible_cuda_ordinal, Some(0));
    assert_eq!(normalized[1].pci_ordinal, 1);
    assert_eq!(normalized[1].visible_cuda_ordinal, None);

    let err = resolve_gpu_target(&normalized, 1, Some("0")).expect_err("GPU 1 should be hidden");
    let msg = err.to_string();
    assert!(
        msg.contains("CUDA_VISIBLE_DEVICES=0"),
        "expected CUDA_VISIBLE_DEVICES=0 in error: {msg}"
    );
    assert!(
        msg.contains("[0]"),
        "expected visible PCI indices [0] in error: {msg}"
    );
    assert!(
        msg.contains("GTX 1070"),
        "expected GPU name in error: {msg}"
    );
}

#[test]
fn cuda_visible_devices_1_0_swaps_visible_ordinals_preserving_pci_and_uuid() {
    let devices = sample_dual_t1_t2_gpus();
    let normalized = normalize_topology(&devices, Some("1,0"), None).expect("normalize succeeds");

    let gpu0 = normalized.iter().find(|g| g.pci_ordinal == 0).unwrap();
    let gpu1 = normalized.iter().find(|g| g.pci_ordinal == 1).unwrap();
    assert_eq!(gpu1.visible_cuda_ordinal, Some(0));
    assert_eq!(gpu1.uuid, "GPU-1070-bbbb-2222");
    assert_eq!(gpu0.visible_cuda_ordinal, Some(1));
    assert_eq!(gpu0.uuid, "GPU-1660-aaaa-1111");

    let resolved = resolve_gpu_target(&normalized, 1, Some("1,0")).expect("GPU 1 is visible");
    assert_eq!(resolved.visible_cuda_ordinal, Some(0));
}

#[test]
fn uuid_based_cuda_visible_devices_resolves_and_rejects_unknown_or_out_of_range() {
    let devices = sample_dual_t1_t2_gpus();

    let by_uuid = normalize_topology(&devices, Some("GPU-1070-bbbb-2222"), None)
        .expect("UUID token should resolve");
    assert_eq!(by_uuid[0].visible_cuda_ordinal, None);
    assert_eq!(by_uuid[1].visible_cuda_ordinal, Some(0));

    let by_prefix =
        normalize_topology(&devices, Some("GPU-1070"), None).expect("UUID prefix should resolve");
    assert_eq!(by_prefix[1].visible_cuda_ordinal, Some(0));

    let err_uuid =
        normalize_topology(&devices, Some("GPU-deadbeef"), None).expect_err("unknown UUID fails");
    assert!(matches!(
        err_uuid,
        TopologyError::InvalidVisibleDevice { .. }
    ));

    let err_idx = normalize_topology(&devices, Some("5"), None).expect_err("out-of-range fails");
    assert!(matches!(
        err_idx,
        TopologyError::InvalidVisibleDevice { .. }
    ));

    let err_bad = normalize_topology(&devices, Some("foo"), None).expect_err("garbage token fails");
    assert!(matches!(
        err_bad,
        TopologyError::InvalidVisibleDevice { .. }
    ));
}

#[test]
fn unset_cuda_visible_devices_exposes_all_in_pci_bus_id_order() {
    let mut devices = sample_dual_t1_t2_gpus();
    devices.reverse();

    let normalized = normalize_topology(&devices, None, None).expect("unset exposes all");
    assert_eq!(normalized[0].pci_bus_id, "0000:01:00.0");
    assert_eq!(normalized[0].visible_cuda_ordinal, Some(0));
    assert_eq!(normalized[1].pci_bus_id, "0000:02:00.0");
    assert_eq!(normalized[1].visible_cuda_ordinal, Some(1));
}

#[test]
fn fastest_first_order_and_invalid_order_and_masking_and_duplicates() {
    let devices = sample_dual_t1_t2_gpus();

    let ff = normalize_topology(&devices, None, Some("FASTEST_FIRST")).expect("FASTEST_FIRST ok");
    assert_eq!(ff[0].sm_arch, 75);
    assert_eq!(ff[0].visible_cuda_ordinal, Some(0));
    assert_eq!(ff[1].sm_arch, 61);
    assert_eq!(ff[1].visible_cuda_ordinal, Some(1));

    let pci = normalize_topology(&devices, None, Some("pci_bus_id")).expect("PCI_BUS_ID ok");
    assert_eq!(pci[0].pci_ordinal, 0);

    let bad_order = normalize_topology(&devices, None, Some("RANDOM")).expect_err("invalid order");
    assert!(matches!(
        bad_order,
        TopologyError::InvalidDeviceOrder { .. }
    ));

    for mask in ["", "   ", "-1", "NoDevFiles"] {
        let masked = normalize_topology(&devices, Some(mask), None).expect("masking succeeds");
        assert!(masked.iter().all(|g| g.visible_cuda_ordinal.is_none()));
    }

    let dup = normalize_topology(&devices, Some("1,1,0"), None).expect("duplicates deduplicated");
    let gpu1 = dup.iter().find(|g| g.pci_ordinal == 1).unwrap();
    let gpu0 = dup.iter().find(|g| g.pci_ordinal == 0).unwrap();
    assert_eq!(gpu1.visible_cuda_ordinal, Some(0));
    assert_eq!(gpu0.visible_cuda_ordinal, Some(1));

    let unknown = resolve_gpu_target(&dup, 99, Some("1,0")).expect_err("unknown index fails");
    assert!(matches!(
        unknown,
        TopologyError::UnknownGpuIndex { requested: 99, .. }
    ));
}

#[test]
fn ambiguous_uuid_prefix_and_from_discovered_gpu() {
    let mut devices = sample_dual_t1_t2_gpus();
    devices[0].uuid = "GPU-same-1111".to_string();
    devices[1].uuid = "GPU-same-2222".to_string();

    let err = normalize_topology(&devices, Some("GPU-same"), None).expect_err("ambiguous prefix");
    assert!(matches!(err, TopologyError::AmbiguousUuidPrefix { .. }));

    let disc = crate::supervisor::gpu_discovery::DiscoveredGpu {
        pci_ordinal: 0,
        nvidia_smi_index: 0,
        pci_bus_id: "0000:01:00.0".to_string(),
        uuid: "GPU-test".to_string(),
        name: "Test GPU".to_string(),
        vram_total_mb: 8192,
        vram_free_mb: 8000,
        compute_cap: 75,
    };
    let raw = RawGpuDevice::from(&disc);
    assert_eq!(raw.sm_arch, 75);
    assert_eq!(raw.uuid, "GPU-test");
}
