//! Unit tests for the hardware-aware contiguous layer placement planner.

use super::planner::{HardwareAwarePlanner, LayerPlacementPlanner, PlacementRequest};
use protocol::{ExecutionMode, LayerRange, PeerCapability, SpilloverPolicy};
use std::net::{IpAddr, Ipv4Addr};

fn cap(
    peer_id: &str,
    start: u16,
    end: u16,
    vram_mb: u32,
    ram_mb: u32,
    listen_addr: &str,
) -> PeerCapability {
    PeerCapability {
        peer_id: peer_id.to_string(),
        available_ram_mb: ram_mb,
        available_vram_mb: vram_mb,
        compute_score: if vram_mb > 0 { 10.0 } else { 1.0 },
        rtt_bucket_ms: 1,
        layer_range: LayerRange { start, end },
        quantization_capable: true,
        uptime_pct: 100.0,
        execution_mode: ExecutionMode::TensorSlice,
        listen_addr: listen_addr.to_string(),
        vocab_fingerprint: 0,
        answers_subqueries: false,
        token_input: false,
        total_layers: Some(28),
        advertised_models: Vec::new(),
        specialization: protocol::ComputeSpecialization::default(),
        advertised_adapters: Vec::new(),
        activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
        build_sha: None,
        compiled_backends: Vec::new(),
    }
}

#[test]
fn gpu_claimants_supersede_cpu_optiplex_worker_to_cover_all_28_qwen_layers() {
    let planner = HardwareAwarePlanner;
    // harmony-worker-0 (CPU-only on optiplex-worker-1) booted first and claimed [0, 8).
    let existing = vec![cap("optiplex-cpu", 0, 8, 0, 7168, "192.168.0.50:7777")];

    // GTX 1660 (6 GB) joins with ~12-layer budget (e.g. 5376 MB free, 448 MB/layer) and !max_slice_explicit.
    let gpu0 = planner.plan_slice(&PlacementRequest {
        total_layers: 28,
        layer_mem_mb: 448,
        max_slice_layers: 8,
        max_slice_explicit: false,
        pledged_ram_mb: 16384,
        pledged_vram_mb: 5376,
        kv_headroom_mb: 0,
        claimant_host_ip: Some(IpAddr::V4(Ipv4Addr::new(192, 168, 0, 179))),
        spillover_policy: SpilloverPolicy::GpuPreferred,
        force_stages: None,
        existing_peers: &existing,
    });
    assert_eq!(gpu0.range, Some(LayerRange { start: 0, end: 12 }));
    assert!(!gpu0.is_standby_fallback);

    // GTX 1070 (8 GB) on same host joins next and covers [12, 28) without 8-layer truncation.
    let mut with_gpu0 = existing;
    with_gpu0.push(cap("gtx-1660", 0, 12, 5376, 16384, "192.168.0.179:7778"));
    let gpu1 = planner.plan_slice(&PlacementRequest {
        total_layers: 28,
        layer_mem_mb: 448,
        max_slice_layers: 8,
        max_slice_explicit: false,
        pledged_ram_mb: 16384,
        pledged_vram_mb: 7424,
        kv_headroom_mb: 0,
        claimant_host_ip: Some(IpAddr::V4(Ipv4Addr::new(192, 168, 0, 179))),
        spillover_policy: SpilloverPolicy::GpuPreferred,
        force_stages: None,
        existing_peers: &with_gpu0,
    });
    assert_eq!(gpu1.range, Some(LayerRange { start: 12, end: 28 }));
    assert!(!gpu1.is_standby_fallback);
}

#[test]
fn cpu_worker_joining_fully_gpu_covered_28_layer_model_becomes_standby_without_splitting_gpu_donor()
{
    let planner = HardwareAwarePlanner;
    let existing = vec![
        cap("gtx-1660", 0, 12, 5376, 16384, "192.168.0.179:7778"),
        cap("gtx-1070", 12, 28, 7424, 16384, "192.168.0.179:7779"),
    ];

    let cpu_late = planner.plan_slice(&PlacementRequest {
        total_layers: 28,
        layer_mem_mb: 448,
        max_slice_layers: 8,
        max_slice_explicit: false,
        pledged_ram_mb: 7168,
        pledged_vram_mb: 0,
        kv_headroom_mb: 0,
        claimant_host_ip: Some(IpAddr::V4(Ipv4Addr::new(192, 168, 0, 50))),
        spillover_policy: SpilloverPolicy::GpuPreferred,
        force_stages: None,
        existing_peers: &existing,
    });
    assert!(cpu_late.range.is_some());
    assert!(cpu_late.is_standby_fallback);
    assert!(cpu_late.reason.contains("standby fallback"));
}

#[test]
fn three_low_memory_laptops_split_28_layers_contiguously_across_all_three_nodes() {
    let planner = HardwareAwarePlanner;
    let mut existing = Vec::new();

    // Laptop 1: 5120 MB RAM -> 10 layers [0, 10)
    let d1 = planner.plan_slice(&PlacementRequest {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 10,
        max_slice_explicit: true,
        pledged_ram_mb: 5120,
        pledged_vram_mb: 0,
        kv_headroom_mb: 0,
        claimant_host_ip: Some(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10))),
        spillover_policy: SpilloverPolicy::GpuPreferred,
        force_stages: None,
        existing_peers: &existing,
    });
    assert_eq!(d1.range, Some(LayerRange { start: 0, end: 10 }));
    assert!(!d1.is_standby_fallback);
    existing.push(cap("laptop-1", 0, 10, 0, 5120, "192.168.1.10:7777"));

    // Laptop 2: 5120 MB RAM -> 10 layers [10, 20)
    let d2 = planner.plan_slice(&PlacementRequest {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 10,
        max_slice_explicit: true,
        pledged_ram_mb: 5120,
        pledged_vram_mb: 0,
        kv_headroom_mb: 0,
        claimant_host_ip: Some(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 11))),
        spillover_policy: SpilloverPolicy::GpuPreferred,
        force_stages: None,
        existing_peers: &existing,
    });
    assert_eq!(d2.range, Some(LayerRange { start: 10, end: 20 }));
    assert!(!d2.is_standby_fallback);
    existing.push(cap("laptop-2", 10, 20, 0, 5120, "192.168.1.11:7777"));

    // Laptop 3: 5120 MB RAM -> remaining 8 layers [20, 28)
    let d3 = planner.plan_slice(&PlacementRequest {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 10,
        max_slice_explicit: true,
        pledged_ram_mb: 5120,
        pledged_vram_mb: 0,
        kv_headroom_mb: 0,
        claimant_host_ip: Some(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 12))),
        spillover_policy: SpilloverPolicy::GpuPreferred,
        force_stages: None,
        existing_peers: &existing,
    });
    assert_eq!(d3.range, Some(LayerRange { start: 20, end: 28 }));
    assert!(!d3.is_standby_fallback);
}

#[test]
fn model_exceeding_gpu_vram_spills_remaining_tail_layers_onto_cpu_worker() {
    let planner = HardwareAwarePlanner;
    let existing = vec![cap("gpu-1", 0, 16, 8192, 16384, "192.168.0.179:7778")];

    let cpu_spill = planner.plan_slice(&PlacementRequest {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 12,
        max_slice_explicit: true,
        pledged_ram_mb: 8192,
        pledged_vram_mb: 0,
        kv_headroom_mb: 0,
        claimant_host_ip: Some(IpAddr::V4(Ipv4Addr::new(192, 168, 0, 50))),
        spillover_policy: SpilloverPolicy::GpuPreferred,
        force_stages: None,
        existing_peers: &existing,
    });
    assert_eq!(cpu_spill.range, Some(LayerRange { start: 16, end: 28 }));
    assert!(!cpu_spill.is_standby_fallback);
}

#[test]
fn same_host_second_gpu_claims_contiguous_adjacent_slice_avoiding_cross_host_alternation() {
    let planner = HardwareAwarePlanner;
    let existing = vec![
        cap("host-a-gpu0", 0, 8, 4096, 8192, "192.168.0.179:7778"),
        cap("host-b-gpu0", 16, 24, 4096, 8192, "192.168.0.180:7778"),
    ];

    let host_a_gpu1 = planner.plan_slice(&PlacementRequest {
        total_layers: 32,
        layer_mem_mb: 512,
        max_slice_layers: 8,
        max_slice_explicit: true,
        pledged_ram_mb: 8192,
        pledged_vram_mb: 4096,
        kv_headroom_mb: 0,
        claimant_host_ip: Some(IpAddr::V4(Ipv4Addr::new(192, 168, 0, 179))),
        spillover_policy: SpilloverPolicy::GpuPreferred,
        force_stages: None,
        existing_peers: &existing,
    });
    assert_eq!(host_a_gpu1.range, Some(LayerRange { start: 8, end: 16 }));

    let tail_existing = vec![cap(
        "host-a-gpu1",
        16,
        28,
        8192,
        16384,
        "192.168.0.179:7779",
    )];
    let host_a_gpu0 = planner.plan_slice(&PlacementRequest {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 8,
        max_slice_explicit: true,
        pledged_ram_mb: 8192,
        pledged_vram_mb: 4096,
        kv_headroom_mb: 0,
        claimant_host_ip: Some(IpAddr::V4(Ipv4Addr::new(192, 168, 0, 179))),
        spillover_policy: SpilloverPolicy::GpuPreferred,
        force_stages: None,
        existing_peers: &tail_existing,
    });
    assert_eq!(host_a_gpu0.range, Some(LayerRange { start: 8, end: 16 }));
}

#[test]
fn force_stages_and_allow_cpu_overrides_honor_explicit_test_flags() {
    let planner = HardwareAwarePlanner;
    let existing = vec![cap("optiplex-cpu", 0, 8, 0, 7168, "192.168.0.50:7777")];

    let gpu_under_allow_cpu = planner.plan_slice(&PlacementRequest {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 8,
        max_slice_explicit: false,
        pledged_ram_mb: 16384,
        pledged_vram_mb: 8192,
        kv_headroom_mb: 0,
        claimant_host_ip: Some(IpAddr::V4(Ipv4Addr::new(192, 168, 0, 179))),
        spillover_policy: SpilloverPolicy::AllowCpuHotPath,
        force_stages: Some(3),
        existing_peers: &existing,
    });
    assert_eq!(
        gpu_under_allow_cpu.range,
        Some(LayerRange { start: 8, end: 18 })
    );

    let cpu_rejected = planner.plan_slice(&PlacementRequest {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 8,
        max_slice_explicit: false,
        pledged_ram_mb: 8192,
        pledged_vram_mb: 0,
        kv_headroom_mb: 0,
        claimant_host_ip: None,
        spillover_policy: SpilloverPolicy::GpuOnly,
        force_stages: None,
        existing_peers: &[],
    });
    assert_eq!(cpu_rejected.range, None);
    assert!(cpu_rejected.reason.contains("gpu-only"));
}

#[test]
fn planner_handles_invalid_inputs_gpu_only_gpu_redundancy_and_bare_ip() {
    let planner = HardwareAwarePlanner;

    // Zero total_layers or layer_mem_mb returns None.
    let zero_layers = planner.plan_slice(&PlacementRequest {
        total_layers: 0,
        layer_mem_mb: 512,
        max_slice_layers: 8,
        max_slice_explicit: false,
        pledged_ram_mb: 8192,
        pledged_vram_mb: 4096,
        kv_headroom_mb: 0,
        claimant_host_ip: None,
        spillover_policy: SpilloverPolicy::GpuPreferred,
        force_stages: None,
        existing_peers: &[],
    });
    assert_eq!(zero_layers.range, None);

    // GpuOnly allows GPU claimant and kv_headroom_mb reduces usable VRAM.
    let gpu_only_ok = planner.plan_slice(&PlacementRequest {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 8,
        max_slice_explicit: false,
        pledged_ram_mb: 8192,
        pledged_vram_mb: 4608,
        kv_headroom_mb: 512,
        claimant_host_ip: Some(IpAddr::V4(Ipv4Addr::new(192, 168, 0, 179))),
        spillover_policy: SpilloverPolicy::GpuOnly,
        force_stages: None,
        existing_peers: &[],
    });
    assert_eq!(gpu_only_ok.range, Some(LayerRange { start: 0, end: 8 }));

    // When GPUs already cover [0, 28), a third GPU under GpuPreferred adds redundancy.
    let mut whole_tok = cap("whole", 0, 28, 8192, 8192, "192.168.0.10");
    whole_tok.execution_mode = ExecutionMode::WholeModelToken;
    let existing = vec![
        whole_tok,
        cap("gpu-0", 0, 12, 6144, 8192, "192.168.0.179"),
        cap("gpu-1", 12, 28, 8192, 8192, "192.168.0.179:7779"),
    ];
    let gpu_redundancy = planner.plan_slice(&PlacementRequest {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 8,
        max_slice_explicit: false,
        pledged_ram_mb: 8192,
        pledged_vram_mb: 8192,
        kv_headroom_mb: 0,
        claimant_host_ip: Some(IpAddr::V4(Ipv4Addr::new(192, 168, 0, 179))),
        spillover_policy: SpilloverPolicy::GpuPreferred,
        force_stages: None,
        existing_peers: &existing,
    });
    assert_eq!(gpu_redundancy.range, Some(LayerRange { start: 0, end: 16 }));
    assert!(!gpu_redundancy.is_standby_fallback);
}

#[test]
fn heterogeneous_four_and_ten_gpu_clusters_pack_all_gpus_before_ram_spillover() {
    let planner = HardwareAwarePlanner;
    let total_layers: u16 = 80;
    let layer_mem_mb: u32 = 1024; // 1 GB per layer -> 80 GB total model
    let kv_headroom_mb: u32 = 1024; // 1 GB KV headroom per GPU

    // Case A: 4-GPU heterogeneous cluster (6GB, 8GB, 12GB, 24GB -> 5, 7, 11, 23 = 46 layers < 80).
    // All 4 GPUs MUST receive contiguous layer assignments first; only after all 4 GPUs are packed
    // does a CPU/RAM worker fill the remaining uncovered layers [46, 80).
    let four_gpu_vrams = [6144u32, 8192, 12288, 24576];
    let mut existing = Vec::new();
    let mut expected_cursor = 0u16;
    for (idx, &vram_mb) in four_gpu_vrams.iter().enumerate() {
        let decision = planner.plan_slice(&PlacementRequest {
            total_layers,
            layer_mem_mb,
            max_slice_layers: 8,
            max_slice_explicit: false,
            pledged_ram_mb: 32768,
            pledged_vram_mb: vram_mb,
            kv_headroom_mb,
            claimant_host_ip: Some(IpAddr::V4(Ipv4Addr::new(192, 168, 0, 10 + idx as u8))),
            spillover_policy: SpilloverPolicy::GpuPreferred,
            force_stages: None,
            existing_peers: &existing,
        });
        let fit = ((vram_mb - kv_headroom_mb) / layer_mem_mb) as u16;
        let expected_range = LayerRange {
            start: expected_cursor,
            end: expected_cursor + fit,
        };
        assert_eq!(decision.range, Some(expected_range));
        assert!(!decision.is_standby_fallback);
        existing.push(cap(
            &format!("gpu-{idx}"),
            expected_range.start,
            expected_range.end,
            vram_mb,
            32768,
            &format!("192.168.0.{}:7777", 10 + idx),
        ));
        expected_cursor = expected_range.end;
    }
    assert_eq!(expected_cursor, 46);

    // Now that all 4 GPUs are exhausted and layers [46, 80) remain uncovered,
    // GpuOnly rejects CPU spillover, while GpuPreferred allows CPU hot-path spillover for [46, 80).
    let cpu_rejected = planner.plan_slice(&PlacementRequest {
        total_layers,
        layer_mem_mb,
        max_slice_layers: 40,
        max_slice_explicit: true,
        pledged_ram_mb: 65536,
        pledged_vram_mb: 0,
        kv_headroom_mb: 0,
        claimant_host_ip: Some(IpAddr::V4(Ipv4Addr::new(192, 168, 0, 99))),
        spillover_policy: SpilloverPolicy::GpuOnly,
        force_stages: None,
        existing_peers: &existing,
    });
    assert_eq!(cpu_rejected.range, None);

    let cpu_spill = planner.plan_slice(&PlacementRequest {
        total_layers,
        layer_mem_mb,
        max_slice_layers: 40,
        max_slice_explicit: true,
        pledged_ram_mb: 65536,
        pledged_vram_mb: 0,
        kv_headroom_mb: 0,
        claimant_host_ip: Some(IpAddr::V4(Ipv4Addr::new(192, 168, 0, 99))),
        spillover_policy: SpilloverPolicy::GpuPreferred,
        force_stages: None,
        existing_peers: &existing,
    });
    assert_eq!(cpu_spill.range, Some(LayerRange { start: 46, end: 80 }));
    assert!(!cpu_spill.is_standby_fallback);

    // Case B: 10-GPU heterogeneous cluster (6GB/8GB/12GB/24GB cards -> aggregate 92 layers >= 80).
    // All 80 layers fit across the GPUs with ZERO CPU/RAM hot-path spillover; a CPU node joining
    // afterwards is strictly marked as standby fallback.
    let ten_gpu_vrams = [
        6144u32, 8192, 12288, 24576, 6144, 8192, 12288, 24576, 6144, 8192,
    ];
    let mut existing_10 = Vec::new();
    let mut cursor_10 = 0u16;
    let mut gpus_assigned = 0usize;
    for (idx, &vram_mb) in ten_gpu_vrams.iter().enumerate() {
        let decision = planner.plan_slice(&PlacementRequest {
            total_layers,
            layer_mem_mb,
            max_slice_layers: 8,
            max_slice_explicit: false,
            pledged_ram_mb: 32768,
            pledged_vram_mb: vram_mb,
            kv_headroom_mb,
            claimant_host_ip: Some(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10 + idx as u8))),
            spillover_policy: SpilloverPolicy::GpuPreferred,
            force_stages: None,
            existing_peers: &existing_10,
        });
        let range = decision.range.expect("GPU must receive a slice");
        assert!(!decision.is_standby_fallback);
        gpus_assigned += 1;
        existing_10.push(cap(
            &format!("gpu10-{idx}"),
            range.start,
            range.end,
            vram_mb,
            32768,
            &format!("192.168.1.{}:7777", 10 + idx),
        ));
        if cursor_10 < total_layers {
            assert_eq!(range.start, cursor_10);
            cursor_10 = range.end;
        }
    }
    assert_eq!(gpus_assigned, 10);
    assert_eq!(cursor_10, total_layers);

    // CPU node joining after 10-GPU cluster covers 0..80 must NOT enter active hot path.
    let cpu_standby = planner.plan_slice(&PlacementRequest {
        total_layers,
        layer_mem_mb,
        max_slice_layers: 16,
        max_slice_explicit: true,
        pledged_ram_mb: 65536,
        pledged_vram_mb: 0,
        kv_headroom_mb: 0,
        claimant_host_ip: Some(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 99))),
        spillover_policy: SpilloverPolicy::GpuPreferred,
        force_stages: None,
        existing_peers: &existing_10,
    });
    assert!(cpu_standby.is_standby_fallback);
}
