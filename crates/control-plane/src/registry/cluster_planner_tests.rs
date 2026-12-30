use super::*;

fn qwen25_1_5b_spec() -> ClusterModelSpec {
    // 28 layers, ~100 MB/layer in FP16, ~450 MB embed, ~450 MB head.
    ClusterModelSpec {
        total_layers: 28,
        tie_word_embeddings: true,
        embed_bytes: 450 * 1024 * 1024,
        head_bytes: 450 * 1024 * 1024,
        per_layer_pinned_bytes: vec![100 * 1024 * 1024; 28],
        per_layer_expert_bytes: vec![0; 28],
        kv_bytes_per_token_per_layer_fp16: 8192,
        model_hash: "Qwen2.5-Coder-1.5B-Instruct".into(),
    }
}

fn qwen3_30b_moe_spec() -> ClusterModelSpec {
    // 48 layers, ~380 MB/layer total (20 MB pinned + 360 MB MoE experts) -> ~18.6 GB total.
    ClusterModelSpec {
        total_layers: 48,
        tie_word_embeddings: false,
        embed_bytes: 175 * 1024 * 1024,
        head_bytes: 176 * 1024 * 1024,
        per_layer_pinned_bytes: vec![20 * 1024 * 1024; 48],
        per_layer_expert_bytes: vec![360 * 1024 * 1024; 48],
        kv_bytes_per_token_per_layer_fp16: 4096,
        model_hash: "Qwen3-Coder-30B-A3B-Q4_K_M".into(),
    }
}

fn cuda_peer(id: &str, ip: &str, vram_mb: u32, ram_mb: u32, rtt: f32) -> PlannerPeerInput {
    PlannerPeerInput {
        peer_id: id.into(),
        host_ip: ip.into(),
        allocation_request: AllocationRequest::Auto,
        hardware: WorkerHardwareTelemetry {
            backend: "cuda".into(),
            gpu_name: Some("NVIDIA GPU".into()),
            gpu_ordinal: Some(0),
            gpu_count: 1,
            vram_total_mb: vram_mb,
            vram_free_mb: vram_mb,
            vram_usable_mb: vram_mb,
            ram_total_mb: ram_mb,
            ram_free_mb: ram_mb,
            ram_usable_mb: ram_mb,
            cpu_cores: 8,
            pcie_h2d_gbps: 6.5,
            spillover_override: None,
            ram_offload_override_mb: None,
            ..Default::default()
        },
        link_rtt_ms: rtt,
    }
}

fn cpu_peer(id: &str, ip: &str, ram_mb: u32, cores: u32, rtt: f32) -> PlannerPeerInput {
    PlannerPeerInput {
        peer_id: id.into(),
        host_ip: ip.into(),
        allocation_request: AllocationRequest::Auto,
        hardware: WorkerHardwareTelemetry {
            backend: "cpu".into(),
            gpu_name: None,
            gpu_ordinal: None,
            gpu_count: 0,
            vram_total_mb: 0,
            vram_free_mb: 0,
            vram_usable_mb: 0,
            ram_total_mb: ram_mb,
            ram_free_mb: ram_mb,
            ram_usable_mb: ram_mb,
            cpu_cores: cores,
            pcie_h2d_gbps: 0.0,
            spillover_override: None,
            ram_offload_override_mb: None,
            ..Default::default()
        },
        link_rtt_ms: rtt,
    }
}

#[test]
fn manual_overlap_triggers_conflict_and_parks_auto_peers() {
    let spec = qwen25_1_5b_spec();
    let mut p1 = cuda_peer("p1", "192.168.0.179", 8041, 16384, 0.5);
    p1.allocation_request = AllocationRequest::Manual { start: 0, end: 8 };
    let mut p2 = cuda_peer("p2", "192.168.0.179", 4438, 16384, 0.5);
    p2.allocation_request = AllocationRequest::Manual { start: 0, end: 13 };
    let p3 = cpu_peer("p3", "192.168.0.235", 16384, 8, 1.0);

    let plan = compute_cluster_plan(&spec, &[p1, p2, p3], &ClusterPlanOptions::default());
    assert_eq!(plan.planner_state, PlannerState::Conflict);
    assert_eq!(plan.layer_overlaps.len(), 1);
    assert_eq!(plan.layer_overlaps[0].start, 0);
    assert_eq!(plan.layer_overlaps[0].end, 8);
    let a3 = plan.assignments.iter().find(|a| a.peer_id == "p3").unwrap();
    assert_eq!(a3.mode, AssignmentMode::Standby);
    assert_eq!(a3.range, None);
}

#[test]
fn manual_full_coverage_parks_auto_worker_as_standby() {
    let spec = qwen25_1_5b_spec();
    let mut p1 = cuda_peer("p1", "192.168.0.179", 4438, 16384, 0.5);
    p1.allocation_request = AllocationRequest::Manual { start: 0, end: 13 };
    let mut p2 = cuda_peer("p2", "192.168.0.179", 8041, 16384, 0.5);
    p2.allocation_request = AllocationRequest::Manual { start: 13, end: 28 };
    let p3 = cpu_peer("p3", "192.168.0.235", 16384, 8, 1.0);

    let plan = compute_cluster_plan(&spec, &[p1, p2, p3], &ClusterPlanOptions::default());
    assert_eq!(plan.planner_state, PlannerState::Converged);
    assert!(plan.layer_overlaps.is_empty());
    assert!(plan.layer_gaps.is_empty());
    let a3 = plan.assignments.iter().find(|a| a.peer_id == "p3").unwrap();
    assert_eq!(a3.mode, AssignmentMode::Standby);
    assert_eq!(a3.range, None);
}

#[test]
fn manual_partial_plus_auto_fills_only_remaining_gap() {
    let spec = qwen25_1_5b_spec();
    let mut p1 = cuda_peer("p1", "192.168.0.179", 4438, 16384, 0.5);
    p1.allocation_request = AllocationRequest::Manual { start: 0, end: 12 };
    let p2 = cuda_peer("p2", "192.168.0.179", 8041, 16384, 0.5);

    let plan = compute_cluster_plan(&spec, &[p1, p2], &ClusterPlanOptions::default());
    assert_eq!(plan.planner_state, PlannerState::Converged);
    let a2 = plan.assignments.iter().find(|a| a.peer_id == "p2").unwrap();
    assert_eq!(a2.mode, AssignmentMode::Auto);
    assert_eq!(a2.range, Some(LayerRange { start: 12, end: 28 }));
}

#[test]
fn manual_out_of_bounds_is_rejected_loudly() {
    let spec = qwen25_1_5b_spec();
    let mut p1 = cuda_peer("p1", "192.168.0.179", 8041, 16384, 0.5);
    p1.allocation_request = AllocationRequest::Manual { start: 20, end: 30 };

    let plan = compute_cluster_plan(&spec, &[p1], &ClusterPlanOptions::default());
    assert_eq!(plan.rejected_peers.len(), 1);
    assert!(plan.rejected_peers[0].1.contains("28"));
}

#[test]
fn qwen25_1_5b_prefers_cuda_gpus_and_parks_optiplex_cpu_as_standby() {
    let spec = qwen25_1_5b_spec();
    let gtx1660 = cuda_peer("win-1660", "192.168.0.179", 4438, 16384, 0.4);
    let gtx1070 = cuda_peer("win-1070", "192.168.0.179", 8041, 16384, 0.4);
    let optiplex = cpu_peer("optiplex-cpu", "192.168.0.235", 16384, 8, 0.8);

    let plan = compute_cluster_plan(
        &spec,
        &[optiplex, gtx1660, gtx1070],
        &ClusterPlanOptions::default(),
    );
    assert_eq!(plan.planner_state, PlannerState::Converged);
    assert!(plan.layer_gaps.is_empty());
    assert!(plan.layer_overlaps.is_empty());

    let a_cpu = plan
        .assignments
        .iter()
        .find(|a| a.peer_id == "optiplex-cpu")
        .unwrap();
    assert_eq!(a_cpu.mode, AssignmentMode::Standby);
    assert_eq!(a_cpu.range, None);

    let a_1070 = plan
        .assignments
        .iter()
        .find(|a| a.peer_id == "win-1070")
        .unwrap();
    let a_1660 = plan
        .assignments
        .iter()
        .find(|a| a.peer_id == "win-1660")
        .unwrap();
    let r_1070 = a_1070.range.unwrap();
    let r_1660 = a_1660.range.unwrap();
    assert!(r_1070.layer_count() >= r_1660.layer_count());
    assert_eq!(r_1070.layer_count() + r_1660.layer_count(), 28);
    // Contiguous on the same Windows host.
    assert!(r_1070.end == r_1660.start || r_1660.end == r_1070.start);
}

#[test]
fn qwen3_30b_moe_splits_48_layers_with_gpus_carrying_majority_and_ram_cap() {
    let spec = qwen3_30b_moe_spec();
    let gtx1660 = cuda_peer("win-1660", "192.168.0.179", 4096, 8192, 0.4);
    let gtx1070 = cuda_peer("win-1070", "192.168.0.179", 6144, 10240, 0.4);
    let optiplex = cpu_peer("optiplex-cpu", "192.168.0.235", 8192, 8, 0.9);

    // Under Latency objective, GPUs + pledged RAM offload cover all 48 layers so CPU is parked.
    let latency_plan = compute_cluster_plan(
        &spec,
        &[optiplex.clone(), gtx1660.clone(), gtx1070.clone()],
        &ClusterPlanOptions::default(),
    );
    assert_eq!(latency_plan.planner_state, PlannerState::Converged);
    assert_eq!(latency_plan.objective, AllocationObjective::Latency);
    assert_eq!(latency_plan.overlapping_layer_count, 0);
    assert!(latency_plan.layer_gaps.is_empty());
    let lat_cpu = latency_plan
        .assignments
        .iter()
        .find(|a| a.peer_id == "optiplex-cpu")
        .unwrap();
    assert_eq!(lat_cpu.mode, AssignmentMode::Standby);
    assert_eq!(lat_cpu.range, None);

    // Under Capacity objective, GPU + CPU pool memory with CPU placed on a disjoint interior slice.
    let cap_opts = ClusterPlanOptions {
        objective: AllocationObjective::Capacity,
        ..ClusterPlanOptions::default()
    };
    let plan = compute_cluster_plan(&spec, &[optiplex, gtx1660, gtx1070], &cap_opts);
    assert_eq!(plan.planner_state, PlannerState::Converged);
    assert_eq!(plan.objective, AllocationObjective::Capacity);
    assert_eq!(plan.overlapping_layer_count, 0);
    assert!(plan.layer_gaps.is_empty());
    assert!(plan.layer_overlaps.is_empty());

    let r_1070 = plan
        .assignments
        .iter()
        .find(|a| a.peer_id == "win-1070")
        .unwrap()
        .range
        .unwrap();
    let r_1660 = plan
        .assignments
        .iter()
        .find(|a| a.peer_id == "win-1660")
        .unwrap()
        .range
        .unwrap();
    let a_cpu = plan
        .assignments
        .iter()
        .find(|a| a.peer_id == "optiplex-cpu")
        .unwrap();
    let r_cpu = a_cpu.range.unwrap();
    assert_eq!(
        r_1070.layer_count() + r_1660.layer_count() + r_cpu.layer_count(),
        48
    );
    assert!(r_1070.layer_count() + r_1660.layer_count() > r_cpu.layer_count());
    assert!(r_cpu.start > 0 && r_cpu.end < 48);

    for a in &plan.assignments {
        if a.peer_id == "win-1660" {
            assert!(a.recommended_ram_offload_mb <= 8192);
        } else if a.peer_id == "win-1070" {
            assert!(a.recommended_ram_offload_mb <= 10240);
        }
    }
}

#[test]
fn duplicate_manual_0_to_28_reports_overlapping_layer_count_28_and_parks_auto() {
    let spec = qwen25_1_5b_spec();
    let mut p1 = cuda_peer("9b9b336f", "192.168.0.179", 8041, 16384, 4.0);
    p1.allocation_request = AllocationRequest::Manual { start: 0, end: 28 };
    let mut p2 = cpu_peer("7e2501be", "192.168.0.235", 16384, 8, 0.9);
    p2.allocation_request = AllocationRequest::Manual { start: 0, end: 28 };
    let p3 = cuda_peer("auto-gpu", "192.168.0.179", 4438, 16384, 0.5);

    let plan = compute_cluster_plan(&spec, &[p1, p2, p3], &ClusterPlanOptions::default());
    assert_eq!(plan.planner_state, PlannerState::Conflict);
    assert_eq!(plan.overlapping_layer_count, 28);
    assert_eq!(plan.layer_overlaps.len(), 1);
    assert_eq!(plan.layer_overlaps[0].start, 0);
    assert_eq!(plan.layer_overlaps[0].end, 28);
    let a3 = plan
        .assignments
        .iter()
        .find(|a| a.peer_id == "auto-gpu")
        .unwrap();
    assert_eq!(a3.mode, AssignmentMode::Standby);
    assert_eq!(a3.range, None);
}

#[test]
fn zero_layer_model_returns_degraded_without_panicking() {
    let mut spec = qwen25_1_5b_spec();
    spec.total_layers = 0;
    let p1 = cuda_peer("p1", "192.168.0.179", 8041, 16384, 0.5);
    let plan = compute_cluster_plan(&spec, &[p1], &ClusterPlanOptions::default());
    assert_eq!(plan.planner_state, PlannerState::Degraded);
    assert!(plan.assignments.is_empty());
    assert_eq!(plan.overlapping_layer_count, 0);
}

#[test]
fn throughput_objective_and_forced_gpu_only_cpu_auto_are_handled() {
    let spec = qwen3_30b_moe_spec();
    let gtx1660 = cuda_peer("win-1660", "192.168.0.179", 4096, 8192, 0.4);
    let mut optiplex = cpu_peer("optiplex-cpu", "192.168.0.235", 8192, 8, 0.9);
    optiplex.hardware.spillover_override = Some(SpilloverPolicy::GpuOnly);

    let opts = ClusterPlanOptions {
        objective: AllocationObjective::Throughput,
        ..ClusterPlanOptions::default()
    };
    let plan = compute_cluster_plan(&spec, &[gtx1660, optiplex], &opts);
    assert_eq!(plan.objective, AllocationObjective::Throughput);
    assert_ne!(plan.planner_state, PlannerState::Converged);
    assert!(plan
        .rejected_peers
        .iter()
        .any(|(id, msg)| id == "optiplex-cpu" && msg.contains("gpu-only")));
}

#[test]
fn manual_spillover_error_paths_are_rejected_without_panicking() {
    let spec = qwen25_1_5b_spec();

    // 1. CPU Manual with forced GpuOnly
    let mut cpu_gpu_only = cpu_peer("cpu-1", "10.0.0.1", 16384, 8, 1.0);
    cpu_gpu_only.allocation_request = AllocationRequest::Manual { start: 0, end: 14 };
    cpu_gpu_only.hardware.spillover_override = Some(SpilloverPolicy::GpuOnly);

    // 2. CPU Manual exceeding ram_usable_mb
    let mut cpu_oom = cpu_peer("cpu-2", "10.0.0.2", 100, 8, 1.0);
    cpu_oom.allocation_request = AllocationRequest::Manual { start: 14, end: 28 };

    let p1 = compute_cluster_plan(
        &spec,
        &[cpu_gpu_only, cpu_oom],
        &ClusterPlanOptions::default(),
    );
    assert_eq!(p1.planner_state, PlannerState::Degraded);
    assert_eq!(p1.rejected_peers.len(), 2);

    // 3. CUDA Manual exceeding VRAM under GpuOnly
    let mut cuda_gpu_only = cuda_peer("gpu-1", "10.0.0.3", 512, 16384, 0.5);
    cuda_gpu_only.allocation_request = AllocationRequest::Manual { start: 0, end: 14 };
    cuda_gpu_only.hardware.spillover_override = Some(SpilloverPolicy::GpuOnly);

    // 4. CUDA Manual exceeding VRAM + RAM
    let mut cuda_oom = cuda_peer("gpu-2", "10.0.0.4", 512, 100, 0.5);
    cuda_oom.allocation_request = AllocationRequest::Manual { start: 14, end: 28 };

    let p2 = compute_cluster_plan(
        &spec,
        &[cuda_gpu_only, cuda_oom],
        &ClusterPlanOptions::default(),
    );
    assert_eq!(p2.planner_state, PlannerState::Degraded);
    assert_eq!(p2.rejected_peers.len(), 2);
}

#[test]
fn forced_gpu_only_when_model_exceeds_vram_fails_loudly() {
    let spec = qwen3_30b_moe_spec();
    let mut gtx1660 = cuda_peer("win-1660", "192.168.0.179", 4096, 8192, 0.4);
    gtx1660.hardware.spillover_override = Some(SpilloverPolicy::GpuOnly);
    let mut gtx1070 = cuda_peer("win-1070", "192.168.0.179", 6144, 10240, 0.4);
    gtx1070.hardware.spillover_override = Some(SpilloverPolicy::GpuOnly);

    let plan = compute_cluster_plan(&spec, &[gtx1660, gtx1070], &ClusterPlanOptions::default());
    assert_ne!(plan.planner_state, PlannerState::Converged);
    assert!(!plan.rejected_peers.is_empty());
    assert!(plan.rejected_peers[0].1.contains("gpu-only"));
}
