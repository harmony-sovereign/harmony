//! Unit & integration smoke tests for [`ExpertMigrationController`] (`M7.4`).

use crate::moe_migration::{
    format_peer_migration_error, sanitize_migration_peer_error, ExpertMigrationConfig,
    ExpertMigrationController, MigrationCandidate, MoeMigrationError,
};
use compute_plane::moe::{
    DualMicroBatchCoordinator, ExpertBranchSplitter, ExpertContribution, ExpertExecBranch,
    LayerExpertSplit, RooflineExpertSplitter,
};
use compute_plane::offload::{InferencePhase, OffloadCostProfile, OffloadMode};
use compute_plane::path_safety::{sha256_bytes_hex, ManifestSignatureVerifier};
use ed25519_dalek::{Signer, SigningKey};
use latency_engine::{
    select_expert_route, DeviceProfile, DeviceTier, ExpertPlacementPolicy, ExpertReplicaAssignment,
    ExpertRouteTarget, LinkHealthSample, LinkHysteresisConfig, LinkQualityEstimator,
};
use protocol::moe::MoeLayerGeometry;
use std::fs;

fn temp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "harmony_m74_mig_{name}_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn peer(peer_id: &str, rtt: f64, relayed_hops: u32) -> DeviceProfile {
    DeviceProfile {
        peer_id: peer_id.to_string(),
        host_id: format!("host-{peer_id}"),
        tier: DeviceTier::GpuVram,
        free_vram_bytes: 64 * 1024 * 1024,
        memory_bw_gbps: 400.0,
        link_rtt_ms: rtt,
        relayed_hops,
        authenticated: true,
        healthy: true,
        ..DeviceProfile::default()
    }
}

#[test]
fn dense_bypass_and_invalid_config_rejected() {
    assert!(matches!(
        ExpertMigrationController::new(ExpertMigrationConfig {
            max_migration_bytes_per_window: 0,
            ..Default::default()
        }),
        Err(MoeMigrationError::InvalidConfig(_))
    ));

    let mut ctrl = ExpertMigrationController::new(ExpertMigrationConfig::default()).unwrap();
    let cand = MigrationCandidate {
        layer_idx: 0,
        expert_idx: 0,
        source_peer_id: "p0".to_string(),
        target_peer_id: "p1".to_string(),
        shard_bytes: 1024,
        priority_score: 1.0,
        already_covered_by_healthy_replica: false,
    };
    let plan = ctrl
        .plan_migrations(0, 0, false, &[cand], None, &[])
        .unwrap();
    assert!(plan.planned.is_empty());
    assert_eq!(plan.total_bytes, 0);
}

#[test]
fn enforces_rate_limit_dwell_cooldown_overflow_and_degraded_link_guard() {
    let cfg = ExpertMigrationConfig {
        max_migration_bytes_per_window: 1000,
        min_dwell_steps: 10,
        cooldown_windows: 2,
        require_manifest_signature: true,
    };
    let mut ctrl = ExpertMigrationController::new(cfg).unwrap();
    assert_eq!(ctrl.config().min_dwell_steps, 10);

    let p_ok = peer("p-ok", 1.0, 0);
    let p_wifi = peer("p-wifi", 60.0, 1);
    let mut est = LinkQualityEstimator::with_hysteresis(
        4,
        LinkHysteresisConfig {
            min_dwell_samples: 1,
            ..Default::default()
        },
    );
    est.observe_with_hops(
        "p-wifi",
        LinkHealthSample {
            rtt_ms: 80.0,
            jitter_ms: 20.0,
            loss_rate: 0.1,
            retransmit_rate: 0.05,
            current_mtu: 1200,
            estimated_bw_mbps: 10.0,
        },
        0,
        1,
    );

    let c1 = MigrationCandidate {
        layer_idx: 0,
        expert_idx: 0,
        source_peer_id: "src".to_string(),
        target_peer_id: "p-ok".to_string(),
        shard_bytes: 600,
        priority_score: 10.0,
        already_covered_by_healthy_replica: true,
    };
    let c2 = MigrationCandidate {
        layer_idx: 0,
        expert_idx: 1,
        source_peer_id: "src".to_string(),
        target_peer_id: "p-ok".to_string(),
        shard_bytes: 600, // exceeds 1000 window cap after c1
        priority_score: 5.0,
        already_covered_by_healthy_replica: false,
    };
    let c_wifi = MigrationCandidate {
        layer_idx: 0,
        expert_idx: 2,
        source_peer_id: "src".to_string(),
        target_peer_id: "p-wifi".to_string(),
        shard_bytes: 200,
        priority_score: 20.0,
        already_covered_by_healthy_replica: true,
    };

    let devs = vec![p_ok, p_wifi];
    let p0 = ctrl
        .plan_migrations(10, 0, true, &[c1.clone(), c2, c_wifi], Some(&est), &devs)
        .unwrap();
    assert_eq!(p0.planned.len(), 1);
    assert_eq!(p0.planned[0].expert_idx, 0);
    assert_eq!(p0.total_bytes, 600);
    assert_eq!(p0.skipped_degraded_link, 1);
    assert_eq!(p0.skipped_rate_limit, 1);

    // Dwell step guard (step 15 - 10 < 10)
    let p_dwell = ctrl
        .plan_migrations(15, 3, true, std::slice::from_ref(&c1), Some(&est), &devs)
        .unwrap();
    assert_eq!(p_dwell.skipped_dwell_or_cooldown, 1);

    // Cooldown window guard (step 25 >= 10+10, but window 1 < cooldown_until 2)
    let p_cool = ctrl
        .plan_migrations(25, 1, true, &[c1], Some(&est), &devs)
        .unwrap();
    assert_eq!(p_cool.skipped_dwell_or_cooldown, 1);

    // Arithmetic overflow guard
    let overflow_c1 = MigrationCandidate {
        layer_idx: 1,
        expert_idx: 0,
        source_peer_id: "src".to_string(),
        target_peer_id: "p-ok".to_string(),
        shard_bytes: u64::MAX,
        priority_score: f64::NAN,
        already_covered_by_healthy_replica: false,
    };
    let overflow_c2 = MigrationCandidate {
        layer_idx: 1,
        expert_idx: 1,
        ..overflow_c1.clone()
    };
    let mut big_ctrl = ExpertMigrationController::new(ExpertMigrationConfig {
        max_migration_bytes_per_window: u64::MAX,
        ..Default::default()
    })
    .unwrap();
    assert!(matches!(
        big_ctrl.plan_migrations(0, 0, true, &[overflow_c1, overflow_c2], None, &devs),
        Err(MoeMigrationError::ArithmeticOverflow)
    ));
}

#[test]
fn shard_activation_gated_by_manifest_signature_and_sha256sums() {
    let dir = temp_dir("sig");
    let shard_name = "layer0_expert3.gguf";
    let shard_bytes = b"synthetic quantized expert weights";
    fs::write(dir.join(shard_name), shard_bytes).unwrap();

    let digest = sha256_bytes_hex(shard_bytes);
    let manifest_text = format!("{digest}  {shard_name}\n");
    fs::write(dir.join("SHA256SUMS"), manifest_text.as_bytes()).unwrap();

    let signing_key = SigningKey::from_bytes(&[7u8; 32]);
    let verifier = ManifestSignatureVerifier::new(signing_key.verifying_key());
    let sig = signing_key.sign(manifest_text.as_bytes());
    fs::write(dir.join("SHA256SUMS.sig"), sig.to_bytes()).unwrap();

    let ctrl = ExpertMigrationController::new(ExpertMigrationConfig::default()).unwrap();

    // Missing verifier -> SignatureRequired
    assert!(matches!(
        ctrl.verify_and_activate_expert_shard(&dir, shard_name, None),
        Err(MoeMigrationError::SignatureRequired)
    ));

    // Path traversal rejected
    assert!(matches!(
        ctrl.verify_and_activate_expert_shard(&dir, "../evil.gguf", Some(&verifier)),
        Err(MoeMigrationError::VerificationFailed(_))
    ));

    // Valid signed manifest + matching SHA256SUMS -> Ok
    let verified_path = ctrl
        .verify_and_activate_expert_shard(&dir, shard_name, Some(&verifier))
        .expect("signed valid shard should activate");
    assert!(verified_path.ends_with(shard_name));

    // Tamper with shard bytes -> hash mismatch rejected
    fs::write(dir.join(shard_name), b"tampered weights!").unwrap();
    assert!(matches!(
        ctrl.verify_and_activate_expert_shard(&dir, shard_name, Some(&verifier)),
        Err(MoeMigrationError::VerificationFailed(_))
    ));

    // Tamper with SHA256SUMS.sig -> signature failure rejected
    fs::write(dir.join(shard_name), shard_bytes).unwrap();
    fs::write(dir.join("SHA256SUMS.sig"), [0u8; 64]).unwrap();
    assert!(matches!(
        ctrl.verify_and_activate_expert_shard(&dir, shard_name, Some(&verifier)),
        Err(MoeMigrationError::VerificationFailed(_))
    ));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sanitizes_peer_errors_and_integrates_with_dual_micro_batch_coordinator() {
    let raw = "failed reading /home/karlito/secrets/cluster.key Bearer tok_secret_123 secret=abc (os error 2)\nstack backtrace:\n0: panic";
    let clean = sanitize_migration_peer_error(raw);
    assert!(!clean.contains("/home/karlito"));
    assert!(!clean.contains("tok_secret_123"));
    assert!(!clean.contains("=abc"));
    assert!(!clean.contains("os error 2"));
    assert!(!clean.contains("stack backtrace"));

    let err = format_peer_migration_error(raw);
    assert!(matches!(err, MoeMigrationError::PeerTransport(_)));

    // Synthetic smoke test: select_expert_route -> RemotePeer -> DualMicroBatchCoordinator
    let local = peer("local", 0.5, 0);
    let remote = peer("remote-gpu", 0.5, 0);
    let devs = vec![local, remote];
    let assign = ExpertReplicaAssignment {
        layer_idx: 0,
        expert_idx: 1,
        replica_peer_ids: vec!["remote-gpu".to_string()],
    };
    let route = select_expert_route(
        "local",
        &assign,
        &devs,
        None,
        1024 * 1024,
        Some(20.0),
        &ExpertPlacementPolicy::default(),
    );
    assert_eq!(
        route.target,
        ExpertRouteTarget::RemotePeer {
            peer_id: "remote-gpu".to_string()
        }
    );

    let geom = MoeLayerGeometry {
        layer_idx: 0,
        num_experts: 4,
        top_k: 2,
        single_expert_bytes: 1024 * 1024,
        routed_experts_total_bytes: 4 * 1024 * 1024,
        ..MoeLayerGeometry::default()
    };
    let split = LayerExpertSplit {
        layer_idx: 0,
        hot_trunk_on_gpu: true,
        gpu_resident_experts: 0..1,
        cpu_ram_experts: 1..4,
        vram_bytes: 0,
        ram_bytes: 0,
    };
    let mut splitter = RooflineExpertSplitter::new(
        OffloadCostProfile::pcie_gen3_x8_default(),
        OffloadMode::Auto,
    );
    let mut decision = splitter
        .split_active_experts(&geom, &split, &[0, 1], InferencePhase::Decode, None)
        .unwrap();
    // Simulate M7.4 routing expert 1 to RemotePeer
    decision.cpu_ram_experts.retain(|&id| id != 1);
    decision.remote_peer_experts.push(1);

    let mut coord = DualMicroBatchCoordinator::new(
        "gpu0",
        &geom,
        1,
        2,
        2,
        1024,
        4096,
        compute_plane::moe::DEFAULT_MAX_MERGE_SCRATCH_BYTES,
    )
    .unwrap();
    let stage_fn = |_eid: u16, _slot: &mut compute_plane::offload::StagingSlot<Vec<u8>>| Ok(());
    let merged = coord
        .execute_layer_step(&geom, &decision, &stage_fn, |batch, branch, experts| {
            Ok(experts
                .iter()
                .map(|&eid| ExpertContribution {
                    token_idx: batch.start_token,
                    router_rank: eid,
                    expert_id: eid,
                    branch,
                    weight: if branch == ExpertExecBranch::RemotePeer {
                        0.25
                    } else {
                        0.75
                    },
                    output: vec![1.0, 2.0],
                })
                .collect())
        })
        .unwrap();
    assert_eq!(merged, vec![1.0, 2.0]);
}

#[test]
fn covers_manifest_error_paths_unsigned_mode_and_missing_target_peer() {
    let dir = temp_dir("errors");
    let shard_name = "expert0.gguf";
    let ctrl_sig = ExpertMigrationController::new(ExpertMigrationConfig::default()).unwrap();

    // Missing SHA256SUMS
    assert!(matches!(
        ctrl_sig.verify_and_activate_expert_shard(&dir, shard_name, None),
        Err(MoeMigrationError::VerificationFailed(_))
    ));

    // SHA256SUMS present, missing .sig when require_manifest_signature = true
    let shard_bytes = b"expert0";
    fs::write(dir.join(shard_name), shard_bytes).unwrap();
    let digest = sha256_bytes_hex(shard_bytes);
    let manifest_text = format!("{digest}  {shard_name}\n");
    fs::write(dir.join("SHA256SUMS"), manifest_text.as_bytes()).unwrap();
    let signing_key = SigningKey::from_bytes(&[9u8; 32]);
    let verifier = ManifestSignatureVerifier::new(signing_key.verifying_key());
    assert!(matches!(
        ctrl_sig.verify_and_activate_expert_shard(&dir, shard_name, Some(&verifier)),
        Err(MoeMigrationError::SignatureRequired)
    ));

    // require_manifest_signature = false activates without .sig
    let mut ctrl_nosig = ExpertMigrationController::new(ExpertMigrationConfig {
        require_manifest_signature: false,
        ..Default::default()
    })
    .unwrap();
    assert!(ctrl_nosig
        .verify_and_activate_expert_shard(&dir, shard_name, None)
        .is_ok());

    // Missing shard file -> VerificationFailed
    assert!(matches!(
        ctrl_nosig.verify_and_activate_expert_shard(&dir, "missing.gguf", None),
        Err(MoeMigrationError::VerificationFailed(_))
    ));

    // Invalid SHA256SUMS syntax -> VerificationFailed
    fs::write(dir.join("SHA256SUMS"), b"not-a-valid-manifest").unwrap();
    assert!(matches!(
        ctrl_nosig.verify_and_activate_expert_shard(&dir, shard_name, None),
        Err(MoeMigrationError::VerificationFailed(_))
    ));

    // Unknown target peer + NaN priority_score on first candidate
    let c_unknown = MigrationCandidate {
        layer_idx: 0,
        expert_idx: 0,
        source_peer_id: "src".to_string(),
        target_peer_id: "unknown-peer".to_string(),
        shard_bytes: 100,
        priority_score: f64::NAN,
        already_covered_by_healthy_replica: false,
    };
    let c_ok = MigrationCandidate {
        layer_idx: 0,
        expert_idx: 1,
        source_peer_id: "src".to_string(),
        target_peer_id: "p-ok".to_string(),
        shard_bytes: 100,
        priority_score: 1.0,
        already_covered_by_healthy_replica: false,
    };
    let plan = ctrl_nosig
        .plan_migrations(
            0,
            0,
            true,
            &[c_unknown, c_ok],
            None,
            &[peer("p-ok", 1.0, 0)],
        )
        .unwrap();
    assert_eq!(plan.skipped_degraded_link, 1);
    assert_eq!(plan.planned.len(), 1);

    // Re-migration succeeds once both min_dwell_steps and cooldown_windows have elapsed,
    // and high link_loss_rate (> 0.01) blocks migration when covered by a healthy replica.
    let mut lossy_peer = peer("p-lossy", 1.0, 0);
    lossy_peer.link_loss_rate = 0.05;
    let c_re = MigrationCandidate {
        layer_idx: 0,
        expert_idx: 1,
        source_peer_id: "src".to_string(),
        target_peer_id: "p-ok".to_string(),
        shard_bytes: 100,
        priority_score: 2.0,
        already_covered_by_healthy_replica: true,
    };
    let c_lossy = MigrationCandidate {
        layer_idx: 0,
        expert_idx: 2,
        source_peer_id: "src".to_string(),
        target_peer_id: "p-lossy".to_string(),
        shard_bytes: 100,
        priority_score: 1.0,
        already_covered_by_healthy_replica: true,
    };
    let plan2 = ctrl_nosig
        .plan_migrations(
            100,
            10,
            true,
            &[c_re, c_lossy],
            None,
            &[peer("p-ok", 1.0, 0), lossy_peer],
        )
        .unwrap();
    assert_eq!(plan2.planned.len(), 1);
    assert_eq!(plan2.skipped_degraded_link, 1);

    let _ = fs::remove_dir_all(&dir);
}
