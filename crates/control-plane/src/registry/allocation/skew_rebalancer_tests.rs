use super::*;
use crate::registry::allocation::types::NodeRoleClass;
use protocol::KvQuantMode;

fn p8_signal() -> PeerHealthSignal {
    PeerHealthSignal {
        p_state_tag: Some("P8".into()),
        oom_events: 0,
        unaccounted_ms: 1.0,
        step_total_ms: 20.0,
    }
}

fn healthy_signal() -> PeerHealthSignal {
    PeerHealthSignal {
        p_state_tag: Some("P0".into()),
        oom_events: 0,
        unaccounted_ms: 0.5,
        step_total_ms: 20.0,
    }
}

#[test]
fn single_transient_p8_does_not_rebalance_but_sustained_p8_shifts_weight() {
    let mut reb = SkewRebalancer::default();
    let peer: PeerId = "t2-1660".into();

    // 1st transient P8 -> unchanged
    assert_eq!(
        reb.observe_sample(&peer, &p8_signal(), 1_000),
        RebalanceDecision::Unchanged(1.0)
    );
    assert!(!reb.is_degraded(&peer));

    // Healthy recovery resets P8 streak
    assert_eq!(
        reb.observe_sample(&peer, &healthy_signal(), 2_000),
        RebalanceDecision::Unchanged(1.0)
    );

    // 3 consecutive P8 samples trigger rebalance
    assert_eq!(
        reb.observe_sample(&peer, &p8_signal(), 3_000),
        RebalanceDecision::Unchanged(1.0)
    );
    assert_eq!(
        reb.observe_sample(&peer, &p8_signal(), 4_000),
        RebalanceDecision::Unchanged(1.0)
    );
    assert_eq!(
        reb.observe_sample(&peer, &p8_signal(), 5_000),
        RebalanceDecision::ShiftedDown {
            new_factor: 0.50,
            reason: SkewReason::SustainedP8Downclock,
        }
    );
    assert!(reb.is_degraded(&peer));
    assert_eq!(reb.weight_factor(&peer), 0.50);
}

#[test]
fn repeated_oom_and_elevated_unaccounted_ms_trigger_rebalance_and_cooldown_prevents_thrash() {
    let mut reb = SkewRebalancer::new(SkewRebalancerConfig {
        cooldown_ms: 10_000,
        recovery_samples: 2,
        ..Default::default()
    });
    let peer: PeerId = "t1-1070".into();

    // 1 OOM below threshold
    let oom1 = PeerHealthSignal {
        oom_events: 1,
        ..healthy_signal()
    };
    assert_eq!(
        reb.observe_sample(&peer, &oom1, 1_000),
        RebalanceDecision::Unchanged(1.0)
    );
    // 2nd OOM hits threshold=2
    assert_eq!(
        reb.observe_sample(&peer, &oom1, 2_000),
        RebalanceDecision::ShiftedDown {
            new_factor: 0.50,
            reason: SkewReason::RepeatedOom,
        }
    );

    // Healthy samples during cooldown -> CooldownHeld
    assert_eq!(
        reb.observe_sample(&peer, &healthy_signal(), 3_000),
        RebalanceDecision::CooldownHeld(0.50)
    );
    assert_eq!(
        reb.observe_sample(&peer, &healthy_signal(), 4_000),
        RebalanceDecision::CooldownHeld(0.50)
    );

    // After cooldown expires -> Recovered
    assert_eq!(
        reb.observe_sample(&peer, &healthy_signal(), 15_000),
        RebalanceDecision::Recovered
    );
    assert!(!reb.is_degraded(&peer));
    assert_eq!(reb.weight_factor(&peer), 1.0);

    // Elevated unaccounted_ms for 3 samples
    let high_unacct = PeerHealthSignal {
        p_state_tag: Some("P2".into()),
        oom_events: 0,
        unaccounted_ms: 15.0,
        step_total_ms: 30.0,
    };
    // Within cooldown from recovery at 15_000 -> 3rd sample at 20_000 is held
    assert_eq!(
        reb.observe_sample(&peer, &high_unacct, 18_000),
        RebalanceDecision::Unchanged(1.0)
    );
    assert_eq!(
        reb.observe_sample(&peer, &high_unacct, 19_000),
        RebalanceDecision::Unchanged(1.0)
    );
    assert_eq!(
        reb.observe_sample(&peer, &high_unacct, 20_000),
        RebalanceDecision::CooldownHeld(1.0)
    );
    // After cooldown at 26_000 -> shifts down
    assert_eq!(
        reb.observe_sample(&peer, &high_unacct, 26_000),
        RebalanceDecision::ShiftedDown {
            new_factor: 0.50,
            reason: SkewReason::ElevatedUnaccountedMs,
        }
    );

    // Apply to NodeCapacityProfile scales bandwidth and measured_tok_s
    let mut node = NodeCapacityProfile {
        peer_id: peer.clone(),
        host_ip: "192.168.0.179".into(),
        role: NodeRoleClass::GpuWithRamOffload,
        backend: "cuda".into(),
        vram_usable_mb: 7680,
        ram_usable_mb: 16384,
        link_rtt_ms: 0.5,
        measured_tok_s: Some(20.0),
        est_bw_gbps: 200.0,
        pcie_h2d_gbps: 8.0,
        manual_range: None,
        healthy: true,
        kv_quant: KvQuantMode::Auto,
        max_slice_layers: None,
    };
    reb.apply_to_node_profile(&mut node);
    assert_eq!(node.est_bw_gbps, 100.0);
    assert_eq!(node.measured_tok_s, Some(10.0));

    reb.remove_peer(&peer);
    assert_eq!(reb.weight_factor(&peer), 1.0);
}

#[test]
fn sanitizes_nan_config_holds_already_degraded_and_skips_healthy_profile_scaling() {
    let mut reb = SkewRebalancer::new(SkewRebalancerConfig {
        unaccounted_ratio_threshold: f64::NAN,
        degraded_weight_factor: f64::INFINITY,
        p8_debounce_samples: 1,
        cooldown_ms: 0,
        ..Default::default()
    });
    let peer: PeerId = "p-nan".into();
    let mut node = NodeCapacityProfile {
        peer_id: peer.clone(),
        host_ip: "127.0.0.1".into(),
        role: NodeRoleClass::GpuPrimary,
        backend: "cuda".into(),
        vram_usable_mb: 8000,
        ram_usable_mb: 8000,
        link_rtt_ms: 0.5,
        measured_tok_s: Some(20.0),
        est_bw_gbps: 200.0,
        pcie_h2d_gbps: 8.0,
        manual_range: None,
        healthy: true,
        kv_quant: KvQuantMode::Auto,
        max_slice_layers: None,
    };

    // Healthy peer profile is untouched
    reb.apply_to_node_profile(&mut node);
    assert_eq!(node.est_bw_gbps, 200.0);

    // First P8 shifts down to default 0.50 (since INFINITY sanitized to 0.50)
    assert_eq!(
        reb.observe_sample(&peer, &p8_signal(), 1_000),
        RebalanceDecision::ShiftedDown {
            new_factor: 0.50,
            reason: SkewReason::SustainedP8Downclock,
        }
    );
    // Repeated P8 while already degraded returns Unchanged(0.50)
    assert_eq!(
        reb.observe_sample(&peer, &p8_signal(), 2_000),
        RebalanceDecision::Unchanged(0.50)
    );
}
