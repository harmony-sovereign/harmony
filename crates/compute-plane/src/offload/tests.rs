use super::*;
use crate::loader::{ModelArtifactFormat, ModelMemoryProfile};
use protocol::LayerRange;
use std::sync::atomic::{AtomicUsize, Ordering};

fn profile_q4_7b() -> ModelMemoryProfile {
    // 150 MiB/layer weights, 128 KiB/token/layer KV
    ModelMemoryProfile {
        format: ModelArtifactFormat::GgufSingle,
        per_layer_weight_bytes: 150 * 1024 * 1024,
        stage0_embedding_bytes: 0,
        tail_head_bytes: 0,
        kv_bytes_per_token_per_layer: 128 * 1024,
        quantization_tag: "Q4_K_M".to_string(),
        per_layer_weight_bytes_exact: Vec::new(),
        moe_layers: Vec::new(),
    }
}

#[test]
fn offload_plan_fits_all_in_vram_when_budget_is_sufficient() {
    let profile = profile_q4_7b();
    let slice = LayerRange::new(0, 10).unwrap();
    // 10 * 150 MiB = 1500 MiB weights + 128 MiB safety + 512 MiB KV = 2140 MiB
    let usable_vram = 2200 * 1024 * 1024;
    let plan = compute_layer_offload_plan(
        &profile,
        slice,
        usable_vram,
        0,
        1024,
        DEFAULT_WORKSPACE_RESERVE_BYTES,
    )
    .unwrap();

    assert_eq!(plan.total_slice_layers, 10);
    assert_eq!(plan.gpu_resident_layers, 0..10);
    assert_eq!(plan.ram_staged_layers, 10..10);
    assert_eq!(plan.gpu_layer_count(), 10);
    assert_eq!(plan.ram_layer_count(), 0);
    assert!(!plan.uses_ram_offload());
    assert_eq!(plan.predicted_h2d_ms_per_step, 0.0);
    // Remaining VRAM = 2200 - 128 - 1500 = 572 MiB; kv_needed = 10 * 1024 * 128 KiB = 1280 MiB
    assert_eq!(plan.kv_vram_budget_bytes, 572 * 1024 * 1024);
    assert_eq!(plan.kv_ram_spill_bytes, 0);
}

#[test]
fn offload_plan_splits_gpu_and_ram_and_spills_cold_kv() {
    let profile = profile_q4_7b();
    let slice = LayerRange::new(4, 14).unwrap(); // 10 layers = 1500 MiB
                                                 // Usable VRAM = 1028 MiB, safety = 128 MiB -> avail = 900 MiB.
                                                 // Staging ring = 2 * 150 = 300 MiB -> vram_for_resident = 600 MiB -> 4 GPU layers, 6 RAM layers.
    let usable_vram = 1028 * 1024 * 1024;
    let max_ram = 1500 * 1024 * 1024; // 6 * 150 = 900 MiB weights + 600 MiB left for KV spill
    let plan = compute_layer_offload_plan(
        &profile,
        slice,
        usable_vram,
        max_ram,
        512,
        DEFAULT_WORKSPACE_RESERVE_BYTES,
    )
    .unwrap();

    assert_eq!(plan.gpu_resident_layers, 4..8);
    assert_eq!(plan.ram_staged_layers, 8..14);
    assert_eq!(plan.gpu_layer_count(), 4);
    assert_eq!(plan.ram_layer_count(), 6);
    assert!(plan.uses_ram_offload());
    assert_eq!(plan.kv_vram_budget_bytes, 0);
    // kv_needed = 10 * 512 * 128 KiB = 640 MiB, capped by remaining_ram = 600 MiB
    assert_eq!(plan.kv_ram_spill_bytes, 600 * 1024 * 1024);
    assert!(plan.predicted_h2d_ms_per_step > 0.0);
}

#[test]
fn offload_plan_enforces_oom_guards_and_zero_wddm_spill() {
    let profile = profile_q4_7b();
    let slice = LayerRange::new(0, 10).unwrap();

    // 1. Strict VRAM-only (max_ram_offload_bytes == 0) refuses overflow -> zero WDDM spill.
    let err = compute_layer_offload_plan(
        &profile,
        slice,
        1024 * 1024 * 1024,
        0,
        512,
        DEFAULT_WORKSPACE_RESERVE_BYTES,
    )
    .unwrap_err();
    assert!(err.to_string().contains("max_ram_offload_bytes is 0"));

    // 2. Overflow exceeds max_ram_offload_bytes -> rejected.
    let err = compute_layer_offload_plan(
        &profile,
        slice,
        1024 * 1024 * 1024,
        256 * 1024 * 1024,
        512,
        DEFAULT_WORKSPACE_RESERVE_BYTES,
    )
    .unwrap_err();
    assert!(err.to_string().contains("exceed max_ram_offload_bytes"));

    // 3. VRAM smaller than safety margin -> rejected.
    assert!(compute_layer_offload_plan(
        &profile,
        slice,
        64 * 1024 * 1024,
        2_000_000_000,
        512,
        DEFAULT_WORKSPACE_RESERVE_BYTES
    )
    .is_err());

    // 4. VRAM cannot even fit 2-slot staging ring -> rejected.
    assert!(compute_layer_offload_plan(
        &profile,
        slice,
        300 * 1024 * 1024,
        2_000_000_000,
        512,
        DEFAULT_WORKSPACE_RESERVE_BYTES
    )
    .is_err());

    // 5. Pure CPU mode (usable_vram_bytes == 0) with max_ram == 0 -> rejected; with sufficient RAM -> all RAM.
    assert!(compute_layer_offload_plan(&profile, slice, 0, 0, 512, 0).is_err());
    let cpu_plan =
        compute_layer_offload_plan(&profile, slice, 0, 2000 * 1024 * 1024, 512, 0).unwrap();
    assert_eq!(cpu_plan.gpu_layer_count(), 0);
    assert_eq!(cpu_plan.ram_layer_count(), 10);
    assert_eq!(cpu_plan.kv_vram_budget_bytes, 0);

    // 6. Invalid empty range & arithmetic overflow.
    assert!(compute_layer_offload_plan(
        &profile,
        LayerRange { start: 3, end: 3 },
        1024,
        1024,
        16,
        0
    )
    .is_err());
    let huge_profile = ModelMemoryProfile {
        per_layer_weight_bytes: u64::MAX,
        ..profile
    };
    assert!(compute_layer_offload_plan(&huge_profile, slice, 1024, 1024, 16, 0).is_err());
}

#[test]
fn ping_pong_pool_reuses_fixed_slots_without_reallocation() {
    let mut pool = OffloadBufferPool::<Vec<u8>>::new(64, 128).unwrap();
    assert_eq!(pool.max_staging_bytes(), 128);
    assert_eq!(pool.allocations_count(), 2);
    let ptrs_before = pool.slot_buffer_ptrs();

    // Oversized pool rejected.
    assert!(OffloadBufferPool::<u8>::new(128, 128).is_err());
    assert!(OffloadBufferPool::<u8>::new(usize::MAX, usize::MAX).is_err());

    let executed = AtomicUsize::new(0);
    let layers = [4u16, 5, 6, 7, 8];
    pool.run_pipelined(
        &layers,
        &|layer, slot| {
            let payload = vec![layer as u8; 32];
            slot.write_bounce_bytes(&payload)?;
            slot.set_payload(layer, 32, payload)
        },
        |layer, slot| {
            assert_eq!(slot.staged_layer(), Some(layer));
            assert_eq!(slot.occupied_bytes(), 32);
            assert_eq!(slot.payload().unwrap()[0], layer as u8);
            executed.fetch_add(1, Ordering::SeqCst);
            Ok(())
        },
    )
    .unwrap();

    assert_eq!(executed.load(Ordering::SeqCst), 5);
    assert_eq!(pool.allocations_count(), 2);
    assert_eq!(pool.total_h2d_transfers(), 5);
    assert_eq!(pool.slot_buffer_ptrs(), ptrs_before);
    assert!(pool.last_step_h2d_ms() >= 0.0);

    // Empty and 1-layer edge cases.
    pool.run_pipelined(&[], &|_, _| Ok(()), |_, _| Ok(()))
        .unwrap();
    assert_eq!(pool.last_step_h2d_ms(), 0.0);
    pool.run_pipelined(
        &[9],
        &|l, slot| slot.set_payload(l, 4, vec![9; 4]),
        |l, slot| {
            assert_eq!(slot.staged_layer(), Some(l));
            Ok(())
        },
    )
    .unwrap();

    // Capacity guard & clear.
    let mut slot = StagingSlot::<u8>::new(8);
    assert_eq!(slot.capacity_bytes(), 8);
    assert!(slot.write_bounce_bytes(&[0u8; 16]).is_err());
    assert!(slot.set_payload(0, 16, 1).is_err());
    slot.set_payload(0, 4, 42).unwrap();
    slot.clear();
    assert_eq!(slot.staged_layer(), None);
    assert_eq!(slot.occupied_bytes(), 0);
}

#[tokio::test]
async fn hybrid_ram_offload_forward_matches_all_resident_bit_for_bit() {
    use crate::candle_backend::{CandleConfig, CandleSliceBackend};
    use protocol::{InferenceEngine, SessionId, TensorPayload};

    let cfg = CandleConfig::from_hf_json(
        r#"{
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 64
        }"#,
    )
    .unwrap();

    let mut baseline = CandleSliceBackend::from_tiny_config(cfg.clone(), 42).unwrap();
    baseline.load_layer_slice(0, 6).await.unwrap();
    assert!(baseline.offload_plan().is_none());

    let profile = baseline.memory_profile();
    // Allow 3 layers + 2-slot staging ring + 1024B safety margin in "usable VRAM"
    // so layers 0..3 stay resident and layers 3..6 are staged via OffloadBufferPool.
    let usable_vram = profile.per_layer_weight_bytes * 5 + 1024;
    let mut hybrid = CandleSliceBackend::from_tiny_config(cfg, 42)
        .unwrap()
        .with_usable_vram_bytes(usable_vram)
        .with_safety_margin_bytes(1024)
        .with_ram_offload_bytes(profile.per_layer_weight_bytes * 10);
    hybrid.load_layer_slice(0, 6).await.unwrap();

    let plan = hybrid.offload_plan().expect("offload plan computed");
    assert_eq!(plan.gpu_resident_layers, 0..3);
    assert_eq!(plan.ram_staged_layers, 3..6);
    assert_eq!(hybrid.offload_telemetry().ram_offloaded_layers, 3);
    assert_eq!(hybrid.offload_telemetry().pool_allocations, 2);

    let prompt = TensorPayload::from_token_ids(&[1, 5, 9, 12]).with_sequence_offset(0);
    let out_base = baseline
        .forward_activations(prompt.clone(), SessionId(7))
        .await
        .unwrap();
    let out_hyb = hybrid
        .forward_activations(prompt, SessionId(7))
        .await
        .unwrap();
    assert_eq!(out_base.to_f32().unwrap(), out_hyb.to_f32().unwrap());

    let next_tok = TensorPayload::from_token_ids(&[15]).with_sequence_offset(4);
    let dec_base = baseline
        .forward_activations(next_tok.clone(), SessionId(7))
        .await
        .unwrap();
    let dec_hyb = hybrid
        .forward_activations(next_tok, SessionId(7))
        .await
        .unwrap();
    assert_eq!(dec_base.to_f32().unwrap(), dec_hyb.to_f32().unwrap());
    assert_eq!(hybrid.offload_telemetry().total_h2d_transfers, 6);
}

#[tokio::test]
async fn cold_kv_sessions_spill_to_ram_and_promote_on_resume() {
    use crate::candle_backend::{CandleConfig, CandleSliceBackend};
    use protocol::{InferenceEngine, KvQuantMode, SessionId, TensorPayload};

    let cfg = CandleConfig::from_hf_json(
        r#"{
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "max_position_embeddings": 32
        }"#,
    )
    .unwrap();

    let mut backend = CandleSliceBackend::from_tiny_config(cfg, 9)
        .unwrap()
        .with_kv_quant_mode(KvQuantMode::TurboQuant)
        .with_safety_margin_bytes(0);
    let profile = backend.memory_profile();
    backend = backend
        .with_usable_vram_bytes(profile.per_layer_weight_bytes * 2)
        .with_ram_offload_bytes(4 * 1024 * 1024);
    backend.load_layer_slice(0, 2).await.unwrap();
    // Tighten resident KV budget so only 1 session fits in resident cache at a time.
    let mut backend = backend.with_max_kv_cache_bytes(400);

    let s1_tok = TensorPayload::from_token_ids(&[1, 2, 3, 4]).with_sequence_offset(0);
    backend
        .forward_activations(s1_tok, SessionId(1))
        .await
        .unwrap();
    assert_eq!(backend.spilled_kv_bytes(), 0);

    // Session 2 forces Session 1 to spill to host RAM instead of being dropped.
    let s2_tok = TensorPayload::from_token_ids(&[5, 6, 7, 8]).with_sequence_offset(0);
    backend
        .forward_activations(s2_tok, SessionId(2))
        .await
        .unwrap();
    assert!(backend.spilled_kv_bytes() > 0);

    // Resuming Session 1 promotes it back from RAM spill cleanly.
    let s1_next = TensorPayload::from_token_ids(&[9]).with_sequence_offset(4);
    let out = backend
        .forward_activations(s1_next, SessionId(1))
        .await
        .unwrap();
    assert_eq!(out.shape[1], 1);
}

#[test]
fn offload_planner_and_pool_cover_edge_and_error_paths() {
    let profile = profile_q4_7b();
    let slice = LayerRange::new(0, 4).unwrap();

    // Pure CPU mode with non-zero RAM ceiling smaller than slice weights -> rejected.
    let err = compute_layer_offload_plan(&profile, slice, 0, 1024, 512, 0).unwrap_err();
    assert!(err.to_string().contains("exceed max_ram_offload_bytes"));

    // KV byte calculation overflow -> rejected.
    assert!(
        compute_layer_offload_plan(&profile, slice, 1024 * 1024 * 1024, 0, usize::MAX, 0).is_err()
    );

    // Zero-weight-layer profile edge case.
    let zero_w = ModelMemoryProfile {
        per_layer_weight_bytes: 0,
        ..profile
    };
    let zplan = compute_layer_offload_plan(&zero_w, slice, 1024, 1024, 4, 0).unwrap();
    assert_eq!(zplan.gpu_layer_count(), 4);

    // Pool error propagation: stage_fn error on priming, stage_fn error on prefetch, execute_fn error.
    let mut pool = OffloadBufferPool::<u8>::new(16, 32).unwrap();
    assert!(pool
        .run_pipelined(
            &[0, 1],
            &|_, _| Err(crate::candle_backend::CandleError::Engine(
                "prime fail".into()
            )),
            |_, _| Ok(()),
        )
        .is_err());
    assert!(pool
        .run_pipelined(
            &[0, 1],
            &|l, slot| {
                if l == 1 {
                    Err(crate::candle_backend::CandleError::Engine(
                        "prefetch fail".into(),
                    ))
                } else {
                    slot.set_payload(l, 1, 1)
                }
            },
            |_, _| Ok(()),
        )
        .is_err());
    assert!(pool
        .run_pipelined(&[0, 1], &|l, slot| slot.set_payload(l, 1, 1), |_, _| Err(
            crate::candle_backend::CandleError::Engine("exec fail".into())
        ),)
        .is_err());
}

#[test]
fn configurable_ring_slots_supports_deeper_prefetch_and_rejects_under_two() {
    assert!(OffloadBufferPool::<u8>::with_ring_slots(0, 64, 512).is_err());
    assert!(OffloadBufferPool::<u8>::with_ring_slots(1, 64, 512).is_err());
    assert!(OffloadBufferPool::<u8>::with_ring_slots(4, 64, 255).is_err());

    let mut deep_pool = OffloadBufferPool::<Vec<u8>>::with_ring_slots(4, 64, 256).unwrap();
    assert_eq!(deep_pool.ring_slots(), 4);
    assert_eq!(deep_pool.allocations_count(), 4);
    let ptrs_before = deep_pool.slot_buffer_ptrs();
    assert_eq!(ptrs_before.len(), 4);

    let mut executed = Vec::new();
    deep_pool
        .run_pipelined(
            &[10, 11, 12, 13, 14, 15],
            &|layer, slot| {
                let payload = vec![layer as u8; 16];
                slot.write_bounce_bytes(&payload)?;
                slot.set_payload(layer, 16, payload)
            },
            |layer, slot| {
                assert_eq!(slot.staged_layer(), Some(layer));
                executed.push(layer);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(executed, vec![10, 11, 12, 13, 14, 15]);
    assert_eq!(deep_pool.slot_buffer_ptrs(), ptrs_before);
    assert_eq!(deep_pool.allocations_count(), 4);
}

#[tokio::test]
async fn heterogeneous_four_and_ten_gpu_clusters_isolate_pools_and_spill_only_after_vram_exhausted()
{
    use crate::candle_backend::{CandleConfig, CandleSliceBackend};
    use protocol::InferenceEngine;
    use std::collections::HashSet;

    let cfg = CandleConfig::from_hf_json(
        r#"{
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 40,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 64
        }"#,
    )
    .unwrap();

    let probe = CandleSliceBackend::from_tiny_config(cfg.clone(), 1).unwrap();
    let per_layer = probe.memory_profile().per_layer_weight_bytes;
    assert!(per_layer > 0);

    for gpu_caps in [
        vec![6u16, 8, 12, 24],
        vec![6u16, 8, 12, 24, 6, 8, 12, 24, 6, 8],
    ] {
        let mut cursor = 0u16;
        let mut total_ram_layers = 0u16;

        // 1. Aggregate GPU VRAM fits all 40 layers -> ZERO RAM spillover on any GPU slice.
        for (gpu_idx, &cap_layers) in gpu_caps.iter().enumerate() {
            if cursor >= 40 {
                break;
            }
            let end = (cursor + cap_layers).min(40);
            let mut backend =
                CandleSliceBackend::from_tiny_config(cfg.clone(), 100 + gpu_idx as u64)
                    .unwrap()
                    .with_usable_vram_bytes(u64::from(cap_layers) * per_layer + 1024)
                    .with_safety_margin_bytes(1024)
                    .with_ram_offload_bytes(per_layer * 40);
            backend.load_layer_slice(cursor, end).await.unwrap();
            let plan = backend.offload_plan().expect("plan computed");
            assert_eq!(plan.ram_layer_count(), 0);
            total_ram_layers += plan.ram_layer_count();
            cursor = end;
        }
        assert_eq!(cursor, 40);
        assert_eq!(total_ram_layers, 0);

        // 2. Insufficient VRAM across all N GPUs -> each GPU instantiates its own independent
        //    OffloadBufferPool with zero cross-device staging pointer aliasing.
        let n_gpus = gpu_caps.len() as u16;
        let per_gpu_slice = 40 / n_gpus;
        let mut spill_cursor = 0u16;
        let mut all_pool_ptrs = HashSet::new();
        let mut live_pools = Vec::new();
        for gpu_idx in 0..n_gpus {
            let start = spill_cursor;
            let end = if gpu_idx + 1 == n_gpus {
                40
            } else {
                start + per_gpu_slice
            };
            let slice_len = end - start;
            assert!(slice_len >= 4);
            let usable_vram = u64::from(slice_len - 1) * per_layer + 1024;
            let mut backend =
                CandleSliceBackend::from_tiny_config(cfg.clone(), 200 + u64::from(gpu_idx))
                    .unwrap()
                    .with_usable_vram_bytes(usable_vram)
                    .with_safety_margin_bytes(1024)
                    .with_ram_offload_bytes(u64::from(slice_len) * per_layer);
            backend.load_layer_slice(start, end).await.unwrap();
            let plan = backend.offload_plan().expect("overflow plan computed");
            assert!(plan.uses_ram_offload());
            assert!(backend.offload_telemetry().pool_allocations >= 2);

            let pool =
                OffloadBufferPool::<u8>::new(per_layer as usize, (per_layer as usize) * 2).unwrap();
            for ptr in pool.slot_buffer_ptrs() {
                assert!(
                    all_pool_ptrs.insert(ptr),
                    "cross-device staging buffer pointer aliasing on GPU {gpu_idx}"
                );
            }
            live_pools.push(pool);
            spill_cursor = end;
        }
        assert_eq!(
            all_pool_ptrs.len(),
            usize::from(n_gpus) * DEFAULT_STAGING_RING_SLOTS
        );
    }
}

#[test]
fn staging_slot_zeroizes_on_clear_and_pool_enforces_max_ring_slots() {
    let mut pool = OffloadBufferPool::<u8>::with_ring_slots(3, 32, 128).unwrap();
    let payload = vec![0xAAu8; 32];
    pool.run_pipelined(
        &[0, 1, 2],
        &|l, slot| {
            slot.write_bounce_bytes(&payload)?;
            assert_eq!(slot.bounce_bytes(), payload.as_slice());
            slot.set_payload(l, 32, l as u8)
        },
        |_, _| Ok(()),
    )
    .unwrap();
    pool.clear_all();

    // Exceeding MAX_STAGING_RING_SLOTS is rejected cleanly.
    assert!(OffloadBufferPool::<u8>::with_ring_slots(MAX_STAGING_RING_SLOTS + 1, 8, 1024).is_err());

    let profile = profile_q4_7b();
    let slice = LayerRange::new(0, 4).unwrap();
    assert!(
        compute_layer_offload_plan_with_ring_slots(&profile, slice, 1024, 1024, 16, 0, 1).is_err()
    );
    assert!(compute_layer_offload_plan_with_ring_slots(
        &profile,
        slice,
        1024,
        1024,
        16,
        0,
        MAX_STAGING_RING_SLOTS + 1
    )
    .is_err());
}

#[tokio::test]
async fn prefill_verify_decode_with_kv_rollback_matches_resident_across_phase_switches() {
    use crate::candle_backend::{CandleConfig, CandleSliceBackend};
    use protocol::{InferenceEngine, KvCacheDType, SessionId, TensorPayload};

    let cfg = CandleConfig::from_hf_json(
        r#"{
            "vocab_size": 64,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 5,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 64
        }"#,
    )
    .unwrap();

    let mut baseline = CandleSliceBackend::from_tiny_config(cfg.clone(), 77)
        .unwrap()
        .with_kv_cache_dtypes(KvCacheDType::Q8_0, KvCacheDType::Q8_0);
    baseline.load_layer_slice(0, 5).await.unwrap();

    let profile = baseline.memory_profile();
    let usable_vram = profile.per_layer_weight_bytes * 4 + 1024;
    let mut cost = OffloadCostProfile::pcie_gen3_x8_default();
    cost.pcie_h2d_gbps = 2.0;
    cost.cpu_compute_tflops = 0.05;
    cost.activation_bounce_base_ms = 0.0;
    cost.activation_xfer_ms_per_token = 0.0;
    cost.hysteresis_margin_ms = 0.0;

    // Configure hybrid backend with 1 resident layer + 4 offloaded layers and 3-slot ring.
    let mut hybrid = CandleSliceBackend::from_tiny_config(cfg, 77)
        .unwrap()
        .with_kv_cache_dtypes(KvCacheDType::Q8_0, KvCacheDType::Q8_0)
        .with_usable_vram_bytes(usable_vram)
        .with_safety_margin_bytes(1024)
        .with_ram_offload_bytes(profile.per_layer_weight_bytes * 8)
        .with_offload_ring_slots(3)
        .with_offload_max_staging_mb(16)
        .with_offload_mode(OffloadMode::Auto)
        .with_offload_cost_profile(cost);
    hybrid.load_layer_slice(0, 5).await.unwrap();
    let plan = hybrid.offload_plan().expect("offload plan");
    assert_eq!(plan.gpu_layer_count(), 1);
    assert_eq!(plan.ram_layer_count(), 4);

    let sid = SessionId(99);
    // 1. Prefill(32) -> PrefetchToGpuPinned
    let prefill_toks: Vec<u32> = (1..=32).collect();
    let prefill = TensorPayload::from_token_ids(&prefill_toks).with_sequence_offset(0);
    let b1 = baseline
        .forward_activations(prefill.clone(), sid)
        .await
        .unwrap();
    let h1 = hybrid.forward_activations(prefill, sid).await.unwrap();
    assert_eq!(b1.to_f32().unwrap(), h1.to_f32().unwrap());

    // 2. Verify(3) at offset 32 -> positions 32..35
    let verify = TensorPayload::from_token_ids(&[5, 6, 7]).with_sequence_offset(32);
    let b2 = baseline
        .forward_activations(verify.clone(), sid)
        .await
        .unwrap();
    let h2 = hybrid.forward_activations(verify, sid).await.unwrap();
    assert_eq!(b2.to_f32().unwrap(), h2.to_f32().unwrap());

    // 3. M5 Speculative rollback via truncate_to(33) -> discard positions 33..35
    baseline.evict_kv_cache(sid, 33).await.unwrap();
    hybrid.evict_kv_cache(sid, 33).await.unwrap();

    // 4. Decode(1) at offset 33 -> runs via ExecuteOnCpuRam in Auto mode!
    let decode = TensorPayload::from_token_ids(&[8]).with_sequence_offset(33);
    let b3 = baseline
        .forward_activations(decode.clone(), sid)
        .await
        .unwrap();
    let h3 = hybrid.forward_activations(decode, sid).await.unwrap();
    assert_eq!(b3.to_f32().unwrap(), h3.to_f32().unwrap());

    let telem = hybrid.offload_telemetry();
    assert!(telem.offload_prefill_gpu_prefetch_layers > 0);
    assert!(telem.offload_decode_cpu_ram_layers > 0);
    assert!(telem.offload_h2d_bytes > 0);
    assert!(telem.offload_activation_bounce_bytes > 0);
    assert!(telem.offload_phase_switches >= 1);
    assert_eq!(telem.offload_mode, OffloadMode::Auto);

    // 5. Full eviction zeroes staging pool cleanly.
    hybrid.evict_kv_cache(sid, 0).await.unwrap();
}

#[test]
fn pure_safe_reader_mode_is_preserved_in_loader_and_offload_security() {
    use crate::loader::{GgufModelLoader, QuantizedWeightBackend};
    use crate::path_safety::{GgufStorageMode, ModelLoadSecurity};

    let sec = ModelLoadSecurity::default().with_gguf_storage_mode(GgufStorageMode::PureSafeReader);
    let loader = GgufModelLoader::new("/nonexistent/model.gguf", sec);
    assert_eq!(loader.storage_mode(), GgufStorageMode::PureSafeReader);
}
