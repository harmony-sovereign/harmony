use std::collections::HashSet;

use protocol::signing::jws::{JwsSigner, KeyResolver};
use protocol::signing::receipt::{
    compute_output_sha256_hex, hash_rag_chunk_blake3, sign_inference_receipt,
    verify_inference_receipt, EuAiActProvenance, InferenceReceipt, INFERENCE_RECEIPT_SCHEMA_V1,
};
use protocol::signing::SigningError;
use protocol::LayerRange;

use crate::network::jws_identity::{format_node_kid, parse_node_kid};
use crate::network::tests::{fast_cfg, start_with};

fn unique_temp_dir(label: &str) -> std::path::PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!("harmony-{label}-{}-{nanos}", std::process::id()))
}

fn build_receipt(peer_id: &str, output: &[u8]) -> InferenceReceipt {
    InferenceReceipt {
        schema_version: INFERENCE_RECEIPT_SCHEMA_V1.to_string(),
        model_ref: "meta-llama/Llama-3.1-8B@abc123".to_string(),
        weight_manifest_hash: "22".repeat(32),
        peer_ids: vec![peer_id.to_string()],
        layer_ranges: vec![LayerRange { start: 0, end: 32 }],
        quant_mode: "wire:f16,kv:f16".to_string(),
        speculative: false,
        rag_chunk_blake3: vec![hash_rag_chunk_blake3(b"chunk")],
        caller_tenant: None,
        task_id: "task-net-1".to_string(),
        parent_task_id: None,
        timestamp: 1_735_600_000_000,
        output_sha256: compute_output_sha256_hex(output),
        eu_ai_act_art50: Some(EuAiActProvenance::harmony_default()),
    }
}

#[test]
fn format_and_parse_node_kid_round_trip() {
    let peer_id = "ab".repeat(32);
    let kid = format_node_kid(&peer_id);
    assert_eq!(kid, format!("harmony:ed25519:{peer_id}"));
    assert_eq!(parse_node_kid(&kid), Some(peer_id.as_str()));
    assert_eq!(parse_node_kid("harmony:ed25519:"), None);
    assert_eq!(parse_node_kid("other:kid"), None);
}

#[tokio::test]
async fn control_plane_network_jws_signer_and_resolver_persist_across_restarts() {
    let dir = unique_temp_dir("jws-id-persist");
    let _ = std::fs::remove_dir_all(&dir);

    let mut cfg1 = fast_cfg();
    cfg1.transport.identity_dir = Some(dir.clone());
    let net1 = start_with(cfg1).await;
    let kid1 = net1.jws_kid();
    let signer1 = net1.jws_signer();
    assert_eq!(signer1.kid(), kid1);

    let output = b"sovereign inference output";
    let receipt = build_receipt(net1.local_peer_id(), output);
    let signed = sign_inference_receipt(&signer1, &receipt).expect("sign receipt");
    let resolved1 = verify_inference_receipt(&signed, output, &net1.key_resolver(), None)
        .expect("verify with net1 resolver");
    assert_eq!(resolved1.kid, kid1);
    assert_eq!(resolved1.verifying_key, signer1.verifying_key());
    net1.shutdown().await;

    let mut cfg2 = fast_cfg();
    cfg2.transport.identity_dir = Some(dir.clone());
    let net2 = start_with(cfg2).await;
    assert_eq!(
        net2.jws_kid(),
        kid1,
        "kid must remain stable across restart"
    );
    assert_eq!(
        net2.jws_signer().verifying_key(),
        signer1.verifying_key(),
        "verifying key must remain stable across restart"
    );
    verify_inference_receipt(&signed, output, &net2.key_resolver(), None)
        .expect("restarted node must verify receipt signed before restart");
    net2.shutdown().await;

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn revoking_peer_id_in_control_plane_network_fails_mesh_key_resolver_verification() {
    let net = start_with(fast_cfg()).await;
    let signer = net.jws_signer();
    let resolver = net.key_resolver();

    let output = b"revocation test output";
    let receipt = build_receipt(net.local_peer_id(), output);
    let signed = sign_inference_receipt(&signer, &receipt).expect("sign receipt");

    verify_inference_receipt(&signed, output, &resolver, None)
        .expect("should verify before revocation");

    let mut revoked = HashSet::new();
    revoked.insert(net.local_peer_id().clone());
    net.registry().set_revoked_peers(revoked);

    let err = verify_inference_receipt(&signed, output, &resolver, None).unwrap_err();
    assert_eq!(err, SigningError::RevokedKey(net.jws_kid()));

    net.shutdown().await;
}

#[tokio::test]
async fn mesh_key_resolver_supports_registered_peers_and_rejects_unknown_kids() {
    let net = start_with(fast_cfg()).await;
    let mut resolver = net.key_resolver();

    let unknown_err = resolver.resolve("harmony:ed25519:unknown").unwrap_err();
    assert_eq!(
        unknown_err,
        SigningError::UnknownKeyId("harmony:ed25519:unknown".to_string())
    );

    let peer2_id = "cd".repeat(32);
    let peer2_sk = ed25519_dalek::SigningKey::from_bytes(&[0x55; 32]);
    resolver.register_peer_key(peer2_id.clone(), peer2_sk.verifying_key());

    let resolved = resolver
        .resolve(&format_node_kid(&peer2_id))
        .expect("registered peer key should resolve");
    assert_eq!(resolved.verifying_key, peer2_sk.verifying_key());
    assert!(!resolved.revoked);

    net.shutdown().await;
}
