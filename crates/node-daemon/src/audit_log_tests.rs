use super::*;
use ed25519_dalek::SigningKey;
use protocol::{LayerRange, SessionId};

#[test]
fn format_receipt_line_emits_canonical_json_and_verifies_signature() {
    let signing_key = SigningKey::from_bytes(&[9u8; 32]);
    let verifying_key = signing_key.verifying_key();
    let mut receipt = WorkReceipt::unsigned(
        "peer-audit-1".to_string(),
        SessionId(42),
        LayerRange { start: 0, end: 16 },
        17,
        1_700_000_000_000,
    );
    receipt.sign(&signing_key);
    assert!(receipt.verify(&verifying_key));

    let vk_hex = hex_encode(&verifying_key.to_bytes());
    let line = format_receipt_line(&receipt, &vk_hex).expect("serialize audit line");
    let v: serde_json::Value = serde_json::from_str(&line).expect("valid JSON line");
    assert_eq!(v["peer_id"], "peer-audit-1");
    assert_eq!(v["session_id"], 42);
    assert_eq!(v["layer_start"], 0);
    assert_eq!(v["layer_end"], 16);
    assert_eq!(v["verified_tokens"], 17);
    assert_eq!(v["timestamp_ms"], 1_700_000_000_000u64);
    assert_eq!(v["verifying_key_hex"], vk_hex);
    assert_eq!(v["signature_hex"], hex_encode(&receipt.signature));
}

#[tokio::test]
async fn spawn_work_receipt_audit_log_appends_jsonl_lines() {
    let dir = std::env::temp_dir().join(format!("harmony-audit-log-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let log_path = dir.join("nested").join("receipts.jsonl");

    let signing_key = SigningKey::from_bytes(&[3u8; 32]);
    let verifying_key = signing_key.verifying_key();
    let vk_hex = hex_encode(&verifying_key.to_bytes());
    let mut receipt = WorkReceipt::unsigned(
        "peer-audit-2".to_string(),
        SessionId(7),
        LayerRange { start: 8, end: 16 },
        5,
        1_700_000_000_123,
    );
    receipt.sign(&signing_key);

    let (tx, rx) = mpsc::unbounded_channel();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let handle = spawn_work_receipt_audit_log(log_path.clone(), rx, vk_hex.clone(), shutdown_rx);
    tx.send(receipt).unwrap();
    drop(tx);
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), handle).await;
    let _ = shutdown_tx.send(true);

    let text = std::fs::read_to_string(&log_path).expect("audit log written");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 1);
    let v: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(v["peer_id"], "peer-audit-2");
    assert_eq!(v["verifying_key_hex"], vk_hex);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&log_path)
            .expect("audit log metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "audit log must have 0600 permissions");
    }

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn audit_log_preserves_exact_golden_vector_jsonl_and_appends_optional_wire_quant_attribution() {
    let signing_key = SigningKey::from_bytes(&[9u8; 32]);
    let verifying_key = signing_key.verifying_key();
    let mut receipt = WorkReceipt::unsigned(
        "peer-audit-1".to_string(),
        SessionId(42),
        LayerRange { start: 0, end: 16 },
        17,
        1_700_000_000_000,
    );
    receipt.sign(&signing_key);
    let payload_before = receipt.signing_payload();

    let vk_hex = hex_encode(&verifying_key.to_bytes());
    let base_line = format_receipt_line(&receipt, &vk_hex).expect("base line");
    let default_attr_line =
        format_receipt_line_with_attribution(&receipt, &vk_hex, &AuditAttribution::default())
            .expect("default attribution line");
    assert_eq!(
        base_line, default_attr_line,
        "omitted optional attribution fields must keep JSONL byte-identical"
    );

    let attr = AuditAttribution {
        wire_quant: Some("aswt-int8".to_string()),
        wire_bytes: Some(2048),
        compute_ms: Some(12.5),
        network_ms: Some(1.75),
        stage_hops: Some(2),
        cross_host_hops: Some(1),
    };
    let enriched_line =
        format_receipt_line_with_attribution(&receipt, &vk_hex, &attr).expect("enriched line");
    let v: serde_json::Value = serde_json::from_str(&enriched_line).expect("valid JSON");
    assert_eq!(v["wire_quant"], "aswt-int8");
    assert_eq!(v["wire_bytes"], 2048);
    assert_eq!(v["compute_ms"], 12.5);
    assert_eq!(v["network_ms"], 1.75);
    assert_eq!(v["stage_hops"], 2);
    assert_eq!(v["cross_host_hops"], 1);
    assert_eq!(receipt.signing_payload(), payload_before);
}

#[tokio::test]
async fn spawn_work_receipt_audit_log_with_attribution_enriches_jsonl_lines() {
    let dir = std::env::temp_dir().join(format!("harmony-audit-attr-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let log_path = dir.join("receipts.jsonl");

    let store = AuditAttributionStore::default();
    assert!(format!("{store:?}").contains("AuditAttributionStore"));
    for i in 0..4100u64 {
        store.record("overflow", i, AuditAttribution::default());
    }
    store.record(
        "peer-attr-1",
        99,
        AuditAttribution {
            wire_quant: Some("aswt-int8".to_string()),
            wire_bytes: Some(512),
            compute_ms: Some(4.25),
            network_ms: Some(0.75),
            stage_hops: Some(2),
            cross_host_hops: Some(1),
        },
    );

    let signing_key = SigningKey::from_bytes(&[5u8; 32]);
    let verifying_key = signing_key.verifying_key();
    let vk_hex = hex_encode(&verifying_key.to_bytes());
    let mut receipt = WorkReceipt::unsigned(
        "peer-attr-1".to_string(),
        SessionId(99),
        LayerRange { start: 12, end: 28 },
        3,
        1_700_000_000_555,
    );
    receipt.sign(&signing_key);

    let (tx, rx) = mpsc::unbounded_channel();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let handle = spawn_work_receipt_audit_log_with_attribution(
        log_path.clone(),
        rx,
        vk_hex,
        shutdown_rx,
        Some(store.clone()),
    );
    tx.send(receipt).unwrap();
    drop(tx);
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), handle).await;
    let _ = shutdown_tx.send(true);

    let text = std::fs::read_to_string(&log_path).expect("audit log written");
    let v: serde_json::Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
    assert_eq!(v["peer_id"], "peer-attr-1");
    assert_eq!(v["wire_quant"], "aswt-int8");
    assert_eq!(v["wire_bytes"], 512);
    assert_eq!(v["stage_hops"], 2);
    assert_eq!(v["cross_host_hops"], 1);
    assert!(store.take("peer-attr-1", 99).is_none());

    let _ = std::fs::remove_dir_all(dir);
}
