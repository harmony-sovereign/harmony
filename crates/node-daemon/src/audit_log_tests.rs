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
