//! Append-only canonical JSONL audit log for Ed25519-signed [`WorkReceipt`]
//! entries emitted when `--audit-log-path` is configured.

use protocol::WorkReceipt;
use serde::Serialize;
use std::path::PathBuf;
use tokio::io::AsyncWriteExt;
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;
use tracing::warn;

#[derive(Debug, Clone, Serialize)]
struct AuditReceiptLine {
    peer_id: String,
    session_id: u64,
    layer_start: u16,
    layer_end: u16,
    verified_tokens: u32,
    timestamp_ms: u64,
    signature_hex: String,
    verifying_key_hex: String,
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Serialize a signed [`WorkReceipt`] and its Ed25519 verifying key into a
/// canonical JSONL line suitable for offline signature auditing.
pub fn format_receipt_line(
    receipt: &WorkReceipt,
    verifying_key_hex: &str,
) -> Result<String, serde_json::Error> {
    let line = AuditReceiptLine {
        peer_id: receipt.peer_id.clone(),
        session_id: receipt.session_id.0,
        layer_start: receipt.layer_range.start,
        layer_end: receipt.layer_range.end,
        verified_tokens: receipt.verified_tokens,
        timestamp_ms: receipt.timestamp_ms,
        signature_hex: hex_encode(&receipt.signature),
        verifying_key_hex: verifying_key_hex.to_string(),
    };
    serde_json::to_string(&line)
}

pub fn spawn_work_receipt_audit_log(
    path: PathBuf,
    mut rx: mpsc::UnboundedReceiver<WorkReceipt>,
    verifying_key_hex: String,
    mut shutdown: watch::Receiver<bool>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let open_path = path.clone();
        let file =
            tokio::task::spawn_blocking(move || control_plane::open_secret_append_file(&open_path))
                .await;
        let std_file = match file {
            Ok(Ok(f)) => f,
            Ok(Err(e)) => {
                warn!(path = %path.display(), error = %e, "audit log disabled: could not open restricted file");
                return;
            }
            Err(e) => {
                warn!(path = %path.display(), error = %e, "audit log disabled: file open task failed");
                return;
            }
        };
        let mut file = tokio::fs::File::from_std(std_file);

        loop {
            tokio::select! {
                _ = shutdown.changed() => return,
                maybe = rx.recv() => {
                    let Some(receipt) = maybe else {
                        return;
                    };
                    let line = match format_receipt_line(&receipt, &verifying_key_hex) {
                        Ok(line) => line,
                        Err(e) => {
                            warn!(error = %e, "skipping audit receipt: cannot serialize JSON line");
                            continue;
                        }
                    };
                    if let Err(e) = file.write_all(line.as_bytes()).await {
                        warn!(path = %path.display(), error = %e, "audit log write failed");
                        continue;
                    }
                    if let Err(e) = file.write_all(b"\n").await {
                        warn!(path = %path.display(), error = %e, "audit log newline write failed");
                        continue;
                    }
                    if let Err(e) = file.flush().await {
                        warn!(path = %path.display(), error = %e, "audit log flush failed");
                    }
                }
            }
        }
    })
}

#[cfg(test)]
#[path = "audit_log_tests.rs"]
mod tests;
