//! Append-only canonical JSONL audit log for Ed25519-signed [`WorkReceipt`]
//! entries emitted when `--audit-log-path` is configured.

use protocol::WorkReceipt;
use serde::Serialize;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tokio::io::AsyncWriteExt;
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;
use tracing::warn;

/// Optional per-round wire-quantization, compute, and network attribution attached to
/// an [`AuditReceiptLine`] without altering [`WorkReceipt::signing_payload`].
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct AuditAttribution {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wire_quant: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wire_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compute_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub network_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stage_hops: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cross_host_hops: Option<usize>,
}

/// Thread-safe sidecar store mapping `(peer_id, session_id)` to the latest [`AuditAttribution`]
/// so [`SwarmClient`] can enrich JSONL audit lines without mutating [`WorkReceipt`].
#[derive(Clone, Default)]
pub struct AuditAttributionStore {
    inner: Arc<Mutex<HashMap<(String, u64), AuditAttribution>>>,
}

impl std::fmt::Debug for AuditAttributionStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuditAttributionStore").finish()
    }
}

impl AuditAttributionStore {
    pub fn record(&self, peer_id: &str, session_id: u64, attribution: AuditAttribution) {
        if let Ok(mut map) = self.inner.lock() {
            if map.len() > 4096 {
                map.clear();
            }
            map.insert((peer_id.to_string(), session_id), attribution);
        }
    }

    pub fn take(&self, peer_id: &str, session_id: u64) -> Option<AuditAttribution> {
        self.inner
            .lock()
            .ok()
            .and_then(|mut map| map.remove(&(peer_id.to_string(), session_id)))
    }
}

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
    #[serde(flatten)]
    attribution: AuditAttribution,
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
    format_receipt_line_with_attribution(receipt, verifying_key_hex, &AuditAttribution::default())
}

/// Serialize a signed [`WorkReceipt`], its Ed25519 verifying key, and optional
/// pipeline attribution metadata into a canonical JSONL line.
pub fn format_receipt_line_with_attribution(
    receipt: &WorkReceipt,
    verifying_key_hex: &str,
    attribution: &AuditAttribution,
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
        attribution: attribution.clone(),
    };
    serde_json::to_string(&line)
}

pub fn spawn_work_receipt_audit_log(
    path: PathBuf,
    rx: mpsc::UnboundedReceiver<WorkReceipt>,
    verifying_key_hex: String,
    shutdown: watch::Receiver<bool>,
) -> JoinHandle<()> {
    spawn_work_receipt_audit_log_with_attribution(path, rx, verifying_key_hex, shutdown, None)
}

pub fn spawn_work_receipt_audit_log_with_attribution(
    path: PathBuf,
    mut rx: mpsc::UnboundedReceiver<WorkReceipt>,
    verifying_key_hex: String,
    mut shutdown: watch::Receiver<bool>,
    attribution_store: Option<AuditAttributionStore>,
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
                    let attribution = attribution_store
                        .as_ref()
                        .and_then(|store| store.take(&receipt.peer_id, receipt.session_id.0))
                        .unwrap_or_default();
                    let line = match format_receipt_line_with_attribution(&receipt, &verifying_key_hex, &attribution) {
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
