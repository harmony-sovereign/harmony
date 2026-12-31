//! Offline CLI verification for `InferenceReceipt` (`H-03`).

use clap::{ArgAction, ArgGroup, Args};
use protocol::signing::agent_card::verify_agent_card_raw_json;
use protocol::signing::jcs::{canonicalize_jcs, parse_json_no_duplicates};
use protocol::signing::jws::{KeyResolver, ResolvedVerifyingKey, StaticKeyResolver, VerifyingKey};
use protocol::signing::receipt::{verify_inference_receipt, SignedInferenceReceipt};
use protocol::signing::SigningError;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Arguments for `harmony verify-receipt`.
#[derive(Debug, Clone, Args)]
#[command(group(
    ArgGroup::new("output_source")
        .args(["output", "response_json"])
        .required(true)
        .multiple(false)
))]
#[command(group(
    ArgGroup::new("key_source")
        .args(["pubkey", "keyset"])
        .required(true)
        .multiple(false)
))]
pub struct VerifyReceiptArgs {
    /// Path to the JSON file containing the `SignedInferenceReceipt`.
    #[arg(long, value_name = "PATH")]
    pub receipt: PathBuf,

    /// Path to the raw canonical output bytes file.
    #[arg(long, value_name = "PATH")]
    pub output: Option<PathBuf>,

    /// Path to a `/v1/chat/completions`, `/v1/rag/query`, or `/v1/research/deep` JSON response file.
    #[arg(long, value_name = "PATH")]
    pub response_json: Option<PathBuf>,

    /// Ed25519 verifying key as 64-char hex or a path to a file containing it.
    #[arg(long, value_name = "HEX_OR_PATH")]
    pub pubkey: Option<String>,

    /// Path to a JSON keyset file mapping `kid` entries to Ed25519 verifying keys.
    #[arg(long, value_name = "PATH")]
    pub keyset: Option<PathBuf>,

    /// Emit a machine-readable JSON verification report.
    #[arg(long, action = ArgAction::SetTrue)]
    pub json: bool,
}

/// Structured verification report emitted by `verify-receipt`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyReceiptReport {
    /// Whether both signature and `output_sha256` verification succeeded.
    pub valid: bool,
    /// Receipt schema version when parsed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schema_version: Option<String>,
    /// Key identifier from the JWS protected header when resolved.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kid: Option<String>,
    /// Task identifier from the receipt when parsed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    /// Model reference from the receipt when parsed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_ref: Option<String>,
    /// Expected `output_sha256` hex digest from the receipt when parsed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_sha256: Option<String>,
    /// Machine-readable diagnostic reason code on failure.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Human-readable diagnostic error message on failure.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

struct VerifyFailure {
    reason: &'static str,
    message: String,
}

impl VerifyFailure {
    fn new(reason: &'static str, message: impl Into<String>) -> Self {
        Self {
            reason,
            message: message.into(),
        }
    }
}

struct SinglePubkeyResolver {
    verifying_key: VerifyingKey,
}

impl KeyResolver for SinglePubkeyResolver {
    fn resolve(&self, kid: &str) -> Result<ResolvedVerifyingKey, SigningError> {
        Ok(ResolvedVerifyingKey {
            kid: kid.to_string(),
            verifying_key: self.verifying_key,
            peer_id: None,
            revoked: false,
            not_after_ms: None,
        })
    }
}

#[derive(Debug, Deserialize)]
struct KeysetEntry {
    kid: String,
    #[serde(alias = "public_key_hex", alias = "verifying_key")]
    verifying_key_hex: String,
    #[serde(default)]
    peer_id: Option<String>,
    #[serde(default)]
    revoked: bool,
    #[serde(default)]
    not_after_ms: Option<u64>,
}

fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_verifying_key_hex(hex_str: &str) -> Result<VerifyingKey, VerifyFailure> {
    let trimmed = hex_str.trim();
    let bytes = trimmed.as_bytes();
    if bytes.len() != 64 {
        return Err(VerifyFailure::new(
            "invalid_pubkey",
            format!(
                "expected 64-char hex Ed25519 public key, got {} chars",
                bytes.len()
            ),
        ));
    }
    let mut raw = [0u8; 32];
    let (chunks, _) = bytes.as_chunks::<2>();
    for (i, chunk) in chunks.iter().enumerate() {
        let hi = decode_hex_nibble(chunk[0]).ok_or_else(|| {
            VerifyFailure::new("invalid_pubkey", "public key contains non-hex characters")
        })?;
        let lo = decode_hex_nibble(chunk[1]).ok_or_else(|| {
            VerifyFailure::new("invalid_pubkey", "public key contains non-hex characters")
        })?;
        raw[i] = (hi << 4) | lo;
    }
    VerifyingKey::from_bytes(&raw).map_err(|e| {
        VerifyFailure::new(
            "invalid_pubkey",
            format!("invalid Ed25519 verifying key: {e}"),
        )
    })
}

fn resolve_pubkey_input(input: &str) -> Result<VerifyingKey, VerifyFailure> {
    let path = Path::new(input);
    if path.is_file() {
        let content = std::fs::read_to_string(path).map_err(|e| {
            VerifyFailure::new(
                "io_error",
                format!("failed to read pubkey file {}: {e}", path.display()),
            )
        })?;
        parse_verifying_key_hex(&content)
    } else {
        parse_verifying_key_hex(input)
    }
}

fn load_keyset_resolver(path: &Path) -> Result<StaticKeyResolver, VerifyFailure> {
    let raw = std::fs::read(path).map_err(|e| {
        VerifyFailure::new(
            "io_error",
            format!("failed to read keyset {}: {e}", path.display()),
        )
    })?;
    let val = parse_json_no_duplicates(&raw)
        .map_err(|e| VerifyFailure::new("invalid_keyset", format!("invalid keyset JSON: {e}")))?;
    let mut resolver = StaticKeyResolver::new();
    let entries_val = match &val {
        Value::Object(map) => {
            if let Some(keys) = map.get("keys") {
                keys.clone()
            } else {
                for (kid, hex_val) in map {
                    let hex_str = hex_val.as_str().ok_or_else(|| {
                        VerifyFailure::new(
                            "invalid_keyset",
                            format!("keyset entry '{kid}' must be a hex string"),
                        )
                    })?;
                    let vk = parse_verifying_key_hex(hex_str)?;
                    resolver.insert(ResolvedVerifyingKey {
                        kid: kid.clone(),
                        verifying_key: vk,
                        peer_id: None,
                        revoked: false,
                        not_after_ms: None,
                    });
                }
                return Ok(resolver);
            }
        }
        Value::Array(_) => val,
        _ => {
            return Err(VerifyFailure::new(
                "invalid_keyset",
                "keyset JSON must be an object or array",
            ))
        }
    };

    let entries: Vec<KeysetEntry> = serde_json::from_value(entries_val).map_err(|e| {
        VerifyFailure::new("invalid_keyset", format!("invalid keyset entries: {e}"))
    })?;
    for entry in entries {
        let vk = parse_verifying_key_hex(&entry.verifying_key_hex)?;
        resolver.insert(ResolvedVerifyingKey {
            kid: entry.kid,
            verifying_key: vk,
            peer_id: entry.peer_id,
            revoked: entry.revoked,
            not_after_ms: entry.not_after_ms,
        });
    }
    Ok(resolver)
}

fn extract_output_bytes(args: &VerifyReceiptArgs) -> Result<Vec<u8>, VerifyFailure> {
    if let Some(ref output_path) = args.output {
        return std::fs::read(output_path).map_err(|e| {
            VerifyFailure::new(
                "io_error",
                format!("failed to read output file {}: {e}", output_path.display()),
            )
        });
    }

    let resp_path = args.response_json.as_ref().ok_or_else(|| {
        VerifyFailure::new(
            "missing_output",
            "either --output or --response-json is required",
        )
    })?;
    let raw = std::fs::read(resp_path).map_err(|e| {
        VerifyFailure::new(
            "io_error",
            format!("failed to read response JSON {}: {e}", resp_path.display()),
        )
    })?;
    let val: Value = serde_json::from_slice(&raw).map_err(|e| {
        VerifyFailure::new(
            "invalid_response_json",
            format!("failed to parse response JSON: {e}"),
        )
    })?;

    if let Some(msg) = val
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c0| c0.get("message"))
    {
        let clean_content = msg
            .get("content")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty());
        let calls = msg
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .filter(|a| !a.is_empty());
        return match (clean_content, calls) {
            (None, Some(tc)) => jcs_value(&Value::Array(tc.clone())),
            (Some(text), Some(tc)) => jcs_value(&json!({ "content": text, "tool_calls": tc })),
            (Some(text), None) => Ok(text.as_bytes().to_vec()),
            (None, None) => Ok(Vec::new()),
        };
    }

    if let Some(answer) = val.get("answer").and_then(|v| v.as_str()) {
        return Ok(answer.as_bytes().to_vec());
    }

    Err(VerifyFailure::new(
        "invalid_response_json",
        "response JSON contains neither choices[0].message nor answer",
    ))
}

fn jcs_value(val: &Value) -> Result<Vec<u8>, VerifyFailure> {
    canonicalize_jcs(val).map_err(|e| VerifyFailure::new("invalid_response_json", e.to_string()))
}

fn signing_error_reason(err: &SigningError) -> &'static str {
    match err {
        SigningError::OutputHashMismatch => "output_hash_mismatch",
        SigningError::SignatureVerificationFailed => "signature_verification_failed",
        SigningError::UnknownKeyId(_) => "unknown_key_id",
        SigningError::RevokedKey(_) => "revoked_key",
        SigningError::ExpiredKey(_) => "expired_key",
        SigningError::InvalidSchemaVersion(_) => "invalid_schema_version",
        SigningError::InvalidOutputSha256(_) => "invalid_output_sha256",
        SigningError::InvalidRagChunkDigest(_) => "invalid_rag_chunk_digest",
        SigningError::DuplicateJsonKey(_) => "duplicate_json_key",
        SigningError::InvalidBase64Url(_) => "invalid_base64url",
        SigningError::InvalidHeader(_) => "invalid_header",
        SigningError::UnsupportedAlgorithm(_) => "unsupported_algorithm",
        SigningError::InvalidSignatureLength(_) => "invalid_signature_length",
        SigningError::JcsNonFiniteNumber | SigningError::JsonSerialize(_) => "invalid_json",
    }
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn write_report(
    report: &VerifyReceiptReport,
    json_mode: bool,
    out: &mut dyn Write,
) -> anyhow::Result<()> {
    if json_mode {
        serde_json::to_writer(&mut *out, report)?;
        writeln!(out)?;
    } else if report.valid {
        writeln!(
            out,
            "VERIFIED: receipt signature and output_sha256 are valid (kid={}, task_id={}, model={})",
            report.kid.as_deref().unwrap_or("<unknown>"),
            report.task_id.as_deref().unwrap_or("<unknown>"),
            report.model_ref.as_deref().unwrap_or("<unknown>")
        )?;
    } else {
        writeln!(
            out,
            "FAILED [{}]: {}",
            report.reason.as_deref().unwrap_or("verification_failed"),
            report.error.as_deref().unwrap_or("unknown error")
        )?;
    }
    Ok(())
}

fn run_verify_inner(args: &VerifyReceiptArgs) -> Result<VerifyReceiptReport, VerifyFailure> {
    let raw_receipt = std::fs::read(&args.receipt).map_err(|e| {
        VerifyFailure::new(
            "io_error",
            format!("failed to read receipt {}: {e}", args.receipt.display()),
        )
    })?;
    let receipt_val = parse_json_no_duplicates(&raw_receipt)
        .map_err(|e| VerifyFailure::new("invalid_receipt", format!("invalid receipt JSON: {e}")))?;
    let signed: SignedInferenceReceipt = serde_json::from_value(receipt_val).map_err(|e| {
        VerifyFailure::new(
            "invalid_receipt",
            format!("malformed SignedInferenceReceipt: {e}"),
        )
    })?;

    let output_bytes = extract_output_bytes(args)?;

    let resolved = if let Some(ref pubkey_arg) = args.pubkey {
        let vk = resolve_pubkey_input(pubkey_arg)?;
        let resolver = SinglePubkeyResolver { verifying_key: vk };
        verify_inference_receipt(&signed, &output_bytes, &resolver, Some(unix_now_ms()))
    } else if let Some(ref keyset_path) = args.keyset {
        let resolver = load_keyset_resolver(keyset_path)?;
        verify_inference_receipt(&signed, &output_bytes, &resolver, Some(unix_now_ms()))
    } else {
        return Err(VerifyFailure::new(
            "missing_key",
            "either --pubkey or --keyset is required",
        ));
    };

    match resolved {
        Ok(key) => Ok(VerifyReceiptReport {
            valid: true,
            schema_version: Some(signed.receipt.schema_version),
            kid: Some(key.kid),
            task_id: Some(signed.receipt.task_id),
            model_ref: Some(signed.receipt.model_ref),
            output_sha256: Some(signed.receipt.output_sha256),
            reason: None,
            error: None,
        }),
        Err(err) => Err(VerifyFailure::new(
            signing_error_reason(&err),
            err.to_string(),
        )),
    }
}

/// Execute `harmony verify-receipt` completely offline and write output to `out`.
pub fn run_verify_receipt_command(
    args: &VerifyReceiptArgs,
    out: &mut dyn Write,
) -> anyhow::Result<VerifyReceiptReport> {
    match run_verify_inner(args) {
        Ok(report) => {
            write_report(&report, args.json, out)?;
            Ok(report)
        }
        Err(failure) => {
            let report = VerifyReceiptReport {
                valid: false,
                schema_version: None,
                kid: None,
                task_id: None,
                model_ref: None,
                output_sha256: None,
                reason: Some(failure.reason.to_string()),
                error: Some(failure.message.clone()),
            };
            let _ = write_report(&report, args.json, out);
            anyhow::bail!("[{}] {}", failure.reason, failure.message)
        }
    }
}

/// Arguments for `harmony verify-card`.
#[derive(Debug, Clone, Args)]
#[command(group(
    ArgGroup::new("card_key_source")
        .args(["pubkey", "keyset"])
        .required(true)
        .multiple(false)
))]
pub struct VerifyCardArgs {
    /// Path to the JSON file containing the signed A2A v1.0 `AgentCard`.
    #[arg(long, value_name = "PATH")]
    pub card: PathBuf,

    /// Ed25519 verifying key as 64-char hex or a path to a file containing it.
    #[arg(long, value_name = "HEX_OR_PATH")]
    pub pubkey: Option<String>,

    /// Path to a JSON keyset file mapping `kid` entries to Ed25519 verifying keys.
    #[arg(long, value_name = "PATH")]
    pub keyset: Option<PathBuf>,

    /// Emit a machine-readable JSON verification report.
    #[arg(long, action = ArgAction::SetTrue)]
    pub json: bool,
}

/// Structured verification report emitted by `verify-card`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyCardReport {
    /// Whether the `AgentCard` schema and JWS signature verification succeeded.
    pub valid: bool,
    /// Card `name` when parsed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Card `version` when parsed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Key identifier from the JWS protected header when resolved.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kid: Option<String>,
    /// Supported protocol bindings advertised by the card.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interfaces: Vec<String>,
    /// Machine-readable diagnostic reason code on failure.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Human-readable diagnostic error message on failure.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

fn write_card_report(
    report: &VerifyCardReport,
    json_mode: bool,
    out: &mut dyn Write,
) -> anyhow::Result<()> {
    if json_mode {
        serde_json::to_writer(&mut *out, report)?;
        writeln!(out)?;
    } else if report.valid {
        writeln!(
            out,
            "VERIFIED: AgentCard signature is valid (kid={}, name={}, version={})",
            report.kid.as_deref().unwrap_or("<unknown>"),
            report.name.as_deref().unwrap_or("<unknown>"),
            report.version.as_deref().unwrap_or("<unknown>")
        )?;
    } else {
        writeln!(
            out,
            "FAILED [{}]: {}",
            report.reason.as_deref().unwrap_or("verification_failed"),
            report.error.as_deref().unwrap_or("unknown error")
        )?;
    }
    Ok(())
}

fn run_verify_card_inner(args: &VerifyCardArgs) -> Result<VerifyCardReport, VerifyFailure> {
    let raw_card = std::fs::read(&args.card).map_err(|e| {
        VerifyFailure::new(
            "io_error",
            format!("failed to read card {}: {e}", args.card.display()),
        )
    })?;

    let resolved = if let Some(ref pubkey_arg) = args.pubkey {
        let vk = resolve_pubkey_input(pubkey_arg)?;
        let resolver = SinglePubkeyResolver { verifying_key: vk };
        verify_agent_card_raw_json(&raw_card, &resolver, Some(unix_now_ms()))
    } else if let Some(ref keyset_path) = args.keyset {
        let resolver = load_keyset_resolver(keyset_path)?;
        verify_agent_card_raw_json(&raw_card, &resolver, Some(unix_now_ms()))
    } else {
        return Err(VerifyFailure::new(
            "missing_key",
            "either --pubkey or --keyset is required",
        ));
    };

    match resolved {
        Ok((card, key)) => Ok(VerifyCardReport {
            valid: true,
            name: Some(card.name),
            version: Some(card.version),
            kid: Some(key.kid),
            interfaces: card
                .supported_interfaces
                .into_iter()
                .map(|i| i.protocol_binding)
                .collect(),
            reason: None,
            error: None,
        }),
        Err(err) => Err(VerifyFailure::new(
            signing_error_reason(&err),
            err.to_string(),
        )),
    }
}

/// Execute `harmony verify-card` completely offline and write output to `out`.
pub fn run_verify_card_command(
    args: &VerifyCardArgs,
    out: &mut dyn Write,
) -> anyhow::Result<VerifyCardReport> {
    match run_verify_card_inner(args) {
        Ok(report) => {
            write_card_report(&report, args.json, out)?;
            Ok(report)
        }
        Err(failure) => {
            let report = VerifyCardReport {
                valid: false,
                name: None,
                version: None,
                kid: None,
                interfaces: Vec::new(),
                reason: Some(failure.reason.to_string()),
                error: Some(failure.message.clone()),
            };
            let _ = write_card_report(&report, args.json, out);
            anyhow::bail!("[{}] {}", failure.reason, failure.message)
        }
    }
}

#[cfg(test)]
#[path = "verify_cmd_tests.rs"]
mod tests;
