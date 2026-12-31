use super::*;
use crate::cli::{CliArgs, CliCommand};
use clap::Parser;
use ed25519_dalek::SigningKey;
use protocol::signing::jcs::canonicalize_jcs;
use protocol::signing::jws::Ed25519JwsSigner;
use protocol::signing::receipt::{
    compute_output_sha256_hex, hash_rag_chunk_blake3, sign_inference_receipt, EuAiActProvenance,
    InferenceReceipt, INFERENCE_RECEIPT_SCHEMA_V1,
};
use protocol::LayerRange;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> std::io::Result<Self> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "harmony_verify_cmd_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn encode_lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn test_signer(seed_byte: u8, kid: &str) -> (Ed25519JwsSigner, String) {
    let sk = SigningKey::from_bytes(&[seed_byte; 32]);
    let vk_hex = encode_lower_hex(sk.verifying_key().as_bytes());
    (Ed25519JwsSigner::new(kid, sk), vk_hex)
}

fn sample_receipt(
    output_bytes: &[u8],
    rag_chunks: Vec<String>,
    eu_ai_act: bool,
) -> InferenceReceipt {
    InferenceReceipt {
        schema_version: INFERENCE_RECEIPT_SCHEMA_V1.to_string(),
        model_ref: "meta-llama/Llama-3.1-8B@0123456789abcdef0123456789abcdef01234567".to_string(),
        weight_manifest_hash: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            .to_string(),
        peer_ids: vec![
            "0101010101010101010101010101010101010101010101010101010101010101".to_string(),
        ],
        layer_ranges: vec![LayerRange { start: 0, end: 32 }],
        quant_mode: "wire:f16,kv:f16".to_string(),
        speculative: false,
        rag_chunk_blake3: rag_chunks,
        caller_tenant: Some("tenant-alpha".to_string()),
        task_id: "task-001".to_string(),
        parent_task_id: None,
        timestamp: 1_767_139_200_000,
        output_sha256: compute_output_sha256_hex(output_bytes),
        eu_ai_act_art50: eu_ai_act.then(EuAiActProvenance::harmony_default),
    }
}

#[test]
fn cli_parses_verify_receipt_with_pubkey_and_output() {
    let args = CliArgs::try_parse_from([
        "harmony",
        "verify-receipt",
        "--receipt",
        "/tmp/r.json",
        "--output",
        "/tmp/out.txt",
        "--pubkey",
        "2152f8d19b791d24453242e15f2eab6cb7cffa7b6a5ed30097960e069881db12",
        "--json",
    ])
    .expect("should parse verify-receipt");

    match args.command {
        Some(CliCommand::VerifyReceipt(vr)) => {
            assert_eq!(vr.receipt, PathBuf::from("/tmp/r.json"));
            assert_eq!(vr.output, Some(PathBuf::from("/tmp/out.txt")));
            assert!(vr.response_json.is_none());
            assert!(vr.pubkey.is_some());
            assert!(vr.keyset.is_none());
            assert!(vr.json);
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn verify_standalone_receipt_and_output_file_succeeds() {
    let dir = TempDir::new().unwrap();
    let output_text = "Sovereign inference complete.";
    let (signer, vk_hex) = test_signer(0x42, "harmony:ed25519:node-alpha");
    let receipt = sample_receipt(output_text.as_bytes(), vec![], false);
    let signed = sign_inference_receipt(&signer, &receipt).unwrap();

    let receipt_path = dir.path().join("receipt.json");
    let output_path = dir.path().join("output.txt");
    let pubkey_path = dir.path().join("node.pub");
    std::fs::write(&receipt_path, serde_json::to_vec_pretty(&signed).unwrap()).unwrap();
    std::fs::write(&output_path, output_text.as_bytes()).unwrap();
    std::fs::write(&pubkey_path, format!("{vk_hex}\n")).unwrap();

    let mut out = Vec::new();
    let report = run_verify_receipt_command(
        &VerifyReceiptArgs {
            receipt: receipt_path.clone(),
            output: Some(output_path.clone()),
            response_json: None,
            pubkey: Some(vk_hex),
            keyset: None,
            json: true,
        },
        &mut out,
    )
    .expect("hex pubkey verification should succeed");
    assert!(report.valid);
    assert_eq!(report.kid.as_deref(), Some("harmony:ed25519:node-alpha"));
    let parsed: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(parsed["valid"], Value::Bool(true));

    let mut out2 = Vec::new();
    let report2 = run_verify_receipt_command(
        &VerifyReceiptArgs {
            receipt: receipt_path,
            output: Some(output_path),
            response_json: None,
            pubkey: Some(pubkey_path.to_string_lossy().into_owned()),
            keyset: None,
            json: false,
        },
        &mut out2,
    )
    .expect("file pubkey verification should succeed");
    assert!(report2.valid);
    let text = String::from_utf8(out2).unwrap();
    assert!(text.contains("VERIFIED"));
}

#[test]
fn verify_chat_completion_and_rag_response_json_succeeds() {
    let dir = TempDir::new().unwrap();
    let kid = "harmony:ed25519:node-alpha";
    let (signer, vk_hex) = test_signer(0x42, kid);

    let keyset_path = dir.path().join("keyset.json");
    std::fs::write(
        &keyset_path,
        serde_json::to_vec_pretty(&json!({
            "keys": [{ "kid": kid, "verifying_key_hex": vk_hex }]
        }))
        .unwrap(),
    )
    .unwrap();

    // 1. Chat text response
    let chat_text_resp = json!({
        "id": "chatcmpl-1",
        "choices": [{ "index": 0, "message": { "role": "assistant", "content": "Hello world" } }]
    });
    let signed_text =
        sign_inference_receipt(&signer, &sample_receipt(b"Hello world", vec![], false)).unwrap();
    let r1 = dir.path().join("r1.json");
    let resp1 = dir.path().join("resp1.json");
    std::fs::write(&r1, serde_json::to_vec(&signed_text).unwrap()).unwrap();
    std::fs::write(&resp1, serde_json::to_vec(&chat_text_resp).unwrap()).unwrap();
    let mut out = Vec::new();
    let rep1 = run_verify_receipt_command(
        &VerifyReceiptArgs {
            receipt: r1,
            output: None,
            response_json: Some(resp1),
            pubkey: None,
            keyset: Some(keyset_path.clone()),
            json: true,
        },
        &mut out,
    )
    .expect("chat text response should verify");
    assert!(rep1.valid);

    // 2. Chat tool_calls response (content null)
    let tool_calls = json!([{
        "id": "call_1",
        "type": "function",
        "function": { "name": "lookup", "arguments": "{\"q\":\"harmony\"}" }
    }]);
    let tool_bytes = canonicalize_jcs(&tool_calls).unwrap();
    let signed_tc =
        sign_inference_receipt(&signer, &sample_receipt(&tool_bytes, vec![], false)).unwrap();
    let chat_tc_resp = json!({
        "id": "chatcmpl-2",
        "choices": [{ "index": 0, "message": { "role": "assistant", "content": null, "tool_calls": tool_calls } }]
    });
    let r2 = dir.path().join("r2.json");
    let resp2 = dir.path().join("resp2.json");
    std::fs::write(&r2, serde_json::to_vec(&signed_tc).unwrap()).unwrap();
    std::fs::write(&resp2, serde_json::to_vec(&chat_tc_resp).unwrap()).unwrap();
    out.clear();
    let rep2 = run_verify_receipt_command(
        &VerifyReceiptArgs {
            receipt: r2,
            output: None,
            response_json: Some(resp2),
            pubkey: None,
            keyset: Some(keyset_path.clone()),
            json: true,
        },
        &mut out,
    )
    .expect("chat tool_calls response should verify");
    assert!(rep2.valid);

    // 3. RAG query response
    let rag_answer = "Grounded answer [doc#0].";
    let chunk_hash = hash_rag_chunk_blake3(b"secret corpus chunk");
    let signed_rag = sign_inference_receipt(
        &signer,
        &sample_receipt(rag_answer.as_bytes(), vec![chunk_hash], true),
    )
    .unwrap();
    let rag_resp = json!({
        "answer": rag_answer,
        "citations": []
    });
    let r3 = dir.path().join("r3.json");
    let resp3 = dir.path().join("resp3.json");
    std::fs::write(&r3, serde_json::to_vec(&signed_rag).unwrap()).unwrap();
    std::fs::write(&resp3, serde_json::to_vec(&rag_resp).unwrap()).unwrap();
    out.clear();
    let rep3 = run_verify_receipt_command(
        &VerifyReceiptArgs {
            receipt: r3,
            output: None,
            response_json: Some(resp3),
            pubkey: None,
            keyset: Some(keyset_path),
            json: true,
        },
        &mut out,
    )
    .expect("rag response should verify");
    assert!(rep3.valid);
}

#[test]
fn verify_rejects_tamper_and_wrong_key_with_diagnostic_reasons() {
    let dir = TempDir::new().unwrap();
    let kid = "harmony:ed25519:node-alpha";
    let (signer, vk_hex) = test_signer(0x42, kid);
    let (_wrong_signer, wrong_vk_hex) = test_signer(0x99, kid);

    let output_text = "Exact output payload";
    let chunk_hash = hash_rag_chunk_blake3(b"chunk-1");
    let receipt = sample_receipt(output_text.as_bytes(), vec![chunk_hash], false);
    let signed = sign_inference_receipt(&signer, &receipt).unwrap();

    let receipt_path = dir.path().join("receipt.json");
    let output_path = dir.path().join("output.txt");
    std::fs::write(&receipt_path, serde_json::to_vec(&signed).unwrap()).unwrap();
    std::fs::write(&output_path, output_text.as_bytes()).unwrap();

    // 1. 1-byte output tamper
    let tampered_output_path = dir.path().join("output_tampered.txt");
    std::fs::write(&tampered_output_path, b"Exact output payloae").unwrap();
    let mut out = Vec::new();
    let err = run_verify_receipt_command(
        &VerifyReceiptArgs {
            receipt: receipt_path.clone(),
            output: Some(tampered_output_path),
            response_json: None,
            pubkey: Some(vk_hex.clone()),
            keyset: None,
            json: true,
        },
        &mut out,
    )
    .unwrap_err();
    assert!(err.to_string().contains("output_sha256"), "{err}");
    let rep: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(rep["valid"], Value::Bool(false));
    assert_eq!(rep["reason"], "output_hash_mismatch");

    // 2. 1-byte model_ref tamper
    let mut bad_model = signed.clone();
    bad_model.receipt.model_ref.push('x');
    let bad_model_path = dir.path().join("bad_model.json");
    std::fs::write(&bad_model_path, serde_json::to_vec(&bad_model).unwrap()).unwrap();
    out.clear();
    assert!(run_verify_receipt_command(
        &VerifyReceiptArgs {
            receipt: bad_model_path,
            output: Some(output_path.clone()),
            response_json: None,
            pubkey: Some(vk_hex.clone()),
            keyset: None,
            json: true,
        },
        &mut out,
    )
    .is_err());
    let rep: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(rep["reason"], "signature_verification_failed");

    // 3. 1-byte rag_chunk_blake3 tamper
    let mut bad_rag = signed.clone();
    let mut chars: Vec<char> = bad_rag.receipt.rag_chunk_blake3[0].chars().collect();
    chars[0] = if chars[0] == 'a' { 'b' } else { 'a' };
    bad_rag.receipt.rag_chunk_blake3[0] = chars.into_iter().collect();
    let bad_rag_path = dir.path().join("bad_rag.json");
    std::fs::write(&bad_rag_path, serde_json::to_vec(&bad_rag).unwrap()).unwrap();
    out.clear();
    assert!(run_verify_receipt_command(
        &VerifyReceiptArgs {
            receipt: bad_rag_path,
            output: Some(output_path.clone()),
            response_json: None,
            pubkey: Some(vk_hex.clone()),
            keyset: None,
            json: true,
        },
        &mut out,
    )
    .is_err());
    let rep: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(rep["reason"], "signature_verification_failed");

    // 4. 1-byte JWS signature tamper
    let mut bad_sig = signed.clone();
    let mut sig_bytes = bad_sig.jws.signature.as_bytes().to_vec();
    sig_bytes[0] = if sig_bytes[0] == b'A' { b'B' } else { b'A' };
    bad_sig.jws.signature = String::from_utf8(sig_bytes).unwrap();
    let bad_sig_path = dir.path().join("bad_sig.json");
    std::fs::write(&bad_sig_path, serde_json::to_vec(&bad_sig).unwrap()).unwrap();
    out.clear();
    assert!(run_verify_receipt_command(
        &VerifyReceiptArgs {
            receipt: bad_sig_path,
            output: Some(output_path.clone()),
            response_json: None,
            pubkey: Some(vk_hex),
            keyset: None,
            json: true,
        },
        &mut out,
    )
    .is_err());

    // 5. Wrong pubkey
    out.clear();
    assert!(run_verify_receipt_command(
        &VerifyReceiptArgs {
            receipt: receipt_path.clone(),
            output: Some(output_path.clone()),
            response_json: None,
            pubkey: Some(wrong_vk_hex),
            keyset: None,
            json: true,
        },
        &mut out,
    )
    .is_err());
    let rep: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(rep["reason"], "signature_verification_failed");

    // 6. Unknown kid in keyset
    let empty_keyset = dir.path().join("empty_keyset.json");
    std::fs::write(&empty_keyset, br#"{"keys":[]}"#).unwrap();
    out.clear();
    assert!(run_verify_receipt_command(
        &VerifyReceiptArgs {
            receipt: receipt_path,
            output: Some(output_path),
            response_json: None,
            pubkey: None,
            keyset: Some(empty_keyset),
            json: true,
        },
        &mut out,
    )
    .is_err());
    let rep: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(rep["reason"], "unknown_key_id");
}

#[test]
fn golden_inference_receipt_vectors_pass_and_fail_as_specified() {
    let vector_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../sdks/test-vectors/inference_receipt_vectors.json");
    let raw = std::fs::read(&vector_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", vector_path.display()));
    let suite: Value = serde_json::from_slice(&raw).unwrap();
    let dir = TempDir::new().unwrap();

    let pubkey_hex = suite["signer_public_key_hex"].as_str().unwrap().to_string();

    let valid_cases = suite["valid_cases"].as_array().unwrap();
    assert!(!valid_cases.is_empty());
    for (idx, case) in valid_cases.iter().enumerate() {
        let receipt_path = dir.path().join(format!("valid_{idx}.json"));
        std::fs::write(
            &receipt_path,
            serde_json::to_vec(&case["signed_receipt"]).unwrap(),
        )
        .unwrap();

        let (output, response_json) =
            if let Some(text) = case.get("output_text").and_then(|v| v.as_str()) {
                let p = dir.path().join(format!("valid_out_{idx}.txt"));
                std::fs::write(&p, text.as_bytes()).unwrap();
                (Some(p), None)
            } else {
                let p = dir.path().join(format!("valid_resp_{idx}.json"));
                std::fs::write(&p, serde_json::to_vec(&case["response_json"]).unwrap()).unwrap();
                (None, Some(p))
            };

        let mut out = Vec::new();
        let rep = run_verify_receipt_command(
            &VerifyReceiptArgs {
                receipt: receipt_path,
                output,
                response_json,
                pubkey: Some(pubkey_hex.clone()),
                keyset: None,
                json: true,
            },
            &mut out,
        )
        .unwrap_or_else(|e| panic!("valid golden case {} failed: {e}", case["name"]));
        assert!(rep.valid);
    }

    let neg_cases = suite["negative_cases"].as_array().unwrap();
    assert!(!neg_cases.is_empty());
    for (idx, case) in neg_cases.iter().enumerate() {
        let receipt_path = dir.path().join(format!("neg_{idx}.json"));
        std::fs::write(
            &receipt_path,
            serde_json::to_vec(&case["signed_receipt"]).unwrap(),
        )
        .unwrap();

        let (output, response_json) =
            if let Some(text) = case.get("output_text").and_then(|v| v.as_str()) {
                let p = dir.path().join(format!("neg_out_{idx}.txt"));
                std::fs::write(&p, text.as_bytes()).unwrap();
                (Some(p), None)
            } else {
                let p = dir.path().join(format!("neg_resp_{idx}.json"));
                std::fs::write(&p, serde_json::to_vec(&case["response_json"]).unwrap()).unwrap();
                (None, Some(p))
            };

        let (pubkey, keyset) = if let Some(ks) = case.get("keyset") {
            let p = dir.path().join(format!("neg_ks_{idx}.json"));
            std::fs::write(&p, serde_json::to_vec(ks).unwrap()).unwrap();
            (None, Some(p))
        } else {
            (
                Some(
                    case.get("pubkey_hex")
                        .and_then(|v| v.as_str())
                        .unwrap_or(&pubkey_hex)
                        .to_string(),
                ),
                None,
            )
        };

        let mut out = Vec::new();
        let res = run_verify_receipt_command(
            &VerifyReceiptArgs {
                receipt: receipt_path,
                output,
                response_json,
                pubkey,
                keyset,
                json: true,
            },
            &mut out,
        );
        assert!(
            res.is_err(),
            "negative case {} unexpectedly passed",
            case["name"]
        );
        let rep: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(rep["valid"], Value::Bool(false));
        assert_eq!(
            rep["reason"].as_str(),
            case["expected_reason"].as_str(),
            "negative case {} reason mismatch",
            case["name"]
        );
    }
}

#[test]
fn verify_edge_cases_keyset_formats_and_error_paths() {
    let dir = TempDir::new().unwrap();
    let kid = "harmony:ed25519:node-alpha";
    let (signer, vk_hex) = test_signer(0x42, kid);

    // 1. Both content + tool_calls in --response-json
    let tool_calls = json!([{
        "id": "call_both",
        "type": "function",
        "function": { "name": "ping", "arguments": "{}" }
    }]);
    let combined_bytes = canonicalize_jcs(&json!({
        "content": "Checking status.",
        "tool_calls": tool_calls,
    }))
    .unwrap();
    let signed_both =
        sign_inference_receipt(&signer, &sample_receipt(&combined_bytes, vec![], false)).unwrap();
    let r_both = dir.path().join("r_both.json");
    let resp_both = dir.path().join("resp_both.json");
    std::fs::write(&r_both, serde_json::to_vec(&signed_both).unwrap()).unwrap();
    std::fs::write(
        &resp_both,
        serde_json::to_vec(&json!({
            "choices": [{ "index": 0, "message": { "role": "assistant", "content": "Checking status.", "tool_calls": tool_calls } }]
        }))
        .unwrap(),
    )
    .unwrap();

    // Keyset as flat map { "<kid>": "<hex>" }
    let map_keyset = dir.path().join("map_keyset.json");
    std::fs::write(
        &map_keyset,
        serde_json::to_vec(&json!({ kid: vk_hex })).unwrap(),
    )
    .unwrap();
    let mut out = Vec::new();
    let rep = run_verify_receipt_command(
        &VerifyReceiptArgs {
            receipt: r_both.clone(),
            output: None,
            response_json: Some(resp_both.clone()),
            pubkey: None,
            keyset: Some(map_keyset),
            json: false,
        },
        &mut out,
    )
    .expect("map keyset + content+tool_calls should verify");
    assert!(rep.valid);

    // 2. Revoked key in array keyset
    let revoked_keyset = dir.path().join("revoked_keyset.json");
    std::fs::write(
        &revoked_keyset,
        serde_json::to_vec(&json!([{
            "kid": kid,
            "verifying_key_hex": vk_hex,
            "revoked": true
        }]))
        .unwrap(),
    )
    .unwrap();
    out.clear();
    let err = run_verify_receipt_command(
        &VerifyReceiptArgs {
            receipt: r_both.clone(),
            output: None,
            response_json: Some(resp_both.clone()),
            pubkey: None,
            keyset: Some(revoked_keyset),
            json: false,
        },
        &mut out,
    )
    .unwrap_err();
    assert!(err.to_string().contains("revoked_key"), "{err}");
    assert!(String::from_utf8_lossy(&out).contains("FAILED [revoked_key]"));

    // 3. Expired key in keyset
    let expired_keyset = dir.path().join("expired_keyset.json");
    std::fs::write(
        &expired_keyset,
        serde_json::to_vec(&json!({
            "keys": [{
                "kid": kid,
                "verifying_key_hex": vk_hex,
                "not_after_ms": 1
            }]
        }))
        .unwrap(),
    )
    .unwrap();
    out.clear();
    let err = run_verify_receipt_command(
        &VerifyReceiptArgs {
            receipt: r_both.clone(),
            output: None,
            response_json: Some(resp_both.clone()),
            pubkey: None,
            keyset: Some(expired_keyset),
            json: true,
        },
        &mut out,
    )
    .unwrap_err();
    assert!(err.to_string().contains("expired_key"), "{err}");

    // 4. Invalid pubkey & invalid response JSON & missing receipt file
    out.clear();
    let err = run_verify_receipt_command(
        &VerifyReceiptArgs {
            receipt: r_both.clone(),
            output: None,
            response_json: Some(resp_both),
            pubkey: Some("not-hex".to_string()),
            keyset: None,
            json: true,
        },
        &mut out,
    )
    .unwrap_err();
    assert!(err.to_string().contains("invalid_pubkey"), "{err}");

    let bad_resp = dir.path().join("bad_resp.json");
    std::fs::write(&bad_resp, br#"{"unexpected":true}"#).unwrap();
    out.clear();
    let err = run_verify_receipt_command(
        &VerifyReceiptArgs {
            receipt: r_both,
            output: None,
            response_json: Some(bad_resp),
            pubkey: Some(vk_hex.clone()),
            keyset: None,
            json: true,
        },
        &mut out,
    )
    .unwrap_err();
    assert!(err.to_string().contains("invalid_response_json"), "{err}");

    out.clear();
    let err = run_verify_receipt_command(
        &VerifyReceiptArgs {
            receipt: dir.path().join("does_not_exist.json"),
            output: Some(dir.path().join("missing.txt")),
            response_json: None,
            pubkey: Some(vk_hex),
            keyset: None,
            json: true,
        },
        &mut out,
    )
    .unwrap_err();
    assert!(err.to_string().contains("io_error"), "{err}");
}

#[test]
fn verify_additional_output_and_key_error_paths() {
    let dir = TempDir::new().unwrap();
    let kid = "harmony:ed25519:node-alpha";
    let (signer, vk_hex) = test_signer(0x42, kid);
    let receipt = sample_receipt(b"", vec![], false);
    let signed = sign_inference_receipt(&signer, &receipt).unwrap();
    let r_empty = dir.path().join("r_empty.json");
    std::fs::write(&r_empty, serde_json::to_vec(&signed).unwrap()).unwrap();

    // Uppercase hex pubkey + empty choices[0].message -> empty output bytes
    let empty_msg_resp = dir.path().join("empty_msg.json");
    std::fs::write(
        &empty_msg_resp,
        br#"{"choices":[{"index":0,"message":{}}]}"#,
    )
    .unwrap();
    let mut out = Vec::new();
    let rep = run_verify_receipt_command(
        &VerifyReceiptArgs {
            receipt: r_empty.clone(),
            output: None,
            response_json: Some(empty_msg_resp),
            pubkey: Some(vk_hex.to_ascii_uppercase()),
            keyset: None,
            json: false,
        },
        &mut out,
    )
    .expect("uppercase hex + empty message should verify");
    assert!(rep.valid);

    // 64-char non-hex pubkey (hits both high and low nibble), non-UTF8 pubkey file, & invalid Ed25519 point
    let existing_out = dir.path().join("existing_empty.txt");
    std::fs::write(&existing_out, b"").unwrap();
    let bad_pub_file = dir.path().join("bad_pub.bin");
    std::fs::write(&bad_pub_file, [0xff_u8, 0xfe]).unwrap();
    let mut bad_lo = "0".repeat(63);
    bad_lo.push('z');
    for bad_pk in [
        "z".repeat(64),
        bad_lo,
        "03".to_string() + &"00".repeat(31),
        "04".to_string() + &"00".repeat(31),
        "05".to_string() + &"00".repeat(31),
        bad_pub_file.to_string_lossy().into_owned(),
    ] {
        out.clear();
        assert!(run_verify_receipt_command(
            &VerifyReceiptArgs {
                receipt: r_empty.clone(),
                output: Some(existing_out.clone()),
                response_json: None,
                pubkey: Some(bad_pk),
                keyset: None,
                json: true,
            },
            &mut out,
        )
        .is_err());
    }

    // Missing output file, missing response_json, malformed response_json, missing args
    let bad_json_resp = dir.path().join("bad_json_resp.json");
    std::fs::write(&bad_json_resp, b"{not json").unwrap();
    for (output, response_json, pubkey) in [
        (
            Some(dir.path().join("missing_out.txt")),
            None,
            Some(vk_hex.clone()),
        ),
        (
            None,
            Some(dir.path().join("missing_resp.json")),
            Some(vk_hex.clone()),
        ),
        (None, Some(bad_json_resp), Some(vk_hex.clone())),
        (None, None, Some(vk_hex)),
    ] {
        out.clear();
        assert!(run_verify_receipt_command(
            &VerifyReceiptArgs {
                receipt: r_empty.clone(),
                output,
                response_json,
                pubkey,
                keyset: None,
                json: true,
            },
            &mut out,
        )
        .is_err());
    }
}

#[test]
fn verify_additional_keyset_receipt_and_reason_paths() {
    let dir = TempDir::new().unwrap();
    let kid = "harmony:ed25519:node-alpha";
    let (signer, vk_hex) = test_signer(0x42, kid);
    let signed = sign_inference_receipt(&signer, &sample_receipt(b"", vec![], false)).unwrap();
    let r_empty = dir.path().join("r_empty.json");
    std::fs::write(&r_empty, serde_json::to_vec(&signed).unwrap()).unwrap();
    let empty_out_file = dir.path().join("empty.txt");
    std::fs::write(&empty_out_file, b"").unwrap();

    // Neither pubkey nor keyset
    let mut out = Vec::new();
    assert!(run_verify_receipt_command(
        &VerifyReceiptArgs {
            receipt: r_empty.clone(),
            output: Some(empty_out_file.clone()),
            response_json: None,
            pubkey: None,
            keyset: None,
            json: true,
        },
        &mut out,
    )
    .is_err());

    // Keyset errors
    out.clear();
    assert!(run_verify_receipt_command(
        &VerifyReceiptArgs {
            receipt: r_empty.clone(),
            output: Some(empty_out_file.clone()),
            response_json: None,
            pubkey: None,
            keyset: Some(dir.path().join("missing_ks.json")),
            json: true,
        },
        &mut out,
    )
    .is_err());
    for (name, content) in [
        ("ks_bad_json.json", b"{bad" as &[u8]),
        ("ks_bad_map.json", br#"{"k":123}"#),
        ("ks_prim.json", b"123"),
        ("ks_bad_entry.json", br#"{"keys":[{"kid":1}]}"#),
    ] {
        let p = dir.path().join(name);
        std::fs::write(&p, content).unwrap();
        out.clear();
        assert!(run_verify_receipt_command(
            &VerifyReceiptArgs {
                receipt: r_empty.clone(),
                output: Some(empty_out_file.clone()),
                response_json: None,
                pubkey: None,
                keyset: Some(p),
                json: true,
            },
            &mut out,
        )
        .is_err());
    }

    // Duplicate key in receipt JSON & malformed receipt
    for (name, content) in [
        ("dup_receipt.json", br#"{"a":1,"a":2}"# as &[u8]),
        ("malformed_receipt.json", br#"{"unexpected":true}"#),
    ] {
        let p = dir.path().join(name);
        std::fs::write(&p, content).unwrap();
        out.clear();
        assert!(run_verify_receipt_command(
            &VerifyReceiptArgs {
                receipt: p,
                output: Some(empty_out_file.clone()),
                response_json: None,
                pubkey: Some(vk_hex.clone()),
                keyset: None,
                json: true,
            },
            &mut out,
        )
        .is_err());
    }

    // All SigningError reason mappings
    assert_eq!(
        signing_error_reason(&SigningError::InvalidSchemaVersion("v0".into())),
        "invalid_schema_version"
    );
    assert_eq!(
        signing_error_reason(&SigningError::InvalidOutputSha256("bad".into())),
        "invalid_output_sha256"
    );
    assert_eq!(
        signing_error_reason(&SigningError::InvalidRagChunkDigest("bad".into())),
        "invalid_rag_chunk_digest"
    );
    assert_eq!(
        signing_error_reason(&SigningError::DuplicateJsonKey("k".into())),
        "duplicate_json_key"
    );
    assert_eq!(
        signing_error_reason(&SigningError::InvalidBase64Url("bad".into())),
        "invalid_base64url"
    );
    assert_eq!(
        signing_error_reason(&SigningError::InvalidHeader("bad".into())),
        "invalid_header"
    );
    assert_eq!(
        signing_error_reason(&SigningError::UnsupportedAlgorithm("HS256".into())),
        "unsupported_algorithm"
    );
    assert_eq!(
        signing_error_reason(&SigningError::InvalidSignatureLength(32)),
        "invalid_signature_length"
    );
    assert_eq!(
        signing_error_reason(&SigningError::JcsNonFiniteNumber),
        "invalid_json"
    );
}

#[test]
fn verify_card_cli_parses_and_verifies_signed_agent_card() {
    use protocol::signing::agent_card::{
        sign_agent_card, AgentCapabilities, AgentCard, AgentInterface, AgentSkill,
    };
    use protocol::signing::jws::{Ed25519JwsSigner, JwsSigner};

    let dir = TempDir::new().unwrap();
    let sk = SigningKey::from_bytes(&[9u8; 32]);
    let kid = "harmony:ed25519:card-cli-test".to_string();
    let signer = Ed25519JwsSigner::new(kid.clone(), sk);
    let vk_hex: String = signer
        .verifying_key()
        .as_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();

    let mut card = AgentCard {
        name: "Harmony Sovereign Gateway".to_string(),
        description: "Test card".to_string(),
        version: "0.1.0".to_string(),
        supported_interfaces: vec![AgentInterface {
            url: "http://127.0.0.1:8787/a2a/v1".to_string(),
            protocol_binding: "HTTP+JSON".to_string(),
            tenant: None,
            protocol_version: Some("1.0".to_string()),
        }],
        capabilities: AgentCapabilities {
            streaming: Some(true),
            ..Default::default()
        },
        default_input_modes: vec!["text/plain".to_string()],
        default_output_modes: vec!["application/json".to_string()],
        skills: vec![AgentSkill {
            id: "rag".to_string(),
            name: "RAG".to_string(),
            description: "RAG skill".to_string(),
            tags: Vec::new(),
            examples: Vec::new(),
            input_modes: Vec::new(),
            output_modes: Vec::new(),
        }],
        tenant: None,
        signatures: Vec::new(),
    };
    sign_agent_card(&mut card, &signer).unwrap();

    let card_path = dir.path().join("agent-card.json");
    std::fs::write(&card_path, serde_json::to_vec_pretty(&card).unwrap()).unwrap();

    let cli = CliArgs::try_parse_from([
        "harmony",
        "verify-card",
        "--card",
        card_path.to_str().unwrap(),
        "--pubkey",
        &vk_hex,
        "--json",
    ])
    .unwrap();
    let vc_args = match cli.command {
        Some(CliCommand::VerifyCard(vc)) => vc,
        other => panic!("expected VerifyCard, got {other:?}"),
    };

    let mut out = Vec::new();
    let report = run_verify_card_command(&vc_args, &mut out).expect("verify-card succeeds");
    assert!(report.valid);
    assert_eq!(report.name.as_deref(), Some("Harmony Sovereign Gateway"));
    assert_eq!(report.kid.as_deref(), Some(kid.as_str()));
    assert_eq!(report.interfaces, vec!["HTTP+JSON".to_string()]);

    let json_out: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(json_out["valid"], true);

    // Keyset verification + text output
    let keyset_path = dir.path().join("keyset.json");
    std::fs::write(&keyset_path, json!({ kid.clone(): vk_hex }).to_string()).unwrap();
    out.clear();
    let rep_ks = run_verify_card_command(
        &VerifyCardArgs {
            card: card_path.clone(),
            pubkey: None,
            keyset: Some(keyset_path),
            json: false,
        },
        &mut out,
    )
    .expect("keyset verify-card");
    assert!(rep_ks.valid);
    assert!(String::from_utf8_lossy(&out).contains("VERIFIED:"));

    // Tampered card fails non-zero
    let mut tampered = card.clone();
    tampered.name = "Tampered Gateway".to_string();
    let tampered_path = dir.path().join("tampered-card.json");
    std::fs::write(&tampered_path, serde_json::to_vec(&tampered).unwrap()).unwrap();
    out.clear();
    let err = run_verify_card_command(
        &VerifyCardArgs {
            card: tampered_path,
            pubkey: Some(vk_hex),
            keyset: None,
            json: true,
        },
        &mut out,
    );
    assert!(err.is_err());
    let fail_json: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(fail_json["valid"], false);
    assert_eq!(fail_json["reason"], "signature_verification_failed");
}

#[test]
fn verify_card_cli_error_paths_text_and_missing_file() {
    let dir = TempDir::new().unwrap();
    let mut out = Vec::new();
    let err = run_verify_card_command(
        &VerifyCardArgs {
            card: dir.path().join("missing.json"),
            pubkey: Some("00".repeat(32)),
            keyset: None,
            json: false,
        },
        &mut out,
    );
    assert!(err.is_err());
    assert!(String::from_utf8_lossy(&out).contains("FAILED [io_error]"));
}
