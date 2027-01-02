use ed25519_dalek::SigningKey;

use super::*;
use crate::signing::jws::{Ed25519JwsSigner, StaticKeyResolver};

fn test_signing_key() -> SigningKey {
    SigningKey::from_bytes(&[0x42; 32])
}

fn test_resolver(
    kid: &str,
    sk: &SigningKey,
    revoked: bool,
    not_after_ms: Option<u64>,
) -> StaticKeyResolver {
    let mut resolver = StaticKeyResolver::new();
    resolver.insert(ResolvedVerifyingKey {
        kid: kid.to_string(),
        verifying_key: sk.verifying_key(),
        peer_id: Some("a".repeat(64)),
        revoked,
        not_after_ms,
    });
    resolver
}

fn sample_receipt(output_bytes: &[u8]) -> InferenceReceipt {
    InferenceReceipt {
        schema_version: INFERENCE_RECEIPT_SCHEMA_V1.to_string(),
        model_ref: "Qwen/Qwen2.5-7B-Instruct@deadbeef".to_string(),
        weight_manifest_hash: "11".repeat(32),
        peer_ids: vec!["aa".repeat(32), "bb".repeat(32)],
        layer_ranges: vec![
            LayerRange { start: 0, end: 16 },
            LayerRange { start: 16, end: 32 },
        ],
        quant_mode: "wire:f16,kv:q8".to_string(),
        speculative: true,
        rag_chunk_blake3: vec![hash_rag_chunk_blake3(b"sovereign rag chunk 1")],
        caller_tenant: Some("tenant-alpha".to_string()),
        task_id: "task-001".to_string(),
        parent_task_id: Some("parent-000".to_string()),
        timestamp: 1_735_600_000_000,
        output_sha256: compute_output_sha256_hex(output_bytes),
        eu_ai_act_art50: Some(EuAiActProvenance::harmony_default()),
    }
}

#[test]
fn sign_and_verify_inference_receipt_round_trip() {
    let output = b"Hello from Harmony Sovereign!";
    let sk = test_signing_key();
    let kid = format!("harmony:ed25519:{}", "aa".repeat(32));
    let signer = Ed25519JwsSigner::new(kid.clone(), sk.clone());
    let resolver = test_resolver(&kid, &sk, false, Some(2_000_000_000_000));

    let receipt = sample_receipt(output);
    let signed = sign_inference_receipt(&signer, &receipt).expect("sign receipt");
    let resolved = verify_inference_receipt(&signed, output, &resolver, Some(1_735_600_000_000))
        .expect("verify receipt");
    assert_eq!(resolved.kid, kid);
    assert_eq!(resolved.verifying_key, sk.verifying_key());
}

#[test]
fn single_byte_mutation_in_output_bytes_fails_verification() {
    let output = b"Hello from Harmony Sovereign!";
    let sk = test_signing_key();
    let kid = "harmony:ed25519:peer1";
    let signer = Ed25519JwsSigner::new(kid, sk.clone());
    let resolver = test_resolver(kid, &sk, false, None);

    let signed = sign_inference_receipt(&signer, &sample_receipt(output)).expect("sign");
    let mut tampered = output.to_vec();
    tampered[0] ^= 0x01;

    let err = verify_inference_receipt(&signed, &tampered, &resolver, None).unwrap_err();
    assert_eq!(err, SigningError::OutputHashMismatch);
}

#[test]
fn single_byte_mutation_in_every_receipt_field_fails_verification() {
    let output = b"canonical response bytes";
    let sk = test_signing_key();
    let kid = "harmony:ed25519:peer1";
    let signer = Ed25519JwsSigner::new(kid, sk.clone());
    let resolver = test_resolver(kid, &sk, false, None);

    let base = sample_receipt(output);
    let signed = sign_inference_receipt(&signer, &base).expect("sign");

    let mutations: Vec<(&str, InferenceReceipt)> = vec![
        ("model_ref", {
            let mut r = base.clone();
            r.model_ref = "Qwen/Qwen2.5-7B-Instruct@deadbeee".to_string();
            r
        }),
        ("weight_manifest_hash", {
            let mut r = base.clone();
            r.weight_manifest_hash = "12".repeat(32);
            r
        }),
        ("peer_ids", {
            let mut r = base.clone();
            r.peer_ids[0] = "ac".repeat(32);
            r
        }),
        ("layer_ranges", {
            let mut r = base.clone();
            r.layer_ranges[1].end = 31;
            r
        }),
        ("quant_mode", {
            let mut r = base.clone();
            r.quant_mode = "wire:f16,kv:q4".to_string();
            r
        }),
        ("speculative", {
            let mut r = base.clone();
            r.speculative = false;
            r
        }),
        ("rag_chunk_blake3", {
            let mut r = base.clone();
            r.rag_chunk_blake3[0] = hash_rag_chunk_blake3(b"tampered chunk");
            r
        }),
        ("caller_tenant", {
            let mut r = base.clone();
            r.caller_tenant = Some("tenant-betaz".to_string());
            r
        }),
        ("task_id", {
            let mut r = base.clone();
            r.task_id = "task-002".to_string();
            r
        }),
        ("parent_task_id", {
            let mut r = base.clone();
            r.parent_task_id = Some("parent-001".to_string());
            r
        }),
        ("timestamp", {
            let mut r = base.clone();
            r.timestamp += 1;
            r
        }),
        ("eu_ai_act_art50", {
            let mut r = base.clone();
            r.eu_ai_act_art50 = None;
            r
        }),
    ];

    for (field, mutated_receipt) in mutations {
        let mut tampered = signed.clone();
        tampered.receipt = mutated_receipt;
        let err = verify_inference_receipt(&tampered, output, &resolver, None)
            .expect_err(&format!("mutating {field} must fail verification"));
        assert_eq!(
            err,
            SigningError::SignatureVerificationFailed,
            "mutating {field} should fail signature check"
        );
    }
}
#[test]
fn rejects_non_hex_or_raw_text_in_rag_chunk_blake3_at_sign_and_verify() {
    let output = b"ok";
    let sk = test_signing_key();
    let kid = "harmony:ed25519:peer1";
    let signer = Ed25519JwsSigner::new(kid, sk.clone());
    let resolver = test_resolver(kid, &sk, false, None);

    for bad_digest in [
        "raw secret rag chunk text".to_string(),
        "AA".repeat(32),
        "ab".repeat(31),
        "zz".repeat(32),
    ] {
        let mut receipt = sample_receipt(output);
        receipt.rag_chunk_blake3 = vec![bad_digest.clone()];

        let sign_err = sign_inference_receipt(&signer, &receipt).unwrap_err();
        assert!(
            matches!(sign_err, SigningError::InvalidRagChunkDigest(_)),
            "expected InvalidRagChunkDigest on sign for {bad_digest:?}, got {sign_err:?}"
        );

        let raw_jws = crate::signing::jws::sign_detached_jws(&signer, &receipt).expect("raw jws");
        let signed = SignedInferenceReceipt {
            receipt,
            jws: raw_jws,
        };
        let verify_err = verify_inference_receipt(&signed, output, &resolver, None).unwrap_err();
        assert!(
            matches!(verify_err, SigningError::InvalidRagChunkDigest(_)),
            "expected InvalidRagChunkDigest on verify for {bad_digest:?}, got {verify_err:?}"
        );
    }
}

#[test]
fn rejects_invalid_schema_version_and_malformed_output_sha256() {
    let output = b"ok";
    let sk = test_signing_key();
    let kid = "harmony:ed25519:peer1";
    let signer = Ed25519JwsSigner::new(kid, sk.clone());
    let resolver = test_resolver(kid, &sk, false, None);

    let mut bad_schema = sample_receipt(output);
    bad_schema.schema_version = "harmony.receipt.v99".to_string();
    assert!(matches!(
        sign_inference_receipt(&signer, &bad_schema),
        Err(SigningError::InvalidSchemaVersion(_))
    ));

    let mut bad_sha = sample_receipt(output);
    bad_sha.output_sha256 = "not-a-sha256".to_string();
    assert!(matches!(
        sign_inference_receipt(&signer, &bad_sha),
        Err(SigningError::InvalidOutputSha256(_))
    ));

    let raw_jws = crate::signing::jws::sign_detached_jws(&signer, &bad_sha).expect("raw jws");
    let signed_bad_sha = SignedInferenceReceipt {
        receipt: bad_sha,
        jws: raw_jws,
    };
    assert!(matches!(
        verify_inference_receipt(&signed_bad_sha, output, &resolver, None),
        Err(SigningError::InvalidOutputSha256(_))
    ));
}

#[test]
fn rejects_revoked_or_expired_key_on_receipt_verification() {
    let output = b"ok";
    let sk = test_signing_key();
    let kid = "harmony:ed25519:peer1";
    let signer = Ed25519JwsSigner::new(kid, sk.clone());
    let signed = sign_inference_receipt(&signer, &sample_receipt(output)).expect("sign");

    let revoked_resolver = test_resolver(kid, &sk, true, None);
    assert_eq!(
        verify_inference_receipt(&signed, output, &revoked_resolver, None).unwrap_err(),
        SigningError::RevokedKey(kid.to_string())
    );

    let expired_resolver = test_resolver(kid, &sk, false, Some(100));
    assert_eq!(
        verify_inference_receipt(&signed, output, &expired_resolver, Some(101)).unwrap_err(),
        SigningError::ExpiredKey(kid.to_string())
    );
}
