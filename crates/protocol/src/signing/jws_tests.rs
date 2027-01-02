use ed25519_dalek::{Signer, SigningKey};
use serde_json::json;

use super::{
    sign_detached_jws, verify_detached_jws, verify_detached_jws_raw_json,
    verify_detached_jws_value, DetachedJws, Ed25519JwsSigner, JwsProtectedHeader, JwsSigner,
    ResolvedVerifyingKey, StaticKeyResolver,
};
use crate::signing::{base64url_decode, base64url_encode, jcs, SigningError};

fn rfc8037_signing_key() -> SigningKey {
    // RFC 8037 Appendix A.1 Ed25519 private key `d` (32 bytes):
    // 9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60
    let seed: [u8; 32] = [
        0x9d, 0x61, 0xb1, 0x9d, 0xef, 0xfd, 0x5a, 0x60, 0xba, 0x84, 0x4a, 0xf4, 0x92, 0xec, 0x2c,
        0xc4, 0x44, 0x49, 0xc5, 0x69, 0x7b, 0x32, 0x69, 0x19, 0x70, 0x3b, 0xac, 0x03, 0x1c, 0xae,
        0x7f, 0x60,
    ];
    SigningKey::from_bytes(&seed)
}

#[test]
fn base64url_round_trip_and_strict_rejection() {
    assert_eq!(base64url_encode(b""), "");
    assert_eq!(base64url_decode("").unwrap(), b"");
    assert_eq!(base64url_encode(b"f"), "Zg");
    assert_eq!(base64url_decode("Zg").unwrap(), b"f");
    assert_eq!(base64url_encode(b"fo"), "Zm8");
    assert_eq!(base64url_decode("Zm8").unwrap(), b"fo");
    assert_eq!(base64url_encode(b"foo"), "Zm9v");
    assert_eq!(base64url_decode("Zm9v").unwrap(), b"foo");
    assert_eq!(base64url_encode(&[0xfb, 0xff]), "-_8");
    assert_eq!(base64url_decode("-_8").unwrap(), &[0xfb, 0xff]);

    // Reject padding, whitespace, invalid chars, invalid lengths, non-zero trailing bits
    assert!(matches!(
        base64url_decode("Zg=="),
        Err(SigningError::InvalidBase64Url(_))
    ));
    assert!(matches!(
        base64url_decode("Zm 9v"),
        Err(SigningError::InvalidBase64Url(_))
    ));
    assert!(matches!(
        base64url_decode("+/8"),
        Err(SigningError::InvalidBase64Url(_))
    ));
    assert!(matches!(
        base64url_decode("A"),
        Err(SigningError::InvalidBase64Url(_))
    ));
    // "AB" -> 0x00, 0x01: low 4 bits of second char are non-zero (canonical is "AA")
    assert!(matches!(
        base64url_decode("AB"),
        Err(SigningError::InvalidBase64Url(_))
    ));
    // "AAB" -> low 2 bits of third char are non-zero
    assert!(matches!(
        base64url_decode("AAB"),
        Err(SigningError::InvalidBase64Url(_))
    ));
}

#[test]
fn rfc8037_deterministic_ed25519_jws_round_trip() {
    let sk = rfc8037_signing_key();
    let vk = sk.verifying_key();
    // RFC 8037 Appendix A.1 public key `x`
    assert_eq!(
        base64url_encode(vk.as_bytes()),
        "11qYAYKxCrfVS_7TyWQHOg7hcvPapiMlrwIaaPcHURo"
    );

    let kid = "harmony:ed25519:rfc8037-test";
    let signer = Ed25519JwsSigner::new(kid, sk.clone());
    let payload = json!({"b": 2, "a": 1});
    let jws = sign_detached_jws(&signer, &payload).unwrap();

    // Verify deterministic signing input matches RFC 7515 §5.1
    let canonical = jcs::to_jcs_bytes(&payload).unwrap();
    let signing_input = format!("{}.{}", jws.protected, base64url_encode(&canonical));
    let expected_sig = sk.sign(signing_input.as_bytes());
    assert_eq!(jws.signature, base64url_encode(&expected_sig.to_bytes()));

    let mut resolver = StaticKeyResolver::new();
    resolver.insert(ResolvedVerifyingKey {
        kid: kid.to_string(),
        verifying_key: vk,
        peer_id: Some("a".repeat(64)),
        revoked: false,
        not_after_ms: Some(2_000_000),
    });

    let resolved = verify_detached_jws_value(&jws, &payload, &resolver, Some(1_000_000)).unwrap();
    assert_eq!(resolved.kid, kid);
    assert_eq!(resolved.verifying_key, vk);
}

#[test]
fn tamper_detection_rejects_one_bit_flips() {
    let sk = rfc8037_signing_key();
    let kid = "harmony:ed25519:tamper-test";
    let signer = Ed25519JwsSigner::new(kid, sk.clone());
    let payload = json!({"msg": "hello", "count": 42});
    let canonical = jcs::to_jcs_bytes(&payload).unwrap();
    let jws = signer.sign_jcs(&canonical).unwrap();

    let mut resolver = StaticKeyResolver::new();
    resolver.insert(ResolvedVerifyingKey {
        kid: kid.to_string(),
        verifying_key: sk.verifying_key(),
        peer_id: None,
        revoked: false,
        not_after_ms: None,
    });

    // 1-bit flip in payload
    let mut bad_payload = canonical.clone();
    bad_payload[0] ^= 0x01;
    assert_eq!(
        verify_detached_jws(&jws, &bad_payload, &resolver, None),
        Err(SigningError::SignatureVerificationFailed)
    );

    // 1-bit flip in signature
    let mut sig_bytes = base64url_decode(&jws.signature).unwrap();
    sig_bytes[63] ^= 0x01;
    let bad_sig_jws = DetachedJws {
        protected: jws.protected.clone(),
        signature: base64url_encode(&sig_bytes),
        header: None,
    };
    assert_eq!(
        verify_detached_jws(&bad_sig_jws, &canonical, &resolver, None),
        Err(SigningError::SignatureVerificationFailed)
    );

    // 1-bit flip in protected header (changing kid character)
    let mut hdr_bytes = base64url_decode(&jws.protected).unwrap();
    let last = hdr_bytes.len() - 2;
    hdr_bytes[last] ^= 0x01;
    let bad_hdr_jws = DetachedJws {
        protected: base64url_encode(&hdr_bytes),
        signature: jws.signature.clone(),
        header: None,
    };
    assert!(verify_detached_jws(&bad_hdr_jws, &canonical, &resolver, None).is_err());
}

#[test]
fn header_and_key_policy_validations() {
    let sk = rfc8037_signing_key();
    let kid = "harmony:ed25519:policy-test";
    let signer = Ed25519JwsSigner::new(kid, sk.clone());
    let canonical = br#"{"x":1}"#;
    let valid_jws = signer.sign_jcs(canonical).unwrap();

    let mut resolver = StaticKeyResolver::new();
    resolver.insert(ResolvedVerifyingKey {
        kid: kid.to_string(),
        verifying_key: sk.verifying_key(),
        peer_id: None,
        revoked: false,
        not_after_ms: Some(1_000),
    });

    // Unknown kid
    let empty_resolver = StaticKeyResolver::new();
    assert_eq!(
        verify_detached_jws(&valid_jws, canonical, &empty_resolver, None),
        Err(SigningError::UnknownKeyId(kid.to_string()))
    );

    // Expired key
    assert_eq!(
        verify_detached_jws(&valid_jws, canonical, &resolver, Some(1_001)),
        Err(SigningError::ExpiredKey(kid.to_string()))
    );
    // Boundary: now_ms == not_after_ms is still valid
    assert!(verify_detached_jws(&valid_jws, canonical, &resolver, Some(1_000)).is_ok());

    // Revoked key
    let mut revoked_resolver = StaticKeyResolver::new();
    revoked_resolver.insert(ResolvedVerifyingKey {
        kid: kid.to_string(),
        verifying_key: sk.verifying_key(),
        peer_id: None,
        revoked: true,
        not_after_ms: None,
    });
    assert_eq!(
        verify_detached_jws(&valid_jws, canonical, &revoked_resolver, None),
        Err(SigningError::RevokedKey(kid.to_string()))
    );

    // Wrong algorithm
    let wrong_alg = JwsProtectedHeader {
        alg: "HS256".to_string(),
        kid: kid.to_string(),
        typ: Some("JOSE".to_string()),
    };
    let wrong_alg_jws = DetachedJws {
        protected: base64url_encode(&jcs::to_jcs_bytes(&wrong_alg).unwrap()),
        signature: valid_jws.signature.clone(),
        header: None,
    };
    assert!(matches!(
        verify_detached_jws(&wrong_alg_jws, canonical, &resolver, None),
        Err(SigningError::UnsupportedAlgorithm(_))
    ));

    // Wrong typ
    let wrong_typ = JwsProtectedHeader {
        alg: "EdDSA".to_string(),
        kid: kid.to_string(),
        typ: Some("JWT".to_string()),
    };
    let wrong_typ_jws = DetachedJws {
        protected: base64url_encode(&jcs::to_jcs_bytes(&wrong_typ).unwrap()),
        signature: valid_jws.signature.clone(),
        header: None,
    };
    assert!(matches!(
        verify_detached_jws(&wrong_typ_jws, canonical, &resolver, None),
        Err(SigningError::UnsupportedAlgorithm(_))
    ));

    // Wrong signature length (63 bytes)
    let short_sig_jws = DetachedJws {
        protected: valid_jws.protected.clone(),
        signature: base64url_encode(&[0u8; 63]),
        header: None,
    };
    assert_eq!(
        verify_detached_jws(&short_sig_jws, canonical, &resolver, None),
        Err(SigningError::InvalidSignatureLength(63))
    );

    // Malformed protected header JSON
    let bad_json_jws = DetachedJws {
        protected: base64url_encode(b"{not-json"),
        signature: valid_jws.signature,
        header: None,
    };
    assert!(matches!(
        verify_detached_jws(&bad_json_jws, canonical, &resolver, None),
        Err(SigningError::InvalidHeader(_))
    ));
}

#[test]
fn signer_accessors_and_empty_kid_rejection() {
    let sk = rfc8037_signing_key();
    let kid = "harmony:ed25519:accessor-test";
    let signer = Ed25519JwsSigner::new(kid, sk.clone());
    assert_eq!(signer.kid(), kid);
    assert_eq!(signer.verifying_key(), sk.verifying_key());

    let empty_kid_hdr = JwsProtectedHeader {
        alg: "EdDSA".to_string(),
        kid: String::new(),
        typ: Some("JOSE".to_string()),
    };
    let jws = DetachedJws {
        protected: base64url_encode(&jcs::to_jcs_bytes(&empty_kid_hdr).unwrap()),
        signature: base64url_encode(&[0u8; 64]),
        header: None,
    };
    let resolver = StaticKeyResolver::new();
    assert!(matches!(
        verify_detached_jws(&jws, b"{}", &resolver, None),
        Err(SigningError::InvalidHeader(_))
    ));
}

#[test]
fn accepts_absent_typ_preserves_header_and_rejects_duplicate_keys() {
    let sk = rfc8037_signing_key();
    let kid = "harmony:ed25519:compat-test";
    let mut resolver = StaticKeyResolver::new();
    resolver.insert(ResolvedVerifyingKey {
        kid: kid.to_string(),
        verifying_key: sk.verifying_key(),
        peer_id: None,
        revoked: false,
        not_after_ms: None,
    });

    // Absent `typ` in protected header is accepted
    let no_typ_hdr = JwsProtectedHeader {
        alg: "EdDSA".to_string(),
        kid: kid.to_string(),
        typ: None,
    };
    let protected = base64url_encode(&jcs::to_jcs_bytes(&no_typ_hdr).unwrap());
    let raw_payload = br#"{"b":2,"a":1}"#;
    let canonical = jcs::canonicalize_jcs_raw(raw_payload).unwrap();
    let signing_input = format!("{}.{}", protected, base64url_encode(&canonical));
    let sig = sk.sign(signing_input.as_bytes());
    let mut jws = DetachedJws {
        protected,
        signature: base64url_encode(&sig.to_bytes()),
        header: Some(json!({"x-a2a": "agent-card-sig"})),
    };

    // Serde round-trip preserves `header`
    let jws_json = serde_json::to_string(&jws).unwrap();
    jws = serde_json::from_str(&jws_json).unwrap();
    assert_eq!(jws.header, Some(json!({"x-a2a": "agent-card-sig"})));

    assert!(verify_detached_jws_raw_json(&jws, raw_payload, &resolver, None).is_ok());

    // Duplicate key in raw payload rejected before verification
    assert_eq!(
        verify_detached_jws_raw_json(&jws, br#"{"a":1,"a":2}"#, &resolver, None),
        Err(SigningError::DuplicateJsonKey("a".to_string()))
    );

    // Duplicate key in protected header rejected before verification
    let dup_hdr = format!(r#"{{"alg":"HS256","alg":"EdDSA","kid":"{kid}"}}"#);
    let dup_hdr_jws = DetachedJws {
        protected: base64url_encode(dup_hdr.as_bytes()),
        signature: jws.signature,
        header: None,
    };
    assert_eq!(
        verify_detached_jws(&dup_hdr_jws, &canonical, &resolver, None),
        Err(SigningError::DuplicateJsonKey("alg".to_string()))
    );
}
