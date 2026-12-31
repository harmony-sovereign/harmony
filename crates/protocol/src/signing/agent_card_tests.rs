use ed25519_dalek::SigningKey;
use serde_json::{json, Value};

use crate::signing::jws::{Ed25519JwsSigner, JwsSigner, ResolvedVerifyingKey, StaticKeyResolver};
use crate::signing::SigningError;

use super::{
    canonicalize_agent_card_jcs, canonicalize_agent_card_value, sign_agent_card, verify_agent_card,
    verify_agent_card_raw_json, AgentCapabilities, AgentCard, AgentInterface, AgentSkill,
};

fn test_signer() -> (Ed25519JwsSigner, StaticKeyResolver) {
    let sk = SigningKey::from_bytes(&[7u8; 32]);
    let kid = "harmony:ed25519:test-card-key".to_string();
    let signer = Ed25519JwsSigner::new(kid.clone(), sk);
    let mut resolver = StaticKeyResolver::new();
    resolver.insert(ResolvedVerifyingKey {
        kid,
        verifying_key: signer.verifying_key(),
        peer_id: None,
        revoked: false,
        not_after_ms: None,
    });
    (signer, resolver)
}

fn sample_card() -> AgentCard {
    AgentCard {
        name: "Harmony Sovereign Gateway".to_string(),
        description: "Decentralized inference and RAG gateway.".to_string(),
        version: "0.1.0".to_string(),
        supported_interfaces: vec![
            AgentInterface {
                url: "https://127.0.0.1:8787/a2a/v1".to_string(),
                protocol_binding: "HTTP+JSON".to_string(),
                tenant: None,
                protocol_version: Some("1.0".to_string()),
            },
            AgentInterface {
                url: "https://127.0.0.1:8787/a2a/v1/rpc".to_string(),
                protocol_binding: "JSONRPC".to_string(),
                tenant: None,
                protocol_version: Some("1.0".to_string()),
            },
        ],
        capabilities: AgentCapabilities {
            streaming: Some(true),
            push_notifications: None,
            state_transition_history: Some(true),
            extended_agent_card: None,
        },
        default_input_modes: vec!["text/plain".to_string()],
        default_output_modes: vec!["text/plain".to_string(), "application/json".to_string()],
        skills: vec![AgentSkill {
            id: "federated-rag".to_string(),
            name: "Federated RAG".to_string(),
            description: "Hybrid BM25 + TurboQuant retrieval.".to_string(),
            tags: Vec::new(),
            examples: Vec::new(),
            input_modes: Vec::new(),
            output_modes: Vec::new(),
        }],
        tenant: None,
        signatures: Vec::new(),
    }
}

#[test]
fn sign_and_verify_agent_card_round_trip() {
    let (signer, resolver) = test_signer();
    let mut card = sample_card();
    sign_agent_card(&mut card, &signer).expect("sign card");
    assert_eq!(card.signatures.len(), 1);

    let resolved = verify_agent_card(&card, &resolver, None).expect("verify card");
    assert_eq!(resolved.kid, signer.kid());
}

#[test]
fn default_valued_optional_fields_do_not_break_signature() {
    let (signer, resolver) = test_signer();
    let mut card = sample_card();
    sign_agent_card(&mut card, &signer).expect("sign card");

    // Inject explicit default-valued optional fields into raw JSON.
    let mut raw_val: Value = serde_json::to_value(&card).unwrap();
    raw_val["tenant"] = Value::Null;
    raw_val["capabilities"]["pushNotifications"] = json!(false);
    raw_val["capabilities"]["extendedAgentCard"] = json!(false);
    raw_val["skills"][0]["tags"] = json!([]);
    raw_val["skills"][0]["examples"] = json!([]);
    raw_val["skills"][0]["inputModes"] = json!([]);
    raw_val["skills"][0]["outputModes"] = json!([]);
    raw_val["supportedInterfaces"][0]["tenant"] = Value::Null;

    let raw_bytes = serde_json::to_vec(&raw_val).unwrap();
    let (parsed, resolved) =
        verify_agent_card_raw_json(&raw_bytes, &resolver, None).expect("verify with defaults");
    assert_eq!(parsed.name, card.name);
    assert_eq!(resolved.kid, signer.kid());

    // Also verify canonicalize_agent_card_jcs matches canonicalize_agent_card_value.
    assert_eq!(
        canonicalize_agent_card_jcs(&card).unwrap(),
        canonicalize_agent_card_value(&raw_val).unwrap()
    );
}

#[test]
fn mutating_required_field_or_skill_invalidates_signature() {
    let (signer, resolver) = test_signer();
    let mut card = sample_card();
    sign_agent_card(&mut card, &signer).expect("sign card");

    let mut bad_name = card.clone();
    bad_name.name = "Evil Gateway".to_string();
    assert_eq!(
        verify_agent_card(&bad_name, &resolver, None).unwrap_err(),
        SigningError::SignatureVerificationFailed
    );

    let mut bad_skill = card.clone();
    bad_skill.skills[0].description = "Tampered skill".to_string();
    assert_eq!(
        verify_agent_card(&bad_skill, &resolver, None).unwrap_err(),
        SigningError::SignatureVerificationFailed
    );

    let mut bad_iface = card.clone();
    bad_iface.supported_interfaces[0].url = "https://attacker.example/a2a/v1".to_string();
    assert_eq!(
        verify_agent_card(&bad_iface, &resolver, None).unwrap_err(),
        SigningError::SignatureVerificationFailed
    );
}

#[test]
fn rejects_missing_signatures_duplicate_keys_and_invalid_required_fields() {
    let (signer, resolver) = test_signer();
    let mut card = sample_card();
    assert!(matches!(
        verify_agent_card(&card, &resolver, None),
        Err(SigningError::InvalidHeader(_))
    ));

    sign_agent_card(&mut card, &signer).expect("sign");
    let raw = serde_json::to_string(&card).unwrap();
    let dup_raw = format!("{{\"name\":\"dup\",{}}}", &raw[1..]);
    assert!(matches!(
        verify_agent_card_raw_json(dup_raw.as_bytes(), &resolver, None),
        Err(SigningError::DuplicateJsonKey(_))
    ));

    let mut empty_ifaces = card.clone();
    empty_ifaces.supported_interfaces.clear();
    assert!(matches!(
        verify_agent_card(&empty_ifaces, &resolver, None),
        Err(SigningError::InvalidHeader(_))
    ));
}

#[test]
fn validation_and_raw_json_error_branches() {
    let (_signer, resolver) = test_signer();
    let base = sample_card();

    let mut bad = base.clone();
    bad.name = " ".to_string();
    assert!(matches!(
        super::validate_agent_card(&bad),
        Err(SigningError::InvalidHeader(_))
    ));

    let mut bad = base.clone();
    bad.description = "".to_string();
    assert!(matches!(
        super::validate_agent_card(&bad),
        Err(SigningError::InvalidHeader(_))
    ));

    let mut bad = base.clone();
    bad.version = "".to_string();
    assert!(matches!(
        super::validate_agent_card(&bad),
        Err(SigningError::InvalidHeader(_))
    ));

    let mut bad = base.clone();
    bad.supported_interfaces[0].url = "".to_string();
    assert!(matches!(
        super::validate_agent_card(&bad),
        Err(SigningError::InvalidHeader(_))
    ));

    let mut bad = base.clone();
    bad.skills[0].id = "".to_string();
    assert!(matches!(
        super::validate_agent_card(&bad),
        Err(SigningError::InvalidHeader(_))
    ));

    // Non-object JSON rejected
    assert!(matches!(
        canonicalize_agent_card_value(&json!([1, 2, 3])),
        Err(SigningError::InvalidHeader(_))
    ));

    // Optional empty object stripped
    let mut with_empty_opt = serde_json::to_value(&base).unwrap();
    with_empty_opt["extraMeta"] = json!({});
    assert_eq!(
        canonicalize_agent_card_value(&with_empty_opt).unwrap(),
        canonicalize_agent_card_jcs(&base).unwrap()
    );

    // Malformed AgentCard JSON & missing signatures in raw JSON
    assert!(matches!(
        verify_agent_card_raw_json(br#"{"name":"only"}"#, &resolver, None),
        Err(SigningError::InvalidHeader(_))
    ));
    let no_sig_bytes = serde_json::to_vec(&base).unwrap();
    assert!(matches!(
        verify_agent_card_raw_json(&no_sig_bytes, &resolver, None),
        Err(SigningError::InvalidHeader(_))
    ));
}
