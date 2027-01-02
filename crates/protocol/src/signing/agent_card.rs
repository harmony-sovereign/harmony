//! A2A v1.0 `AgentCard` schema, default-stripping JCS canonicalization, and EdDSA JWS signing/verification (`H-02`).

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::jcs::{canonicalize_jcs, parse_json_no_duplicates};
use super::jws::{verify_detached_jws, DetachedJws, JwsSigner, KeyResolver, ResolvedVerifyingKey};
use super::SigningError;

/// Supported A2A v1.0 protocol interface binding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentInterface {
    /// Base endpoint URL for this binding.
    pub url: String,
    /// Protocol binding identifier (`"HTTP+JSON"`, `"JSONRPC"`, or `"GRPC"`).
    pub protocol_binding: String,
    /// Optional tenant scope.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tenant: Option<String>,
    /// Optional A2A protocol version (e.g. `"1.0"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol_version: Option<String>,
}

/// Optional A2A v1.0 agent capability flags.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentCapabilities {
    /// Whether SSE streaming (`SendStreamingMessage`) is supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub streaming: Option<bool>,
    /// Whether webhook push notifications are supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub push_notifications: Option<bool>,
    /// Whether task state transition history is recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_transition_history: Option<bool>,
    /// Whether an authenticated extended agent card is available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extended_agent_card: Option<bool>,
}

/// A2A v1.0 advertised skill descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentSkill {
    /// Stable machine-readable skill identifier.
    pub id: String,
    /// Human-readable skill name.
    pub name: String,
    /// Description of what the skill does.
    pub description: String,
    /// Optional discovery tags.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    /// Optional example prompts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub examples: Vec<String>,
    /// Optional skill-specific input media types.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input_modes: Vec<String>,
    /// Optional skill-specific output media types.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub output_modes: Vec<String>,
}

/// A2A v1.0 `AgentCard` discovery document with detached JWS `signatures[]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentCard {
    /// Human-readable agent name.
    pub name: String,
    /// Human-readable agent description.
    pub description: String,
    /// Agent version string.
    pub version: String,
    /// Supported protocol bindings (`HTTP+JSON`, `JSONRPC`, optional `GRPC`).
    pub supported_interfaces: Vec<AgentInterface>,
    /// Optional agent capability flags.
    pub capabilities: AgentCapabilities,
    /// Default accepted input MIME types.
    pub default_input_modes: Vec<String>,
    /// Default emitted output MIME types.
    pub default_output_modes: Vec<String>,
    /// Advertised skills.
    pub skills: Vec<AgentSkill>,
    /// Optional tenant scope.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tenant: Option<String>,
    /// Detached JWS signatures over the default-stripped canonical `AgentCard`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub signatures: Vec<DetachedJws>,
}

const REQUIRED_TOP_LEVEL_KEYS: &[&str] = &[
    "name",
    "description",
    "version",
    "supportedInterfaces",
    "capabilities",
    "defaultInputModes",
    "defaultOutputModes",
    "skills",
];

fn strip_optional_defaults_in_value(val: Value, is_required_field: bool) -> Option<Value> {
    match val {
        Value::Null => {
            if is_required_field {
                Some(Value::Null)
            } else {
                None
            }
        }
        Value::Bool(false) => {
            if is_required_field {
                Some(Value::Bool(false))
            } else {
                None
            }
        }
        Value::Array(arr) => {
            let cleaned: Vec<Value> = arr
                .into_iter()
                .filter_map(|item| strip_optional_defaults_in_value(item, true))
                .collect();
            if cleaned.is_empty() && !is_required_field {
                None
            } else {
                Some(Value::Array(cleaned))
            }
        }
        Value::Object(map) => {
            let mut out = Map::new();
            for (k, v) in map {
                if let Some(cleaned) = strip_optional_defaults_in_value(v, false) {
                    out.insert(k, cleaned);
                }
            }
            if out.is_empty() && !is_required_field {
                None
            } else {
                Some(Value::Object(out))
            }
        }
        other => Some(other),
    }
}

/// Validate required A2A v1.0 `AgentCard` fields.
pub fn validate_agent_card(card: &AgentCard) -> Result<(), SigningError> {
    if card.name.trim().is_empty() {
        return Err(SigningError::InvalidHeader(
            "AgentCard missing required non-empty 'name'".to_string(),
        ));
    }
    if card.description.trim().is_empty() {
        return Err(SigningError::InvalidHeader(
            "AgentCard missing required non-empty 'description'".to_string(),
        ));
    }
    if card.version.trim().is_empty() {
        return Err(SigningError::InvalidHeader(
            "AgentCard missing required non-empty 'version'".to_string(),
        ));
    }
    if card.supported_interfaces.is_empty() {
        return Err(SigningError::InvalidHeader(
            "AgentCard must declare at least one supportedInterfaces entry".to_string(),
        ));
    }
    for (idx, iface) in card.supported_interfaces.iter().enumerate() {
        if iface.url.trim().is_empty() || iface.protocol_binding.trim().is_empty() {
            return Err(SigningError::InvalidHeader(format!(
                "AgentCard supportedInterfaces[{idx}] requires non-empty url and protocolBinding"
            )));
        }
    }
    for (idx, skill) in card.skills.iter().enumerate() {
        if skill.id.trim().is_empty()
            || skill.name.trim().is_empty()
            || skill.description.trim().is_empty()
        {
            return Err(SigningError::InvalidHeader(format!(
                "AgentCard skills[{idx}] requires non-empty id, name, and description"
            )));
        }
    }
    Ok(())
}

/// Canonicalize an `AgentCard` JSON [`Value`] after stripping `signatures` and default-valued optional fields.
pub fn canonicalize_agent_card_value(val: &Value) -> Result<Vec<u8>, SigningError> {
    let obj = val.as_object().ok_or_else(|| {
        SigningError::InvalidHeader("AgentCard JSON must be an object".to_string())
    })?;
    let mut cleaned = Map::new();
    for (k, v) in obj {
        if k == "signatures" {
            continue;
        }
        let is_required = REQUIRED_TOP_LEVEL_KEYS.contains(&k.as_str());
        if let Some(stripped) = strip_optional_defaults_in_value(v.clone(), is_required) {
            cleaned.insert(k.clone(), stripped);
        }
    }
    canonicalize_jcs(&Value::Object(cleaned))
}

/// Canonicalize an [`AgentCard`] into RFC 8785 JCS bytes (stripping `signatures` and default optional fields).
pub fn canonicalize_agent_card_jcs(card: &AgentCard) -> Result<Vec<u8>, SigningError> {
    let val = serde_json::to_value(card).map_err(|e| SigningError::JsonSerialize(e.to_string()))?;
    canonicalize_agent_card_value(&val)
}

/// Sign an [`AgentCard`] with `signer` and set its `signatures` entry.
pub fn sign_agent_card(card: &mut AgentCard, signer: &dyn JwsSigner) -> Result<(), SigningError> {
    validate_agent_card(card)?;
    let canonical = canonicalize_agent_card_jcs(card)?;
    let jws = signer.sign_jcs(&canonical)?;
    card.signatures.push(jws);
    Ok(())
}

/// Verify an [`AgentCard`]'s `signatures[0]` against `resolver`.
pub fn verify_agent_card(
    card: &AgentCard,
    resolver: &dyn KeyResolver,
    now_ms: Option<u64>,
) -> Result<ResolvedVerifyingKey, SigningError> {
    validate_agent_card(card)?;
    let jws = card
        .signatures
        .first()
        .ok_or_else(|| SigningError::InvalidHeader("AgentCard has no signatures".to_string()))?;
    let canonical = canonicalize_agent_card_jcs(card)?;
    verify_detached_jws(jws, &canonical, resolver, now_ms)
}

/// Parse raw `AgentCard` JSON (rejecting duplicate keys), validate required fields, and verify `signatures[0]`.
pub fn verify_agent_card_raw_json(
    raw_json: &[u8],
    resolver: &dyn KeyResolver,
    now_ms: Option<u64>,
) -> Result<(AgentCard, ResolvedVerifyingKey), SigningError> {
    let val = parse_json_no_duplicates(raw_json)?;
    let card: AgentCard = serde_json::from_value(val.clone())
        .map_err(|e| SigningError::InvalidHeader(format!("malformed AgentCard: {e}")))?;
    validate_agent_card(&card)?;
    let jws = card
        .signatures
        .first()
        .ok_or_else(|| SigningError::InvalidHeader("AgentCard has no signatures".to_string()))?;
    let canonical = canonicalize_agent_card_value(&val)?;
    let resolved = verify_detached_jws(jws, &canonical, resolver, now_ms)?;
    Ok((card, resolved))
}

#[cfg(test)]
#[path = "agent_card_tests.rs"]
mod tests;
