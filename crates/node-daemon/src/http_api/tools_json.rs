//! OpenAI `tools` / `tool_choice` / `response_format` resolution, system tool-prompt
//! injection, canonical cache fingerprinting, and structured `tool_calls` extraction.

use compute_plane::JsonGrammarMasker;
use protocol::GrammarConstraint;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub(crate) struct OpenAiFunctionDef {
    pub(crate) name: String,
    #[serde(default)]
    pub(crate) description: Option<String>,
    #[serde(default)]
    pub(crate) parameters: Option<Value>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub(crate) struct OpenAiToolSpec {
    #[serde(rename = "type")]
    pub(crate) kind: String,
    pub(crate) function: OpenAiFunctionDef,
}

fn default_schema_name() -> String {
    "response".to_string()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub(crate) struct ResponseFormatJsonSchema {
    #[serde(default = "default_schema_name")]
    pub(crate) name: String,
    pub(crate) schema: Value,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub(crate) struct ResponseFormatSpec {
    #[serde(rename = "type")]
    pub(crate) kind: String,
    #[serde(default)]
    pub(crate) json_schema: Option<ResponseFormatJsonSchema>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub(crate) struct OpenAiFunctionCall {
    pub(crate) name: String,
    pub(crate) arguments: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub(crate) struct OpenAiToolCall {
    pub(crate) id: String,
    #[serde(rename = "type")]
    pub(crate) kind: String,
    pub(crate) function: OpenAiFunctionCall,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct ToolPromptResolution {
    pub(crate) grammar: Option<GrammarConstraint>,
    pub(crate) tool_system_prompt: Option<String>,
    pub(crate) allowed_tools: Vec<String>,
    pub(crate) forced_tool_name: Option<String>,
    pub(crate) tool_mode_active: bool,
    pub(crate) suppress_content_deltas: bool,
}

pub(crate) fn resolve_grammar_and_tool_prompt(
    tools: Option<&[OpenAiToolSpec]>,
    tool_choice: Option<&Value>,
    response_format: Option<&ResponseFormatSpec>,
) -> Result<ToolPromptResolution, String> {
    let mut allowed_tools = Vec::new();
    let mut tool_defs_compact = Vec::new();
    if let Some(specs) = tools {
        for spec in specs {
            if spec.kind != "function" {
                return Err(format!("unsupported tool type '{}'", spec.kind));
            }
            let name = spec.function.name.trim();
            if name.is_empty() {
                return Err("tool function.name must not be empty".to_string());
            }
            allowed_tools.push(name.to_string());
            tool_defs_compact.push(json!({
                "name": name,
                "description": spec.function.description,
                "parameters": spec.function.parameters.clone().unwrap_or_else(|| json!({"type": "object"})),
            }));
        }
    }

    let (choice_mode, forced_tool_name) = match tool_choice {
        None => (
            if allowed_tools.is_empty() {
                "none"
            } else {
                "auto"
            },
            None,
        ),
        Some(Value::String(s)) => match s.as_str() {
            "none" | "auto" | "required" => (s.as_str(), None),
            other => return Err(format!("unsupported tool_choice '{other}'")),
        },
        Some(Value::Object(map)) => {
            let kind = map.get("type").and_then(Value::as_str).unwrap_or("");
            let fn_name = map
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            match (kind, fn_name) {
                ("function", Some(name)) => {
                    if !allowed_tools.iter().any(|t| t == name) {
                        return Err(format!("forced tool '{name}' is not declared in tools"));
                    }
                    ("forced", Some(name.to_string()))
                }
                _ => return Err("invalid object tool_choice specification".to_string()),
            }
        }
        Some(_) => return Err("tool_choice must be a string or function object".to_string()),
    };

    if (choice_mode == "required" || choice_mode == "forced") && allowed_tools.is_empty() {
        return Err("tool_choice requires a non-empty tools list".to_string());
    }

    let tool_mode_active = !allowed_tools.is_empty() && choice_mode != "none";
    let tool_system_prompt = if tool_mode_active {
        let catalog = serde_json::to_string(&tool_defs_compact).unwrap_or_else(|_| "[]".into());
        Some(format!(
            "You have access to these function tools: {catalog}. \
             To call a tool, respond ONLY with a JSON object of the form \
             {{\"name\":\"<tool_name>\",\"arguments\":{{...}}}}."
        ))
    } else {
        None
    };

    let mut suppress_content_deltas = false;
    let grammar = if tool_mode_active && (choice_mode == "required" || choice_mode == "forced") {
        suppress_content_deltas = true;
        let tools_json = serde_json::to_string(&tool_defs_compact).unwrap_or_else(|_| "[]".into());
        let g = GrammarConstraint::ToolCall {
            tools_json,
            forced_tool_name: forced_tool_name.clone(),
        };
        let _ = JsonGrammarMasker::from_constraint(g.clone())?;
        Some(g)
    } else if let Some(rf) = response_format {
        match rf.kind.as_str() {
            "text" => None,
            "json_object" => Some(GrammarConstraint::JsonObject),
            "json_schema" => {
                let spec = rf.json_schema.as_ref().ok_or_else(|| {
                    "response_format 'json_schema' requires 'json_schema' object".to_string()
                })?;
                let schema_json = serde_json::to_string(&spec.schema)
                    .map_err(|e| format!("invalid json_schema: {e}"))?;
                let g = GrammarConstraint::JsonSchema {
                    name: spec.name.clone(),
                    schema_json,
                };
                let _ = JsonGrammarMasker::from_constraint(g.clone())?;
                Some(g)
            }
            other => return Err(format!("unsupported response_format type '{other}'")),
        }
    } else {
        None
    };

    Ok(ToolPromptResolution {
        grammar,
        tool_system_prompt,
        allowed_tools,
        forced_tool_name,
        tool_mode_active,
        suppress_content_deltas,
    })
}

pub(crate) fn extract_tool_calls(
    raw_text: &str,
    allowed_tools: &[String],
    forced_tool_name: Option<&str>,
) -> Option<Vec<OpenAiToolCall>> {
    let trimmed = raw_text.trim();
    let stripped = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .map(|s| s.trim().strip_suffix("```").unwrap_or(s).trim())
        .unwrap_or(trimmed);
    let parsed: Value = serde_json::from_str(stripped).ok()?;
    let items: Vec<&Value> = match &parsed {
        Value::Object(_) => vec![&parsed],
        Value::Array(arr) => arr.iter().collect(),
        _ => return None,
    };
    let mut out = Vec::new();
    for (idx, item) in items.into_iter().enumerate() {
        let name = item.get("name").and_then(Value::as_str)?.trim();
        if !allowed_tools.iter().any(|t| t == name) {
            return None;
        }
        if let Some(forced) = forced_tool_name {
            if name != forced {
                return None;
            }
        }
        let args_str = match item.get("arguments") {
            Some(Value::String(s)) => s.clone(),
            Some(other) => serde_json::to_string(other).ok()?,
            None => "{}".to_string(),
        };
        let mut h = blake3::Hasher::new();
        h.update(name.as_bytes());
        h.update(args_str.as_bytes());
        h.update(&(idx as u64).to_le_bytes());
        let hash = h.finalize();
        let id = format!("call_{}", &hash.to_hex()[..16]);
        out.push(OpenAiToolCall {
            id,
            kind: "function".to_string(),
            function: OpenAiFunctionCall {
                name: name.to_string(),
                arguments: args_str,
            },
        });
    }
    (!out.is_empty()).then_some(out)
}

pub(crate) fn canonical_format_key(
    tools: Option<&[OpenAiToolSpec]>,
    tool_choice: Option<&Value>,
    response_format: Option<&ResponseFormatSpec>,
) -> String {
    serde_json::to_string(&json!({
        "tools": tools,
        "tool_choice": tool_choice,
        "response_format": response_format,
    }))
    .unwrap_or_default()
}
