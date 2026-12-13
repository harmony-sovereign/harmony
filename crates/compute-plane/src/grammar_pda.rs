//! Incremental pushdown automaton (PDA) state machine and schema compiler for [`super::grammar::JsonGrammarMasker`].

use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub(super) enum SchemaNode {
    Object {
        properties: BTreeMap<String, Arc<SchemaNode>>,
        required: BTreeSet<String>,
        allow_additional: bool,
    },
    Array {
        items: Arc<SchemaNode>,
    },
    String {
        enum_values: Option<Vec<String>>,
    },
    Integer,
    Number,
    Boolean,
    Null,
    Any,
}

#[derive(Debug, Clone)]
pub(super) enum RootSpec {
    Schema(Arc<SchemaNode>),
    ToolCall {
        tools: BTreeMap<String, Arc<SchemaNode>>,
        allowed_names: Vec<String>,
    },
}

pub(super) fn parse_schema_node(val: &Value) -> Result<Arc<SchemaNode>, String> {
    let Some(obj) = val.as_object() else {
        return Err("JSON schema must be a JSON object".to_string());
    };
    if let Some(enum_arr) = obj.get("enum").and_then(Value::as_array) {
        let strings: Vec<String> = enum_arr
            .iter()
            .filter_map(Value::as_str)
            .map(ToOwned::to_owned)
            .collect();
        if !strings.is_empty() && strings.len() == enum_arr.len() {
            return Ok(Arc::new(SchemaNode::String {
                enum_values: Some(strings),
            }));
        }
    }
    let kind = obj
        .get("type")
        .and_then(Value::as_str)
        .or_else(|| obj.contains_key("properties").then_some("object"));
    match kind {
        Some("object") => {
            let mut properties = BTreeMap::new();
            if let Some(props) = obj.get("properties").and_then(Value::as_object) {
                for (k, v) in props {
                    properties.insert(k.clone(), parse_schema_node(v)?);
                }
            }
            let mut required = BTreeSet::new();
            if let Some(req) = obj.get("required").and_then(Value::as_array) {
                for item in req {
                    if let Some(s) = item.as_str() {
                        required.insert(s.to_string());
                        properties
                            .entry(s.to_string())
                            .or_insert_with(|| Arc::new(SchemaNode::Any));
                    }
                }
            }
            let allow_additional = obj
                .get("additionalProperties")
                .and_then(Value::as_bool)
                .unwrap_or(properties.is_empty());
            Ok(Arc::new(SchemaNode::Object {
                properties,
                required,
                allow_additional,
            }))
        }
        Some("array") => {
            let items = match obj.get("items") {
                Some(item_val) => parse_schema_node(item_val)?,
                None => Arc::new(SchemaNode::Any),
            };
            Ok(Arc::new(SchemaNode::Array { items }))
        }
        Some("string") => Ok(Arc::new(SchemaNode::String { enum_values: None })),
        Some("integer") => Ok(Arc::new(SchemaNode::Integer)),
        Some("number") => Ok(Arc::new(SchemaNode::Number)),
        Some("boolean") => Ok(Arc::new(SchemaNode::Boolean)),
        Some("null") => Ok(Arc::new(SchemaNode::Null)),
        None => Ok(Arc::new(SchemaNode::Any)),
        Some(other) => Err(format!("unsupported JSON schema type '{other}'")),
    }
}

pub(super) type ParsedTools = (BTreeMap<String, Arc<SchemaNode>>, Vec<String>);

pub(super) fn parse_tools_spec(
    tools_json: &str,
    forced_tool_name: Option<&str>,
) -> Result<ParsedTools, String> {
    let parsed: Value =
        serde_json::from_str(tools_json).map_err(|e| format!("invalid tools_json: {e}"))?;
    let arr = parsed
        .as_array()
        .ok_or_else(|| "tools_json must be a JSON array".to_string())?;
    let mut list = Vec::with_capacity(arr.len());
    for entry in arr {
        let fn_obj = entry.get("function").unwrap_or(entry);
        let name = fn_obj
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "tool entry missing non-empty 'name'".to_string())?
            .to_string();
        let parameters = match fn_obj.get("parameters") {
            Some(p) if !p.is_null() => parse_schema_node(p)?,
            _ => Arc::new(SchemaNode::Object {
                properties: BTreeMap::new(),
                required: BTreeSet::new(),
                allow_additional: true,
            }),
        };
        list.push((name, parameters));
    }
    if let Some(forced) = forced_tool_name {
        list.retain(|(n, _)| n == forced);
        if list.is_empty() {
            return Err(format!("forced_tool_name '{forced}' not found in tools"));
        }
    }
    if list.is_empty() {
        return Err("ToolCall grammar requires at least one tool".to_string());
    }
    let mut map = BTreeMap::new();
    let mut names = Vec::with_capacity(list.len());
    for (name, params) in list {
        names.push(name.clone());
        map.insert(name, params);
    }
    Ok((map, names))
}

pub(super) fn synthesize_root(spec: &RootSpec) -> String {
    match spec {
        RootSpec::Schema(node) => synthesize_value(node).to_string(),
        RootSpec::ToolCall {
            tools,
            allowed_names,
        } => {
            let name = allowed_names
                .first()
                .cloned()
                .unwrap_or_else(|| "tool".to_string());
            let args = tools
                .get(&name)
                .map(|s| synthesize_value(s))
                .unwrap_or_else(|| json!({}));
            json!({ "name": name, "arguments": args }).to_string()
        }
    }
}

fn synthesize_value(node: &SchemaNode) -> Value {
    match node {
        SchemaNode::Object {
            properties,
            required,
            ..
        } => {
            let mut map = serde_json::Map::new();
            let keys: Vec<String> = if !required.is_empty() {
                required.iter().cloned().collect()
            } else {
                properties.keys().take(1).cloned().collect()
            };
            for key in keys {
                let child = properties
                    .get(&key)
                    .map(|s| synthesize_value(s))
                    .unwrap_or_else(|| json!("ok"));
                map.insert(key, child);
            }
            Value::Object(map)
        }
        SchemaNode::Array { items } => Value::Array(vec![synthesize_value(items)]),
        SchemaNode::String { enum_values } => Value::String(
            enum_values
                .as_ref()
                .and_then(|v| v.first())
                .cloned()
                .unwrap_or_else(|| "ok".to_string()),
        ),
        SchemaNode::Integer => json!(1),
        SchemaNode::Number => json!(1.0),
        SchemaNode::Boolean => json!(true),
        SchemaNode::Null => Value::Null,
        SchemaNode::Any => json!({ "ok": true }),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ObjPhase {
    StartOrKey,
    KeyString,
    AfterKey,
    ExpectValue,
    AfterValue,
    ExpectKey,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrPhase {
    StartOrFirst,
    AfterItem,
    ExpectItem,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumPhase {
    AfterMinus,
    LeadingZero,
    IntDigits,
    Dot,
    FracDigits,
    ExpSign,
    ExpSignDone,
    ExpDigits,
}

impl NumPhase {
    fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::LeadingZero | Self::IntDigits | Self::FracDigits | Self::ExpDigits
        )
    }
}

#[derive(Debug, Clone)]
enum Frame {
    ExpectValue(Arc<SchemaNode>),
    Object {
        schema: Arc<SchemaNode>,
        is_tool_call_root: bool,
        phase: ObjPhase,
        seen_keys: BTreeSet<String>,
        key_buf: String,
        escaped: bool,
        unicode_rem: u8,
        current_key: Option<String>,
        chosen_tool: Option<String>,
    },
    Array {
        items: Arc<SchemaNode>,
        phase: ArrPhase,
    },
    String {
        enum_values: Option<Vec<String>>,
        capture_for_tool_name: bool,
        buf: String,
        escaped: bool,
        unicode_rem: u8,
    },
    Number {
        integer_only: bool,
        phase: NumPhase,
    },
    Literal {
        expected: &'static [u8],
        pos: usize,
    },
}

#[derive(Debug, Clone)]
pub(super) struct ParserState {
    stack: Vec<Frame>,
    pub(super) root_done: bool,
    pub(super) invalid: bool,
    tool_map: BTreeMap<String, Arc<SchemaNode>>,
}

impl ParserState {
    pub(super) fn new(spec: &RootSpec) -> Self {
        match spec {
            RootSpec::Schema(root_schema) => Self {
                stack: vec![Frame::ExpectValue(root_schema.clone())],
                root_done: false,
                invalid: false,
                tool_map: BTreeMap::new(),
            },
            RootSpec::ToolCall {
                tools,
                allowed_names,
            } => {
                let mut props = BTreeMap::new();
                props.insert(
                    "name".to_string(),
                    Arc::new(SchemaNode::String {
                        enum_values: Some(allowed_names.clone()),
                    }),
                );
                props.insert("arguments".to_string(), Arc::new(SchemaNode::Any));
                let mut req = BTreeSet::new();
                req.insert("name".to_string());
                req.insert("arguments".to_string());
                let envelope = Arc::new(SchemaNode::Object {
                    properties: props,
                    required: req,
                    allow_additional: false,
                });
                Self {
                    stack: vec![Frame::ExpectValue(envelope)],
                    root_done: false,
                    invalid: false,
                    tool_map: tools.clone(),
                }
            }
        }
    }

    pub(super) fn feed_str(&mut self, s: &str) {
        for ch in s.chars() {
            if self.invalid {
                return;
            }
            self.feed_char(ch);
        }
    }

    fn feed_char(&mut self, ch: char) {
        loop {
            if self.invalid {
                return;
            }
            if self.root_done {
                if is_json_ws(ch) {
                    return;
                }
                self.invalid = true;
                return;
            }
            let Some(top) = self.stack.last_mut() else {
                self.invalid = true;
                return;
            };
            match top {
                Frame::ExpectValue(schema) => {
                    if is_json_ws(ch) {
                        return;
                    }
                    let schema = schema.clone();
                    let _ = self.stack.pop();
                    self.start_value(schema, ch, false);
                    return;
                }
                Frame::Object { .. } => {
                    self.step_object(ch);
                    return;
                }
                Frame::Array { .. } => {
                    self.step_array(ch);
                    return;
                }
                Frame::String { .. } => {
                    self.step_string(ch);
                    return;
                }
                Frame::Literal { expected, pos } => {
                    let b = *expected.get(*pos).unwrap_or(&0);
                    if ch as u32 != u32::from(b) {
                        self.invalid = true;
                        return;
                    }
                    *pos += 1;
                    if *pos == expected.len() {
                        let _ = self.stack.pop();
                        self.on_value_completed(None);
                    }
                    return;
                }
                Frame::Number {
                    integer_only,
                    phase,
                } => {
                    if step_number(*integer_only, phase, ch) {
                        return;
                    }
                    if !phase.is_terminal() {
                        self.invalid = true;
                        return;
                    }
                    let _ = self.stack.pop();
                    self.on_value_completed(None);
                }
            }
        }
    }

    fn start_value(&mut self, schema: Arc<SchemaNode>, ch: char, capture_tool_name: bool) {
        if self.stack.len() > 64 {
            self.invalid = true;
            return;
        }
        let is_tool_call_root = !self.tool_map.is_empty() && self.stack.is_empty();
        match schema.as_ref() {
            SchemaNode::Object { .. } => {
                if ch == '{' {
                    self.stack.push(Frame::Object {
                        schema,
                        is_tool_call_root,
                        phase: ObjPhase::StartOrKey,
                        seen_keys: BTreeSet::new(),
                        key_buf: String::new(),
                        escaped: false,
                        unicode_rem: 0,
                        current_key: None,
                        chosen_tool: None,
                    });
                } else {
                    self.invalid = true;
                }
            }
            SchemaNode::Array { items } => {
                if ch == '[' {
                    self.stack.push(Frame::Array {
                        items: items.clone(),
                        phase: ArrPhase::StartOrFirst,
                    });
                } else {
                    self.invalid = true;
                }
            }
            SchemaNode::String { enum_values } => {
                if ch == '"' {
                    self.stack.push(Frame::String {
                        enum_values: enum_values.clone(),
                        capture_for_tool_name: capture_tool_name,
                        buf: String::new(),
                        escaped: false,
                        unicode_rem: 0,
                    });
                } else {
                    self.invalid = true;
                }
            }
            SchemaNode::Integer => self.start_number(true, ch),
            SchemaNode::Number => self.start_number(false, ch),
            SchemaNode::Boolean => match ch {
                't' => self.stack.push(Frame::Literal {
                    expected: b"true",
                    pos: 1,
                }),
                'f' => self.stack.push(Frame::Literal {
                    expected: b"false",
                    pos: 1,
                }),
                _ => self.invalid = true,
            },
            SchemaNode::Null => {
                if ch == 'n' {
                    self.stack.push(Frame::Literal {
                        expected: b"null",
                        pos: 1,
                    });
                } else {
                    self.invalid = true;
                }
            }
            SchemaNode::Any => match ch {
                '{' => self.start_value(
                    Arc::new(SchemaNode::Object {
                        properties: BTreeMap::new(),
                        required: BTreeSet::new(),
                        allow_additional: true,
                    }),
                    ch,
                    false,
                ),
                '[' => self.start_value(
                    Arc::new(SchemaNode::Array {
                        items: Arc::new(SchemaNode::Any),
                    }),
                    ch,
                    false,
                ),
                '"' => self.start_value(
                    Arc::new(SchemaNode::String { enum_values: None }),
                    ch,
                    false,
                ),
                't' | 'f' => self.start_value(Arc::new(SchemaNode::Boolean), ch, false),
                'n' => self.start_value(Arc::new(SchemaNode::Null), ch, false),
                '-' | '0'..='9' => self.start_number(false, ch),
                _ => self.invalid = true,
            },
        }
    }

    fn start_number(&mut self, integer_only: bool, ch: char) {
        let phase = match ch {
            '-' => NumPhase::AfterMinus,
            '0' => NumPhase::LeadingZero,
            '1'..='9' => NumPhase::IntDigits,
            _ => {
                self.invalid = true;
                return;
            }
        };
        self.stack.push(Frame::Number {
            integer_only,
            phase,
        });
    }

    fn step_object(&mut self, ch: char) {
        let Some(Frame::Object {
            schema,
            is_tool_call_root,
            phase,
            seen_keys,
            key_buf,
            escaped,
            unicode_rem,
            current_key,
            chosen_tool,
        }) = self.stack.last_mut()
        else {
            self.invalid = true;
            return;
        };
        let SchemaNode::Object {
            properties,
            required,
            allow_additional,
        } = schema.as_ref()
        else {
            self.invalid = true;
            return;
        };
        match *phase {
            ObjPhase::StartOrKey => {
                if is_json_ws(ch) {
                    return;
                }
                if ch == '}' {
                    if !required.iter().all(|k| seen_keys.contains(k)) {
                        self.invalid = true;
                        return;
                    }
                    let _ = self.stack.pop();
                    self.on_value_completed(None);
                } else if ch == '"' {
                    key_buf.clear();
                    *escaped = false;
                    *unicode_rem = 0;
                    *phase = ObjPhase::KeyString;
                } else {
                    self.invalid = true;
                }
            }
            ObjPhase::KeyString => {
                let Some(done) = step_string_char(key_buf, escaped, unicode_rem, ch) else {
                    self.invalid = true;
                    return;
                };
                if !done {
                    if !obj_key_prefix_valid(
                        *is_tool_call_root,
                        *allow_additional,
                        properties,
                        seen_keys,
                        key_buf,
                    ) {
                        self.invalid = true;
                    }
                    return;
                }
                if !obj_key_complete_valid(
                    *is_tool_call_root,
                    *allow_additional,
                    properties,
                    seen_keys,
                    key_buf,
                ) {
                    self.invalid = true;
                    return;
                }
                let key = std::mem::take(key_buf);
                seen_keys.insert(key.clone());
                *current_key = Some(key);
                *phase = ObjPhase::AfterKey;
            }
            ObjPhase::AfterKey => {
                if is_json_ws(ch) {
                    return;
                }
                if ch == ':' {
                    *phase = ObjPhase::ExpectValue;
                } else {
                    self.invalid = true;
                }
            }
            ObjPhase::ExpectValue => {
                if is_json_ws(ch) {
                    return;
                }
                let key = current_key.clone().unwrap_or_default();
                let is_tc_root = *is_tool_call_root;
                let chosen = chosen_tool.clone();
                let val_schema = if is_tc_root && key == "arguments" {
                    let Some(tool_name) = chosen else {
                        self.invalid = true;
                        return;
                    };
                    self.tool_map
                        .get(&tool_name)
                        .cloned()
                        .unwrap_or_else(|| Arc::new(SchemaNode::Any))
                } else {
                    properties
                        .get(&key)
                        .cloned()
                        .unwrap_or_else(|| Arc::new(SchemaNode::Any))
                };
                *phase = ObjPhase::AfterValue;
                let capture_tool = is_tc_root && key == "name";
                self.start_value(val_schema, ch, capture_tool);
            }
            ObjPhase::AfterValue => {
                if is_json_ws(ch) {
                    return;
                }
                if ch == '}' {
                    if !required.iter().all(|k| seen_keys.contains(k)) {
                        self.invalid = true;
                        return;
                    }
                    let _ = self.stack.pop();
                    self.on_value_completed(None);
                } else if ch == ',' {
                    let has_more = *allow_additional
                        || properties.is_empty()
                        || properties.keys().any(|k| !seen_keys.contains(k));
                    if !has_more {
                        self.invalid = true;
                        return;
                    }
                    *phase = ObjPhase::ExpectKey;
                } else {
                    self.invalid = true;
                }
            }
            ObjPhase::ExpectKey => {
                if is_json_ws(ch) {
                    return;
                }
                if ch == '"' {
                    key_buf.clear();
                    *escaped = false;
                    *unicode_rem = 0;
                    *phase = ObjPhase::KeyString;
                } else {
                    self.invalid = true;
                }
            }
        }
    }

    fn step_array(&mut self, ch: char) {
        let Some(Frame::Array { items, phase }) = self.stack.last_mut() else {
            self.invalid = true;
            return;
        };
        let item_schema = items.clone();
        match *phase {
            ArrPhase::StartOrFirst => {
                if is_json_ws(ch) {
                    return;
                }
                if ch == ']' {
                    let _ = self.stack.pop();
                    self.on_value_completed(None);
                } else {
                    *phase = ArrPhase::AfterItem;
                    self.start_value(item_schema, ch, false);
                }
            }
            ArrPhase::AfterItem => {
                if is_json_ws(ch) {
                    return;
                }
                if ch == ']' {
                    let _ = self.stack.pop();
                    self.on_value_completed(None);
                } else if ch == ',' {
                    *phase = ArrPhase::ExpectItem;
                } else {
                    self.invalid = true;
                }
            }
            ArrPhase::ExpectItem => {
                if is_json_ws(ch) {
                    return;
                }
                *phase = ArrPhase::AfterItem;
                self.start_value(item_schema, ch, false);
            }
        }
    }

    fn step_string(&mut self, ch: char) {
        let Some(Frame::String {
            enum_values,
            capture_for_tool_name,
            buf,
            escaped,
            unicode_rem,
        }) = self.stack.last_mut()
        else {
            self.invalid = true;
            return;
        };
        let Some(done) = step_string_char(buf, escaped, unicode_rem, ch) else {
            self.invalid = true;
            return;
        };
        if !done {
            if let Some(allowed) = enum_values {
                if !allowed.iter().any(|v| v.starts_with(buf.as_str())) {
                    self.invalid = true;
                }
            }
            return;
        }
        if let Some(allowed) = enum_values {
            if !allowed.iter().any(|v| v == buf) {
                self.invalid = true;
                return;
            }
        }
        let captured = capture_for_tool_name.then(|| std::mem::take(buf));
        let _ = self.stack.pop();
        self.on_value_completed(captured);
    }

    fn on_value_completed(&mut self, captured_tool_name: Option<String>) {
        if self.stack.is_empty() {
            self.root_done = true;
            return;
        }
        if let Some(tool_name) = captured_tool_name {
            if let Some(Frame::Object { chosen_tool, .. }) = self.stack.last_mut() {
                *chosen_tool = Some(tool_name);
            }
        }
    }
}

fn is_json_ws(ch: char) -> bool {
    matches!(ch, ' ' | '\t' | '\n' | '\r')
}

fn obj_key_prefix_valid(
    is_tool_call_root: bool,
    allow_additional: bool,
    properties: &BTreeMap<String, Arc<SchemaNode>>,
    seen_keys: &BTreeSet<String>,
    key_buf: &str,
) -> bool {
    if is_tool_call_root {
        let expected = if !seen_keys.contains("name") {
            "name"
        } else if !seen_keys.contains("arguments") {
            "arguments"
        } else {
            ""
        };
        return !expected.is_empty() && expected.starts_with(key_buf);
    }
    if !allow_additional && !properties.is_empty() {
        return properties
            .keys()
            .any(|k| !seen_keys.contains(k) && k.starts_with(key_buf));
    }
    true
}

fn obj_key_complete_valid(
    is_tool_call_root: bool,
    allow_additional: bool,
    properties: &BTreeMap<String, Arc<SchemaNode>>,
    seen_keys: &BTreeSet<String>,
    key_buf: &str,
) -> bool {
    if seen_keys.contains(key_buf) {
        return false;
    }
    if is_tool_call_root {
        let expected = if !seen_keys.contains("name") {
            "name"
        } else {
            "arguments"
        };
        return key_buf == expected;
    }
    allow_additional || properties.is_empty() || properties.contains_key(key_buf)
}

fn step_string_char(
    buf: &mut String,
    escaped: &mut bool,
    unicode_rem: &mut u8,
    ch: char,
) -> Option<bool> {
    if *unicode_rem > 0 {
        if !ch.is_ascii_hexdigit() {
            return None;
        }
        *unicode_rem -= 1;
        buf.push(ch);
        return Some(false);
    }
    if *escaped {
        *escaped = false;
        let decoded = match ch {
            '"' => '"',
            '\\' => '\\',
            '/' => '/',
            'b' => '\u{0008}',
            'f' => '\u{000c}',
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            'u' => {
                *unicode_rem = 4;
                return Some(false);
            }
            _ => return None,
        };
        buf.push(decoded);
        return Some(false);
    }
    match ch {
        '"' => Some(true),
        '\\' => {
            *escaped = true;
            Some(false)
        }
        c if (c as u32) < 0x20 => None,
        c => {
            buf.push(c);
            Some(false)
        }
    }
}

fn step_number(integer_only: bool, phase: &mut NumPhase, ch: char) -> bool {
    match *phase {
        NumPhase::AfterMinus => match ch {
            '0' => {
                *phase = NumPhase::LeadingZero;
                true
            }
            '1'..='9' => {
                *phase = NumPhase::IntDigits;
                true
            }
            _ => false,
        },
        NumPhase::LeadingZero => match ch {
            '.' if !integer_only => {
                *phase = NumPhase::Dot;
                true
            }
            'e' | 'E' if !integer_only => {
                *phase = NumPhase::ExpSign;
                true
            }
            _ => false,
        },
        NumPhase::IntDigits => match ch {
            '0'..='9' => true,
            '.' if !integer_only => {
                *phase = NumPhase::Dot;
                true
            }
            'e' | 'E' if !integer_only => {
                *phase = NumPhase::ExpSign;
                true
            }
            _ => false,
        },
        NumPhase::Dot => match ch {
            '0'..='9' => {
                *phase = NumPhase::FracDigits;
                true
            }
            _ => false,
        },
        NumPhase::FracDigits => match ch {
            '0'..='9' => true,
            'e' | 'E' => {
                *phase = NumPhase::ExpSign;
                true
            }
            _ => false,
        },
        NumPhase::ExpSign => match ch {
            '+' | '-' => {
                *phase = NumPhase::ExpSignDone;
                true
            }
            '0'..='9' => {
                *phase = NumPhase::ExpDigits;
                true
            }
            _ => false,
        },
        NumPhase::ExpSignDone | NumPhase::ExpDigits => match ch {
            '0'..='9' => {
                *phase = NumPhase::ExpDigits;
                true
            }
            _ => false,
        },
    }
}
