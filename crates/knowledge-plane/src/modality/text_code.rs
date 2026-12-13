//! Built-in extractors for plain text, Markdown, structured JSON/CSV/TSV,
//! and source code files.

use super::{DocumentModality, ExtractedDocument, ExtractedSection, ModalityExtractor};
use crate::{KnowledgeError, Result};
use async_trait::async_trait;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

const MAX_STRUCTURED_TEXT_BYTES: usize = 8 * 1024 * 1024;
const CSV_ROW_WINDOW: usize = 25;

fn ext_lower(filename: &str) -> Option<String> {
    Path::new(filename)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
}

fn validate_utf8_nonempty(raw_bytes: &[u8]) -> Result<String> {
    if raw_bytes.len() > MAX_STRUCTURED_TEXT_BYTES {
        return Err(KnowledgeError::StoreError(format!(
            "text payload exceeds {MAX_STRUCTURED_TEXT_BYTES} bytes"
        )));
    }
    let text = std::str::from_utf8(raw_bytes)
        .map_err(|_| KnowledgeError::StoreError("document payload must be valid UTF-8".into()))?;
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    if normalized.trim().is_empty() {
        return Err(KnowledgeError::StoreError(
            "document content must not be empty".into(),
        ));
    }
    Ok(normalized)
}

fn parse_markdown_heading(line: &str) -> Option<(usize, &str)> {
    let trimmed = line.trim_start();
    if !trimmed.starts_with('#') {
        return None;
    }
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = trimmed[hashes..].trim();
    if rest.is_empty() {
        return None;
    }
    Some((hashes, rest))
}

fn push_heading(stack: &mut Vec<(usize, String)>, level: usize, title: &str) {
    while stack.last().is_some_and(|(lvl, _)| *lvl >= level) {
        stack.pop();
    }
    stack.push((level, title.to_string()));
}

fn split_markdown_sections(text: &str) -> Vec<ExtractedSection> {
    let mut stack: Vec<(usize, String)> = Vec::new();
    let mut sections: Vec<ExtractedSection> = Vec::new();
    let mut current_heading = String::from("root");
    let mut current_lines: Vec<String> = Vec::new();

    for line in text.lines() {
        if let Some((lvl, title)) = parse_markdown_heading(line) {
            let body = current_lines.join("\n").trim().to_string();
            if !body.is_empty() {
                sections.push(ExtractedSection {
                    heading: current_heading.clone(),
                    body,
                });
            }
            current_lines.clear();
            push_heading(&mut stack, lvl, title);
            current_heading = stack
                .iter()
                .map(|(_, t)| t.as_str())
                .collect::<Vec<_>>()
                .join(" > ");
            current_lines.push(line.to_string());
        } else {
            current_lines.push(line.to_string());
        }
    }
    let tail = current_lines.join("\n").trim().to_string();
    if !tail.is_empty() {
        sections.push(ExtractedSection {
            heading: current_heading,
            body: tail,
        });
    }
    if sections.is_empty() && !text.trim().is_empty() {
        sections.push(ExtractedSection {
            heading: "root".to_string(),
            body: text.trim().to_string(),
        });
    }
    sections
}

/// Extractor for `.txt`, `.md`, `.markdown`, and `.rst` text documents.
#[derive(Debug, Default)]
pub struct PlainMarkdownExtractor;

#[async_trait]
impl ModalityExtractor for PlainMarkdownExtractor {
    fn supports(&self, filename: &str, mime_type: Option<&str>, _magic: &[u8]) -> bool {
        if let Some(ext) = ext_lower(filename) {
            if matches!(ext.as_str(), "txt" | "md" | "markdown" | "rst") {
                return true;
            }
        }
        matches!(
            mime_type.map(|m| m.to_ascii_lowercase()).as_deref(),
            Some("text/plain" | "text/markdown" | "text/x-rst")
        )
    }

    async fn extract(
        &self,
        filename: &str,
        _mime_type: Option<&str>,
        raw_bytes: &[u8],
    ) -> Result<ExtractedDocument> {
        let normalized_text = validate_utf8_nonempty(raw_bytes)?;
        let ext = ext_lower(filename).unwrap_or_default();
        let is_markdown = matches!(ext.as_str(), "md" | "markdown");
        let (modality, sections) = if is_markdown {
            (
                DocumentModality::Markdown,
                split_markdown_sections(&normalized_text),
            )
        } else {
            (
                DocumentModality::PlainText,
                vec![ExtractedSection {
                    heading: "root".to_string(),
                    body: normalized_text.trim().to_string(),
                }],
            )
        };
        Ok(ExtractedDocument {
            modality,
            normalized_text,
            sections,
            metadata: BTreeMap::new(),
        })
    }
}

/// Parse RFC 4180 CSV/TSV into records supporting quoted fields and escaped `""`.
fn parse_delimited_records(input: &str, delimiter: char) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(ch);
            }
        } else if ch == '"' {
            in_quotes = true;
        } else if ch == delimiter {
            row.push(field.trim().to_string());
            field.clear();
        } else if ch == '\n' {
            row.push(field.trim().to_string());
            field.clear();
            if row.iter().any(|c| !c.is_empty()) {
                rows.push(std::mem::take(&mut row));
            } else {
                row.clear();
            }
        } else {
            field.push(ch);
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field.trim().to_string());
        if row.iter().any(|c| !c.is_empty()) {
            rows.push(row);
        }
    }
    rows
}

/// Extractor for structured `.json`, `.csv`, and `.tsv` datasets.
#[derive(Debug, Default)]
pub struct StructuredDataExtractor;

#[async_trait]
impl ModalityExtractor for StructuredDataExtractor {
    fn supports(&self, filename: &str, mime_type: Option<&str>, _magic: &[u8]) -> bool {
        if let Some(ext) = ext_lower(filename) {
            if matches!(ext.as_str(), "json" | "csv" | "tsv") {
                return true;
            }
        }
        matches!(
            mime_type.map(|m| m.to_ascii_lowercase()).as_deref(),
            Some("application/json" | "text/csv" | "text/tab-separated-values")
        )
    }

    async fn extract(
        &self,
        filename: &str,
        mime_type: Option<&str>,
        raw_bytes: &[u8],
    ) -> Result<ExtractedDocument> {
        let text = validate_utf8_nonempty(raw_bytes)?;
        let ext = ext_lower(filename).unwrap_or_default();
        let is_json =
            ext == "json" || mime_type.is_some_and(|m| m.eq_ignore_ascii_case("application/json"));

        if is_json {
            let parsed: Value = serde_json::from_str(&text)
                .map_err(|e| KnowledgeError::StoreError(format!("invalid JSON: {e}")))?;
            let sections = match &parsed {
                Value::Object(map) if !map.is_empty() => map
                    .iter()
                    .map(|(k, v)| {
                        let body =
                            serde_json::to_string_pretty(v).unwrap_or_else(|_| v.to_string());
                        ExtractedSection {
                            heading: format!("$.{k}"),
                            body,
                        }
                    })
                    .collect(),
                _ => vec![ExtractedSection {
                    heading: "$".to_string(),
                    body: serde_json::to_string_pretty(&parsed)
                        .unwrap_or_else(|_| parsed.to_string()),
                }],
            };
            let normalized_text = sections
                .iter()
                .map(|s| format!("{}: {}", s.heading, s.body))
                .collect::<Vec<_>>()
                .join("\n\n");
            return Ok(ExtractedDocument {
                modality: DocumentModality::Json,
                normalized_text,
                sections,
                metadata: BTreeMap::new(),
            });
        }

        let delim = if ext == "tsv"
            || mime_type.is_some_and(|m| m.eq_ignore_ascii_case("text/tab-separated-values"))
        {
            '\t'
        } else {
            ','
        };
        let rows = parse_delimited_records(&text, delim);
        if rows.is_empty() {
            return Err(KnowledgeError::StoreError("CSV document is empty".into()));
        }
        let headers = &rows[0];
        let mut row_lines = Vec::with_capacity(rows.len().saturating_sub(1).max(1));
        if rows.len() == 1 {
            row_lines.push(headers.join(", "));
        } else {
            for r in &rows[1..] {
                let pairs: Vec<String> = r
                    .iter()
                    .enumerate()
                    .map(|(idx, val)| {
                        let col = headers
                            .get(idx)
                            .map(String::as_str)
                            .filter(|h| !h.is_empty())
                            .unwrap_or("col");
                        format!("{col}={val}")
                    })
                    .collect();
                row_lines.push(pairs.join(", "));
            }
        }
        let mut sections = Vec::new();
        for (chunk_idx, window) in row_lines.chunks(CSV_ROW_WINDOW).enumerate() {
            let start = chunk_idx * CSV_ROW_WINDOW + 1;
            let end = start + window.len() - 1;
            sections.push(ExtractedSection {
                heading: format!("rows {start}..{end}"),
                body: window.join("\n"),
            });
        }
        let normalized_text = row_lines.join("\n");
        let mut metadata = BTreeMap::new();
        metadata.insert("rows".to_string(), row_lines.len().to_string());
        Ok(ExtractedDocument {
            modality: DocumentModality::Csv,
            normalized_text,
            sections,
            metadata,
        })
    }
}

fn detect_symbol_heading(line: &str) -> Option<String> {
    let trimmed = line.trim_start();
    if trimmed.is_empty()
        || trimmed.starts_with("//")
        || trimmed.starts_with('#')
        || trimmed.starts_with("/*")
    {
        return None;
    }
    let prefixes = [
        "pub async fn ",
        "pub fn ",
        "async fn ",
        "fn ",
        "pub struct ",
        "struct ",
        "pub enum ",
        "enum ",
        "pub trait ",
        "trait ",
        "impl ",
        "pub mod ",
        "mod ",
        "async def ",
        "def ",
        "class ",
        "export async function ",
        "export function ",
        "function ",
        "export interface ",
        "interface ",
        "export type ",
        "type ",
        "func ",
    ];
    for prefix in prefixes {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            let rest = rest.trim_start();
            let ident: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_' || *c == ':' || *c == '<')
                .collect();
            let clean = ident.split('<').next().unwrap_or(&ident).trim();
            if !clean.is_empty() {
                return Some(clean.to_string());
            }
        }
    }
    None
}

/// Extractor for common source code and configuration files.
#[derive(Debug, Default)]
pub struct SourceCodeExtractor;

#[async_trait]
impl ModalityExtractor for SourceCodeExtractor {
    fn supports(&self, filename: &str, _mime_type: Option<&str>, _magic: &[u8]) -> bool {
        ext_lower(filename).is_some_and(|ext| {
            matches!(
                ext.as_str(),
                "rs" | "py"
                    | "ts"
                    | "tsx"
                    | "js"
                    | "jsx"
                    | "go"
                    | "java"
                    | "c"
                    | "cpp"
                    | "h"
                    | "toml"
                    | "yaml"
                    | "yml"
                    | "sql"
                    | "sh"
            )
        })
    }

    async fn extract(
        &self,
        _filename: &str,
        _mime_type: Option<&str>,
        raw_bytes: &[u8],
    ) -> Result<ExtractedDocument> {
        let normalized_text = validate_utf8_nonempty(raw_bytes)?;
        let mut sections = Vec::new();
        let mut current_heading = String::from("root");
        let mut current_lines: Vec<String> = Vec::new();

        for line in normalized_text.lines() {
            let is_top_level = !line.starts_with(' ') && !line.starts_with('\t');
            if is_top_level {
                if let Some(sym) = detect_symbol_heading(line) {
                    let body = current_lines.join("\n").trim().to_string();
                    if !body.is_empty() {
                        sections.push(ExtractedSection {
                            heading: current_heading.clone(),
                            body,
                        });
                    }
                    current_lines.clear();
                    current_heading = sym;
                }
            }
            current_lines.push(line.to_string());
        }
        let tail = current_lines.join("\n").trim().to_string();
        if !tail.is_empty() {
            sections.push(ExtractedSection {
                heading: current_heading,
                body: tail,
            });
        }
        if sections.is_empty() {
            sections.push(ExtractedSection {
                heading: "root".to_string(),
                body: normalized_text.trim().to_string(),
            });
        }
        Ok(ExtractedDocument {
            modality: DocumentModality::SourceCode,
            normalized_text,
            sections,
            metadata: BTreeMap::new(),
        })
    }
}
