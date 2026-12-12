//! Numeric prompt citation aliases (`[1]`, `[2]`, ...) and deduplicated document
//! citation post-processing for Federated RAG and Starlark Deep Research.

use std::collections::{HashMap, HashSet};

/// Parsed provenance for a single retrieved chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceCitationEntry {
    pub alias_index: usize,
    pub raw_source_id: String,
    pub source_name: String,
    pub doc_hash: Option<String>,
    pub chunk_index: Option<usize>,
}

/// Parse a `source_id` like `"report.pdf#a1b2c3d4#0"` or `"notes.md#3"` into
/// `(source_name, doc_hash, chunk_index)`.
pub fn parse_source_id(raw_source_id: &str) -> (String, Option<String>, Option<usize>) {
    let trimmed = raw_source_id.trim();
    if trimmed.is_empty() {
        return ("source".to_string(), None, None);
    }
    if let Some((prefix, tail)) = trimmed.rsplit_once('#') {
        let tail_trimmed = tail.trim();
        if let Ok(chunk_idx) = tail_trimmed.parse::<usize>() {
            if let Some((name, hash)) = prefix.rsplit_once('#') {
                let name_t = name.trim();
                let hash_t = hash.trim();
                if !name_t.is_empty()
                    && !hash_t.is_empty()
                    && hash_t.chars().all(|c| c.is_ascii_hexdigit())
                {
                    return (
                        name_t.to_string(),
                        Some(hash_t.to_string()),
                        Some(chunk_idx),
                    );
                }
            }
            let prefix_t = prefix.trim();
            if !prefix_t.is_empty() {
                return (prefix_t.to_string(), None, Some(chunk_idx));
            }
        } else {
            let prefix_t = prefix.trim();
            if !prefix_t.is_empty()
                && !tail_trimmed.is_empty()
                && tail_trimmed.chars().all(|c| c.is_ascii_hexdigit())
            {
                return (prefix_t.to_string(), Some(tail_trimmed.to_string()), None);
            }
        }
    }
    (trimmed.to_string(), None, None)
}

/// Maps 1-based numeric prompt aliases (`1..=N`) to parsed chunk provenance.
#[derive(Debug, Clone, Default)]
pub struct CitationAliasRegistry {
    entries: Vec<SourceCitationEntry>,
    raw_to_alias: HashMap<String, usize>,
    known_doc_names: HashSet<String>,
}

impl CitationAliasRegistry {
    /// Build a registry from an ordered sequence of `source_id` strings.
    pub fn from_source_ids<'a>(ids: impl IntoIterator<Item = &'a str>) -> Self {
        let mut reg = Self::default();
        for id in ids {
            let trimmed = id.trim();
            if !trimmed.is_empty() {
                reg.register(trimmed);
            }
        }
        reg
    }

    /// Register `raw_source_id` (or return its existing 1-based alias index).
    pub fn register(&mut self, raw_source_id: &str) -> usize {
        let trimmed = raw_source_id.trim();
        let key = if trimmed.is_empty() {
            "source"
        } else {
            trimmed
        };
        if let Some(&idx) = self.raw_to_alias.get(key) {
            return idx;
        }
        let alias_index = self.entries.len() + 1;
        let (source_name, doc_hash, chunk_index) = parse_source_id(key);
        self.known_doc_names.insert(source_name.clone());
        self.entries.push(SourceCitationEntry {
            alias_index,
            raw_source_id: key.to_string(),
            source_name,
            doc_hash,
            chunk_index,
        });
        self.raw_to_alias.insert(key.to_string(), alias_index);
        alias_index
    }

    /// Look up provenance by 1-based alias index.
    pub fn get(&self, alias_index: usize) -> Option<&SourceCitationEntry> {
        alias_index
            .checked_sub(1)
            .and_then(|idx| self.entries.get(idx))
    }

    /// Look up the 1-based alias index for `raw_source_id`.
    pub fn alias_for(&self, raw_source_id: &str) -> Option<usize> {
        self.raw_to_alias.get(raw_source_id.trim()).copied()
    }

    /// Ordered entries (`alias_index = 1..=len`).
    pub fn entries(&self) -> &[SourceCitationEntry] {
        &self.entries
    }

    /// Format a passage with a compact `[<alias_index>]` prefix and no raw `filename#hash#chunk` tag.
    pub fn format_prompt_chunk(alias_index: usize, text: &str) -> String {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            format!("[{alias_index}]")
        } else {
            format!("[{alias_index}] {trimmed}")
        }
    }

    /// Resolve numeric markers (`[1]`, `[1, 2]`) and legacy `filename#hash#chunk` tags,
    /// collapsing multiple chunks from the same document into one deduplicated citation
    /// (`[source_name]`) and stripping out-of-range markers.
    pub fn resolve_and_deduplicate(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut seen_docs: HashSet<String> = HashSet::new();
        let bytes = text.as_bytes();
        let mut i = 0usize;

        while i < bytes.len() {
            if bytes[i] == b'[' {
                if let Some(rel_end) = text[i + 1..].find(']') {
                    let close_idx = i + 1 + rel_end;
                    let inner = &text[i + 1..close_idx];
                    let followed_by_link = bytes.get(close_idx + 1) == Some(&b'(');
                    if !followed_by_link {
                        if let Some(doc_names) = self.try_resolve_bracket(inner) {
                            let mut fresh = Vec::new();
                            for name in doc_names {
                                if seen_docs.insert(name.clone()) {
                                    fresh.push(name);
                                }
                            }
                            if fresh.is_empty() {
                                if out.ends_with(' ')
                                    && matches!(
                                        bytes.get(close_idx + 1),
                                        Some(b' ' | b'.' | b',' | b';' | b':' | b'!' | b'?') | None
                                    )
                                {
                                    out.pop();
                                }
                            } else {
                                out.push('[');
                                out.push_str(&fresh.join(", "));
                                out.push(']');
                            }
                            i = close_idx + 1;
                            continue;
                        }
                    }
                }
            }
            if let Some(ch) = text[i..].chars().next() {
                out.push(ch);
                i += ch.len_utf8();
            } else {
                break;
            }
        }

        out
    }

    fn try_resolve_bracket(&self, inner: &str) -> Option<Vec<String>> {
        let trimmed = inner.trim();
        if trimmed.is_empty() {
            return None;
        }
        // Ignore structural prompt headers (`[doc: ...]` / `[Doc ...]`)
        if trimmed.starts_with("doc:") || trimmed.starts_with("Doc ") {
            return None;
        }
        // 1) Pure numeric citation markers: [1], [1, 2], [99]
        if trimmed.chars().any(|c| c.is_ascii_digit())
            && trimmed
                .chars()
                .all(|c| c.is_ascii_digit() || c == ',' || c.is_whitespace())
        {
            let mut resolved = Vec::new();
            for part in trimmed.split(',') {
                let p = part.trim();
                if p.is_empty() {
                    continue;
                }
                if let Ok(num) = p.parse::<usize>() {
                    if let Some(entry) = self.get(num) {
                        if !resolved.contains(&entry.source_name) {
                            resolved.push(entry.source_name.clone());
                        }
                    }
                }
            }
            return Some(resolved);
        }

        // 2) Legacy `filename#hash#chunk` or `filename#chunk` markers
        if trimmed.contains('#') && !trimmed.contains("://") {
            let mut resolved = Vec::new();
            for part in trimmed.split(',') {
                let tok = part.trim();
                if tok.is_empty() {
                    continue;
                }
                if let Some(idx) = self.alias_for(tok) {
                    if let Some(entry) = self.get(idx) {
                        if !resolved.contains(&entry.source_name) {
                            resolved.push(entry.source_name.clone());
                        }
                        continue;
                    }
                }
                if tok.contains('#') {
                    let (name, _, _) = parse_source_id(tok);
                    if !name.is_empty() && !resolved.contains(&name) {
                        resolved.push(name);
                    }
                }
            }
            if !resolved.is_empty() {
                return Some(resolved);
            }
        }

        // 3) Already-resolved `[doc_name]` matching known documents
        let parts: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if !parts.is_empty()
            && parts
                .iter()
                .all(|p| !p.is_empty() && self.known_doc_names.contains(*p))
        {
            let mut resolved = Vec::new();
            for p in parts {
                let s = p.to_string();
                if !resolved.contains(&s) {
                    resolved.push(s);
                }
            }
            return Some(resolved);
        }

        None
    }
}

#[cfg(test)]
#[path = "citations_tests.rs"]
mod tests;
