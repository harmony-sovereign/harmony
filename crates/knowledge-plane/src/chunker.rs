//! Splits documents into retrieval chunks.
//!
//! Paragraphs are merged up to `max_chars`; a paragraph longer than that is
//! cut into overlapping word windows so context is not lost at the seams.

use std::path::Path;

/// Default chunk size in characters (about 250 tokens of English).
pub const DEFAULT_CHUNK_CHARS: usize = 1000;
/// Characters repeated at the start of the next window when splitting an
/// oversized paragraph.
const OVERLAP_CHARS: usize = 100;

/// Whether `path` is a supported multi-modal document type we ingest.
pub fn is_knowledge_file(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        matches!(
            e.to_ascii_lowercase().as_str(),
            "md" | "markdown"
                | "txt"
                | "rst"
                | "json"
                | "csv"
                | "tsv"
                | "rs"
                | "py"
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
                | "pdf"
                | "png"
                | "jpg"
                | "jpeg"
                | "gif"
                | "webp"
                | "wav"
                | "mp3"
        )
    })
}

fn char_len(s: &str) -> usize {
    s.chars().count()
}

/// Cut a single word longer than `max_chars` into pieces.
fn split_long_word(word: &str, max_chars: usize) -> Vec<String> {
    let chars: Vec<char> = word.chars().collect();
    chars
        .chunks(max_chars)
        .map(|c| c.iter().collect())
        .collect()
}

/// Overlapping word windows for one oversized paragraph.
fn window_paragraph(paragraph: &str, max_chars: usize) -> Vec<String> {
    // The overlap must leave room for new words, so it is at most a quarter
    // of the window, and no word may exceed what is left after the overlap.
    let overlap = OVERLAP_CHARS.min(max_chars / 4);
    let piece = max_chars - overlap;
    let mut words: Vec<String> = Vec::new();
    for w in paragraph.split_whitespace() {
        if char_len(w) > piece {
            words.extend(split_long_word(w, piece));
        } else {
            words.push(w.to_string());
        }
    }

    let mut windows = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    let mut len = 0;
    for word in &words {
        let w = char_len(word) + usize::from(!current.is_empty());
        if len + w > max_chars && !current.is_empty() {
            windows.push(current.join(" "));
            // Carry the tail of this window into the next one.
            let mut carried: Vec<&str> = Vec::new();
            let mut carried_len = 0;
            for prev in current.iter().rev() {
                let add = char_len(prev) + 1;
                if carried_len + add > overlap {
                    break;
                }
                carried.push(prev);
                carried_len += add;
            }
            carried.reverse();
            len = carried.iter().map(|w| char_len(w) + 1).sum::<usize>();
            current = carried;
        }
        len += char_len(word) + usize::from(!current.is_empty());
        current.push(word);
    }
    if !current.is_empty() {
        windows.push(current.join(" "));
    }
    windows
}

/// Paragraphs of `text`, with each single-line markdown heading joined to the
/// paragraph that follows it so a heading is never stranded at the end of a
/// chunk, away from its body.
fn bind_headings(text: &str) -> Vec<String> {
    let mut paragraphs = Vec::new();
    let mut heading: Option<String> = None;
    for p in text.split("\n\n").map(str::trim).filter(|p| !p.is_empty()) {
        let is_heading = p.starts_with('#') && !p.contains('\n') && char_len(p) <= 200;
        match (is_heading, heading.take()) {
            (true, None) => heading = Some(p.to_string()),
            (true, Some(prev)) => heading = Some(format!("{prev}\n{p}")),
            (false, Some(h)) => paragraphs.push(format!("{h}\n\n{p}")),
            (false, None) => paragraphs.push(p.to_string()),
        }
    }
    paragraphs.extend(heading);
    paragraphs
}

/// Split `text` into chunks of at most about `max_chars` characters.
pub fn chunk_text(text: &str, max_chars: usize) -> Vec<String> {
    let max_chars = max_chars.max(1);
    let mut chunks = Vec::new();
    let mut current = String::new();

    let flush = |current: &mut String, chunks: &mut Vec<String>| {
        if !current.is_empty() {
            chunks.push(std::mem::take(current));
        }
    };

    for paragraph in bind_headings(text) {
        let paragraph = paragraph.as_str();
        let p_len = char_len(paragraph);
        if p_len > max_chars {
            flush(&mut current, &mut chunks);
            chunks.extend(window_paragraph(paragraph, max_chars));
        } else if char_len(&current) + p_len + 2 > max_chars {
            flush(&mut current, &mut chunks);
            current.push_str(paragraph);
        } else {
            if !current.is_empty() {
                current.push_str("\n\n");
            }
            current.push_str(paragraph);
        }
    }
    flush(&mut current, &mut chunks);
    chunks
}

#[cfg(test)]
#[path = "chunker_tests.rs"]
mod tests;
