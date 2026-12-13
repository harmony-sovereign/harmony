//! Pure-Rust PDF text extractor powered by `lopdf` page-tree + `/ToUnicode`
//! CMap decoding, with a content-stream-only fallback for minimal trailer-less
//! synthetic test PDFs.

use super::pdf_safety::{
    find_bytes, inflate_zlib_capped_with_limit, lopdf_stream_filter, preflight_pdf_streams,
    rfind_bytes, validate_and_decompress_lopdf_streams, InflateOutcome,
};
pub use super::pdf_safety::{MAX_PDF_EXTRACTED_BYTES, MAX_PDF_INPUT_BYTES, MAX_PDF_OBJECTS};
use super::{DocumentModality, ExtractedDocument, ExtractedSection, ModalityExtractor};
use crate::{KnowledgeError, Result};
use async_trait::async_trait;
use lopdf::content::Content;
use lopdf::{Document, Object};
use std::collections::BTreeMap;
use std::path::Path;

/// Pure-Rust extractor for `.pdf` documents.
#[derive(Debug, Default)]
pub struct PureRustPdfExtractor;

fn decode_pdf_literal(bytes: &[u8], mut i: usize) -> (String, usize) {
    let mut out = String::new();
    let mut depth = 1usize;
    while i < bytes.len() && depth > 0 {
        let b = bytes[i];
        i += 1;
        match b {
            b'(' => {
                depth += 1;
                out.push('(');
            }
            b')' => {
                depth -= 1;
                if depth > 0 {
                    out.push(')');
                }
            }
            b'\\' if i < bytes.len() => {
                let esc = bytes[i];
                i += 1;
                match esc {
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'(' | b')' | b'\\' => out.push(esc as char),
                    b'\n' => {}
                    b'\r' => {
                        if i < bytes.len() && bytes[i] == b'\n' {
                            i += 1;
                        }
                    }
                    b'0'..=b'7' => {
                        let mut oct = u32::from(esc - b'0');
                        for _ in 0..2 {
                            if i < bytes.len() && (b'0'..=b'7').contains(&bytes[i]) {
                                oct = oct * 8 + u32::from(bytes[i] - b'0');
                                i += 1;
                            } else {
                                break;
                            }
                        }
                        if let Some(ch) = char::from_u32(oct) {
                            out.push(ch);
                        }
                    }
                    other => out.push(other as char),
                }
            }
            other => {
                if other.is_ascii() {
                    out.push(other as char);
                } else {
                    out.push(char::from(other));
                }
            }
        }
    }
    (out, i)
}

fn decode_pdf_hex_string(bytes: &[u8], mut i: usize) -> (String, usize) {
    let start = i;
    while i < bytes.len() && bytes[i] != b'>' {
        i += 1;
    }
    let hex_slice = &bytes[start..i];
    if i < bytes.len() {
        i += 1;
    }
    let mut nibbles = Vec::with_capacity(hex_slice.len());
    for &b in hex_slice {
        let val = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => continue,
        };
        nibbles.push(val);
    }
    if nibbles.len() % 2 == 1 {
        nibbles.push(0);
    }
    let raw: Vec<u8> = nibbles
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[hi, lo]| (hi << 4) | lo)
        .collect();
    let decoded = if raw.starts_with(&[0xFE, 0xFF]) {
        let u16s: Vec<u16> = raw[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[b0, b1]| u16::from_be_bytes([b0, b1]))
            .collect();
        String::from_utf16_lossy(&u16s)
    } else {
        String::from_utf8_lossy(&raw).into_owned()
    };
    (decoded, i)
}

fn extract_text_operators(stream_bytes: &[u8]) -> String {
    let mut out = String::new();
    let mut i = 0usize;
    let mut in_text_block = false;
    let mut pending_strings: Vec<String> = Vec::new();
    let mut in_array = false;

    while i < stream_bytes.len() {
        let b = stream_bytes[i];
        if b == b'(' && in_text_block {
            let (s, next_i) = decode_pdf_literal(stream_bytes, i + 1);
            pending_strings.push(s);
            i = next_i;
            continue;
        }
        if b == b'<' && i + 1 < stream_bytes.len() && stream_bytes[i + 1] != b'<' && in_text_block {
            let (s, next_i) = decode_pdf_hex_string(stream_bytes, i + 1);
            pending_strings.push(s);
            i = next_i;
            continue;
        }
        if b == b'[' && in_text_block {
            in_array = true;
            pending_strings.clear();
            i += 1;
            continue;
        }
        if b == b']' && in_text_block {
            in_array = false;
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'*' || b == b'\'' || b == b'"' {
            let start = i;
            i += 1;
            while i < stream_bytes.len()
                && (stream_bytes[i].is_ascii_alphanumeric() || stream_bytes[i] == b'*')
            {
                i += 1;
            }
            let op = &stream_bytes[start..i];
            match op {
                b"BT" => {
                    in_text_block = true;
                    pending_strings.clear();
                }
                b"ET" => {
                    in_text_block = false;
                    pending_strings.clear();
                    if !out.ends_with('\n') && !out.is_empty() {
                        out.push('\n');
                    }
                }
                b"Tj" | b"TJ" | b"'" | b"\"" if in_text_block => {
                    if !in_array && !pending_strings.is_empty() {
                        if (op == b"'" || op == b"\"") && !out.is_empty() && !out.ends_with('\n') {
                            out.push('\n');
                        }
                        for piece in pending_strings.drain(..) {
                            out.push_str(&piece);
                        }
                    }
                }
                b"Td" | b"TD" | b"T*"
                    if in_text_block
                        && !out.is_empty()
                        && !out.ends_with('\n')
                        && !out.ends_with(' ') =>
                {
                    out.push(' ');
                }
                _ => {}
            }
            continue;
        }
        i += 1;
    }
    normalize_pdf_lines(&out)
}

fn normalize_pdf_lines(raw: &str) -> String {
    raw.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

fn decode_lopdf_string_obj(obj: &Object) -> Option<String> {
    let bytes = match obj {
        Object::String(b, _) => b.as_slice(),
        _ => return None,
    };
    if bytes.starts_with(&[0xFE, 0xFF]) && bytes.len() >= 4 {
        let u16s: Vec<u16> = bytes[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[b0, b1]| u16::from_be_bytes([b0, b1]))
            .collect();
        Some(String::from_utf16_lossy(&u16s))
    } else {
        Some(String::from_utf8_lossy(bytes).into_owned())
    }
}

fn extract_page_via_content_ops(
    doc: &Document,
    page_id: lopdf::ObjectId,
    remaining_budget: &mut usize,
) -> Result<String> {
    let mut raw_content = Vec::new();
    for content_id in doc.get_page_contents(page_id) {
        let Ok(obj) = doc.get_object(content_id) else {
            continue;
        };
        let Ok(stream) = obj.as_stream() else {
            continue;
        };
        let decoded = stream.content.as_slice();
        if decoded.len() > *remaining_budget {
            return Err(KnowledgeError::StoreError(format!(
                "PDF extracted page stream exceeds {MAX_PDF_EXTRACTED_BYTES} bytes"
            )));
        }
        *remaining_budget = remaining_budget.saturating_sub(decoded.len());
        raw_content.extend_from_slice(decoded);
        raw_content.push(b'\n');
    }
    if raw_content.is_empty() {
        return Ok(String::new());
    }
    if let Ok(parsed) = Content::decode(&raw_content) {
        let mut out = String::new();
        for op in &parsed.operations {
            match op.operator.as_str() {
                "Tj" | "'" | "\"" => {
                    for operand in &op.operands {
                        if let Some(s) = decode_lopdf_string_obj(operand) {
                            out.push_str(&s);
                        }
                    }
                    if op.operator == "'" || op.operator == "\"" {
                        out.push('\n');
                    }
                }
                "TJ" => {
                    for operand in &op.operands {
                        if let Ok(arr) = operand.as_array() {
                            for item in arr {
                                match item {
                                    Object::String(_, _) => {
                                        if let Some(s) = decode_lopdf_string_obj(item) {
                                            out.push_str(&s);
                                        }
                                    }
                                    Object::Integer(n)
                                        if *n < -150 && !out.ends_with(' ') && !out.is_empty() =>
                                    {
                                        out.push(' ');
                                    }
                                    Object::Real(n)
                                        if *n < -150.0
                                            && !out.ends_with(' ')
                                            && !out.is_empty() =>
                                    {
                                        out.push(' ');
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
                "Td" | "TD" | "T*"
                    if !out.is_empty() && !out.ends_with('\n') && !out.ends_with(' ') =>
                {
                    out.push(' ');
                }
                "ET" if !out.is_empty() && !out.ends_with('\n') => {
                    out.push('\n');
                }
                _ => {}
            }
        }
        let cleaned = normalize_pdf_lines(&out);
        if !cleaned.is_empty() {
            return Ok(cleaned);
        }
    }
    Ok(extract_text_operators(&raw_content))
}

fn parse_with_lopdf(raw_bytes: &[u8]) -> Result<Option<Vec<ExtractedSection>>> {
    let options = lopdf::LoadOptions {
        filter: Some(lopdf_stream_filter),
        max_decompressed_size: Some(MAX_PDF_EXTRACTED_BYTES),
        ..Default::default()
    };
    let mut doc = match Document::load_mem_with_options(raw_bytes, options) {
        Ok(d) => d,
        Err(_) => return Ok(None),
    };
    if doc.objects.len() > MAX_PDF_OBJECTS {
        return Err(KnowledgeError::StoreError(format!(
            "PDF object count {} exceeds limit of {MAX_PDF_OBJECTS}",
            doc.objects.len()
        )));
    }
    let mut remaining_budget = validate_and_decompress_lopdf_streams(&mut doc)?;

    let pages = doc.get_pages();
    if pages.is_empty() {
        return Ok(None);
    }
    let mut sections = Vec::new();
    let mut cumulative_text_bytes = 0usize;
    for (page_no, page_id) in pages {
        let mut page_text = doc
            .extract_text(&[page_no])
            .ok()
            .map(|t| normalize_pdf_lines(&t))
            .unwrap_or_default();
        if page_text.is_empty() {
            page_text = extract_page_via_content_ops(&doc, page_id, &mut remaining_budget)?;
        }
        cumulative_text_bytes = cumulative_text_bytes.saturating_add(page_text.len());
        if cumulative_text_bytes > MAX_PDF_EXTRACTED_BYTES {
            return Err(KnowledgeError::StoreError(format!(
                "PDF extracted text exceeds {MAX_PDF_EXTRACTED_BYTES} bytes"
            )));
        }
        if !page_text.is_empty() {
            sections.push(ExtractedSection {
                heading: format!("Page {page_no}"),
                body: page_text,
            });
        }
    }
    Ok((!sections.is_empty()).then_some(sections))
}

fn is_non_content_stream_dict(dict_window: &[u8]) -> bool {
    const NON_CONTENT_MARKERS: &[&[u8]] = &[
        b"/Subtype /Type1",
        b"/Subtype/Type1",
        b"/Subtype /CIDFont",
        b"/Subtype/CIDFont",
        b"/Subtype /Image",
        b"/Subtype/Image",
        b"/FontFile",
        b"/Type /Metadata",
        b"/Type/Metadata",
        b"/Type /XRef",
        b"/Type/XRef",
        b"/Type /ObjStm",
        b"/Type/ObjStm",
    ];
    NON_CONTENT_MARKERS
        .iter()
        .any(|marker| find_bytes(dict_window, marker, 0).is_some())
}

fn is_cmap_stream_body(stream_bytes: &[u8]) -> bool {
    find_bytes(stream_bytes, b"beginbfchar", 0).is_some()
        || find_bytes(stream_bytes, b"begincmap", 0).is_some()
        || find_bytes(stream_bytes, b"/CIDInit", 0).is_some()
}

fn parse_synthetic_content_streams(raw_bytes: &[u8]) -> Result<Vec<ExtractedSection>> {
    let mut sections = Vec::new();
    let mut pos = 0usize;
    let mut page_num = 1usize;
    let mut stream_count = 0usize;
    let mut remaining_budget = MAX_PDF_EXTRACTED_BYTES;
    let mut cumulative_text_bytes = 0usize;

    while let Some(stream_kw) = find_bytes(raw_bytes, b"stream", pos) {
        let prev_ok = stream_kw == 0
            || matches!(
                raw_bytes[stream_kw - 1],
                b' ' | b'\n' | b'\r' | b'\t' | b'>'
            );
        let next_ok = matches!(raw_bytes.get(stream_kw + 6), Some(b'\n' | b'\r'));
        if !prev_ok || !next_ok {
            pos = stream_kw + b"stream".len();
            continue;
        }
        stream_count += 1;
        if stream_count > MAX_PDF_OBJECTS {
            return Err(KnowledgeError::StoreError(format!(
                "PDF stream count exceeds limit of {MAX_PDF_OBJECTS}"
            )));
        }

        let dict_start = stream_kw.saturating_sub(512);
        let dict_window = &raw_bytes[dict_start..stream_kw];
        let dict_slice =
            rfind_bytes(dict_window, b"<<").map_or(dict_window, |rel| &dict_window[rel..]);
        let is_flate = find_bytes(dict_slice, b"/FlateDecode", 0).is_some();
        let skip_non_content = is_non_content_stream_dict(dict_slice);

        let mut data_start = stream_kw + b"stream".len();
        if raw_bytes.get(data_start..data_start + 2) == Some(b"\r\n") {
            data_start += 2;
        } else if matches!(raw_bytes.get(data_start), Some(b'\n' | b'\r')) {
            data_start += 1;
        }

        let Some(endstream_kw) = find_bytes(raw_bytes, b"endstream", data_start) else {
            break;
        };
        let mut data_end = endstream_kw;
        while data_end > data_start && matches!(raw_bytes[data_end - 1], b'\n' | b'\r') {
            data_end -= 1;
        }

        if skip_non_content {
            pos = endstream_kw + b"endstream".len();
            continue;
        }

        let slice = &raw_bytes[data_start..data_end];
        let decoded_bytes = if is_flate {
            match inflate_zlib_capped_with_limit(slice, remaining_budget) {
                InflateOutcome::Ok(v) => {
                    remaining_budget = remaining_budget.saturating_sub(v.len());
                    v
                }
                InflateOutcome::BudgetExceeded => {
                    return Err(KnowledgeError::StoreError(format!(
                        "PDF decompressed streams exceed {MAX_PDF_EXTRACTED_BYTES} bytes"
                    )));
                }
                InflateOutcome::InvalidStream => {
                    pos = endstream_kw + b"endstream".len();
                    continue;
                }
            }
        } else {
            if slice.len() > remaining_budget {
                return Err(KnowledgeError::StoreError(format!(
                    "PDF extracted streams exceed {MAX_PDF_EXTRACTED_BYTES} bytes"
                )));
            }
            remaining_budget = remaining_budget.saturating_sub(slice.len());
            slice.to_vec()
        };

        if !is_cmap_stream_body(&decoded_bytes) {
            let page_text = extract_text_operators(&decoded_bytes);
            if !page_text.is_empty() {
                cumulative_text_bytes = cumulative_text_bytes.saturating_add(page_text.len());
                if cumulative_text_bytes > MAX_PDF_EXTRACTED_BYTES {
                    return Err(KnowledgeError::StoreError(format!(
                        "PDF extracted text exceeds {MAX_PDF_EXTRACTED_BYTES} bytes"
                    )));
                }
                sections.push(ExtractedSection {
                    heading: format!("Page {page_num}"),
                    body: page_text,
                });
                page_num += 1;
            }
        }
        pos = endstream_kw + b"endstream".len();
    }
    Ok(sections)
}

fn parse_pdf_bytes(raw_bytes: &[u8]) -> Result<ExtractedDocument> {
    if raw_bytes.len() > MAX_PDF_INPUT_BYTES {
        return Err(KnowledgeError::StoreError(format!(
            "PDF input size {} exceeds limit of {MAX_PDF_INPUT_BYTES} bytes",
            raw_bytes.len()
        )));
    }
    if !raw_bytes.starts_with(b"%PDF-") {
        return Err(KnowledgeError::StoreError("invalid PDF header".into()));
    }
    preflight_pdf_streams(raw_bytes)?;

    let sections = match parse_with_lopdf(raw_bytes)? {
        Some(s) => s,
        None => parse_synthetic_content_streams(raw_bytes)?,
    };

    if sections.is_empty() {
        return Err(KnowledgeError::StoreError(
            "PDF contained no extractable text streams".into(),
        ));
    }

    let normalized_text = sections
        .iter()
        .map(|s| format!("{}: {}", s.heading, s.body))
        .collect::<Vec<_>>()
        .join("\n\n");
    let mut metadata = BTreeMap::new();
    metadata.insert("pages".to_string(), sections.len().to_string());

    Ok(ExtractedDocument {
        modality: DocumentModality::Pdf,
        normalized_text,
        sections,
        metadata,
    })
}

#[async_trait]
impl ModalityExtractor for PureRustPdfExtractor {
    fn supports(&self, filename: &str, mime_type: Option<&str>, magic: &[u8]) -> bool {
        let ext_is_pdf = Path::new(filename)
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("pdf"));
        let mime_is_pdf = mime_type.is_some_and(|m| m.eq_ignore_ascii_case("application/pdf"));
        let magic_is_pdf = magic.starts_with(b"%PDF-");
        ext_is_pdf || mime_is_pdf || magic_is_pdf
    }

    async fn extract(
        &self,
        _filename: &str,
        _mime_type: Option<&str>,
        raw_bytes: &[u8],
    ) -> Result<ExtractedDocument> {
        if raw_bytes.len() > MAX_PDF_INPUT_BYTES {
            return Err(KnowledgeError::StoreError(format!(
                "PDF input size {} exceeds limit of {MAX_PDF_INPUT_BYTES} bytes",
                raw_bytes.len()
            )));
        }
        let owned = raw_bytes.to_vec();
        tokio::task::spawn_blocking(move || parse_pdf_bytes(&owned))
            .await
            .map_err(|e| KnowledgeError::StoreError(format!("PDF extraction task panicked: {e}")))?
    }
}
