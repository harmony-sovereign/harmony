//! Security bounds and pre-decompression validation for untrusted PDF input:
//! byte-size limits, object-count caps, stream `/Length` checks, and capped
//! `/FlateDecode` + `/ASCII85Decode` decompression budgets.

use crate::{KnowledgeError, Result};
use flate2::read::ZlibDecoder;
use lopdf::{Document, Object};
use std::io::Read;

/// Maximum accepted raw PDF byte size (32 MiB).
pub const MAX_PDF_INPUT_BYTES: usize = 32 * 1024 * 1024;
/// Maximum number of indirect PDF objects (or streams) allowed in one document.
pub const MAX_PDF_OBJECTS: usize = 25_000;
/// Maximum cumulative decompressed stream / extracted text bytes per PDF (32 MiB).
pub const MAX_PDF_EXTRACTED_BYTES: usize = 32 * 1024 * 1024;

pub(super) enum InflateOutcome {
    Ok(Vec<u8>),
    BudgetExceeded,
    InvalidStream,
}

pub(super) fn find_bytes(haystack: &[u8], needle: &[u8], start: usize) -> Option<usize> {
    if needle.is_empty() || start + needle.len() > haystack.len() {
        return None;
    }
    haystack[start..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|rel| start + rel)
}

pub(super) fn rfind_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).rposition(|w| w == needle)
}

pub(super) fn inflate_zlib_capped_with_limit(data: &[u8], max_bytes: usize) -> InflateOutcome {
    let decoder = ZlibDecoder::new(data);
    let mut limited = decoder.take((max_bytes as u64).saturating_add(1));
    let mut out = Vec::new();
    let read_res = limited.read_to_end(&mut out);
    if out.len() > max_bytes {
        return InflateOutcome::BudgetExceeded;
    }
    match read_res {
        Ok(_) => InflateOutcome::Ok(out),
        Err(_) => InflateOutcome::InvalidStream,
    }
}

fn parse_direct_stream_length(dict_slice: &[u8]) -> Option<i64> {
    let mut search_from = 0usize;
    while let Some(pos) = find_bytes(dict_slice, b"/Length", search_from) {
        let after_kw = pos + b"/Length".len();
        if !dict_slice
            .get(after_kw)
            .is_some_and(|b| b.is_ascii_whitespace())
        {
            search_from = after_kw;
            continue;
        }
        let mut idx = after_kw;
        while idx < dict_slice.len() && dict_slice[idx].is_ascii_whitespace() {
            idx += 1;
        }
        let num_start = idx;
        if dict_slice.get(idx) == Some(&b'-') {
            idx += 1;
        }
        let digits_start = idx;
        while idx < dict_slice.len() && dict_slice[idx].is_ascii_digit() {
            idx += 1;
        }
        if idx == digits_start {
            search_from = after_kw;
            continue;
        }
        let mut lookahead = idx;
        while lookahead < dict_slice.len() && dict_slice[lookahead].is_ascii_whitespace() {
            lookahead += 1;
        }
        let gen_start = lookahead;
        while lookahead < dict_slice.len() && dict_slice[lookahead].is_ascii_digit() {
            lookahead += 1;
        }
        if lookahead > gen_start {
            while lookahead < dict_slice.len() && dict_slice[lookahead].is_ascii_whitespace() {
                lookahead += 1;
            }
            if dict_slice.get(lookahead) == Some(&b'R') {
                return None;
            }
        }
        let parsed = std::str::from_utf8(&dict_slice[num_start..idx])
            .ok()
            .and_then(|s| s.parse::<i64>().ok())
            .unwrap_or(i64::MAX);
        return Some(parsed);
    }
    None
}

fn decode_ascii85_bounded(input: &[u8], max_bytes: usize) -> Result<Vec<u8>> {
    let mut output = Vec::new();
    let mut buffer: u32 = 0;
    let mut count = 0usize;
    for &ch in input {
        if ch == b'~' {
            break;
        }
        if ch == b'z' && count == 0 {
            if output.len() + 4 > max_bytes {
                return Err(KnowledgeError::StoreError(format!(
                    "PDF /ASCII85Decode stream exceeds {max_bytes} bytes"
                )));
            }
            output.extend_from_slice(&[0, 0, 0, 0]);
            continue;
        }
        if ch.is_ascii_whitespace() {
            continue;
        }
        if !(b'!'..=b'u').contains(&ch) {
            break;
        }
        buffer = buffer.saturating_mul(85).saturating_add((ch - b'!') as u32);
        count += 1;
        if count == 5 {
            if output.len() + 4 > max_bytes {
                return Err(KnowledgeError::StoreError(format!(
                    "PDF /ASCII85Decode stream exceeds {max_bytes} bytes"
                )));
            }
            output.extend_from_slice(&buffer.to_be_bytes());
            buffer = 0;
            count = 0;
        }
    }
    if count > 1 {
        for _ in count..5 {
            buffer = buffer.saturating_mul(85).saturating_add(84);
        }
        let needed = count - 1;
        if output.len() + needed > max_bytes {
            return Err(KnowledgeError::StoreError(format!(
                "PDF /ASCII85Decode stream exceeds {max_bytes} bytes"
            )));
        }
        let bytes = buffer.to_be_bytes();
        output.extend_from_slice(&bytes[..needed]);
    }
    Ok(output)
}

pub(super) fn lopdf_stream_filter(
    id: lopdf::ObjectId,
    obj: &mut Object,
) -> Option<(lopdf::ObjectId, Object)> {
    if let Object::Stream(stream) = obj {
        if let Ok(len) = stream.dict.get(b"Length").and_then(Object::as_i64) {
            if len < 0 || (len as usize) > MAX_PDF_EXTRACTED_BYTES {
                return None;
            }
        }
        if stream.dict.type_is(b"ObjStm") {
            if let Ok(filters) = stream.filters() {
                if filters.len() > 1 || filters.iter().any(|f| f != "FlateDecode") {
                    return None;
                }
                if filters.len() == 1 {
                    match inflate_zlib_capped_with_limit(&stream.content, MAX_PDF_EXTRACTED_BYTES) {
                        InflateOutcome::Ok(decoded) => {
                            if stream.dict.get(b"DecodeParms").is_err() {
                                stream.set_plain_content(decoded);
                            }
                        }
                        InflateOutcome::BudgetExceeded | InflateOutcome::InvalidStream => {
                            return None;
                        }
                    }
                }
            }
        }
    }
    Some((id, obj.clone()))
}

pub(super) fn preflight_pdf_streams(raw_bytes: &[u8]) -> Result<()> {
    let mut pos = 0usize;
    let mut stream_count = 0usize;
    let mut remaining_budget = MAX_PDF_EXTRACTED_BYTES;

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

        let dict_start = stream_kw.saturating_sub(1024);
        let dict_window = &raw_bytes[dict_start..stream_kw];
        let dict_slice =
            rfind_bytes(dict_window, b"<<").map_or(dict_window, |rel| &dict_window[rel..]);
        if let Some(declared_len) = parse_direct_stream_length(dict_slice) {
            if declared_len < 0 || (declared_len as u64) > MAX_PDF_EXTRACTED_BYTES as u64 {
                return Err(KnowledgeError::StoreError(format!(
                    "PDF stream /Length {declared_len} exceeds {MAX_PDF_EXTRACTED_BYTES} bytes"
                )));
            }
        }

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

        let is_struct_stream = find_bytes(dict_slice, b"/Type /ObjStm", 0).is_some()
            || find_bytes(dict_slice, b"/Type/ObjStm", 0).is_some()
            || find_bytes(dict_slice, b"/Type /XRef", 0).is_some()
            || find_bytes(dict_slice, b"/Type/XRef", 0).is_some();
        let is_image = !is_struct_stream
            && (find_bytes(dict_slice, b"/Subtype /Image", 0).is_some()
                || find_bytes(dict_slice, b"/Subtype/Image", 0).is_some());
        let has_flate = find_bytes(dict_slice, b"/FlateDecode", 0).is_some();
        if !is_image && has_flate {
            let slice = &raw_bytes[data_start..data_end];
            match inflate_zlib_capped_with_limit(slice, remaining_budget) {
                InflateOutcome::Ok(decoded) => {
                    remaining_budget = remaining_budget.saturating_sub(decoded.len());
                }
                InflateOutcome::BudgetExceeded => {
                    return Err(KnowledgeError::StoreError(format!(
                        "PDF decompressed streams exceed {MAX_PDF_EXTRACTED_BYTES} bytes"
                    )));
                }
                InflateOutcome::InvalidStream => {}
            }
        }
        pos = endstream_kw + b"endstream".len();
    }
    Ok(())
}

pub(super) fn validate_and_decompress_lopdf_streams(doc: &mut Document) -> Result<usize> {
    for obj in doc.objects.values() {
        let Object::Stream(stream) = obj else {
            continue;
        };
        if let Ok(len_obj) = stream.dict.get(b"Length") {
            let declared = match len_obj {
                Object::Reference(ref_id) => doc.objects.get(ref_id).and_then(|o| o.as_i64().ok()),
                other => other.as_i64().ok(),
            };
            if let Some(len) = declared {
                if len < 0 || (len as u64) > MAX_PDF_EXTRACTED_BYTES as u64 {
                    return Err(KnowledgeError::StoreError(format!(
                        "PDF stream /Length {len} exceeds {MAX_PDF_EXTRACTED_BYTES} bytes"
                    )));
                }
            }
        }
    }

    let mut remaining_budget = MAX_PDF_EXTRACTED_BYTES;
    for obj in doc.objects.values_mut() {
        let Object::Stream(stream) = obj else {
            continue;
        };
        if stream
            .dict
            .get(b"Subtype")
            .and_then(Object::as_name_str)
            .ok()
            == Some("Image")
        {
            continue;
        }
        let Ok(filters) = stream.filters() else {
            continue;
        };
        if filters.is_empty() {
            continue;
        }
        if filters.iter().any(|f| f == "LZWDecode") {
            return Err(KnowledgeError::StoreError(
                "PDF /LZWDecode stream filter is disallowed".into(),
            ));
        }
        let flate_count = filters
            .iter()
            .filter(|f| f.as_str() == "FlateDecode")
            .count();
        if flate_count > 1 {
            return Err(KnowledgeError::StoreError(
                "PDF nested /FlateDecode stream filters are disallowed".into(),
            ));
        }
        let mut stage = stream.content.clone();
        let mut decoded_any = false;
        for filter in &filters {
            match filter.as_str() {
                "ASCII85Decode" => {
                    stage = decode_ascii85_bounded(&stage, remaining_budget)?;
                    decoded_any = true;
                }
                "FlateDecode" => match inflate_zlib_capped_with_limit(&stage, remaining_budget) {
                    InflateOutcome::Ok(decoded) => {
                        remaining_budget = remaining_budget.saturating_sub(decoded.len());
                        stage = decoded;
                        decoded_any = true;
                    }
                    InflateOutcome::BudgetExceeded => {
                        return Err(KnowledgeError::StoreError(format!(
                            "PDF decompressed streams exceed {MAX_PDF_EXTRACTED_BYTES} bytes"
                        )));
                    }
                    InflateOutcome::InvalidStream => {
                        decoded_any = false;
                        break;
                    }
                },
                _ => {
                    return Err(KnowledgeError::StoreError(format!(
                        "PDF stream filter '/{filter}' is disallowed"
                    )));
                }
            }
        }
        if decoded_any && stream.dict.get(b"DecodeParms").is_err() {
            stream.set_plain_content(stage);
        }
    }
    Ok(remaining_budget)
}
