//! Binary image and audio metadata extraction with optional [`MediaCaptionHook`]
//! integration for vision/ASR descriptions.

use super::{
    DocumentModality, ExtractedDocument, ExtractedSection, MediaCaptionHook, ModalityExtractor,
};
use crate::{KnowledgeError, Result};
use async_trait::async_trait;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

/// Extractor for PNG/JPEG/GIF/WebP images and WAV/MP3 audio files.
pub struct MediaMetadataExtractor {
    caption_hook: Option<Arc<dyn MediaCaptionHook>>,
}

impl MediaMetadataExtractor {
    /// Construct a media metadata extractor with an optional async caption hook.
    pub fn new(caption_hook: Option<Arc<dyn MediaCaptionHook>>) -> Self {
        Self { caption_hook }
    }
}

fn ext_lower(filename: &str) -> Option<String> {
    Path::new(filename)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
}

fn parse_png(raw: &[u8], meta: &mut BTreeMap<String, String>) -> Result<()> {
    const PNG_SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    if !raw.starts_with(&PNG_SIG) {
        return Err(KnowledgeError::StoreError("invalid PNG signature".into()));
    }
    meta.insert("format".into(), "PNG".into());
    let mut pos = 8usize;
    while pos + 12 <= raw.len() {
        let len = u32::from_be_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
        let kind = &raw[pos + 4..pos + 8];
        let data_start = pos + 8;
        let Some(data_end) = data_start.checked_add(len) else {
            break;
        };
        if data_end + 4 > raw.len() {
            break;
        }
        let data = &raw[data_start..data_end];
        if kind == b"IHDR" && data.len() >= 13 {
            let width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
            let height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
            meta.insert("dimensions".into(), format!("{width}x{height}"));
            meta.insert("bit_depth".into(), data[8].to_string());
        } else if kind == b"tEXt" {
            if let Some(nul) = data.iter().position(|&b| b == 0) {
                let key = String::from_utf8_lossy(&data[..nul]).trim().to_string();
                let val = String::from_utf8_lossy(&data[nul + 1..]).trim().to_string();
                if !key.is_empty() && !val.is_empty() {
                    meta.insert(key, val);
                }
            }
        } else if kind == b"iTXt" {
            if let Some(nul) = data.iter().position(|&b| b == 0) {
                let key = String::from_utf8_lossy(&data[..nul]).trim().to_string();
                let rest = &data[nul + 1..];
                if rest.len() >= 2 {
                    let mut p = 2usize;
                    if let Some(n1) = rest[p..].iter().position(|&b| b == 0) {
                        p += n1 + 1;
                        if let Some(n2) = rest[p..].iter().position(|&b| b == 0) {
                            p += n2 + 1;
                            let val = String::from_utf8_lossy(&rest[p..]).trim().to_string();
                            if !key.is_empty() && !val.is_empty() {
                                meta.insert(key, val);
                            }
                        }
                    }
                }
            }
        } else if kind == b"IEND" {
            break;
        }
        pos = data_end + 4;
    }
    Ok(())
}

fn parse_jpeg(raw: &[u8], meta: &mut BTreeMap<String, String>) -> Result<()> {
    if !raw.starts_with(&[0xFF, 0xD8]) {
        return Err(KnowledgeError::StoreError("invalid JPEG signature".into()));
    }
    meta.insert("format".into(), "JPEG".into());
    let mut pos = 2usize;
    while pos + 4 <= raw.len() {
        if raw[pos] != 0xFF {
            pos += 1;
            continue;
        }
        let marker = raw[pos + 1];
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        if (0xD0..=0xD7).contains(&marker) || marker == 0x01 || marker == 0x00 {
            pos += 2;
            continue;
        }
        let seg_len = u16::from_be_bytes([raw[pos + 2], raw[pos + 3]]) as usize;
        if seg_len < 2 || pos + 2 + seg_len > raw.len() {
            break;
        }
        let seg = &raw[pos + 4..pos + 2 + seg_len];
        if (marker == 0xC0 || marker == 0xC2) && seg.len() >= 5 {
            let height = u16::from_be_bytes([seg[1], seg[2]]);
            let width = u16::from_be_bytes([seg[3], seg[4]]);
            meta.insert("dimensions".into(), format!("{width}x{height}"));
        } else if marker == 0xFE {
            let comment = String::from_utf8_lossy(seg).trim().to_string();
            if !comment.is_empty() {
                meta.insert("comment".into(), comment);
            }
        }
        pos += 2 + seg_len;
    }
    Ok(())
}

fn parse_gif(raw: &[u8], meta: &mut BTreeMap<String, String>) -> Result<()> {
    if !(raw.starts_with(b"GIF87a") || raw.starts_with(b"GIF89a")) || raw.len() < 10 {
        return Err(KnowledgeError::StoreError("invalid GIF signature".into()));
    }
    let width = u16::from_le_bytes([raw[6], raw[7]]);
    let height = u16::from_le_bytes([raw[8], raw[9]]);
    meta.insert("format".into(), "GIF".into());
    meta.insert("dimensions".into(), format!("{width}x{height}"));
    Ok(())
}

fn parse_webp(raw: &[u8], meta: &mut BTreeMap<String, String>) -> Result<()> {
    if raw.len() < 30 || !raw.starts_with(b"RIFF") || &raw[8..12] != b"WEBP" {
        return Err(KnowledgeError::StoreError("invalid WebP header".into()));
    }
    meta.insert("format".into(), "WebP".into());
    if &raw[12..16] == b"VP8X" && raw.len() >= 30 {
        let w = 1 + (u32::from(raw[24]) | (u32::from(raw[25]) << 8) | (u32::from(raw[26]) << 16));
        let h = 1 + (u32::from(raw[27]) | (u32::from(raw[28]) << 8) | (u32::from(raw[29]) << 16));
        meta.insert("dimensions".into(), format!("{w}x{h}"));
    }
    Ok(())
}

fn parse_wav(raw: &[u8], meta: &mut BTreeMap<String, String>) -> Result<()> {
    if raw.len() < 12 || !raw.starts_with(b"RIFF") || &raw[8..12] != b"WAVE" {
        return Err(KnowledgeError::StoreError("invalid WAV header".into()));
    }
    meta.insert("format".into(), "WAV".into());
    let mut byte_rate = 0u32;
    let mut data_bytes = 0u32;
    let mut pos = 12usize;
    while pos + 8 <= raw.len() {
        let id = &raw[pos..pos + 4];
        let size =
            u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]]) as usize;
        let start = pos + 8;
        let end = start.saturating_add(size).min(raw.len());
        let payload = &raw[start..end];
        if id == b"fmt " && payload.len() >= 16 {
            let channels = u16::from_le_bytes([payload[2], payload[3]]);
            let sample_rate = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            byte_rate = u32::from_le_bytes([payload[8], payload[9], payload[10], payload[11]]);
            let bits = u16::from_le_bytes([payload[14], payload[15]]);
            meta.insert("channels".into(), channels.to_string());
            meta.insert("sample_rate_hz".into(), sample_rate.to_string());
            meta.insert("bits_per_sample".into(), bits.to_string());
        } else if id == b"data" {
            data_bytes = size as u32;
        } else if id == b"LIST" && payload.len() >= 4 && &payload[..4] == b"INFO" {
            let mut ipos = 4usize;
            while ipos + 8 <= payload.len() {
                let tag = String::from_utf8_lossy(&payload[ipos..ipos + 4]).into_owned();
                let ilen = u32::from_le_bytes([
                    payload[ipos + 4],
                    payload[ipos + 5],
                    payload[ipos + 6],
                    payload[ipos + 7],
                ]) as usize;
                let istart = ipos + 8;
                let iend = istart.saturating_add(ilen).min(payload.len());
                let text = String::from_utf8_lossy(&payload[istart..iend])
                    .trim_end_matches('\0')
                    .trim()
                    .to_string();
                if !text.is_empty() {
                    meta.insert(format!("info_{tag}"), text);
                }
                let padded = ilen + (ilen % 2);
                ipos = istart.saturating_add(padded);
            }
        }
        let padded = size + (size % 2);
        pos = start.saturating_add(padded);
    }
    if byte_rate > 0 && data_bytes > 0 {
        let secs = f64::from(data_bytes) / f64::from(byte_rate);
        meta.insert("duration_secs".into(), format!("{secs:.2}"));
    }
    Ok(())
}

fn parse_mp3(raw: &[u8], meta: &mut BTreeMap<String, String>) -> Result<()> {
    meta.insert("format".into(), "MP3".into());
    if raw.len() >= 10 && &raw[..3] == b"ID3" {
        let size = ((usize::from(raw[6]) & 0x7f) << 21)
            | ((usize::from(raw[7]) & 0x7f) << 14)
            | ((usize::from(raw[8]) & 0x7f) << 7)
            | (usize::from(raw[9]) & 0x7f);
        let limit = (10 + size).min(raw.len());
        let mut pos = 10usize;
        while pos + 10 <= limit {
            let frame_id = &raw[pos..pos + 4];
            if frame_id == [0, 0, 0, 0] {
                break;
            }
            let frame_len =
                u32::from_be_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]])
                    as usize;
            let fstart = pos + 10;
            let fend = fstart.saturating_add(frame_len).min(limit);
            if matches!(frame_id, b"TIT2" | b"TPE1" | b"TALB" | b"COMM") && fend > fstart + 1 {
                let text = String::from_utf8_lossy(&raw[fstart + 1..fend])
                    .trim_matches('\0')
                    .trim()
                    .to_string();
                if !text.is_empty() {
                    let key = String::from_utf8_lossy(frame_id).into_owned();
                    meta.insert(key, text);
                }
            }
            if frame_len == 0 {
                break;
            }
            pos = fend;
        }
    } else if !(raw.len() >= 2 && raw[0] == 0xFF && (raw[1] & 0xE0) == 0xE0) {
        return Err(KnowledgeError::StoreError("invalid MP3 header".into()));
    }
    Ok(())
}

fn detect_media_kind(
    filename: &str,
    mime_type: Option<&str>,
    magic: &[u8],
) -> Option<(DocumentModality, &'static str)> {
    let ext = ext_lower(filename).unwrap_or_default();
    let mime = mime_type
        .map(|m| m.to_ascii_lowercase())
        .unwrap_or_default();
    if ext == "png" || mime == "image/png" || magic.starts_with(&[0x89, b'P', b'N', b'G']) {
        return Some((DocumentModality::Image, "png"));
    }
    if matches!(ext.as_str(), "jpg" | "jpeg")
        || mime == "image/jpeg"
        || magic.starts_with(&[0xFF, 0xD8])
    {
        return Some((DocumentModality::Image, "jpeg"));
    }
    if ext == "gif" || mime == "image/gif" || magic.starts_with(b"GIF8") {
        return Some((DocumentModality::Image, "gif"));
    }
    if ext == "webp"
        || mime == "image/webp"
        || (magic.len() >= 12 && magic.starts_with(b"RIFF") && &magic[8..12] == b"WEBP")
    {
        return Some((DocumentModality::Image, "webp"));
    }
    if ext == "wav"
        || mime == "audio/wav"
        || mime == "audio/x-wav"
        || (magic.len() >= 12 && magic.starts_with(b"RIFF") && &magic[8..12] == b"WAVE")
    {
        return Some((DocumentModality::Audio, "wav"));
    }
    if ext == "mp3" || mime == "audio/mpeg" || magic.starts_with(b"ID3") {
        return Some((DocumentModality::Audio, "mp3"));
    }
    None
}

#[async_trait]
impl ModalityExtractor for MediaMetadataExtractor {
    fn supports(&self, filename: &str, mime_type: Option<&str>, magic: &[u8]) -> bool {
        detect_media_kind(filename, mime_type, magic).is_some()
    }

    async fn extract(
        &self,
        filename: &str,
        mime_type: Option<&str>,
        raw_bytes: &[u8],
    ) -> Result<ExtractedDocument> {
        let Some((modality, kind)) = detect_media_kind(filename, mime_type, raw_bytes) else {
            return Err(KnowledgeError::StoreError(
                "unsupported media format".into(),
            ));
        };
        let owned = raw_bytes.to_vec();
        let metadata = tokio::task::spawn_blocking(move || -> Result<BTreeMap<String, String>> {
            let mut meta = BTreeMap::new();
            match kind {
                "png" => parse_png(&owned, &mut meta)?,
                "jpeg" => parse_jpeg(&owned, &mut meta)?,
                "gif" => parse_gif(&owned, &mut meta)?,
                "webp" => parse_webp(&owned, &mut meta)?,
                "wav" => parse_wav(&owned, &mut meta)?,
                "mp3" => parse_mp3(&owned, &mut meta)?,
                _ => {}
            }
            Ok(meta)
        })
        .await
        .map_err(|e| KnowledgeError::StoreError(format!("media parse task panicked: {e}")))??;

        let mut metadata = metadata;
        if let Some(hook) = &self.caption_hook {
            if let Some(caption) = hook
                .caption_media(filename, modality, raw_bytes, &metadata)
                .await?
            {
                let trimmed = caption.trim();
                if !trimmed.is_empty() {
                    metadata.insert("caption".into(), trimmed.to_string());
                }
            }
        }

        let summary_lines: Vec<String> =
            metadata.iter().map(|(k, v)| format!("{k}: {v}")).collect();
        let body = if summary_lines.is_empty() {
            format!("media file: {filename}")
        } else {
            summary_lines.join("\n")
        };
        let heading = match modality {
            DocumentModality::Image => "image metadata".to_string(),
            DocumentModality::Audio => "audio metadata".to_string(),
            _ => "root".to_string(),
        };

        Ok(ExtractedDocument {
            modality,
            normalized_text: body.clone(),
            sections: vec![ExtractedSection { heading, body }],
            metadata,
        })
    }
}
