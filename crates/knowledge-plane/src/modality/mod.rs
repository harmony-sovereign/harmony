//! Pluggable multi-modal document extraction for text, structured JSON/CSV,
//! source code, pure-Rust PDF streams, and image/audio metadata + caption hooks.

pub mod media;
pub mod pdf;
mod pdf_safety;
pub mod text_code;

use crate::{chunk_text, KnowledgeError, Result};
use async_trait::async_trait;
use media::MediaMetadataExtractor;
use pdf::PureRustPdfExtractor;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;
use text_code::{PlainMarkdownExtractor, SourceCodeExtractor, StructuredDataExtractor};

/// Supported document modality classes detected at ingestion time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DocumentModality {
    PlainText,
    Markdown,
    Json,
    Csv,
    SourceCode,
    Pdf,
    Image,
    Audio,
}

/// Structural section extracted from a document with its heading breadcrumb.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedSection {
    /// Structural heading (Markdown `h1 > h2`, JSON key path, CSV row span, code symbol, PDF `Page N`, or media track/frame).
    pub heading: String,
    pub body: String,
}

/// Extracted multi-modal document ready for section-aware chunking and indexing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedDocument {
    pub modality: DocumentModality,
    pub normalized_text: String,
    pub sections: Vec<ExtractedSection>,
    pub metadata: BTreeMap<String, String>,
}

/// Optional async hook invoked for binary image/audio uploads (e.g., local vision/ASR runtime).
#[async_trait]
pub trait MediaCaptionHook: Send + Sync {
    async fn caption_media(
        &self,
        filename: &str,
        modality: DocumentModality,
        raw_bytes: &[u8],
        metadata: &BTreeMap<String, String>,
    ) -> Result<Option<String>>;
}

/// Pluggable ingestion-time extractor converting raw file bytes into section-annotated text.
#[async_trait]
pub trait ModalityExtractor: Send + Sync {
    fn supports(&self, filename: &str, mime_type: Option<&str>, magic: &[u8]) -> bool;

    async fn extract(
        &self,
        filename: &str,
        mime_type: Option<&str>,
        raw_bytes: &[u8],
    ) -> Result<ExtractedDocument>;
}

/// Ordered registry of built-in and custom [`ModalityExtractor`] implementations.
pub struct ModalityRegistry {
    extractors: Vec<Arc<dyn ModalityExtractor>>,
}

impl ModalityRegistry {
    /// Create a registry preloaded with PDF, media, JSON/CSV, source code, and text/Markdown extractors.
    pub fn with_defaults(caption_hook: Option<Arc<dyn MediaCaptionHook>>) -> Self {
        Self {
            extractors: vec![
                Arc::new(PureRustPdfExtractor),
                Arc::new(MediaMetadataExtractor::new(caption_hook)),
                Arc::new(StructuredDataExtractor),
                Arc::new(SourceCodeExtractor),
                Arc::new(PlainMarkdownExtractor),
            ],
        }
    }

    /// Append a custom [`ModalityExtractor`] to the registry.
    pub fn register(&mut self, extractor: Arc<dyn ModalityExtractor>) {
        self.extractors.push(extractor);
    }

    /// Extract structured text and sections from `raw_bytes` using the first matching extractor.
    pub async fn extract(
        &self,
        filename: &str,
        mime_type: Option<&str>,
        raw_bytes: &[u8],
    ) -> Result<ExtractedDocument> {
        let magic = &raw_bytes[..raw_bytes.len().min(64)];
        for extractor in &self.extractors {
            if extractor.supports(filename, mime_type, magic) {
                return extractor.extract(filename, mime_type, raw_bytes).await;
            }
        }
        Err(KnowledgeError::StoreError(format!(
            "unsupported document modality for '{filename}'"
        )))
    }
}

/// Chunk an [`ExtractedDocument`] per section while preserving `[doc: <filename> | section: <heading>]` headers.
pub fn chunk_extracted_document(
    doc: &ExtractedDocument,
    filename: &str,
    max_chars: usize,
) -> Vec<String> {
    let mut out = Vec::new();
    if doc.sections.is_empty() {
        for piece in chunk_text(&doc.normalized_text, max_chars) {
            out.push(format!("[doc: {filename} | section: root]\n{piece}"));
        }
        return out;
    }
    for section in &doc.sections {
        let heading = if section.heading.trim().is_empty() {
            "root"
        } else {
            section.heading.trim()
        };
        for piece in chunk_text(&section.body, max_chars) {
            out.push(format!("[doc: {filename} | section: {heading}]\n{piece}"));
        }
    }
    out
}

#[cfg(test)]
mod tests;
