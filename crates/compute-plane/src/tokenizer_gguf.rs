//! Safe GGUF vocabulary validation and embedded GGUF [`SwarmTokenizer`] implementation.
//!
//! Enables zero-external-file tokenization directly from GGUF `tokenizer.ggml.*`
//! metadata when `tokenizer.json` is absent, while defending against malformed
//! byte-token injections (`<0x-1>`, `<0x100>`, `<0xZZ>`) and mismatched array lengths.

use crate::loader::SafeGgufHeaderParser;
use crate::path_safety::{
    load_sha256sums_from_dir, validate_single_model_file, verify_file_checksum_against_manifest,
    ModelLoadSecurity,
};
use crate::tokenizer::{detect_chat_format, ChatPromptFormat, SwarmTokenizer};
use crate::{ComputeError, Result};
use candle_core::quantized::gguf_file;
use protocol::fnv1a64;
use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

/// Validates GGUF `tokenizer.ggml.*` vocabulary arrays and rejects malformed byte tokens.
pub struct SafeGgufVocabularyValidator;

impl SafeGgufVocabularyValidator {
    /// Reject malformed `<0x...>` byte tokens (must be exactly `<0xHH>` with 2 ASCII hex digits).
    pub fn validate_byte_token(token: &str) -> Result<()> {
        if let Some(rest) = token.strip_prefix("<0x") {
            if let Some(hex) = rest.strip_suffix('>') {
                if hex.len() != 2 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(ComputeError::Tokenizer(format!(
                        "malformed GGUF byte token '{token}' (expected <0xHH>)"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Validate `tokenizer.ggml.tokens` against optional `scores` and `token_type` arrays.
    pub fn validate_arrays(
        tokens: &[String],
        scores: Option<&[f32]>,
        token_types: Option<&[i32]>,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Err(ComputeError::Tokenizer(
                "GGUF tokenizer.ggml.tokens is empty".into(),
            ));
        }
        if let Some(s) = scores {
            if s.len() != tokens.len() {
                return Err(ComputeError::Tokenizer(format!(
                    "GGUF tokenizer array parity mismatch: {} tokens vs {} scores",
                    tokens.len(),
                    s.len()
                )));
            }
        }
        if let Some(tt) = token_types {
            if tt.len() != tokens.len() {
                return Err(ComputeError::Tokenizer(format!(
                    "GGUF tokenizer array parity mismatch: {} tokens vs {} token_type entries",
                    tokens.len(),
                    tt.len()
                )));
            }
        }
        for tok in tokens {
            Self::validate_byte_token(tok)?;
        }
        Ok(())
    }

    /// Validate `tokenizer.ggml.*` entries in parsed [`gguf_file::Content`] metadata.
    pub fn validate_metadata(
        metadata: &HashMap<String, gguf_file::Value>,
    ) -> Result<(Vec<String>, Option<Vec<i32>>)> {
        let Some(tokens_val) = metadata.get("tokenizer.ggml.tokens") else {
            return Err(ComputeError::Tokenizer(
                "GGUF metadata lacks tokenizer.ggml.tokens".into(),
            ));
        };
        let tokens_arr = tokens_val.to_vec().map_err(|_| {
            ComputeError::Tokenizer("GGUF tokenizer.ggml.tokens is not an array".into())
        })?;
        let mut tokens = Vec::with_capacity(tokens_arr.len());
        for v in tokens_arr {
            let s = v.to_string().map_err(|_| {
                ComputeError::Tokenizer(
                    "GGUF tokenizer.ggml.tokens contains non-string entry".into(),
                )
            })?;
            tokens.push(s.clone());
        }

        let scores = if let Some(scores_val) = metadata.get("tokenizer.ggml.scores") {
            let arr = scores_val.to_vec().map_err(|_| {
                ComputeError::Tokenizer("GGUF tokenizer.ggml.scores is not an array".into())
            })?;
            let mut out = Vec::with_capacity(arr.len());
            for v in arr {
                let f = v.to_f32().map_err(|_| {
                    ComputeError::Tokenizer(
                        "GGUF tokenizer.ggml.scores contains non-f32 entry".into(),
                    )
                })?;
                out.push(f);
            }
            Some(out)
        } else {
            None
        };

        let token_types = if let Some(tt_val) = metadata.get("tokenizer.ggml.token_type") {
            let arr = tt_val.to_vec().map_err(|_| {
                ComputeError::Tokenizer("GGUF tokenizer.ggml.token_type is not an array".into())
            })?;
            let mut out = Vec::with_capacity(arr.len());
            for v in arr {
                let i = v
                    .to_i32()
                    .or_else(|_| v.to_u32().map(|u| u as i32))
                    .map_err(|_| {
                        ComputeError::Tokenizer(
                            "GGUF tokenizer.ggml.token_type contains non-integer entry".into(),
                        )
                    })?;
                out.push(i);
            }
            Some(out)
        } else {
            None
        };

        Self::validate_arrays(&tokens, scores.as_deref(), token_types.as_deref())?;
        Ok((tokens, token_types))
    }
}

/// [`SwarmTokenizer`] backed directly by embedded GGUF `tokenizer.ggml.*` metadata.
pub struct GgufEmbeddedTokenizer {
    tokens: Vec<String>,
    token_to_id: HashMap<String, u32>,
    token_types: Option<Vec<i32>>,
    byte_tokens: [Option<u32>; 256],
    is_gpt2_bpe: bool,
    fingerprint: u64,
    chat_prompt_format: ChatPromptFormat,
    stop_token_ids: Vec<u32>,
    max_token_bytes: usize,
}

impl GgufEmbeddedTokenizer {
    /// Load an embedded tokenizer from a `.gguf` file after enforcing [`ModelLoadSecurity`].
    pub fn from_gguf_path(path: &Path, security: &ModelLoadSecurity) -> Result<Self> {
        let verified_path = validate_single_model_file(path, security)
            .map_err(|e| ComputeError::Tokenizer(format!("validating {}: {e}", path.display())))?;
        if let Some(parent) = path.parent() {
            let manifest = load_sha256sums_from_dir(parent, security)
                .map_err(|e| ComputeError::Tokenizer(format!("loading SHA256SUMS: {e}")))?;
            if security.require_checksums && manifest.is_none() {
                return Err(ComputeError::Tokenizer(format!(
                    "missing SHA256SUMS manifest in {}",
                    parent.display()
                )));
            }
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                verify_file_checksum_against_manifest(
                    name,
                    &verified_path,
                    manifest.as_ref(),
                    security.require_checksums,
                    true,
                )
                .map_err(|e| {
                    ComputeError::Tokenizer(format!("verifying {}: {e}", path.display()))
                })?;
            }
        }
        let mut file = File::open(&verified_path)
            .map_err(|e| ComputeError::Tokenizer(format!("opening {}: {e}", path.display())))?;
        let file_len = file
            .metadata()
            .map_err(|e| ComputeError::Tokenizer(format!("stat {}: {e}", path.display())))?
            .len();
        SafeGgufHeaderParser::validate_reader(&mut file, file_len)
            .map_err(|e| ComputeError::Tokenizer(format!("validating GGUF header: {e}")))?;
        let mut reader = BufReader::new(file);
        let content = gguf_file::Content::read(&mut reader)
            .map_err(|e| ComputeError::Tokenizer(format!("reading GGUF metadata: {e}")))?;
        Self::from_gguf_content(&content)
    }

    /// Construct an embedded tokenizer from already-parsed [`gguf_file::Content`].
    pub fn from_gguf_content(content: &gguf_file::Content) -> Result<Self> {
        let (tokens, token_types) =
            SafeGgufVocabularyValidator::validate_metadata(&content.metadata)?;
        let is_gpt2_bpe = content
            .metadata
            .get("tokenizer.ggml.model")
            .and_then(|v| v.to_string().ok())
            .is_some_and(|m| m == "gpt2");

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut byte_tokens = [None; 256];
        let mut max_token_bytes = 1usize;
        let mut fp_bytes = b"gguf-embed-v1".to_vec();

        for (idx, tok) in tokens.iter().enumerate() {
            let id = u32::try_from(idx)
                .map_err(|_| ComputeError::Tokenizer("GGUF vocabulary exceeds u32".into()))?;
            token_to_id.insert(tok.clone(), id);
            max_token_bytes = max_token_bytes.max(tok.len());
            if let Some(byte_val) = parse_hex_byte_token(tok) {
                byte_tokens[byte_val as usize] = Some(id);
            }
            fp_bytes.extend_from_slice(&id.to_le_bytes());
            fp_bytes.extend_from_slice(tok.as_bytes());
            fp_bytes.push(0);
        }

        let (chat_prompt_format, mut stop_token_ids) = detect_chat_format(&token_to_id);
        if let Some(eos) = content
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.to_u32().ok())
        {
            if !stop_token_ids.contains(&eos) {
                stop_token_ids.push(eos);
            }
        }
        stop_token_ids.sort_unstable();
        stop_token_ids.dedup();
        let fingerprint = fnv1a64(&fp_bytes).max(1);

        Ok(Self {
            tokens,
            token_to_id,
            token_types,
            byte_tokens,
            is_gpt2_bpe,
            fingerprint,
            chat_prompt_format,
            stop_token_ids,
            max_token_bytes,
        })
    }
}

fn parse_hex_byte_token(tok: &str) -> Option<u8> {
    let hex = tok.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

impl SwarmTokenizer for GgufEmbeddedTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(&id) = self.token_to_id.get(text) {
            return Ok(vec![id]);
        }
        let normalized = if self.is_gpt2_bpe {
            text.replace(' ', "\u{0120}").replace('\n', "\u{010A}")
        } else if text.starts_with(' ') {
            text.replace(' ', "\u{2581}")
        } else {
            format!("\u{2581}{}", text.replace(' ', "\u{2581}"))
        };
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < normalized.len() {
            let mut matched = None;
            let max_end = (pos + self.max_token_bytes).min(normalized.len());
            let mut end = max_end;
            while end > pos {
                if normalized.is_char_boundary(end) {
                    if let Some(&id) = self.token_to_id.get(&normalized[pos..end]) {
                        matched = Some((id, end));
                        break;
                    }
                }
                end -= 1;
            }
            if let Some((id, next_pos)) = matched {
                out.push(id);
                pos = next_pos;
            } else {
                let ch = normalized[pos..]
                    .chars()
                    .next()
                    .ok_or_else(|| ComputeError::Tokenizer("invalid UTF-8 boundary".into()))?;
                for &b in &normalized.as_bytes()[pos..pos + ch.len_utf8()] {
                    if let Some(id) = self.byte_tokens[b as usize] {
                        out.push(id);
                    } else if let Some(&unk) = self.token_to_id.get("<unk>") {
                        out.push(unk);
                    }
                }
                pos += ch.len_utf8();
            }
        }
        Ok(out)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String> {
        let mut raw_bytes = Vec::with_capacity(tokens.len() * 4);
        for &id in tokens {
            let idx = usize::try_from(id)
                .map_err(|_| ComputeError::Tokenizer(format!("token id {id} overflows usize")))?;
            let tok = self.tokens.get(idx).ok_or_else(|| {
                ComputeError::Tokenizer(format!(
                    "token id {id} is outside the {}-token GGUF vocabulary",
                    self.tokens.len()
                ))
            })?;
            if let Some(tt) = self.token_types.as_ref().and_then(|v| v.get(idx)).copied() {
                if tt == 3 {
                    continue;
                }
            }
            if let Some(byte_val) = parse_hex_byte_token(tok) {
                raw_bytes.push(byte_val);
            } else if self.is_gpt2_bpe {
                let replaced = tok.replace('\u{0120}', " ").replace('\u{010A}', "\n");
                raw_bytes.extend_from_slice(replaced.as_bytes());
            } else {
                let replaced = tok.replace('\u{2581}', " ");
                raw_bytes.extend_from_slice(replaced.as_bytes());
            }
        }
        Ok(String::from_utf8_lossy(&raw_bytes).into_owned())
    }

    fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    fn vocab_fingerprint(&self) -> u64 {
        self.fingerprint
    }

    fn chat_prompt_format(&self) -> ChatPromptFormat {
        self.chat_prompt_format
    }

    fn stop_token_ids(&self) -> Vec<u32> {
        self.stop_token_ids.clone()
    }
}

#[cfg(test)]
#[path = "tokenizer_gguf_tests.rs"]
mod tests;
