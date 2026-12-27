//! Tokenizers shared by every swarm node.
//!
//! All nodes must agree on the vocabulary: a token id means nothing to a node
//! that uses a different one. [`SwarmTokenizer::vocab_fingerprint`] is
//! advertised in every peer record and mismatches are refused at registration.
//!
//! Tokenization is CPU work; async callers run it inside `spawn_blocking`.
//!
//! * [`HfJsonTokenizer`] loads any HuggingFace `tokenizer.json` (pure Rust:
//!   the `fancy-regex` backend, no C library).
//! * [`ByteFallbackTokenizer`] needs no files: 4 special tokens plus the 256
//!   byte values, so zero-config runs and CI still round-trip real UTF-8.

use crate::{ComputeError, Result};
use protocol::fnv1a64;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatPromptFormat {
    Plain,
    ChatMl,
    Llama3,
}

pub trait SwarmTokenizer: Send + Sync {
    fn encode(&self, text: &str) -> Result<Vec<u32>>;

    /// Encode untrusted text (user turns, retrieved RAG chunks, tool results)
    /// without synthesizing chat-template or special control token IDs.
    fn encode_untrusted(&self, text: &str) -> Result<Vec<u32>> {
        let sanitized = sanitize_chat_control_tokens(text);
        self.encode(&sanitized)
    }

    /// Decode token ids back into text. Special tokens are dropped.
    fn decode(&self, tokens: &[u32]) -> Result<String>;

    fn vocab_size(&self) -> usize;

    /// Stable hash of the vocabulary (token strings and ids). Never `0`:
    /// zero is reserved for token-agnostic nodes.
    fn vocab_fingerprint(&self) -> u64;

    /// Prompt format implied by special vocabulary tokens.
    fn chat_prompt_format(&self) -> ChatPromptFormat;

    /// Token ids that should terminate assistant-turn generation.
    fn stop_token_ids(&self) -> Vec<u32>;
}

/// First byte-token id of [`ByteFallbackTokenizer`]; byte `b` is id `4 + b`.
pub const BYTE_TOKEN_BASE: u32 = 4;
const BYTE_SPECIALS: [&str; 4] = ["<pad>", "<bos>", "<eos>", "<unk>"];

/// 4 special tokens (`<pad>`, `<bos>`, `<eos>`, `<unk>`) then 256 bytes.
#[derive(Debug, Clone, Default)]
pub struct ByteFallbackTokenizer;

impl ByteFallbackTokenizer {
    pub fn new() -> Self {
        Self
    }

    /// Id of the end-of-sequence token.
    pub fn eos_id(&self) -> u32 {
        2
    }
}

impl SwarmTokenizer for ByteFallbackTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(text
            .bytes()
            .map(|b| BYTE_TOKEN_BASE + u32::from(b))
            .collect())
    }

    fn decode(&self, tokens: &[u32]) -> Result<String> {
        let mut bytes = Vec::with_capacity(tokens.len());
        for &t in tokens {
            match t {
                0..=3 => {}
                4..=259 => bytes.push((t - BYTE_TOKEN_BASE) as u8),
                other => {
                    return Err(ComputeError::Tokenizer(format!(
                        "token id {other} is outside the {}-token byte vocabulary",
                        self.vocab_size()
                    )))
                }
            }
        }
        // A model can emit a multi-byte character one byte at a time and stop
        // mid-character; show that as U+FFFD instead of failing.
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn vocab_size(&self) -> usize {
        BYTE_TOKEN_BASE as usize + 256
    }

    fn vocab_fingerprint(&self) -> u64 {
        let mut bytes = b"byte-fallback-v1".to_vec();
        for special in BYTE_SPECIALS {
            bytes.extend_from_slice(special.as_bytes());
        }
        bytes.extend_from_slice(&(self.vocab_size() as u32).to_le_bytes());
        fnv1a64(&bytes)
    }

    fn chat_prompt_format(&self) -> ChatPromptFormat {
        ChatPromptFormat::Plain
    }

    fn stop_token_ids(&self) -> Vec<u32> {
        vec![self.eos_id()]
    }
}

/// Break literal chat-template control tokens (`<|im_start|>`, `<|im_end|>`,
/// `<|endoftext|>`, `<|begin_of_text|>`, `<|start_header_id|>`, `<|end_header_id|>`,
/// `<|eot_id|>`, `<｜User｜>`, `<｜Assistant｜>`, `[INST]`, `[/INST]`, `<<SYS>>`,
/// `<</SYS>>`, `<s>`, `</s>`, `<bos>`, `<eos>`, `<start_of_turn>`, `<end_of_turn>`)
/// by inserting U+200B after their opening delimiter so untrusted text cannot
/// synthesize special role/turn tokens. Idempotent.
pub fn sanitize_chat_control_tokens(text: &str) -> String {
    const LITERAL_CONTROLS: &[&str] = &[
        "[INST]",
        "[/INST]",
        "<<SYS>>",
        "<</SYS>>",
        "<start_of_turn>",
        "<end_of_turn>",
        "<bos>",
        "<eos>",
        "<s>",
        "</s>",
    ];
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        let rest = &text[i..];
        if rest.starts_with("<|")
            && rest[2..]
                .find("|>")
                .is_some_and(|end| end <= 128 && !rest[2..2 + end].contains(['\n', '\r']))
        {
            out.push_str("<\u{200B}|");
            i += 2;
            continue;
        }
        if rest.starts_with("<\u{FF5C}")
            && rest[1 + '\u{FF5C}'.len_utf8()..]
                .find("\u{FF5C}>")
                .is_some_and(|end| {
                    let body = &rest[1 + '\u{FF5C}'.len_utf8()..1 + '\u{FF5C}'.len_utf8() + end];
                    end <= 128 && !body.contains(['\n', '\r'])
                })
        {
            out.push_str("<\u{200B}\u{FF5C}");
            i += 1 + '\u{FF5C}'.len_utf8();
            continue;
        }
        let mut matched_literal = false;
        for marker in LITERAL_CONTROLS {
            if rest.starts_with(marker) {
                let mut chars = marker.chars();
                if let Some(first) = chars.next() {
                    out.push(first);
                    out.push('\u{200B}');
                    out.push_str(chars.as_str());
                    i += marker.len();
                    matched_literal = true;
                    break;
                }
            }
        }
        if matched_literal {
            continue;
        }
        if let Some(ch) = rest.chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// A HuggingFace `tokenizer.json`.
pub struct HfJsonTokenizer {
    inner: tokenizers::Tokenizer,
    fingerprint: u64,
    chat_prompt_format: ChatPromptFormat,
    stop_token_ids: Vec<u32>,
    special_tokens: Vec<String>,
}

impl HfJsonTokenizer {
    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_file_with_security(path, &crate::path_safety::ModelLoadSecurity::default())
    }

    /// Load a `tokenizer.json` file while enforcing [`ModelLoadSecurity`] (symlink & `SHA256SUMS` checks).
    pub fn from_file_with_security(
        path: &Path,
        security: &crate::path_safety::ModelLoadSecurity,
    ) -> Result<Self> {
        let verified_path = crate::path_safety::validate_single_model_file(path, security)
            .map_err(|e| ComputeError::Tokenizer(format!("validating {}: {e}", path.display())))?;
        if let Some(parent) = path.parent() {
            let manifest = crate::path_safety::load_sha256sums_from_dir(parent, security)
                .map_err(|e| ComputeError::Tokenizer(format!("loading SHA256SUMS: {e}")))?;
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                crate::path_safety::verify_file_checksum_against_manifest(
                    name,
                    &verified_path,
                    manifest.as_ref(),
                    security.require_checksums,
                    false,
                )
                .map_err(|e| {
                    ComputeError::Tokenizer(format!("verifying {}: {e}", path.display()))
                })?;
            }
        } else if security.require_checksums {
            return Err(ComputeError::Tokenizer(format!(
                "cannot verify SHA256SUMS for {} without parent directory",
                path.display()
            )));
        }
        let inner = tokenizers::Tokenizer::from_file(&verified_path)
            .map_err(|e| ComputeError::Tokenizer(format!("loading {}: {e}", path.display())))?;
        Ok(Self::from_tokenizer(inner))
    }

    fn from_tokenizer(inner: tokenizers::Tokenizer) -> Self {
        // Hash tokens in id order so the fingerprint does not depend on
        // `HashMap` iteration order.
        let token_to_id = inner.get_vocab(true);
        let mut vocab: Vec<(u32, String)> = token_to_id
            .iter()
            .map(|(token, id)| (*id, token.clone()))
            .collect();
        vocab.sort();
        let mut bytes = b"hf-json-v1".to_vec();
        for (id, token) in &vocab {
            bytes.extend_from_slice(&id.to_le_bytes());
            bytes.extend_from_slice(token.as_bytes());
            bytes.push(0);
        }
        let (chat_prompt_format, mut stop_token_ids) = detect_chat_format(&token_to_id);
        stop_token_ids.sort_unstable();
        stop_token_ids.dedup();
        // `0` is reserved for token-agnostic nodes; never produce it.
        let fingerprint = fnv1a64(&bytes).max(1);
        let mut special_tokens: Vec<String> = inner
            .get_added_tokens_decoder()
            .into_values()
            .filter(|t| t.special && t.content.chars().count() >= 2)
            .map(|t| t.content)
            .collect();
        special_tokens.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        special_tokens.dedup();
        Self {
            inner,
            fingerprint,
            chat_prompt_format,
            stop_token_ids,
            special_tokens,
        }
    }

    fn sanitize_untrusted_text(&self, text: &str) -> String {
        let mut sanitized = sanitize_chat_control_tokens(text);
        for tok in &self.special_tokens {
            if sanitized.contains(tok) {
                let mut chars = tok.chars();
                if let Some(first) = chars.next() {
                    let broken = format!("{first}\u{200B}{}", chars.as_str());
                    sanitized = sanitized.replace(tok, &broken);
                }
            }
        }
        sanitized
    }
}

pub(crate) fn detect_chat_format(vocab: &HashMap<String, u32>) -> (ChatPromptFormat, Vec<u32>) {
    let get = |name: &str| vocab.get(name).copied();

    if let (Some(_im_start), Some(im_end)) = (get("<|im_start|>"), get("<|im_end|>")) {
        let mut stops = vec![im_end];
        if let Some(eot) = get("<|endoftext|>") {
            stops.push(eot);
        }
        if let Some(eot_id) = get("<|eot_id|>") {
            stops.push(eot_id);
        }
        return (ChatPromptFormat::ChatMl, stops);
    }

    if let (Some(_start), Some(_end), Some(eot)) = (
        get("<|start_header_id|>"),
        get("<|end_header_id|>"),
        get("<|eot_id|>"),
    ) {
        return (ChatPromptFormat::Llama3, vec![eot]);
    }

    (ChatPromptFormat::Plain, vec![])
}

impl SwarmTokenizer for HfJsonTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        if text.starts_with("<|") && text.ends_with("|>") {
            if let Some(id) = self.inner.token_to_id(text) {
                return Ok(vec![id]);
            }
        }
        self.inner
            .encode(text, false)
            .map(|e| e.get_ids().to_vec())
            .map_err(|e| ComputeError::Tokenizer(format!("encode: {e}")))
    }

    fn encode_untrusted(&self, text: &str) -> Result<Vec<u32>> {
        let sanitized = self.sanitize_untrusted_text(text);
        self.inner
            .encode(sanitized, false)
            .map(|e| e.get_ids().to_vec())
            .map_err(|e| ComputeError::Tokenizer(format!("encode_untrusted: {e}")))
    }

    fn decode(&self, tokens: &[u32]) -> Result<String> {
        self.inner
            .decode(tokens, true)
            .map_err(|e| ComputeError::Tokenizer(format!("decode: {e}")))
    }

    fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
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

/// The tokenizer for `--tokenizer-path`: the HF file when given, otherwise
/// the byte fallback.
pub fn load_tokenizer(path: Option<&Path>) -> Result<Arc<dyn SwarmTokenizer>> {
    load_tokenizer_with_security(path, &crate::path_safety::ModelLoadSecurity::default())
}

/// Load a tokenizer while enforcing [`ModelLoadSecurity`].
pub fn load_tokenizer_with_security(
    path: Option<&Path>,
    security: &crate::path_safety::ModelLoadSecurity,
) -> Result<Arc<dyn SwarmTokenizer>> {
    match path {
        Some(path) => Ok(Arc::new(HfJsonTokenizer::from_file_with_security(
            path, security,
        )?)),
        None => Ok(Arc::new(ByteFallbackTokenizer::new())),
    }
}

#[cfg(test)]
#[path = "tokenizer_tests.rs"]
mod tests;
