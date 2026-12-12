//! Embedding providers: a deterministic offline embedder for CI and
//! air-gapped nodes, and an HTTP client for a local Ollama / OpenAI-compatible
//! runtime.
//!
//! Embeddings only compare within one model, so every provider reports an
//! [`EmbeddingProvider::id`]; peers advertise it and queriers skip peers with
//! a different one.

use crate::{KnowledgeError, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::net::IpAddr;
use std::time::Duration;

pub use protocol::fnv1a64;

#[async_trait]
pub trait EmbeddingProvider: Send + Sync {
    /// Identifies the embedding space (model + dimension).
    fn id(&self) -> String;

    /// One vector per input, all of equal, non-zero length with finite values.
    async fn embed(&self, inputs: &[String]) -> Result<Vec<Vec<f32>>>;
}

/// Words that carry no topical signal for the offline embedder.
const STOPWORDS: &[&str] = &[
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "by", "for", "with", "is", "are",
    "was", "were", "be", "it", "its", "this", "that", "as", "do", "does", "how", "what", "when",
    "which", "who", "why", "can", "from", "into", "than", "then", "so", "if", "we", "you", "i",
];

/// Feature-hashing bag-of-words embedder. Deterministic, dependency-free and
/// instant; texts that share vocabulary land close together. It captures word
/// overlap, not meaning, so it is a CI/offline fallback rather than a
/// replacement for a real model.
#[derive(Debug, Clone)]
pub struct DeterministicHashEmbedder {
    dim: usize,
}

impl DeterministicHashEmbedder {
    /// `dim` is clamped to at least 8.
    pub fn new(dim: usize) -> Self {
        Self { dim: dim.max(8) }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    fn add(&self, v: &mut [f32], feature: &[u8], weight: f32) {
        let h = fnv1a64(feature);
        let slot = (h % self.dim as u64) as usize;
        let sign = if (h >> 40) & 1 == 1 { 1.0 } else { -1.0 };
        v[slot] += sign * weight;
    }

    pub fn embed_one(&self, text: &str) -> Vec<f32> {
        let lowered = text.to_lowercase();
        let tokens: Vec<&str> = lowered
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| t.len() > 1 && !STOPWORDS.contains(t))
            .collect();

        let mut v = vec![0.0f32; self.dim];
        for token in &tokens {
            self.add(&mut v, token.as_bytes(), 1.0);
        }
        for pair in tokens.windows(2) {
            let bigram = format!("{} {}", pair[0], pair[1]);
            self.add(&mut v, bigram.as_bytes(), 0.5);
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            v.iter_mut().for_each(|x| *x /= norm);
        }
        v
    }
}

#[async_trait]
impl EmbeddingProvider for DeterministicHashEmbedder {
    fn id(&self) -> String {
        format!("hash-v1-{}", self.dim)
    }

    async fn embed(&self, inputs: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(inputs.iter().map(|t| self.embed_one(t)).collect())
    }
}

/// Which HTTP embeddings API to speak.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingApi {
    /// Ollama `POST /api/embeddings` `{model, prompt}`; one request per input.
    Ollama,
    /// OpenAI-compatible `POST /v1/embeddings` `{model, input[]}` (LM Studio, vLLM, llama-server).
    OpenAi,
}

/// Embeddings from a runtime on this machine. Like the compute bridge it only
/// talks to plain-http loopback, so document text never leaves the host
/// through this path.
pub struct HttpEmbeddingProvider {
    client: reqwest::Client,
    base_url: String,
    api: EmbeddingApi,
    model: String,
}

fn validate_loopback(url: &str) -> Result<String> {
    let parsed = reqwest::Url::parse(url)
        .map_err(|e| KnowledgeError::Embedding(format!("invalid runtime URL {url}: {e}")))?;
    let host = parsed.host_str().unwrap_or("").trim_matches(['[', ']']);
    let loopback = host.eq_ignore_ascii_case("localhost")
        || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback());
    if parsed.scheme() != "http" || !loopback {
        return Err(KnowledgeError::Embedding(format!(
            "embedding runtime must be plain http on loopback, got {url}"
        )));
    }
    Ok(parsed.as_str().trim_end_matches('/').to_string())
}

impl HttpEmbeddingProvider {
    pub fn new(base_url: &str, api: EmbeddingApi, model: impl Into<String>) -> Result<Self> {
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_secs(60))
            .pool_max_idle_per_host(4)
            .build()
            .map_err(|e| KnowledgeError::Embedding(e.to_string()))?;
        Ok(Self {
            client,
            base_url: validate_loopback(base_url)?,
            api,
            model: model.into(),
        })
    }

    async fn post(&self, path: &str, body: Value) -> Result<Value> {
        let response = self
            .client
            .post(format!("{}{path}", self.base_url))
            .json(&body)
            .send()
            .await
            .map_err(|e| KnowledgeError::Embedding(format!("{path}: {e}")))?;
        if !response.status().is_success() {
            return Err(KnowledgeError::Embedding(format!(
                "{path} returned HTTP {}",
                response.status()
            )));
        }
        response
            .json::<Value>()
            .await
            .map_err(|e| KnowledgeError::Embedding(format!("{path}: bad JSON: {e}")))
    }
}

fn float_row(v: &Value) -> Option<Vec<f32>> {
    let row: Vec<f32> = v
        .as_array()?
        .iter()
        .map(|x| x.as_f64().map(|f| f as f32))
        .collect::<Option<_>>()?;
    (!row.is_empty() && row.iter().all(|x| x.is_finite())).then_some(row)
}

#[async_trait]
impl EmbeddingProvider for HttpEmbeddingProvider {
    fn id(&self) -> String {
        match self.api {
            EmbeddingApi::Ollama => format!("ollama:{}", self.model),
            EmbeddingApi::OpenAi => format!("openai:{}", self.model),
        }
    }

    async fn embed(&self, inputs: &[String]) -> Result<Vec<Vec<f32>>> {
        let bad = || KnowledgeError::Embedding("runtime returned a malformed embedding".into());
        let rows: Vec<Vec<f32>> = match self.api {
            EmbeddingApi::Ollama => {
                let mut rows = Vec::with_capacity(inputs.len());
                for input in inputs {
                    let reply = self
                        .post(
                            "/api/embeddings",
                            json!({ "model": self.model, "prompt": input }),
                        )
                        .await?;
                    rows.push(float_row(&reply["embedding"]).ok_or_else(bad)?);
                }
                rows
            }
            EmbeddingApi::OpenAi => {
                let reply = self
                    .post(
                        "/v1/embeddings",
                        json!({ "model": self.model, "input": inputs }),
                    )
                    .await?;
                let mut data: Vec<&Value> =
                    reply["data"].as_array().ok_or_else(bad)?.iter().collect();
                // Order by `index` when present; servers may return out of order.
                data.sort_by_key(|d| d["index"].as_u64().unwrap_or(0));
                data.iter()
                    .map(|d| float_row(&d["embedding"]).ok_or_else(bad))
                    .collect::<Result<_>>()?
            }
        };
        if rows.len() != inputs.len() {
            return Err(KnowledgeError::Embedding(format!(
                "asked for {} embeddings, got {}",
                inputs.len(),
                rows.len()
            )));
        }
        if rows.windows(2).any(|w| w[0].len() != w[1].len()) {
            return Err(KnowledgeError::Embedding(
                "embeddings differ in dimension".into(),
            ));
        }
        Ok(rows)
    }
}

#[cfg(test)]
#[path = "embedding_tests.rs"]
mod tests;
