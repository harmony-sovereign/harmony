//! `LocalAiBridgeBackend`: lets a contributor join with an already-running
//! local AI runtime (Ollama, `llama-server`, LM Studio, vLLM, ...) instead of
//! loading GGUF weights in-process.
//!
//! # What an HTTP runtime can and cannot do
//!
//! These runtimes expose text/token APIs, not per-layer hidden states. The
//! bridge therefore offers three *token-level* roles:
//!
//! | Role                    | Ollama | llama-server | OpenAI-compatible (LM Studio, vLLM) |
//! |-------------------------|:------:|:------------:|:-----------------------------------:|
//! | Local draft SLM (text)  |   yes  |     yes      |                 yes                 |
//! | Local draft SLM (ids)   |   no   |     yes      |                 no                  |
//! | Embedding worker        |   yes  |     yes      |                 yes                 |
//! | Whole-model stage       |   no   |     yes      |                 no                  |
//!
//! "Whole-model stage" implements [`InferenceEngine`] over `TokenIds`
//! payloads: the stage consumes token context and greedily verifies/extends
//! it. It can only host the *entire* layer range `0..total_layers`, never a
//! slice. Slice execution needs native hooks (see `LlamaCppBackend`).
//!
//! The bridge only talks to loopback `http://` URLs so activations and
//! prompts never leave the machine through this path.

use async_trait::async_trait;
use protocol::{
    DataType, DraftGenerator, InferenceEngine, ProtocolError, QueryAnswerer, SessionId,
    TensorPayload, VerificationResult,
};
use serde_json::{json, Value};
use std::net::IpAddr;
use std::time::Duration;
use thiserror::Error;
use tracing::debug;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RuntimeKind {
    Ollama,
    /// llama.cpp's `llama-server`.
    LlamaServer,
    /// Any other OpenAI-compatible server (LM Studio, vLLM, ...).
    OpenAiCompatible,
}

impl RuntimeKind {
    pub fn name(&self) -> &'static str {
        match self {
            RuntimeKind::Ollama => "Ollama",
            RuntimeKind::LlamaServer => "llama-server",
            RuntimeKind::OpenAiCompatible => "OpenAI-compatible",
        }
    }
}

#[derive(Error, Debug)]
pub enum BridgeError {
    #[error("invalid runtime URL: {0}")]
    InvalidUrl(String),
    #[error("runtime URL must be plain http on loopback (127.0.0.1, ::1 or localhost): {0}")]
    NotLoopback(String),
    #[error("no supported local AI runtime answered at {0}")]
    NotDetected(String),
    #[error("runtime request failed: {0}")]
    Request(String),
    #[error("unexpected runtime response: {0}")]
    Response(String),
    #[error("the runtime lists no models; pass one explicitly")]
    NoModel,
    #[error("{} does not support {what}", kind.name())]
    Unsupported {
        kind: RuntimeKind,
        what: &'static str,
    },
}

impl From<BridgeError> for ProtocolError {
    fn from(e: BridgeError) -> Self {
        match e {
            BridgeError::Unsupported { .. } => ProtocolError::Unsupported(e.to_string()),
            other => ProtocolError::Backend(other.to_string()),
        }
    }
}

pub type BridgeResult<T> = std::result::Result<T, BridgeError>;

/// A detected runtime and the models it reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeInfo {
    pub kind: RuntimeKind,
    pub base_url: String,
    pub models: Vec<String>,
}

/// Default localhost ports of common runtimes, in probe order.
pub const WELL_KNOWN_RUNTIME_URLS: [&str; 3] = [
    "http://127.0.0.1:11434", // Ollama
    "http://127.0.0.1:8080",  // llama-server
    "http://127.0.0.1:1234",  // LM Studio
];

/// Validate that `url` is plain-http loopback and return it without a
/// trailing slash.
pub fn validate_loopback_url(url: &str) -> BridgeResult<String> {
    let parsed =
        reqwest::Url::parse(url).map_err(|e| BridgeError::InvalidUrl(format!("{url}: {e}")))?;
    if parsed.scheme() != "http" {
        return Err(BridgeError::NotLoopback(url.to_string()));
    }
    let host = parsed
        .host_str()
        .ok_or_else(|| BridgeError::InvalidUrl(format!("{url}: missing host")))?
        .trim_matches(['[', ']']);
    let loopback = host.eq_ignore_ascii_case("localhost")
        || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback());
    if !loopback {
        return Err(BridgeError::NotLoopback(url.to_string()));
    }
    Ok(parsed.as_str().trim_end_matches('/').to_string())
}

fn http_client(connect_timeout: Duration, timeout: Duration) -> BridgeResult<reqwest::Client> {
    reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(connect_timeout)
        .timeout(timeout)
        .pool_max_idle_per_host(8)
        .pool_idle_timeout(Duration::from_secs(60))
        .tcp_nodelay(true)
        .build()
        .map_err(|e| BridgeError::Request(e.to_string()))
}

async fn get_json(client: &reqwest::Client, url: String) -> Option<Value> {
    let response = client.get(url).send().await.ok()?;
    if !response.status().is_success() {
        return None;
    }
    response.json::<Value>().await.ok()
}

fn names(value: &Value, list_key: &str, name_key: &str) -> Vec<String> {
    value[list_key]
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(|m| m[name_key].as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

/// Identify the runtime behind `base_url`, if any. Never errors: an
/// unreachable or unrecognised endpoint is simply `None`.
pub async fn probe_runtime(base_url: &str, timeout: Duration) -> Option<RuntimeInfo> {
    let base = validate_loopback_url(base_url).ok()?;
    let client = http_client(timeout, timeout).ok()?;

    // Order matters: Ollama and llama-server both also serve /v1/models.
    if let Some(tags) = get_json(&client, format!("{base}/api/tags")).await {
        if tags.get("models").is_some() {
            return Some(RuntimeInfo {
                kind: RuntimeKind::Ollama,
                models: names(&tags, "models", "name"),
                base_url: base,
            });
        }
    }
    if get_json(&client, format!("{base}/props")).await.is_some() {
        let models = get_json(&client, format!("{base}/v1/models"))
            .await
            .map(|v| names(&v, "data", "id"))
            .unwrap_or_default();
        return Some(RuntimeInfo {
            kind: RuntimeKind::LlamaServer,
            models,
            base_url: base,
        });
    }
    if let Some(models) = get_json(&client, format!("{base}/v1/models")).await {
        if models.get("data").is_some() {
            return Some(RuntimeInfo {
                kind: RuntimeKind::OpenAiCompatible,
                models: names(&models, "data", "id"),
                base_url: base,
            });
        }
    }
    debug!(%base, "no local AI runtime detected");
    None
}

#[derive(Debug, Clone)]
pub struct BridgeConfig {
    pub base_url: String,
    /// Model to use; defaults to the first one the runtime reports.
    pub model: Option<String>,
    pub connect_timeout: Duration,
    pub request_timeout: Duration,
    /// Layer count of the served model; the only range this backend accepts
    /// in `load_layer_slice` is `0..total_layers`.
    pub total_layers: u16,
}

impl BridgeConfig {
    pub fn new(base_url: impl Into<String>, total_layers: u16) -> Self {
        Self {
            base_url: base_url.into(),
            model: None,
            connect_timeout: Duration::from_secs(2),
            request_timeout: Duration::from_secs(60),
            total_layers,
        }
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
}

/// Text (and, where the runtime supports it, token ids) from a draft model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftOutput {
    pub text: String,
    pub token_ids: Option<Vec<u32>>,
}

pub struct LocalAiBridgeBackend {
    client: reqwest::Client,
    base_url: String,
    kind: RuntimeKind,
    model: String,
    total_layers: u16,
    full_model_loaded: bool,
}

impl LocalAiBridgeBackend {
    /// Detect the runtime at `cfg.base_url` and pick a model.
    pub async fn connect(cfg: BridgeConfig) -> BridgeResult<Self> {
        let info = probe_runtime(&cfg.base_url, cfg.connect_timeout)
            .await
            .ok_or_else(|| {
                // Distinguish a bad URL from "nothing there".
                match validate_loopback_url(&cfg.base_url) {
                    Err(e) => e,
                    Ok(_) => BridgeError::NotDetected(cfg.base_url.clone()),
                }
            })?;
        let model = cfg
            .model
            .or_else(|| info.models.first().cloned())
            .ok_or(BridgeError::NoModel)?;

        Ok(Self {
            client: http_client(cfg.connect_timeout, cfg.request_timeout)?,
            base_url: info.base_url,
            kind: info.kind,
            model,
            total_layers: cfg.total_layers,
            full_model_loaded: false,
        })
    }

    pub fn kind(&self) -> RuntimeKind {
        self.kind
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    async fn post(&self, path: &str, body: Value) -> BridgeResult<Value> {
        let response = self
            .client
            .post(format!("{}{path}", self.base_url))
            .json(&body)
            .send()
            .await
            .map_err(|e| BridgeError::Request(e.to_string()))?;
        let status = response.status();
        if !status.is_success() {
            return Err(BridgeError::Request(format!(
                "{path} returned HTTP {status}"
            )));
        }
        response
            .json::<Value>()
            .await
            .map_err(|e| BridgeError::Response(format!("{path}: {e}")))
    }

    fn require_llama_server(&self, what: &'static str) -> BridgeResult<()> {
        if self.kind == RuntimeKind::LlamaServer {
            Ok(())
        } else {
            Err(BridgeError::Unsupported {
                kind: self.kind,
                what,
            })
        }
    }

    /// Local draft SLM, text level: continue `prompt` by up to `k` tokens,
    /// greedily, through Ollama `/api/generate`, llama-server `/completion` or
    /// an OpenAI-compatible `/v1/completions`. Only llama-server also returns
    /// token ids (see the `DraftGenerator` impl).
    pub async fn draft_text(&self, prompt: &str, k: u32) -> BridgeResult<DraftOutput> {
        match self.kind {
            RuntimeKind::Ollama => {
                let v = self
                    .post(
                        "/api/generate",
                        json!({
                            "model": self.model, "prompt": prompt, "stream": false, "raw": true,
                            "options": { "num_predict": k, "temperature": 0 }
                        }),
                    )
                    .await?;
                Ok(DraftOutput {
                    text: str_field(&v["response"], "response")?,
                    token_ids: None,
                })
            }
            RuntimeKind::LlamaServer => {
                let v = self
                    .post(
                        "/completion",
                        json!({
                            "prompt": prompt, "n_predict": k, "temperature": 0,
                            "cache_prompt": true, "return_tokens": true
                        }),
                    )
                    .await?;
                Ok(DraftOutput {
                    text: str_field(&v["content"], "content")?,
                    token_ids: token_ids(&v["tokens"]),
                })
            }
            RuntimeKind::OpenAiCompatible => {
                let v = self
                    .post(
                        "/v1/completions",
                        json!({
                            "model": self.model, "prompt": prompt,
                            "max_tokens": k, "temperature": 0
                        }),
                    )
                    .await?;
                Ok(DraftOutput {
                    text: str_field(&v["choices"][0]["text"], "choices[0].text")?,
                    token_ids: None,
                })
            }
        }
    }

    /// Greedy continuation of `context` (token ids) by `n` tokens.
    /// Requires `llama-server`, the only runtime that accepts and returns ids.
    pub async fn greedy_tokens(&self, context: &[u32], n: u32) -> BridgeResult<Vec<u32>> {
        self.require_llama_server("token-id completion")?;
        let v = self
            .post(
                "/completion",
                json!({
                    "prompt": context, "n_predict": n, "temperature": 0, "top_k": 1,
                    "cache_prompt": true, "return_tokens": true
                }),
            )
            .await?;
        token_ids(&v["tokens"]).ok_or_else(|| {
            BridgeError::Response(
                "completion has no `tokens`; llama-server too old for return_tokens".into(),
            )
        })
    }

    /// Embedding worker: one vector per input string.
    pub async fn embed(&self, inputs: &[String]) -> BridgeResult<Vec<Vec<f32>>> {
        let vectors = match self.kind {
            RuntimeKind::Ollama => {
                let v = self
                    .post(
                        "/api/embed",
                        json!({ "model": self.model, "input": inputs }),
                    )
                    .await?;
                v["embeddings"]
                    .as_array()
                    .map(|rows| rows.iter().map(float_row).collect::<Option<Vec<_>>>())
                    .unwrap_or(None)
            }
            RuntimeKind::LlamaServer | RuntimeKind::OpenAiCompatible => {
                let v = self
                    .post(
                        "/v1/embeddings",
                        json!({ "model": self.model, "input": inputs }),
                    )
                    .await?;
                v["data"]
                    .as_array()
                    .map(|rows| {
                        rows.iter()
                            .map(|r| float_row(&r["embedding"]))
                            .collect::<Option<Vec<_>>>()
                    })
                    .unwrap_or(None)
            }
        };
        let vectors =
            vectors.ok_or_else(|| BridgeError::Response("malformed embeddings".into()))?;
        if vectors.len() != inputs.len() {
            return Err(BridgeError::Response(format!(
                "asked for {} embeddings, got {}",
                inputs.len(),
                vectors.len()
            )));
        }
        Ok(vectors)
    }
}

fn str_field(v: &Value, name: &str) -> BridgeResult<String> {
    v.as_str()
        .map(str::to_string)
        .ok_or_else(|| BridgeError::Response(format!("missing string field `{name}`")))
}

fn token_ids(v: &Value) -> Option<Vec<u32>> {
    v.as_array()?
        .iter()
        .map(|t| t.as_u64().and_then(|t| u32::try_from(t).ok()))
        .collect()
}

fn float_row(v: &Value) -> Option<Vec<f32>> {
    v.as_array()?
        .iter()
        .map(|x| x.as_f64().map(|f| f as f32))
        .collect()
}

#[async_trait]
impl QueryAnswerer for LocalAiBridgeBackend {
    /// Text-level answer through any supported runtime (Ollama, llama-server,
    /// OpenAI-compatible): greedy completion of a context + question prompt.
    async fn answer(
        &self,
        sub_prompt: &str,
        context_slice: &str,
        max_tokens: u32,
    ) -> protocol::Result<(String, u32)> {
        let prompt = format!("Context:\n{context_slice}\n\nQuestion: {sub_prompt}\nAnswer:");
        let out = self.draft_text(&prompt, max_tokens.max(1)).await?;
        let used = out
            .token_ids
            .as_ref()
            .map_or_else(|| out.text.split_whitespace().count(), Vec::len);
        Ok((out.text.trim().to_string(), used as u32))
    }
}

#[async_trait]
impl DraftGenerator for LocalAiBridgeBackend {
    /// Token-level drafting needs a runtime that accepts and returns token
    /// ids: only llama-server does. Ollama and OpenAI-compatible servers speak
    /// text, and mapping text to the target's vocabulary is not possible
    /// without that runtime's tokenizer, so they are refused explicitly (use
    /// [`LocalAiBridgeBackend::draft_text`] for text).
    async fn draft(&self, context: &[u32], k: u32) -> protocol::Result<Vec<u32>> {
        if context.is_empty() || k == 0 {
            return Err(ProtocolError::Backend("empty context or k == 0".into()));
        }
        let tokens = self.greedy_tokens(context, k).await?;
        if tokens.is_empty() {
            return Err(ProtocolError::Backend(
                "draft model returned no tokens".into(),
            ));
        }
        Ok(tokens)
    }
}

#[async_trait]
impl InferenceEngine for LocalAiBridgeBackend {
    /// Only the full model can be hosted; HTTP runtimes have no layer hooks.
    async fn load_layer_slice(&mut self, start: u16, end: u16) -> protocol::Result<()> {
        if start != 0 || end != self.total_layers {
            return Err(ProtocolError::Unsupported(format!(
                "{} cannot host layers {start}..{end}; it can only serve the whole model 0..{}",
                self.kind.name(),
                self.total_layers
            )));
        }
        self.full_model_loaded = true;
        Ok(())
    }

    /// Token-level stage: `activations` must be `TokenIds` context; returns
    /// the greedy next token as a `[1, 1]` `TokenIds` payload.
    async fn forward_activations(
        &mut self,
        activations: TensorPayload,
        _session_id: SessionId,
    ) -> protocol::Result<TensorPayload> {
        if !self.full_model_loaded {
            return Err(ProtocolError::Backend(
                "load the full layer range first".into(),
            ));
        }
        if activations.dtype != DataType::TokenIds {
            return Err(ProtocolError::Unsupported(format!(
                "{} has no tensor hooks; send TokenIds, not {:?}",
                self.kind.name(),
                activations.dtype
            )));
        }
        let context = activations.to_token_ids()?;
        let next = self.greedy_tokens(&context, 1).await?;
        Ok(TensorPayload::from_token_ids(&next).with_sequence_offset(activations.sequence_offset))
    }

    /// Greedy verification. `activations` is the `TokenIds` context ending at
    /// the last committed token (drafts excluded). Draft `i` is accepted while
    /// it equals the runtime's greedy token `i`.
    async fn verify_speculative_batch(
        &self,
        draft_tokens: Vec<u32>,
        activations: TensorPayload,
    ) -> protocol::Result<VerificationResult> {
        if !self.full_model_loaded {
            return Err(ProtocolError::Backend(
                "load the full layer range first".into(),
            ));
        }
        let context = activations.to_token_ids()?;
        let batch_size = draft_tokens.len() as u32;
        let target = self.greedy_tokens(&context, batch_size + 1).await?;

        let accepted = draft_tokens
            .iter()
            .zip(&target)
            .take_while(|(d, t)| d == t)
            .count();
        Ok(VerificationResult {
            accepted_count: accepted as u32,
            batch_size,
            correction_token: target.get(accepted).copied(),
            output_activations: None,
        })
    }

    /// No-op: the runtime owns its KV cache and reuses prefixes itself.
    async fn evict_kv_cache(
        &mut self,
        _session_id: SessionId,
        _before_offset: u32,
    ) -> protocol::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
#[path = "bridge_backend_tests.rs"]
mod tests;
