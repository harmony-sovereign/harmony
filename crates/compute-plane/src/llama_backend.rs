//! `LlamaCppBackend`: native GGUF inference through `llama-cpp-2`.
//! Compiled only with `--features llama-cpp` (needs cmake + a C++ toolchain).
//!
//! # Execution model
//!
//! `llama_cpp_2` contexts borrow their model, so they cannot live in a
//! struct next to it. Instead the model, context and KV state are created
//! *inside* one long-lived `tokio::task::spawn_blocking` worker; the async
//! side talks to it over a channel. No FFI call ever runs on the async
//! runtime, and the worker exits when the backend is dropped.
//!
//! # What it implements
//!
//! A token-level, whole-model stage (the same `TokenIds` convention as
//! `LocalAiBridgeBackend`): `activations` carry the token context ending at
//! the last committed token; verification decodes `context + draft` in one
//! batch with real KV-cache reuse and compares greedy tokens.
//!
//! # Layer ranges
//!
//! The assigned [`LayerRange`] is validated against the GGUF's layer count,
//! but stock llama.cpp has **no public API to execute a layer subset and
//! export/import hidden states**. Partial slices are therefore rejected with
//! `Unsupported`; only the full range `0..n_layer` can be hosted until a
//! patched llama.cpp with layer-range hooks is available.
//!
//! # KV cache
//!
//! The context holds one sequence. After every operation its length is
//! mirrored into a [`KvCacheManager`], keyed by [`SessionId`]. Switching
//! sessions resets the sequence.

use crate::cache::KvCacheManager;
use async_trait::async_trait;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::token::LlamaToken;
use protocol::{
    DataType, InferenceEngine, LayerRange, ProtocolError, SessionId, TensorPayload,
    VerificationResult,
};
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::mpsc;
use tokio::sync::oneshot;
use tracing::{debug, info};

#[derive(Debug, Clone)]
pub struct LlamaConfig {
    pub model_path: PathBuf,
    /// Context window in tokens.
    pub n_ctx: u32,
    /// Max tokens per decode call; also bounds `draft.len() + 1`.
    pub n_batch: u32,
    /// Layers to offload to the GPU (0 = CPU only; a large value = all).
    pub n_gpu_layers: u32,
}

impl LlamaConfig {
    pub fn new(model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_path: model_path.into(),
            n_ctx: 4096,
            n_batch: 512,
            n_gpu_layers: 0,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Outcome {
    accepted: usize,
    correction: Option<u32>,
    kv_len: u32,
    reused: usize,
}

enum Command {
    Verify {
        session: SessionId,
        context: Vec<u32>,
        draft: Vec<u32>,
        reply: oneshot::Sender<Result<Outcome, String>>,
    },
    Truncate {
        session: SessionId,
        offset: u32,
        reply: oneshot::Sender<Result<(), String>>,
    },
    KvOffset {
        session: SessionId,
        reply: oneshot::Sender<Option<u32>>,
    },
}

pub struct LlamaCppBackend {
    tx: mpsc::Sender<Command>,
    n_layer: u16,
    loaded: Option<LayerRange>,
    session: SessionId,
}

impl LlamaCppBackend {
    /// Load the GGUF on the worker thread. One instance per process:
    /// llama.cpp's global backend can only be initialised once.
    pub async fn load(cfg: LlamaConfig) -> protocol::Result<Self> {
        if !cfg.model_path.is_file() {
            return Err(ProtocolError::Backend(format!(
                "model file not found: {}",
                cfg.model_path.display()
            )));
        }
        let (tx, rx) = mpsc::channel();
        let (ready_tx, ready_rx) = oneshot::channel();

        tokio::task::spawn_blocking(move || run_worker(cfg, rx, ready_tx));

        let n_layer = ready_rx
            .await
            .map_err(|_| ProtocolError::Backend("llama worker exited during load".into()))?
            .map_err(ProtocolError::Backend)?;
        let n_layer = u16::try_from(n_layer)
            .map_err(|_| ProtocolError::Backend(format!("model reports {n_layer} layers")))?;
        info!(n_layer, "GGUF model loaded");

        Ok(Self {
            tx,
            n_layer,
            loaded: None,
            session: SessionId(0),
        })
    }

    pub fn n_layer(&self) -> u16 {
        self.n_layer
    }

    /// KV length the worker currently holds for `session`, mirrored in its
    /// `KvCacheManager`.
    pub async fn kv_offset(&self, session: SessionId) -> Option<u32> {
        let (reply, rx) = oneshot::channel();
        self.tx.send(Command::KvOffset { session, reply }).ok()?;
        rx.await.ok()?
    }

    async fn call<T>(
        &self,
        make: impl FnOnce(oneshot::Sender<Result<T, String>>) -> Command,
    ) -> protocol::Result<T> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(make(reply))
            .map_err(|_| ProtocolError::Backend("llama worker is gone".into()))?;
        rx.await
            .map_err(|_| ProtocolError::Backend("llama worker dropped the request".into()))?
            .map_err(ProtocolError::Backend)
    }

    fn require_full_model(&self) -> protocol::Result<()> {
        match self.loaded {
            Some(r) if r.start == 0 && r.end == self.n_layer => Ok(()),
            _ => Err(ProtocolError::Backend(
                "load the full layer range first".into(),
            )),
        }
    }
}

#[async_trait]
impl InferenceEngine for LlamaCppBackend {
    async fn load_layer_slice(&mut self, start: u16, end: u16) -> protocol::Result<()> {
        if start >= end || end > self.n_layer {
            return Err(ProtocolError::InvalidLayerRange { start, end });
        }
        if start != 0 || end != self.n_layer {
            return Err(ProtocolError::Unsupported(format!(
                "stock llama.cpp cannot execute layers {start}..{end} in isolation; \
                 host the whole model 0..{}",
                self.n_layer
            )));
        }
        self.loaded = Some(LayerRange { start, end });
        Ok(())
    }

    /// `activations` must be `TokenIds` context; returns the greedy next token.
    async fn forward_activations(
        &mut self,
        activations: TensorPayload,
        session_id: SessionId,
    ) -> protocol::Result<TensorPayload> {
        self.require_full_model()?;
        if activations.dtype != DataType::TokenIds {
            return Err(ProtocolError::Unsupported(format!(
                "llama.cpp backend takes TokenIds, not {:?}",
                activations.dtype
            )));
        }
        let context = activations.to_token_ids()?;
        self.session = session_id;
        let outcome = self
            .call(|reply| Command::Verify {
                session: session_id,
                context,
                draft: Vec::new(),
                reply,
            })
            .await?;
        let next = outcome
            .correction
            .ok_or_else(|| ProtocolError::Backend("model produced no token".into()))?;
        Ok(
            TensorPayload::from_token_ids(&[next])
                .with_sequence_offset(activations.sequence_offset),
        )
    }

    async fn verify_speculative_batch(
        &self,
        draft_tokens: Vec<u32>,
        activations: TensorPayload,
    ) -> protocol::Result<VerificationResult> {
        self.require_full_model()?;
        let context = activations.to_token_ids()?;
        let batch_size = draft_tokens.len() as u32;
        let session = self.session;
        let outcome = self
            .call(|reply| Command::Verify {
                session,
                context,
                draft: draft_tokens,
                reply,
            })
            .await?;
        debug!(
            accepted = outcome.accepted,
            reused = outcome.reused,
            "verified batch"
        );
        Ok(VerificationResult {
            accepted_count: outcome.accepted as u32,
            batch_size,
            correction_token: outcome.correction,
            output_activations: None,
        })
    }

    /// Drop KV entries at positions `>= before_offset`.
    async fn evict_kv_cache(
        &mut self,
        _session_id: SessionId,
        before_offset: u32,
    ) -> protocol::Result<()> {
        let session = self.session;
        self.call(|reply| Command::Truncate {
            session,
            offset: before_offset,
            reply,
        })
        .await
    }
}

/// Number of leading tokens `cached` and `wanted` share.
fn common_prefix(cached: &[u32], wanted: &[u32]) -> usize {
    cached
        .iter()
        .zip(wanted)
        .take_while(|(a, b)| a == b)
        .count()
}

/// Index of the largest logit (first on ties).
fn argmax(logits: &[f32]) -> Option<u32> {
    let mut best: Option<(usize, f32)> = None;
    for (i, &v) in logits.iter().enumerate() {
        if best.is_none_or(|(_, b)| v > b) {
            best = Some((i, v));
        }
    }
    best.and_then(|(i, _)| u32::try_from(i).ok())
}

/// Longest accepted draft prefix and the target's token at that position.
/// `targets[i]` is the greedy token predicted for `draft[i]`'s slot;
/// `targets.len() == draft.len() + 1`.
fn accept_prefix(draft: &[u32], targets: &[u32]) -> (usize, Option<u32>) {
    let accepted = draft
        .iter()
        .zip(targets)
        .take_while(|(d, t)| d == t)
        .count();
    (accepted, targets.get(accepted).copied())
}

/// Bring the manager's offset for `session` to `len`.
fn sync_kv_manager(mgr: &mut KvCacheManager, session: SessionId, len: u32, capacity: u32) {
    if mgr.get_or_create(session, capacity).is_err() {
        return;
    }
    let current = mgr.current_offset(session).unwrap_or(0);
    // Both calls only fail for unknown sessions, which `get_or_create` ruled out.
    if len > current {
        let _ = mgr.append(session, len - current);
    } else if len < current {
        let _ = mgr.evict_before(session, len);
    }
}

fn run_worker(
    cfg: LlamaConfig,
    rx: mpsc::Receiver<Command>,
    ready: oneshot::Sender<Result<u32, String>>,
) {
    let mut backend = match LlamaBackend::init() {
        Ok(b) => b,
        Err(e) => {
            let _ = ready.send(Err(format!("llama backend init: {e}")));
            return;
        }
    };
    // llama.cpp logs every graph reservation; keep the daemon's output readable.
    backend.void_logs();
    let model_params = LlamaModelParams::default().with_n_gpu_layers(cfg.n_gpu_layers);
    let model = match LlamaModel::load_from_file(&backend, &cfg.model_path, &model_params) {
        Ok(m) => m,
        Err(e) => {
            let _ = ready.send(Err(format!("loading {}: {e}", cfg.model_path.display())));
            return;
        }
    };
    let ctx_params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(cfg.n_ctx))
        .with_n_batch(cfg.n_batch);
    let mut ctx = match model.new_context(&backend, ctx_params) {
        Ok(c) => c,
        Err(e) => {
            let _ = ready.send(Err(format!("creating context: {e}")));
            return;
        }
    };
    let n_batch = cfg.n_batch as usize;
    let mut batch = LlamaBatch::new(n_batch, 1);
    if ready.send(Ok(model.n_layer())).is_err() {
        return;
    }

    let mut state = WorkerState {
        cached: Vec::new(),
        kv: KvCacheManager::new(),
        session: None,
        n_ctx: cfg.n_ctx,
    };

    while let Ok(cmd) = rx.recv() {
        match cmd {
            Command::Verify {
                session,
                context,
                draft,
                reply,
            } => {
                let result = state.verify(&mut ctx, &mut batch, session, &context, &draft, n_batch);
                let _ = reply.send(result);
            }
            Command::Truncate {
                session,
                offset,
                reply,
            } => {
                let _ = reply.send(state.truncate(&mut ctx, session, offset));
            }
            Command::KvOffset { session, reply } => {
                let _ = reply.send(state.kv.current_offset(session).ok());
            }
        }
    }
}

struct WorkerState {
    /// Tokens currently in the context's KV cache (sequence 0).
    cached: Vec<u32>,
    kv: KvCacheManager,
    session: Option<SessionId>,
    n_ctx: u32,
}

impl WorkerState {
    fn switch_session(
        &mut self,
        ctx: &mut LlamaContext<'_>,
        session: SessionId,
    ) -> Result<(), String> {
        if self.session == Some(session) {
            return Ok(());
        }
        ctx.kv_cache_seq_rm(0, None, None)
            .map_err(|e| e.to_string())?;
        self.cached.clear();
        if let Some(old) = self.session {
            let _ = self.kv.remove_session(old);
        }
        self.session = Some(session);
        Ok(())
    }

    fn sync(&mut self, session: SessionId) {
        sync_kv_manager(&mut self.kv, session, self.cached.len() as u32, self.n_ctx);
    }

    fn verify(
        &mut self,
        ctx: &mut LlamaContext<'_>,
        batch: &mut LlamaBatch<'_>,
        session: SessionId,
        context: &[u32],
        draft: &[u32],
        n_batch: usize,
    ) -> Result<Outcome, String> {
        if context.is_empty() {
            return Err("empty context".into());
        }
        let mut full = Vec::with_capacity(context.len() + draft.len());
        full.extend_from_slice(context);
        full.extend_from_slice(draft);
        if full.len() > self.n_ctx as usize {
            return Err(format!(
                "{} tokens exceed the {}-token context",
                full.len(),
                self.n_ctx
            ));
        }
        // Logits are needed from the last committed token onward.
        let need_from = context.len() - 1;
        if full.len() - need_from > n_batch {
            return Err(format!(
                "draft of {} tokens exceeds n_batch {n_batch}",
                draft.len()
            ));
        }

        self.switch_session(ctx, session)?;
        let reused = common_prefix(&self.cached, &full).min(need_from);
        ctx.kv_cache_seq_rm(0, Some(reused as u32), None)
            .map_err(|e| e.to_string())?;
        self.cached.truncate(reused);

        let mut targets = Vec::with_capacity(draft.len() + 1);
        let mut pos = reused;
        while pos < full.len() {
            let end = (pos + n_batch).min(full.len());
            batch.clear();
            for (p, &token) in full.iter().enumerate().take(end).skip(pos) {
                let id =
                    i32::try_from(token).map_err(|_| format!("token id {token} out of range"))?;
                batch
                    .add(LlamaToken::new(id), p as i32, &[0], p >= need_from)
                    .map_err(|e| e.to_string())?;
            }
            ctx.decode(batch).map_err(|e| e.to_string())?;
            for (j, p) in (pos..end).enumerate() {
                if p >= need_from {
                    let token = argmax(ctx.get_logits_ith(j as i32))
                        .ok_or_else(|| "empty logits".to_string())?;
                    targets.push(token);
                }
            }
            pos = end;
        }
        self.cached = full;

        let (accepted, correction) = accept_prefix(draft, &targets);
        // Rejected drafts must not stay in the cache.
        let keep = context.len() + accepted;
        if keep < self.cached.len() {
            ctx.kv_cache_seq_rm(0, Some(keep as u32), None)
                .map_err(|e| e.to_string())?;
            self.cached.truncate(keep);
        }
        self.sync(session);

        Ok(Outcome {
            accepted,
            correction,
            kv_len: self.cached.len() as u32,
            reused,
        })
    }

    fn truncate(
        &mut self,
        ctx: &mut LlamaContext<'_>,
        session: SessionId,
        offset: u32,
    ) -> Result<(), String> {
        self.switch_session(ctx, session)?;
        if (offset as usize) < self.cached.len() {
            ctx.kv_cache_seq_rm(0, Some(offset), None)
                .map_err(|e| e.to_string())?;
            self.cached.truncate(offset as usize);
        }
        self.sync(session);
        Ok(())
    }
}

#[cfg(test)]
#[path = "llama_backend_tests.rs"]
mod tests;
