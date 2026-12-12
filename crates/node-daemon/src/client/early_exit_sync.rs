//! Client-side KV offset tracker and hidden-state buffer for confidence-gated
//! stage-boundary early exits.

use anyhow::{bail, Result};
use latency_engine::ActivationQuantizer;
use protocol::{DataType, TensorPayload};

/// Tracks per-stage KV cache offsets (`stage_offsets`) across a pipeline and
/// buffers Stage `s`'s unforwarded hidden states across consecutive early-exit
/// steps so downstream stages catch up in one causal forward pass.
#[derive(Debug, Clone)]
pub struct SkippedLayerKvBuffer {
    /// Current committed KV cache length on each pipeline stage `0..num_stages`.
    pub stage_offsets: Vec<u32>,
    buffered: Vec<Vec<TensorPayload>>,
}

impl SkippedLayerKvBuffer {
    /// Create a synchronization buffer for `num_stages` stages starting at `initial_offset`.
    pub fn new(num_stages: usize, initial_offset: u32) -> Self {
        Self {
            stage_offsets: vec![initial_offset; num_stages],
            buffered: vec![Vec::new(); num_stages],
        }
    }

    /// Reset all stage offsets to `offset` and discard any buffered hidden states.
    pub fn reset(&mut self, offset: u32) {
        self.stage_offsets.fill(offset);
        for slot in &mut self.buffered {
            slot.clear();
        }
    }

    /// Mark all stages aligned at `offset` after prefill or a full-depth round.
    pub fn set_all_offsets(&mut self, offset: u32) {
        self.reset(offset);
    }

    /// Return `true` when at least one downstream stage lags behind an earlier stage.
    pub fn has_pending_catchup(&self) -> bool {
        self.buffered.iter().any(|b| !b.is_empty())
    }

    /// Total number of missed token positions currently buffered from `stage_idx`.
    pub fn pending_count_from(&self, stage_idx: usize) -> usize {
        self.buffered.get(stage_idx).map_or(0, |items| {
            items
                .iter()
                .map(|t| t.shape.get(1).copied().unwrap_or(0) as usize)
                .sum()
        })
    }

    /// Record a stage-boundary early exit at `exited_stage_idx`, advancing
    /// `stage_offsets[0..=exited_stage_idx]` to `new_stage_offset` and buffering
    /// the unforwarded hidden state for downstream catch-up.
    pub fn record_early_exit(
        &mut self,
        exited_stage_idx: usize,
        new_stage_offset: u32,
        unforwarded_hidden: TensorPayload,
    ) -> Result<()> {
        if exited_stage_idx >= self.stage_offsets.len() {
            bail!(
                "exited stage index {exited_stage_idx} out of range ({})",
                self.stage_offsets.len()
            );
        }
        let fp32 = to_fp32_payload(unforwarded_hidden)?;
        if fp32.shape.len() != 3 || fp32.shape[0] != 1 || fp32.shape[1] == 0 {
            bail!(
                "early-exit unforwarded hidden state must have shape [1, seq>=1, hidden], got {:?}",
                fp32.shape
            );
        }
        for s in 0..exited_stage_idx {
            self.stage_offsets[s] = new_stage_offset;
            self.buffered[s].clear();
        }
        self.stage_offsets[exited_stage_idx] = new_stage_offset;
        self.buffered[exited_stage_idx].push(fp32);
        Ok(())
    }

    /// Prepare the input for `stage_idx` on a full-depth round, concatenating any
    /// missed hidden states from `stage_idx - 1` along `dim = 1` at
    /// `sequence_offset = stage_offsets[stage_idx]`.
    pub fn prepare_stage_input(
        &self,
        stage_idx: usize,
        current_input: TensorPayload,
    ) -> Result<(u32, TensorPayload)> {
        let Some(&stage_offset) = self.stage_offsets.get(stage_idx) else {
            bail!(
                "stage index {stage_idx} out of range ({})",
                self.stage_offsets.len()
            );
        };
        if stage_idx == 0 {
            return Ok((stage_offset, current_input));
        }
        let missed = &self.buffered[stage_idx - 1];
        if missed.is_empty() {
            return Ok((stage_offset, current_input));
        }
        let current_fp32 = to_fp32_payload(current_input)?;
        if current_fp32.shape.len() != 3 || current_fp32.shape[0] != 1 {
            bail!(
                "catch-up stage input must have shape [1, seq, hidden], got {:?}",
                current_fp32.shape
            );
        }
        let hidden_dim = current_fp32.shape[2];
        let mut total_seq = 0u32;
        let mut concat_bytes = Vec::new();
        for prev in missed {
            if prev.shape.len() != 3 || prev.shape[0] != 1 || prev.shape[2] != hidden_dim {
                bail!(
                    "buffered hidden shape {:?} incompatible with hidden_dim {hidden_dim}",
                    prev.shape
                );
            }
            total_seq = total_seq
                .checked_add(prev.shape[1])
                .ok_or_else(|| anyhow::anyhow!("catch-up sequence length overflow"))?;
            concat_bytes.extend_from_slice(&prev.data);
        }
        total_seq = total_seq
            .checked_add(current_fp32.shape[1])
            .ok_or_else(|| anyhow::anyhow!("catch-up sequence length overflow"))?;
        concat_bytes.extend_from_slice(&current_fp32.data);

        let combined =
            TensorPayload::new(vec![1, total_seq, hidden_dim], DataType::Fp32, concat_bytes)
                .with_sequence_offset(stage_offset);
        Ok((stage_offset, combined))
    }
}

fn to_fp32_payload(payload: TensorPayload) -> Result<TensorPayload> {
    match payload.dtype {
        DataType::Fp32 => Ok(payload),
        DataType::Int8 { .. }
        | DataType::HadamardInt4 { .. }
        | DataType::Fp16
        | DataType::Bf16
        | DataType::Int8PerToken => Ok(ActivationQuantizer::dequantize_payload(&payload)?),
        other => bail!("cannot buffer non-hidden payload dtype {other:?} for early-exit catchup"),
    }
}
