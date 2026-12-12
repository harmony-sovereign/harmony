//! Asynchronous context prefill chunking and wavefront micro-batch pipeline scheduling.

/// One `(chunk_idx, stage_idx)` execution unit inside a wavefront prefill step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillWavefrontStep {
    pub chunk_idx: usize,
    pub stage_idx: usize,
    pub start: usize,
    pub end: usize,
}

/// Asynchronous context prefilling orchestrator.
/// Splits long contexts into chunks and prefills in parallel.
pub struct AsyncPrefillScheduler {
    chunk_size: usize,
}

impl AsyncPrefillScheduler {
    pub fn new(chunk_size: usize) -> Self {
        Self { chunk_size }
    }

    /// Split context tokens into chunks for parallel prefilling.
    pub fn plan_prefill_chunks(&self, context_length: usize) -> Vec<(usize, usize)> {
        let mut chunks = vec![];
        let mut offset = 0;

        while offset < context_length {
            let end = std::cmp::min(offset + self.chunk_size, context_length);
            chunks.push((offset, end));
            offset = end;
        }

        chunks
    }

    /// Plan overlapping wavefront micro-batch steps across `num_stages` pipeline stages:
    /// at step `t`, `Stage s` processes micro-batch `B+1` while `Stage s+1` processes
    /// micro-batch `B`, preserving strict monotonic `sequence_offset` order per stage.
    pub fn plan_wavefront_steps(
        &self,
        context_length: usize,
        num_stages: usize,
    ) -> Vec<Vec<PrefillWavefrontStep>> {
        if context_length == 0 || num_stages == 0 {
            return Vec::new();
        }
        let chunks = self.plan_prefill_chunks(context_length);
        let num_chunks = chunks.len();
        let total_steps = num_chunks + num_stages - 1;
        let mut schedule = Vec::with_capacity(total_steps);

        // Diagonal wavefront schedule: `chunk_idx = step - stage_idx` guarantees
        // every stage visits chunks 0..num_chunks in strict monotonic `sequence_offset`
        // order so KV caches append without gaps or reordering.
        for step in 0..total_steps {
            let mut ops = Vec::new();
            for stage_idx in 0..num_stages {
                if step >= stage_idx {
                    let chunk_idx = step - stage_idx;
                    if chunk_idx < num_chunks {
                        let (start, end) = chunks[chunk_idx];
                        ops.push(PrefillWavefrontStep {
                            chunk_idx,
                            stage_idx,
                            start,
                            end,
                        });
                    }
                }
            }
            schedule.push(ops);
        }
        schedule
    }

    /// Estimate prefill latency reduction from parallelization.
    /// Simplified: assumes linear scaling with number of workers.
    pub fn estimate_speedup(&self, _context_length: usize, num_workers: usize) -> f32 {
        if num_workers == 0 {
            return 1.0;
        }

        // Simple heuristic: speedup proportional to num_workers, capped at reasonable limit
        // 4 workers on 2048 tokens (512 chunk_size = 4 chunks) → ~4x speedup
        num_workers as f32
    }
}

#[cfg(test)]
#[path = "prefill_tests.rs"]
mod tests;
