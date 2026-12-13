//! Per-peer `WorkReceipt` reputation ledger and risk-adaptive `AuditLane` sampling decay.

/// Per-peer contribution and audit-integrity ledger.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PeerReputation {
    pub verified_tokens: u64,
    pub forwarded_tokens: u64,
    pub rag_chunks_served: u64,
    pub clean_audits: u64,
    pub faulted: bool,
}

impl PeerReputation {
    /// `true` when this peer has contributed verified layers, tokens, or RAG chunks.
    pub fn is_contributor(&self, hosts_layers_or_knowledge: bool) -> bool {
        if self.faulted {
            return false;
        }
        hosts_layers_or_knowledge
            || self.verified_tokens > 0
            || self.forwarded_tokens > 0
            || self.rag_chunks_served > 0
            || self.clean_audits > 0
    }

    /// Risk-adaptive audit probability: `1.0` (100%) for brand-new (`score == 0`) or faulted peers,
    /// decaying exponentially `p_min + (1 - p_min) * exp(-score / H)` down to `min_sample_rate` (`0.05`).
    pub fn recommended_audit_rate(&self, min_sample_rate: f64, half_life_tokens: u64) -> f64 {
        let p_min = if min_sample_rate.is_nan() {
            0.05
        } else {
            min_sample_rate.clamp(0.0, 1.0)
        };
        let score = self
            .verified_tokens
            .saturating_add(self.forwarded_tokens)
            .saturating_add(self.clean_audits.saturating_mul(50));
        if self.faulted || score == 0 {
            return 1.0;
        }
        if half_life_tokens == 0 {
            return p_min;
        }
        let decay = (-(score as f64) / (half_life_tokens as f64)).exp();
        (p_min + (1.0 - p_min) * decay).clamp(p_min, 1.0)
    }
}
