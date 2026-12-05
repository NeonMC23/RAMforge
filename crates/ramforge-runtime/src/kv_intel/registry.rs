//! Persistent KV architecture, allocation, quality and reuse evidence.
//!
//! R6.1 hardens the evidence model: quality comparisons now carry an explicit
//! scope version and the execution dimensions that materially affect output
//! (backend/device, batch, micro-batch, sequence count, KV formats, flash
//! attention and output budget). Legacy R6 evidence remains readable but is
//! never accepted by the hardened gate.

use serde::{Deserialize, Serialize};

use super::architecture::{KvArchitecture, KvSequenceMode};
use crate::intelligence::quality::{OutputComparison, QualityGateConfig, QualityStatus};

pub const KV_REGISTRY_SCHEMA_VERSION: u32 = 1;
/// Version 2 evidence includes complete execution scope. Version 1 (R6) lacks
/// batch, ubatch, device identity and generation budget, so it cannot authorize
/// selection or promotion under the R6.1 gate.
pub const KV_QUALITY_EVIDENCE_VERSION: u32 = 2;
/// Admission requires at least two distinct prompts. One prompt is useful for
/// exploration but is too narrow to authorize a format.
pub const MIN_KV_QUALITY_PROMPTS: usize = 2;
pub const MAX_KV_ARCHITECTURES: usize = 512;
pub const MAX_KV_ALLOCATIONS: usize = 10_000;
pub const MAX_KV_QUALITY: usize = 10_000;
pub const MAX_KV_REUSE: usize = 5_000;
pub const MAX_KV_BUFFERS: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvBufferPlacement {
    pub device_name: String,
    pub buffer_type: String,
    pub context_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvAllocationObservation {
    pub schema_version: u32,
    pub model_fingerprint: Option<String>,
    pub hardware_fingerprint: String,
    pub backend: String,
    #[serde(default)]
    pub device_id: Option<String>,
    pub format_k: String,
    pub format_v: String,
    pub context_tokens: u32,
    pub sequences: u32,
    #[serde(default)]
    pub sequence_mode: KvSequenceMode,
    #[serde(default)]
    pub batch_tokens: Option<u32>,
    #[serde(default)]
    pub ubatch_tokens: Option<u32>,
    #[serde(default)]
    pub offload_kqv: Option<bool>,
    #[serde(default)]
    pub flash_attn: Option<String>,
    pub estimated_bytes: Option<u64>,
    pub native_context_bytes: Option<u64>,
    #[serde(default)]
    pub host_context_bytes: Option<u64>,
    #[serde(default)]
    pub device_context_bytes: Option<u64>,
    #[serde(default)]
    pub buffers: Vec<KvBufferPlacement>,
    pub relative_error_bps: Option<i64>,
    pub source: String,
    pub captured_at_unix_ms: Option<u64>,
    pub limitations: Vec<String>,
}

impl KvAllocationObservation {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != KV_REGISTRY_SCHEMA_VERSION {
            return Err(format!(
                "unsupported KV allocation schema {}",
                self.schema_version
            ));
        }
        if self.backend.is_empty() || self.format_k.is_empty() || self.format_v.is_empty() {
            return Err("KV allocation identity is empty".to_string());
        }
        if self.hardware_fingerprint.is_empty() {
            return Err("KV allocation hardware identity is empty".to_string());
        }
        if self.context_tokens == 0 || self.sequences == 0 {
            return Err("KV allocation context/sequences must be positive".to_string());
        }
        if self.buffers.len() > MAX_KV_BUFFERS {
            return Err("KV allocation buffer list exceeds its bound".to_string());
        }
        if let (Some(host), Some(device), Some(total)) = (
            self.host_context_bytes,
            self.device_context_bytes,
            self.native_context_bytes,
        ) {
            if host.saturating_add(device) > total.saturating_add(1) {
                return Err("KV host/device placement exceeds native context bytes".to_string());
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvQualityComparison {
    pub schema_version: u32,
    /// `1` is legacy R6 evidence; `2` is the complete R6.1 scope.
    #[serde(default = "legacy_evidence_version")]
    pub evidence_version: u32,
    pub model_fingerprint: Option<String>,
    pub hardware_fingerprint: String,
    /// Runtime backend class, for example `cpu` or `gpu`.
    pub backend: String,
    /// Exact native device identity, for example `cpu` or
    /// `forgecore/gpu/0/cuda0`.
    #[serde(default)]
    pub device_id: Option<String>,
    /// Summary fields retained for R6 compatibility. R6.1 evidence also stores
    /// explicit K/V sides below.
    pub reference_format: String,
    pub candidate_format: String,
    #[serde(default)]
    pub reference_format_k: Option<String>,
    #[serde(default)]
    pub reference_format_v: Option<String>,
    #[serde(default)]
    pub candidate_format_k: Option<String>,
    #[serde(default)]
    pub candidate_format_v: Option<String>,
    pub context_tokens: u32,
    pub sequences: u32,
    #[serde(default)]
    pub sequence_mode: KvSequenceMode,
    #[serde(default)]
    pub batch_tokens: Option<u32>,
    #[serde(default)]
    pub ubatch_tokens: Option<u32>,
    #[serde(default)]
    pub flash_attn: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub allow_similar: bool,
    /// Human-readable summary of the compared prompts.
    pub prompt: String,
    /// Exact prompts used for the comparison. Version 2 evidence requires at
    /// least one entry.
    #[serde(default)]
    pub prompt_texts: Vec<String>,
    /// Optional expected substring per prompt. Correctness is reported as
    /// scenario evidence; it does not replace the exact/similarity gate.
    #[serde(default)]
    pub expected_values: Vec<Option<String>>,
    #[serde(default)]
    pub reference_expected_matches: u32,
    #[serde(default)]
    pub candidate_expected_matches: u32,
    pub status: QualityStatus,
    pub exact_matches: u32,
    /// Number of measured output samples compared.
    pub prompts: u32,
    pub token_agreement_bps: u32,
    pub token_edit_similarity_bps: u32,
    pub text_similarity_bps: Option<u32>,
    #[serde(default)]
    pub comparisons: Vec<OutputComparison>,
    #[serde(default)]
    pub gate_config: Option<QualityGateConfig>,
    pub captured_at_unix_ms: Option<u64>,
    pub limitations: Vec<String>,
}

fn legacy_evidence_version() -> u32 {
    1
}

impl KvQualityComparison {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != KV_REGISTRY_SCHEMA_VERSION {
            return Err(format!(
                "unsupported KV quality schema {}",
                self.schema_version
            ));
        }
        if self.reference_format.is_empty() || self.candidate_format.is_empty() {
            return Err("KV quality format identity is empty".to_string());
        }
        if self.hardware_fingerprint.is_empty() || self.backend.is_empty() {
            return Err("KV quality hardware/backend identity is empty".to_string());
        }
        if self.context_tokens == 0 || self.sequences == 0 {
            return Err("KV quality context/sequences must be positive".to_string());
        }
        if self.evidence_version >= KV_QUALITY_EVIDENCE_VERSION
            && (self.device_id.is_none()
                || self.candidate_format_k.is_none()
                || self.candidate_format_v.is_none()
                || self.batch_tokens.is_none()
                || self.ubatch_tokens.is_none()
                || self.flash_attn.is_none()
                || self.max_tokens.is_none()
                || self.prompt_texts.len() < MIN_KV_QUALITY_PROMPTS
                || self.comparisons.is_empty())
        {
            return Err(
                "version-2 KV quality evidence is missing execution scope fields".to_string(),
            );
        }
        Ok(())
    }

    /// First token position where the candidate diverges from the reference,
    /// across all measured comparisons. `None` means every comparison matched.
    pub fn first_divergence_tokens(&self) -> Option<u32> {
        self.comparisons
            .iter()
            .filter(|comparison| !comparison.exact_match)
            .map(|comparison| comparison.common_prefix_tokens)
            .min()
    }

    pub fn scope_complete(&self) -> bool {
        self.evidence_version >= KV_QUALITY_EVIDENCE_VERSION
            && self.device_id.is_some()
            && self.reference_format_k.is_some()
            && self.reference_format_v.is_some()
            && self.candidate_format_k.is_some()
            && self.candidate_format_v.is_some()
            && self.batch_tokens.is_some()
            && self.ubatch_tokens.is_some()
            && self.flash_attn.is_some()
            && self.max_tokens.is_some()
            && self.prompt_texts.len() >= MIN_KV_QUALITY_PROMPTS
            && !self.comparisons.is_empty()
    }
}

/// Exact execution scope required to reuse quality evidence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvQualityQuery<'a> {
    pub model_fingerprint: &'a str,
    pub hardware_fingerprint: &'a str,
    pub backend: &'a str,
    pub device_id: &'a str,
    pub candidate_format_k: &'a str,
    pub candidate_format_v: &'a str,
    pub context_tokens: u32,
    pub sequences: u32,
    pub sequence_mode: KvSequenceMode,
    pub batch_tokens: u32,
    pub ubatch_tokens: u32,
    pub flash_attn: &'a str,
    pub max_tokens: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvReuseObservation {
    pub schema_version: u32,
    pub model_fingerprint: Option<String>,
    pub hardware_fingerprint: String,
    pub backend: String,
    #[serde(default)]
    pub device_id: Option<String>,
    pub context_tokens: u32,
    #[serde(default)]
    pub sequences: u32,
    #[serde(default)]
    pub sequence_mode: KvSequenceMode,
    #[serde(default)]
    pub kv_type_k: Option<String>,
    #[serde(default)]
    pub kv_type_v: Option<String>,
    #[serde(default)]
    pub flash_attn: Option<String>,
    #[serde(default)]
    pub batch_tokens: Option<u32>,
    #[serde(default)]
    pub ubatch_tokens: Option<u32>,
    pub prompt_tokens: u64,
    pub reused_tokens: u64,
    #[serde(default)]
    pub prompt_text: Option<String>,
    #[serde(default)]
    pub prompt_digest: Option<String>,
    pub ttft_ns: Option<u64>,
    #[serde(default)]
    pub ttft_without_ns: Option<u64>,
    #[serde(default)]
    pub ttft_with_ns: Option<u64>,
    #[serde(default)]
    pub prefill_tokens_per_second_without: Option<f64>,
    #[serde(default)]
    pub prefill_tokens_per_second_with: Option<f64>,
    #[serde(default)]
    pub runs: Option<u32>,
    #[serde(default)]
    pub warmup_runs: Option<u32>,
    pub memory_bytes: Option<u64>,
    pub source: String,
    pub captured_at_unix_ms: Option<u64>,
    pub limitations: Vec<String>,
}

impl KvReuseObservation {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != KV_REGISTRY_SCHEMA_VERSION {
            return Err(format!(
                "unsupported KV reuse schema {}",
                self.schema_version
            ));
        }
        if self.hardware_fingerprint.is_empty() || self.backend.is_empty() {
            return Err("KV reuse hardware/backend identity is empty".to_string());
        }
        if self.context_tokens == 0 {
            return Err("KV reuse context must be positive".to_string());
        }
        if self.reused_tokens > self.prompt_tokens {
            return Err("KV reuse reused more tokens than the prompt contains".to_string());
        }
        Ok(())
    }

    pub fn reused_fraction_bps(&self) -> u32 {
        if self.prompt_tokens == 0 {
            0
        } else {
            u32::try_from(
                self.reused_tokens
                    .saturating_mul(10_000)
                    .checked_div(self.prompt_tokens)
                    .unwrap_or(0),
            )
            .unwrap_or(u32::MAX)
            .min(10_000)
        }
    }

    /// Advisory only: how much TTFT was saved for this repeated prompt. No
    /// future reuse probability is inferred.
    pub fn saved_ttft_ns(&self) -> Option<u64> {
        Some(
            self.ttft_without_ns?
                .saturating_sub(self.ttft_with_ns.unwrap_or(self.ttft_ns?)),
        )
    }

    /// Advisory: measured TTFT saved per reused token. This is a workload
    /// observation, not a predicted cache-hit benefit.
    pub fn saved_ttft_per_reused_token_ns(&self) -> Option<f64> {
        let saved = self.saved_ttft_ns()?;
        (self.reused_tokens > 0).then_some(saved as f64 / self.reused_tokens as f64)
    }

    /// Advisory: retained context bytes per reused token for this observation.
    pub fn retained_bytes_per_reused_token(&self) -> Option<f64> {
        let bytes = self.memory_bytes?;
        (self.reused_tokens > 0).then_some(bytes as f64 / self.reused_tokens as f64)
    }

    /// Whether a retained-context observation belongs to the same execution
    /// scope. RAMforge does not currently persist or restore prefix KV across
    /// sessions; this compatibility check is for evidence interpretation and
    /// future safe reuse, not a claim that reuse is available across sessions.
    #[allow(clippy::too_many_arguments)]
    pub fn is_compatible_with(
        &self,
        model_fingerprint: &str,
        hardware_fingerprint: &str,
        backend: &str,
        device_id: &str,
        context_tokens: u32,
        sequences: u32,
        sequence_mode: KvSequenceMode,
        kv_type_k: &str,
        kv_type_v: &str,
        flash_attn: &str,
        batch_tokens: u32,
        ubatch_tokens: u32,
    ) -> bool {
        self.model_fingerprint.as_deref() == Some(model_fingerprint)
            && self.hardware_fingerprint == hardware_fingerprint
            && self.backend == backend
            && self.device_id.as_deref() == Some(device_id)
            && self.context_tokens == context_tokens
            && self.sequences == sequences
            && self.sequence_mode == sequence_mode
            && self.kv_type_k.as_deref() == Some(kv_type_k)
            && self.kv_type_v.as_deref() == Some(kv_type_v)
            && self.flash_attn.as_deref() == Some(flash_attn)
            && self.batch_tokens == Some(batch_tokens)
            && self.ubatch_tokens == Some(ubatch_tokens)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvRegistry {
    pub schema_version: u32,
    pub architectures: Vec<KvArchitecture>,
    pub allocations: Vec<KvAllocationObservation>,
    pub quality: Vec<KvQualityComparison>,
    pub reuse: Vec<KvReuseObservation>,
}

impl Default for KvRegistry {
    fn default() -> Self {
        Self {
            schema_version: KV_REGISTRY_SCHEMA_VERSION,
            architectures: Vec::new(),
            allocations: Vec::new(),
            quality: Vec::new(),
            reuse: Vec::new(),
        }
    }
}

impl KvRegistry {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != KV_REGISTRY_SCHEMA_VERSION {
            return Err(format!(
                "unsupported KV registry schema {}",
                self.schema_version
            ));
        }
        if self.architectures.len() > MAX_KV_ARCHITECTURES
            || self.allocations.len() > MAX_KV_ALLOCATIONS
            || self.quality.len() > MAX_KV_QUALITY
            || self.reuse.len() > MAX_KV_REUSE
        {
            return Err("KV registry exceeds a bounded collection".to_string());
        }
        for allocation in &self.allocations {
            allocation.validate()?;
        }
        for quality in &self.quality {
            quality.validate()?;
        }
        for reuse in &self.reuse {
            reuse.validate()?;
        }
        Ok(())
    }

    pub fn record_architecture(&mut self, architecture: KvArchitecture) {
        if let Some(existing) = self
            .architectures
            .iter_mut()
            .find(|existing| existing.model_fingerprint == architecture.model_fingerprint)
        {
            *existing = architecture;
        } else {
            self.architectures.push(architecture);
        }
        if self.architectures.len() > MAX_KV_ARCHITECTURES {
            self.architectures.remove(0);
        }
    }

    pub fn record_allocation(
        &mut self,
        observation: KvAllocationObservation,
    ) -> Result<(), String> {
        observation.validate()?;
        self.allocations.push(observation);
        if self.allocations.len() > MAX_KV_ALLOCATIONS {
            let excess = self.allocations.len() - MAX_KV_ALLOCATIONS;
            self.allocations.drain(0..excess);
        }
        Ok(())
    }

    pub fn record_quality(&mut self, comparison: KvQualityComparison) -> Result<(), String> {
        comparison.validate()?;
        self.quality.push(comparison);
        if self.quality.len() > MAX_KV_QUALITY {
            let excess = self.quality.len() - MAX_KV_QUALITY;
            self.quality.drain(0..excess);
        }
        Ok(())
    }

    pub fn record_reuse(&mut self, observation: KvReuseObservation) -> Result<(), String> {
        observation.validate()?;
        self.reuse.push(observation);
        if self.reuse.len() > MAX_KV_REUSE {
            let excess = self.reuse.len() - MAX_KV_REUSE;
            self.reuse.drain(0..excess);
        }
        Ok(())
    }

    /// Exact-scope evidence lookup. Version-1 (R6) records and records with
    /// incomplete scope are ignored, never treated as wildcards.
    pub fn quality_evidence_for_query(
        &self,
        query: &KvQualityQuery<'_>,
    ) -> Option<&KvQualityComparison> {
        self.quality
            .iter()
            .filter(|comparison| {
                comparison.scope_complete()
                    && comparison.model_fingerprint.as_deref() == Some(query.model_fingerprint)
                    && comparison.hardware_fingerprint == query.hardware_fingerprint
                    && comparison.backend == query.backend
                    && comparison.device_id.as_deref() == Some(query.device_id)
                    && comparison.candidate_format_k.as_deref() == Some(query.candidate_format_k)
                    && comparison.candidate_format_v.as_deref() == Some(query.candidate_format_v)
                    && comparison.context_tokens == query.context_tokens
                    && comparison.sequences == query.sequences
                    && comparison.sequence_mode == query.sequence_mode
                    && comparison.batch_tokens == Some(query.batch_tokens)
                    && comparison.ubatch_tokens == Some(query.ubatch_tokens)
                    && comparison.flash_attn.as_deref() == Some(query.flash_attn)
                    && comparison
                        .max_tokens
                        .is_some_and(|max_tokens| max_tokens >= query.max_tokens)
            })
            .max_by_key(|comparison| comparison.captured_at_unix_ms)
    }

    /// Enforce R6.1 admission: exact measured scope, complete evidence, and a
    /// passing status. Similarity-validated evidence is accepted only when the
    /// measurement explicitly allowed it.
    pub fn format_allowed(&self, query: &KvQualityQuery<'_>) -> Result<(), String> {
        let Some(evidence) = self.quality_evidence_for_query(query) else {
            return Err(format!(
                "no complete version-2 {}/{} KV quality evidence for this model/hardware/backend/device/context/sequence/batch/flash/generation scope (run `ramforge kv quality` with matching settings)",
                query.candidate_format_k, query.candidate_format_v
            ));
        };
        let acceptable = match evidence.status {
            QualityStatus::ExactValidated => true,
            QualityStatus::QualityValidated => evidence.allow_similar,
            QualityStatus::RegressionDetected
            | QualityStatus::InsufficientEvidence
            | QualityStatus::NotEvaluated => false,
        };
        if acceptable {
            Ok(())
        } else {
            Err(format!(
                "{}/{} KV quality evidence is {} ({} bps token agreement, {} comparisons); regression or insufficient evidence blocks selection and promotion",
                query.candidate_format_k,
                query.candidate_format_v,
                evidence.status.label(),
                evidence.token_agreement_bps,
                evidence.comparisons.len()
            ))
        }
    }

    /// Latest evidence for a model/hardware/format/context without requiring a
    /// complete execution scope. Intended for advisory display only; plan and
    /// apply gates must use [`Self::format_allowed`].
    pub fn latest_quality_for(
        &self,
        model: &str,
        hardware: &str,
        candidate_format_k: &str,
        candidate_format_v: &str,
        context_tokens: u32,
    ) -> Option<&KvQualityComparison> {
        self.quality
            .iter()
            .filter(|comparison| {
                let (legacy_k, legacy_v) = comparison
                    .candidate_format
                    .split_once('/')
                    .map(|(k, v)| (k, v))
                    .unwrap_or((
                        comparison.candidate_format.as_str(),
                        comparison.candidate_format.as_str(),
                    ));
                let comparison_k = comparison.candidate_format_k.as_deref().unwrap_or(legacy_k);
                let comparison_v = comparison.candidate_format_v.as_deref().unwrap_or(legacy_v);
                comparison.model_fingerprint.as_deref() == Some(model)
                    && comparison.hardware_fingerprint == hardware
                    && comparison_k == candidate_format_k
                    && comparison_v == candidate_format_v
                    && comparison.context_tokens == context_tokens
            })
            .max_by_key(|comparison| comparison.captured_at_unix_ms)
    }

    pub fn merge(&mut self, other: &KvRegistry) -> Result<(), String> {
        for architecture in &other.architectures {
            self.record_architecture(architecture.clone());
        }
        for allocation in &other.allocations {
            if !self.allocations.contains(allocation) {
                self.record_allocation(allocation.clone())?;
            }
        }
        for quality in &other.quality {
            if !self.quality.contains(quality) {
                self.record_quality(quality.clone())?;
            }
        }
        for reuse in &other.reuse {
            if !self.reuse.contains(reuse) {
                self.record_reuse(reuse.clone())?;
            }
        }
        self.validate()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_registry_validates() {
        assert!(KvRegistry::default().validate().is_ok());
    }

    fn comparison(status: QualityStatus, backend: &str) -> KvQualityComparison {
        KvQualityComparison {
            schema_version: KV_REGISTRY_SCHEMA_VERSION,
            evidence_version: KV_QUALITY_EVIDENCE_VERSION,
            model_fingerprint: Some("model".to_string()),
            hardware_fingerprint: "hardware".to_string(),
            backend: backend.to_string(),
            device_id: Some(backend.to_string()),
            reference_format: "f16/f16".to_string(),
            candidate_format: "q8_0/q8_0".to_string(),
            reference_format_k: Some("f16".to_string()),
            reference_format_v: Some("f16".to_string()),
            candidate_format_k: Some("q8_0".to_string()),
            candidate_format_v: Some("q8_0".to_string()),
            context_tokens: 256,
            sequences: 1,
            sequence_mode: KvSequenceMode::PerSequence,
            batch_tokens: Some(64),
            ubatch_tokens: Some(64),
            flash_attn: Some("auto".to_string()),
            max_tokens: Some(32),
            allow_similar: false,
            prompt: "p".to_string(),
            prompt_texts: vec!["p".to_string(), "q".to_string()],
            expected_values: vec![None, None],
            reference_expected_matches: 0,
            candidate_expected_matches: 0,
            status,
            exact_matches: 1,
            prompts: 1,
            token_agreement_bps: 10_000,
            token_edit_similarity_bps: 10_000,
            text_similarity_bps: Some(10_000),
            comparisons: vec![OutputComparison {
                baseline_tokens: 1,
                candidate_tokens: 1,
                exact_match: status == QualityStatus::ExactValidated,
                common_prefix_tokens: 1,
                token_agreement_bps: 10_000,
                token_edit_similarity_bps: 10_000,
                text_similarity_bps: Some(10_000),
                same_stop_reason: true,
                length_delta: 0,
            }],
            gate_config: Some(QualityGateConfig::default()),
            captured_at_unix_ms: Some(1),
            limitations: Vec::new(),
        }
    }

    fn query<'a>(backend: &'a str) -> KvQualityQuery<'a> {
        KvQualityQuery {
            model_fingerprint: "model",
            hardware_fingerprint: "hardware",
            backend,
            device_id: backend,
            candidate_format_k: "q8_0",
            candidate_format_v: "q8_0",
            context_tokens: 256,
            sequences: 1,
            sequence_mode: KvSequenceMode::PerSequence,
            batch_tokens: 64,
            ubatch_tokens: 64,
            flash_attn: "auto",
            max_tokens: 16,
        }
    }

    #[test]
    fn quantized_gate_requires_matching_passing_evidence() {
        let mut registry = KvRegistry::default();
        assert!(registry.format_allowed(&query("cpu")).is_err());
        registry
            .record_quality(comparison(QualityStatus::ExactValidated, "cpu"))
            .unwrap();
        assert!(registry.format_allowed(&query("cpu")).is_ok());
        assert!(registry.format_allowed(&query("gpu")).is_err());
        let mut larger_context = query("cpu");
        larger_context.context_tokens = 512;
        assert!(registry.format_allowed(&larger_context).is_err());
        let mut shorter_generation = query("cpu");
        shorter_generation.max_tokens = 32;
        assert!(registry.format_allowed(&shorter_generation).is_ok());
        let mut longer_generation = query("cpu");
        longer_generation.max_tokens = 64;
        assert!(registry.format_allowed(&longer_generation).is_err());
    }

    #[test]
    fn regression_and_similarity_policy_block_or_pass() {
        let mut registry = KvRegistry::default();
        registry
            .record_quality(comparison(QualityStatus::RegressionDetected, "cpu"))
            .unwrap();
        assert!(registry.format_allowed(&query("cpu")).is_err());

        let mut similar = comparison(QualityStatus::QualityValidated, "cpu");
        similar.allow_similar = false;
        let mut registry = KvRegistry::default();
        registry.record_quality(similar.clone()).unwrap();
        assert!(registry.format_allowed(&query("cpu")).is_err());
        similar.allow_similar = true;
        let mut registry = KvRegistry::default();
        registry.record_quality(similar).unwrap();
        assert!(registry.format_allowed(&query("cpu")).is_ok());
    }

    #[test]
    fn legacy_evidence_is_readable_but_never_authorizes() {
        let mut legacy = comparison(QualityStatus::ExactValidated, "cpu");
        legacy.evidence_version = 1;
        legacy.device_id = None;
        legacy.candidate_format_k = None;
        legacy.candidate_format_v = None;
        legacy.batch_tokens = None;
        legacy.ubatch_tokens = None;
        legacy.flash_attn = None;
        legacy.max_tokens = None;
        legacy.prompt_texts.clear();
        legacy.comparisons.clear();
        let mut registry = KvRegistry::default();
        registry.record_quality(legacy).unwrap();
        assert!(registry.format_allowed(&query("cpu")).is_err());
        assert!(registry
            .latest_quality_for("model", "hardware", "q8_0", "q8_0", 256)
            .is_some());
    }

    #[test]
    fn incomplete_version_two_evidence_is_rejected() {
        let mut incomplete = comparison(QualityStatus::ExactValidated, "cpu");
        incomplete.device_id = None;
        assert!(KvRegistry::default().record_quality(incomplete).is_err());
    }

    #[test]
    fn reuse_fraction_and_saved_ttft_are_deterministic() {
        let observation = KvReuseObservation {
            schema_version: KV_REGISTRY_SCHEMA_VERSION,
            model_fingerprint: Some("m".to_string()),
            hardware_fingerprint: "h".to_string(),
            backend: "cpu".to_string(),
            device_id: Some("cpu".to_string()),
            context_tokens: 512,
            sequences: 1,
            sequence_mode: KvSequenceMode::PerSequence,
            kv_type_k: Some("f16".to_string()),
            kv_type_v: Some("f16".to_string()),
            flash_attn: Some("auto".to_string()),
            batch_tokens: Some(64),
            ubatch_tokens: Some(64),
            prompt_tokens: 25,
            reused_tokens: 24,
            prompt_text: None,
            prompt_digest: None,
            ttft_ns: Some(20),
            ttft_without_ns: Some(100),
            ttft_with_ns: Some(20),
            prefill_tokens_per_second_without: None,
            prefill_tokens_per_second_with: None,
            runs: Some(3),
            warmup_runs: Some(1),
            memory_bytes: Some(1024),
            source: "test".to_string(),
            captured_at_unix_ms: Some(1),
            limitations: Vec::new(),
        };
        assert_eq!(observation.reused_fraction_bps(), 9_600);
        assert_eq!(observation.saved_ttft_ns(), Some(80));
        assert!(observation.is_compatible_with(
            "m",
            "h",
            "cpu",
            "cpu",
            512,
            1,
            KvSequenceMode::PerSequence,
            "f16",
            "f16",
            "auto",
            64,
            64,
        ));
        assert!(!observation.is_compatible_with(
            "m",
            "h",
            "gpu",
            "gpu0",
            512,
            1,
            KvSequenceMode::PerSequence,
            "f16",
            "f16",
            "auto",
            64,
            64,
        ));
    }
}
