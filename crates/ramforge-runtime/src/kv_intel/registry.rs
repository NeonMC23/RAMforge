//! Persistent KV architecture, allocation and quality evidence.

use serde::{Deserialize, Serialize};

use super::architecture::KvArchitecture;
use crate::intelligence::quality::QualityStatus;

pub const KV_REGISTRY_SCHEMA_VERSION: u32 = 1;
pub const MAX_KV_ARCHITECTURES: usize = 512;
pub const MAX_KV_ALLOCATIONS: usize = 10_000;
pub const MAX_KV_QUALITY: usize = 10_000;
pub const MAX_KV_REUSE: usize = 5_000;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvAllocationObservation {
    pub schema_version: u32,
    pub model_fingerprint: Option<String>,
    pub hardware_fingerprint: String,
    pub backend: String,
    pub format_k: String,
    pub format_v: String,
    pub context_tokens: u32,
    pub sequences: u32,
    pub estimated_bytes: Option<u64>,
    pub native_context_bytes: Option<u64>,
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
        if self.context_tokens == 0 || self.sequences == 0 {
            return Err("KV allocation context/sequences must be positive".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvQualityComparison {
    pub schema_version: u32,
    pub model_fingerprint: Option<String>,
    pub hardware_fingerprint: String,
    pub backend: String,
    pub reference_format: String,
    pub candidate_format: String,
    pub context_tokens: u32,
    pub sequences: u32,
    pub prompt: String,
    pub status: QualityStatus,
    pub exact_matches: u32,
    pub prompts: u32,
    pub token_agreement_bps: u32,
    pub token_edit_similarity_bps: u32,
    pub text_similarity_bps: Option<u32>,
    pub captured_at_unix_ms: Option<u64>,
    pub limitations: Vec<String>,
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
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvReuseObservation {
    pub schema_version: u32,
    pub model_fingerprint: Option<String>,
    pub hardware_fingerprint: String,
    pub backend: String,
    pub context_tokens: u32,
    pub prompt_tokens: u64,
    pub reused_tokens: u64,
    pub ttft_ns: Option<u64>,
    pub memory_bytes: Option<u64>,
    pub source: String,
    pub captured_at_unix_ms: Option<u64>,
    pub limitations: Vec<String>,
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

    pub fn record_reuse(&mut self, observation: KvReuseObservation) {
        self.reuse.push(observation);
        if self.reuse.len() > MAX_KV_REUSE {
            let excess = self.reuse.len() - MAX_KV_REUSE;
            self.reuse.drain(0..excess);
        }
    }

    /// Latest quality evidence for an exact model, hardware, format, context
    /// and backend class. `cpu_only` restricts evidence to host execution; when
    /// false, only device offload evidence is considered.
    pub fn quality_evidence_for(
        &self,
        model: &str,
        hardware: &str,
        candidate_format: &str,
        context_tokens: u32,
        cpu_only: bool,
    ) -> Option<&KvQualityComparison> {
        self.quality
            .iter()
            .filter(|comparison| {
                comparison.model_fingerprint.as_deref() == Some(model)
                    && comparison.hardware_fingerprint == hardware
                    && comparison.candidate_format == candidate_format
                    && comparison.context_tokens == context_tokens
                    && if cpu_only {
                        comparison.backend == "cpu"
                    } else {
                        comparison.backend != "cpu"
                    }
            })
            .max_by_key(|comparison| comparison.captured_at_unix_ms)
    }

    /// Enforce the R6 rule that a quantized KV format may only be selected,
    /// applied or promoted when measured quality evidence on the same model,
    /// hardware, context and backend class passed the gate. Unquantized formats
    /// do not need this gate because the reference format is the baseline.
    pub fn format_allowed(
        &self,
        model: &str,
        hardware: &str,
        candidate_format: &str,
        context_tokens: u32,
        cpu_only: bool,
    ) -> Result<(), String> {
        let Some(evidence) =
            self.quality_evidence_for(model, hardware, candidate_format, context_tokens, cpu_only)
        else {
            return Err(format!(
                "no measured {candidate_format} KV quality evidence for this model/hardware/context/backend (run `ramforge kv quality`)"
            ));
        };
        if evidence.status.is_acceptable(true) {
            Ok(())
        } else {
            Err(format!(
                "{candidate_format} KV quality evidence is {} ({} bps token agreement); regression or insufficient evidence blocks selection and promotion",
                evidence.status.label(),
                evidence.token_agreement_bps
            ))
        }
    }

    pub fn quality_for(&self, model: &str, candidate_format: &str) -> Option<&KvQualityComparison> {
        self.quality
            .iter()
            .filter(|comparison| {
                comparison.model_fingerprint.as_deref() == Some(model)
                    && comparison.candidate_format == candidate_format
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
                self.record_reuse(reuse.clone());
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
            model_fingerprint: Some("model".to_string()),
            hardware_fingerprint: "hardware".to_string(),
            backend: backend.to_string(),
            reference_format: "f16".to_string(),
            candidate_format: "q8_0".to_string(),
            context_tokens: 256,
            sequences: 1,
            prompt: "p".to_string(),
            status,
            exact_matches: 1,
            prompts: 1,
            token_agreement_bps: 10_000,
            token_edit_similarity_bps: 10_000,
            text_similarity_bps: Some(10_000),
            captured_at_unix_ms: Some(1),
            limitations: Vec::new(),
        }
    }

    #[test]
    fn quantized_gate_requires_matching_passing_evidence() {
        let mut registry = KvRegistry::default();
        assert!(registry
            .format_allowed("model", "hardware", "q8_0", 256, true)
            .is_err());
        registry
            .record_quality(comparison(QualityStatus::ExactValidated, "cpu"))
            .unwrap();
        assert!(registry
            .format_allowed("model", "hardware", "q8_0", 256, true)
            .is_ok());
        assert!(registry
            .format_allowed("model", "hardware", "q8_0", 512, true)
            .is_err());
        assert!(registry
            .format_allowed("model", "hardware", "q5_0", 256, true)
            .is_err());
    }

    #[test]
    fn regression_blocks_gate() {
        let mut registry = KvRegistry::default();
        registry
            .record_quality(comparison(QualityStatus::RegressionDetected, "cpu"))
            .unwrap();
        assert!(registry
            .format_allowed("model", "hardware", "q8_0", 256, true)
            .is_err());
    }
}
