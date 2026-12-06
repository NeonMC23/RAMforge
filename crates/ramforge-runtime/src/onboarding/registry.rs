//! Registry view over the persistent R2 store.
//!
//! There is no second database. The registry is a query and management view of
//! `PerformanceProfileStore`, which already owns records, hardware profiles and
//! calibration attempts.

use serde::{Deserialize, Serialize};

use crate::intelligence::identity::{assess_compatibility_with_hardware, IdentityTier};
use crate::profiling::{
    ModelProfile, PerformanceIdentity, PerformanceProfileStore, PROFILING_SCHEMA_VERSION,
};

pub const REGISTRY_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegistryModelSummary {
    pub fingerprint: Option<String>,
    pub architecture: Option<String>,
    pub quantization: Option<String>,
    pub records: u32,
    pub exact_records: u32,
    pub compatible_records: u32,
    pub stale_records: u32,
    pub calibration_runs: u32,
    pub completed_calibrations: u32,
    pub skipped_calibrations: u32,
    pub failed_calibrations: u32,
    pub newest_capture_unix_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegistrySummary {
    pub schema_version: u32,
    pub store_schema: u32,
    pub records: u32,
    pub hardware_profiles: u32,
    pub stored_models: u32,
    pub calibration_runs: u32,
    pub stale_records: u32,
    pub models: Vec<RegistryModelSummary>,
    pub validation: crate::validation::ValidationSummary,
    pub memory_snapshots: u32,
    pub memory_plans: u32,
    pub moe_profiles: u32,
    pub transfer_measurements: u32,
    pub execution_plans: u32,
    pub execution_sessions: u32,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegistryStatus {
    pub schema_version: u32,
    pub store_schema: u32,
    pub model_fingerprint: Option<String>,
    pub exact_records: u32,
    pub compatible_records: u32,
    pub stale_records: u32,
    pub calibration_runs: u32,
    pub best_tier: Option<IdentityTier>,
    pub reuse_explanations: Vec<String>,
}

pub struct OnboardingRegistry<'a> {
    pub store: &'a PerformanceProfileStore,
}

impl<'a> OnboardingRegistry<'a> {
    pub fn new(store: &'a PerformanceProfileStore) -> Self {
        Self { store }
    }

    /// Summarize the registry. `freshness_ms` controls only the stale flag;
    /// stale records remain visible rather than disappearing.
    pub fn summarize(&self, now_unix_ms: Option<u64>, freshness_ms: u64) -> RegistrySummary {
        let mut models: Vec<RegistryModelSummary> = Vec::new();
        let mut known: Vec<Option<String>> = self
            .store
            .model_profiles
            .iter()
            .map(|model| model.fingerprint.clone())
            .collect();
        for record in &self.store.records {
            if !known.contains(&record.identity.model_fingerprint) {
                known.push(record.identity.model_fingerprint.clone());
            }
        }
        let mut stale_records = 0;
        for fingerprint in &known {
            let profile = fingerprint
                .as_deref()
                .and_then(|fingerprint| self.store.model_for(fingerprint));
            let model_records: Vec<_> = self
                .store
                .records
                .iter()
                .filter(|record| record.identity.model_fingerprint == *fingerprint)
                .collect();
            let exact = model_records.len() as u32;
            let mut stale = 0;
            for record in &model_records {
                let assessment = assess_compatibility_with_hardware(
                    &record.identity,
                    record.captured_at_unix_ms,
                    self.store
                        .hardware_for(&record.identity.hardware_fingerprint),
                    &record.identity,
                    self.store
                        .hardware_for(&record.identity.hardware_fingerprint),
                    now_unix_ms,
                    freshness_ms,
                );
                if assessment.stale {
                    stale += 1;
                }
            }
            stale_records += stale;
            let runs: Vec<_> = self
                .store
                .calibration_runs
                .iter()
                .filter(|run| run.model_fingerprint == *fingerprint)
                .collect();
            models.push(RegistryModelSummary {
                fingerprint: fingerprint.clone(),
                architecture: profile.and_then(|profile| profile.architecture.clone()),
                quantization: profile.and_then(|profile| profile.quantization.clone()),
                records: model_records.len() as u32,
                exact_records: exact,
                compatible_records: model_records.len() as u32,
                stale_records: stale,
                calibration_runs: runs.len() as u32,
                completed_calibrations: runs.iter().filter(|run| run.status == "completed").count()
                    as u32,
                skipped_calibrations: runs
                    .iter()
                    .filter(|run| {
                        matches!(
                            run.status.as_str(),
                            "skipped"
                                | "not-supported"
                                | "not-applicable"
                                | "insufficient-inputs"
                                | "unsupported-runtime"
                        )
                    })
                    .count() as u32,
                failed_calibrations: runs.iter().filter(|run| run.status == "failed").count()
                    as u32,
                newest_capture_unix_ms: model_records
                    .iter()
                    .filter_map(|record| record.captured_at_unix_ms)
                    .max(),
            });
        }
        models.sort_by(|left, right| left.fingerprint.cmp(&right.fingerprint));

        let mut warnings = Vec::new();
        if self.store.records.is_empty() {
            warnings.push("registry contains no measurements".to_string());
        }
        if self.store.hardware_profiles.is_empty() {
            warnings.push("registry contains no hardware profiles".to_string());
        }
        if stale_records > 0 {
            warnings.push(format!(
                "{stale_records} record(s) are stale and require refresh before exact reuse"
            ));
        }

        RegistrySummary {
            schema_version: REGISTRY_SCHEMA_VERSION,
            store_schema: self.store.schema_version,
            records: self.store.records.len() as u32,
            hardware_profiles: self.store.hardware_profiles.len() as u32,
            stored_models: self.store.model_profiles.len() as u32,
            calibration_runs: self.store.calibration_runs.len() as u32,
            stale_records,
            models,
            validation: self.store.validation.summary(),
            memory_snapshots: self.store.memory.snapshots.len() as u32,
            memory_plans: self.store.memory.plans.len() as u32,
            moe_profiles: self.store.memory.moe_profiles.len() as u32,
            transfer_measurements: self.store.memory.transfers.len() as u32,
            execution_plans: self.store.execution.plans.len() as u32,
            execution_sessions: self.store.execution.sessions.len() as u32,
            warnings,
        }
    }

    /// Explain what the registry can offer for one target identity.
    pub fn status_for(
        &self,
        target: &PerformanceIdentity,
        now_unix_ms: Option<u64>,
        freshness_ms: u64,
    ) -> RegistryStatus {
        let mut exact = 0;
        let mut compatible = 0;
        let mut stale = 0;
        let mut best_tier: Option<IdentityTier> = None;
        let mut explanations = Vec::new();
        for record in &self.store.records {
            if record.identity.model_fingerprint != target.model_fingerprint {
                continue;
            }
            let assessment = assess_compatibility_with_hardware(
                &record.identity,
                record.captured_at_unix_ms,
                self.store
                    .hardware_for(&record.identity.hardware_fingerprint),
                target,
                self.store.hardware_for(&target.hardware_fingerprint),
                now_unix_ms,
                freshness_ms,
            );
            if !assessment.tier.is_usable() {
                continue;
            }
            if assessment.tier == IdentityTier::Exact {
                exact += 1;
                explanations.push(format!(
                    "exact record {} matches model, hardware, backend, device and workload",
                    record.identity.key()
                ));
            } else {
                compatible += 1;
                explanations.push(format!(
                    "compatible record {} at tier {:?} (similarity {} bps)",
                    record.identity.key(),
                    assessment.tier,
                    assessment.similarity_bps
                ));
            }
            if assessment.stale {
                stale += 1;
            }
            if best_tier
                .map(|current| assessment.tier < current)
                .unwrap_or(true)
            {
                best_tier = Some(assessment.tier);
            }
        }
        let calibration_runs = self
            .store
            .calibration_runs
            .iter()
            .filter(|run| {
                run.model_fingerprint == target.model_fingerprint
                    && run.hardware_fingerprint == target.hardware_fingerprint
            })
            .count() as u32;
        RegistryStatus {
            schema_version: REGISTRY_SCHEMA_VERSION,
            store_schema: self.store.schema_version,
            model_fingerprint: target.model_fingerprint.clone(),
            exact_records: exact,
            compatible_records: compatible,
            stale_records: stale,
            calibration_runs,
            best_tier,
            reuse_explanations: explanations,
        }
    }

    /// Import another store by merging records, profiles, models and run
    /// history. Exact duplicate records are replaced; nothing is deleted.
    pub fn merge(
        &self,
        other: &PerformanceProfileStore,
    ) -> Result<PerformanceProfileStore, String> {
        let mut merged = self.store.clone();
        merged.schema_version = PROFILING_SCHEMA_VERSION;
        for record in &other.records {
            merged.insert(record.clone());
        }
        for hardware in &other.hardware_profiles {
            merged.register_hardware(hardware);
        }
        for model in &other.model_profiles {
            merged.register_model(model);
        }
        for run in &other.calibration_runs {
            if !merged.calibration_runs.contains(run) {
                merged.record_calibration(run.clone());
            }
        }
        merged.validation.merge(&other.validation)?;
        merged.memory.merge(&other.memory)?;
        merged.execution.merge(&other.execution)?;
        merged.kv.merge(&other.kv)?;
        merged.runtime.merge(&other.runtime)?;
        Ok(merged)
    }
}

/// Convenience helper used by the CLI: read a standalone store for import.
pub fn read_store(path: &std::path::Path) -> Result<PerformanceProfileStore, String> {
    PerformanceProfileStore::load(path)
}

/// Convenience helper used by the CLI: write a store for export.
pub fn write_store(path: &std::path::Path, store: &PerformanceProfileStore) -> Result<(), String> {
    store.save(path)
}

/// Reserve the model profile when only a fingerprint is known.
pub fn model_summary_from_profile(profile: &ModelProfile) -> RegistryModelSummary {
    RegistryModelSummary {
        fingerprint: profile.fingerprint.clone(),
        architecture: profile.architecture.clone(),
        quantization: profile.quantization.clone(),
        records: 0,
        exact_records: 0,
        compatible_records: 0,
        stale_records: 0,
        calibration_runs: 0,
        completed_calibrations: 0,
        skipped_calibrations: 0,
        failed_calibrations: 0,
        newest_capture_unix_ms: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_registry_is_explicit() {
        let store = PerformanceProfileStore::default();
        let registry = OnboardingRegistry::new(&store);
        let summary = registry.summarize(Some(1_000), 30 * 24 * 60 * 60 * 1000);
        assert_eq!(summary.records, 0);
        assert!(summary
            .warnings
            .iter()
            .any(|warning| warning.contains("no measurements")));
        let status = registry.status_for(
            &PerformanceIdentity {
                model_fingerprint: Some("m".to_string()),
                architecture: Some("qwen2".to_string()),
                quantization: Some("Q4_0".to_string()),
                hardware_fingerprint: "hw".to_string(),
                backend: "cpu".to_string(),
                device_id: "cpu".to_string(),
                workload: crate::profiling::WorkloadProfile {
                    context_tokens: 256,
                    batch_tokens: 64,
                    ubatch_tokens: 64,
                    sequence_max: 1,
                    threads: 4,
                    gpu_layers: 0,
                    kv_type_k: "f16".to_string(),
                    kv_type_v: "f16".to_string(),
                    load_mode: "mmap".to_string(),
                    no_repack: false,
                    backend: "cpu".to_string(),
                    device_id: "cpu".to_string(),
                    residency: "off".to_string(),
                    draft_model_fingerprint: None,
                    draft_tokens: None,
                    max_tokens: Some(8),
                    ram_budget_bytes: None,
                },
                context_key: String::new(),
                multi_device_ids: Vec::new(),
                runtime_schema: PROFILING_SCHEMA_VERSION,
            },
            Some(1_000),
            30 * 24 * 60 * 60 * 1000,
        );
        assert_eq!(status.exact_records, 0);
        assert!(status.reuse_explanations.is_empty());
    }
}
