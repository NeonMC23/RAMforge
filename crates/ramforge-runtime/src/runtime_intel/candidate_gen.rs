//! Bounded automatic candidate generation over typed adaptation parameters.
//!
//! The generator does not search arbitrarily. It derives a small, reproducible
//! candidate set from the active configuration and workload signal, filters it
//! through experiment memory/cooldown and the existing adaptation arbiter, and
//! leaves application to the transactional controller.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::adaptation::AdaptationChange;
use super::unified::{
    arbitrate_adaptations, AdaptationCandidate, AdaptationParameter, AdaptationSnapshot,
};

pub const CANDIDATE_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidatePolicy {
    pub max_candidates: usize,
    pub max_changes_per_candidate: usize,
    pub failure_cooldown_ms: u64,
    pub max_failure_memory: usize,
    pub min_samples: u32,
}

impl Default for CandidatePolicy {
    fn default() -> Self {
        Self {
            max_candidates: 3,
            max_changes_per_candidate: 1,
            failure_cooldown_ms: 600_000,
            max_failure_memory: 64,
            min_samples: 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkloadSignal {
    pub workload_scope: String,
    pub samples: u32,
    pub throughput_tokens_per_second: f64,
    pub p95_latency_ms: f64,
    pub queue_wait_median_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExperimentRecord {
    pub signature: String,
    pub workload_scope: String,
    pub configuration_version: u64,
    pub outcome: String,
    pub recorded_at_unix_ms: u64,
    pub retry_after_unix_ms: u64,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ExperimentMemory {
    pub schema_version: u32,
    pub entries: Vec<ExperimentRecord>,
}

impl ExperimentMemory {
    pub fn load(path: &Path) -> Result<Self, String> {
        if !path.exists() {
            return Ok(Self {
                schema_version: CANDIDATE_SCHEMA_VERSION,
                entries: Vec::new(),
            });
        }
        let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
        let value: ExperimentMemory =
            serde_json::from_slice(&bytes).map_err(|error| format!("experiment memory: {error}"))?;
        if value.schema_version != CANDIDATE_SCHEMA_VERSION {
            return Err(format!(
                "unsupported experiment memory schema {}",
                value.schema_version
            ));
        }
        Ok(value)
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
            }
        }
        let bytes = serde_json::to_vec_pretty(self).map_err(|error| error.to_string())?;
        let temp = PathBuf::from(format!(
            "{}.tmp.{}",
            path.to_string_lossy(),
            std::process::id()
        ));
        use std::io::Write;
        let mut file = std::fs::File::create(&temp).map_err(|error| error.to_string())?;
        file.write_all(&bytes)
            .and_then(|_| file.sync_all())
            .map_err(|error| error.to_string())?;
        std::fs::rename(&temp, path).map_err(|error| error.to_string())?;
        Ok(())
    }

    pub fn is_blocked(&self, signature: &str, now_ms: u64) -> Option<&ExperimentRecord> {
        self.entries
            .iter()
            .filter(|entry| entry.signature == signature)
            .max_by_key(|entry| entry.recorded_at_unix_ms)
            .filter(|entry| entry.outcome != "promoted" && entry.retry_after_unix_ms > now_ms)
    }

    pub fn record(&mut self, record: ExperimentRecord, max_entries: usize) {
        self.entries.push(record);
        if self.entries.len() > max_entries {
            self.entries
                .sort_by_key(|entry| entry.recorded_at_unix_ms);
            let excess = self.entries.len() - max_entries;
            self.entries.drain(0..excess);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeneratedCandidate {
    pub proposal_id: String,
    pub changes: Vec<AdaptationChange>,
    pub rationale: String,
    pub confidence_bps: u16,
    pub expected_benefit_bps: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateGenerationReport {
    pub schema_version: u32,
    pub workload_scope: String,
    pub generated: Vec<GeneratedCandidate>,
    pub selected: Vec<String>,
    pub rejected: Vec<(String, String)>,
    pub blocked_by_memory: Vec<String>,
    pub abstained: bool,
    pub reason: String,
}

fn signature(change: &AdaptationChange) -> String {
    format!("{:?}:{}->{}", change.parameter, change.from, change.to)
}

fn change(
    parameter: AdaptationParameter,
    from: u64,
    to: u64,
    confidence_bps: u16,
    samples: u32,
) -> Option<AdaptationChange> {
    if from == to || to == 0 {
        return None;
    }
    Some(AdaptationChange {
        parameter,
        from,
        to,
        min_value: 1,
        max_value: if matches!(
            parameter,
            AdaptationParameter::DecodeBatchTokens
        ) {
            8192
        } else {
            4096
        },
        confidence_bps,
        evidence_count: samples,
        stale: false,
        resource_delta_host_bytes: 0,
        resource_delta_vram_bytes: 0,
    })
}

/// Generate a bounded candidate set. Prefill and active/batch directions are
/// selected from the observed signal, not from an unbounded parameter sweep.
pub fn generate_runtime_candidates(
    config: &super::adaptation::VersionedAdaptationConfig,
    signal: &WorkloadSignal,
    policy: &CandidatePolicy,
    memory: &ExperimentMemory,
    now_ms: u64,
) -> Vec<GeneratedCandidate> {
    if signal.samples < policy.min_samples {
        return Vec::new();
    }
    let confidence = (signal.samples.saturating_mul(500)).min(9_000) as u16;
    let prefill = config.config.max_prefill_tokens;
    let active = config.config.max_active;
    let batch = config.config.max_batch_tokens;
    let mut changes = Vec::new();
    if signal.queue_wait_median_ms > 500.0 && active < 64 {
        changes.push(change(
            AdaptationParameter::ActiveSequences,
            active,
            active + 1,
            confidence,
            signal.samples,
        ));
        changes.push(change(
            AdaptationParameter::DecodeBatchTokens,
            batch,
            (batch + batch / 4).min(8192),
            confidence,
            signal.samples,
        ));
    } else {
        changes.push(change(
            AdaptationParameter::PrefillBudgetTokens,
            prefill,
            (prefill * 3 / 4).max(1),
            confidence,
            signal.samples,
        ));
    }
    if signal.p95_latency_ms > 1_000.0 {
        changes.push(change(
            AdaptationParameter::PrefillBudgetTokens,
            prefill,
            (prefill / 2).max(1),
            confidence,
            signal.samples,
        ));
    } else {
        changes.push(change(
            AdaptationParameter::PrefillBudgetTokens,
            prefill,
            (prefill + prefill / 4).min(4096),
            confidence,
            signal.samples,
        ));
    }
    let mut generated = Vec::new();
    for (index, change) in changes.into_iter().flatten().enumerate() {
        if generated.len() >= policy.max_candidates {
            break;
        }
        if change.to > change.max_value || change.to < change.min_value {
            continue;
        }
        let sig = signature(&change);
        if memory.is_blocked(&sig, now_ms).is_some() {
            continue;
        }
        generated.push(GeneratedCandidate {
            proposal_id: format!("auto-{}-{index}", config.version.saturating_add(1)),
            rationale: format!(
                "auto candidate from queue_wait={:.1}ms p95={:.1}ms samples={}",
                signal.queue_wait_median_ms, signal.p95_latency_ms, signal.samples
            ),
            changes: vec![change],
            confidence_bps: confidence,
            expected_benefit_bps: 0,
        });
    }
    generated
}

pub fn arbitrate_candidates(
    candidates: &[GeneratedCandidate],
    snapshot: &AdaptationSnapshot,
    config_version: u64,
    workload_scope: &str,
) -> CandidateGenerationReport {
    let mut selected = Vec::new();
    let mut rejected = Vec::new();
    for candidate in candidates {
        let adaptation = candidate
            .changes
            .iter()
            .map(|change| AdaptationCandidate {
                proposal_id: candidate.proposal_id.clone(),
                parameter: change.parameter,
                current_value: change.from,
                candidate_value: change.to,
                min_value: change.min_value,
                max_value: change.max_value,
                resource_delta_host_bytes: change.resource_delta_host_bytes,
                resource_delta_vram_bytes: change.resource_delta_vram_bytes,
                latency_sensitive: true,
                confidence_bps: change.confidence_bps,
                evidence_count: change.evidence_count,
                stale: change.stale,
                workload_scope: workload_scope.to_string(),
            })
            .collect::<Vec<_>>();
        let arbitration = arbitrate_adaptations(&adaptation, snapshot);
        if arbitration.selected.len() == adaptation.len() {
            selected.push(candidate.proposal_id.clone());
        } else {
            rejected.push((
                candidate.proposal_id.clone(),
                arbitration
                    .rejected
                    .first()
                    .map(|(_, reason)| reason.clone())
                    .unwrap_or_else(|| arbitration.explanation.clone()),
            ));
        }
    }
    let selected_count = selected.len();
    let selected_empty = selected.is_empty();
    CandidateGenerationReport {
        schema_version: CANDIDATE_SCHEMA_VERSION,
        workload_scope: workload_scope.to_string(),
        generated: candidates.to_vec(),
        selected,
        rejected,
        blocked_by_memory: Vec::new(),
        abstained: selected_empty,
        reason: if selected_empty {
            "no candidate passed selection".to_string()
        } else {
            format!("selected {} candidate(s) for version {config_version}", selected_count)
        },
    }
}

pub fn signature_of(candidate: &GeneratedCandidate) -> String {
    candidate
        .changes
        .iter()
        .map(signature)
        .collect::<Vec<_>>()
        .join("|")
}

pub fn signature_index(candidates: &[GeneratedCandidate]) -> BTreeMap<String, usize> {
    candidates
        .iter()
        .enumerate()
        .map(|(index, candidate)| (signature_of(candidate), index))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_intel::adaptation::AdaptationConfig;

    fn config() -> super::super::adaptation::VersionedAdaptationConfig {
        super::super::adaptation::VersionedAdaptationConfig {
            schema_version: 1,
            version: 2,
            config: AdaptationConfig {
                max_active: 2,
                max_batch_tokens: 512,
                max_prefill_tokens: 64,
                policy: "balanced".to_string(),
            },
            updated_at_unix_ms: 0,
        }
    }

    fn signal() -> WorkloadSignal {
        WorkloadSignal {
            workload_scope: "smollm2".to_string(),
            samples: 8,
            throughput_tokens_per_second: 200.0,
            p95_latency_ms: 500.0,
            queue_wait_median_ms: 100.0,
        }
    }

    #[test]
    fn generates_bounded_candidates_and_skips_failed_memory() {
        let config = config();
        let candidates =
            generate_runtime_candidates(&config, &signal(), &CandidatePolicy::default(), &ExperimentMemory::default(), 1_000);
        assert!(!candidates.is_empty());
        assert!(candidates.len() <= 3);
        let blocked_signature = signature_of(&candidates[0]);
        let mut memory = ExperimentMemory::default();
        memory.entries.push(ExperimentRecord {
            signature: blocked_signature.clone(),
            workload_scope: "smollm2".to_string(),
            configuration_version: 2,
            outcome: "failed".to_string(),
            recorded_at_unix_ms: 1_000,
            retry_after_unix_ms: 999_999,
            reason: "test".to_string(),
        });
        let candidates = generate_runtime_candidates(&config, &signal(), &CandidatePolicy::default(), &memory, 1_000);
        assert!(candidates
            .iter()
            .all(|candidate| signature_of(candidate) != blocked_signature.as_str()));
    }

    #[test]
    fn insufficient_samples_abstains() {
        let mut signal = signal();
        signal.samples = 1;
        let candidates = generate_runtime_candidates(&config(), &signal, &CandidatePolicy::default(), &ExperimentMemory::default(), 1_000);
        assert!(candidates.is_empty());
    }
}
