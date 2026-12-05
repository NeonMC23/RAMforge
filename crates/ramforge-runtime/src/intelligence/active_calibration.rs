//! Bounded active calibration.
//!
//! Calibration is not a full benchmark sweep. This module ranks candidate
//! experiments by how much they would reduce planning uncertainty, and enforces
//! an explicit experiment budget. The selection is deterministic, inspectable
//! and intentionally simple; it is a foundation for later value-of-information
//! work, not a claim that it is optimal.

use serde::{Deserialize, Serialize};

use crate::profiling::PerformanceIdentity;

use super::planner::PlanObjective;
use super::predict::{PredictionMetric, Predictor};

pub const ACTIVE_CALIBRATION_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationBudget {
    pub max_experiments: u32,
    pub max_runs_per_experiment: u32,
    pub max_total_minutes: u32,
    pub max_contexts_per_target: u32,
    pub min_priority_bps: u16,
}

impl Default for CalibrationBudget {
    fn default() -> Self {
        Self {
            max_experiments: 3,
            max_runs_per_experiment: 3,
            max_total_minutes: 20,
            max_contexts_per_target: 2,
            min_priority_bps: 2_000,
        }
    }
}

impl CalibrationBudget {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_experiments == 0 || self.max_experiments > 32 {
            return Err("calibration experiment budget must be within 1..=32".to_string());
        }
        if self.max_runs_per_experiment == 0 || self.max_runs_per_experiment > 10 {
            return Err("calibration runs per experiment must be within 1..=10".to_string());
        }
        if self.max_total_minutes == 0 {
            return Err("calibration time budget must be greater than zero".to_string());
        }
        if self.max_contexts_per_target == 0 {
            return Err("calibration context budget must be greater than zero".to_string());
        }
        if self.min_priority_bps > 10_000 {
            return Err("minimum priority must be within 0..=10000 bps".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperimentProposal {
    pub id: String,
    pub identity: PerformanceIdentity,
    pub priority_bps: u16,
    pub predicted_confidence_bps: u16,
    pub estimated_minutes: u32,
    pub metrics: Vec<PredictionMetric>,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationSelection {
    pub schema_version: u32,
    pub objective: PlanObjective,
    pub budget: CalibrationBudget,
    pub proposals: Vec<ExperimentProposal>,
    pub skipped: Vec<String>,
    pub notes: Vec<String>,
    pub limitations: Vec<String>,
}

/// Rank candidate configurations by expected information value under a bounded
/// budget. The same configuration is never proposed twice.
pub fn propose_experiments(
    predictor: &Predictor<'_>,
    candidates: &[PerformanceIdentity],
    objective: PlanObjective,
    budget: &CalibrationBudget,
) -> CalibrationSelection {
    let mut proposals = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let metric = decisive_metric(objective);
    for identity in candidates {
        let key = identity.key();
        if !seen.insert(key.clone()) {
            continue;
        }
        let prediction = predictor.predict(identity, metric);
        let mut priority = 10_000u16.saturating_sub(prediction.confidence_bps);
        let mut reasons = Vec::new();
        if prediction.abstained {
            priority = 10_000;
            reasons.push("prediction abstained".to_string());
        }
        if prediction.evidence_count == 0 {
            priority = priority.saturating_add(2_000).min(10_000);
            reasons.push("no compatible observation".to_string());
        } else if prediction.evidence_count < 3 {
            priority = priority.saturating_add(1_000).min(10_000);
            reasons.push("fewer than three observations".to_string());
        }
        if prediction.similarity_bps < 8_000 {
            priority = priority.saturating_add(500).min(10_000);
            reasons.push("partial identity match".to_string());
        }
        if !matches!(
            prediction.extrapolation,
            super::predict::ExtrapolationClass::None
        ) {
            priority = priority.saturating_add(500).min(10_000);
            reasons.push(format!(
                "{} extrapolation",
                prediction.extrapolation.label()
            ));
        }
        if priority < budget.min_priority_bps {
            continue;
        }
        let estimated_minutes = estimate_minutes(budget, identity);
        proposals.push(ExperimentProposal {
            id: format!("calibrate:{}", &key[..key.len().min(12)]),
            identity: identity.clone(),
            priority_bps: priority.min(10_000),
            predicted_confidence_bps: prediction.confidence_bps,
            estimated_minutes,
            metrics: vec![metric],
            reasons,
        });
    }
    proposals.sort_by(|left, right| {
        right
            .priority_bps
            .cmp(&left.priority_bps)
            .then_with(|| left.estimated_minutes.cmp(&right.estimated_minutes))
            .then_with(|| left.id.cmp(&right.id))
    });

    let mut selected = Vec::new();
    let mut skipped = Vec::new();
    let mut minutes = 0u32;
    for proposal in proposals {
        if selected.len() >= budget.max_experiments as usize {
            skipped.push(format!("{}: experiment budget exhausted", proposal.id));
            continue;
        }
        if minutes.saturating_add(proposal.estimated_minutes) > budget.max_total_minutes {
            skipped.push(format!("{}: time budget would be exceeded", proposal.id));
            continue;
        }
        minutes = minutes.saturating_add(proposal.estimated_minutes);
        selected.push(proposal);
    }

    let mut notes = vec![
        "selection maximises uncertainty reduction, not benchmark coverage".to_string(),
        "one experiment per distinct execution identity".to_string(),
    ];
    if selected.is_empty() {
        notes.push("no experiment cleared the priority and budget thresholds".to_string());
    }
    CalibrationSelection {
        schema_version: ACTIVE_CALIBRATION_SCHEMA_VERSION,
        objective,
        budget: budget.clone(),
        proposals: selected,
        skipped,
        notes,
        limitations: vec![
            "priority is a deterministic heuristic, not a value-of-information optimum".to_string(),
            "estimated minutes are conservative planning values; they are not measurements"
                .to_string(),
        ],
    }
}

fn decisive_metric(objective: PlanObjective) -> PredictionMetric {
    match objective {
        PlanObjective::MaxThroughput
        | PlanObjective::QualityConstrained
        | PlanObjective::Balanced => PredictionMetric::DecodeTokensPerSecond,
        PlanObjective::MinTtft => PredictionMetric::TimeToFirstTokenNs,
        PlanObjective::MinGenerationLatency => PredictionMetric::GenerationLatencyNs,
        PlanObjective::MinMemory => PredictionMetric::PeakRamBytes,
        PlanObjective::MaxFeasibleModel => PredictionMetric::Feasibility,
    }
}

fn estimate_minutes(budget: &CalibrationBudget, identity: &PerformanceIdentity) -> u32 {
    // Model load dominates short runs; one minute per experiment is a
    // deliberately conservative planning value, plus one minute per extra run.
    let runs = budget.max_runs_per_experiment.max(1);
    let context_factor = if identity.workload.context_tokens > 4_096 {
        2
    } else {
        1
    };
    (1 + runs.saturating_sub(1) / 2) * context_factor
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiling::{
        MeasurementConditions, MeasurementProvenance, PerformanceProfileStore, PerformanceRecord,
        WorkloadProfile, PROFILING_SCHEMA_VERSION,
    };

    fn identity(context: u32, threads: u32) -> PerformanceIdentity {
        PerformanceIdentity {
            model_fingerprint: Some("m".to_string()),
            architecture: Some("qwen2".to_string()),
            quantization: Some("Q4_0".to_string()),
            hardware_fingerprint: "hw".to_string(),
            backend: "cpu".to_string(),
            device_id: "cpu".to_string(),
            workload: WorkloadProfile {
                context_tokens: context,
                batch_tokens: 64,
                ubatch_tokens: 64,
                sequence_max: 1,
                threads,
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
        }
    }

    fn record(threads: u32) -> PerformanceRecord {
        PerformanceRecord {
            identity: identity(256, threads),
            captured_at_unix_ms: Some(1_000),
            generation_tokens_per_second: 10.0,
            decode_tokens_per_second: Some(10.0),
            prompt_tokens_per_second: Some(80.0),
            time_to_first_token_ns: Some(1_000_000),
            total_generation_ns: 1_000_000,
            emitted_tokens: 8,
            target_forwards: None,
            accepted_tokens: None,
            draft_tokens_generated: None,
            acceptance_rate_bps: None,
            storage_read_bytes: None,
            pss_bytes: Some(2_000),
            target_forward_ns: None,
            draft_forward_ns: None,
            cpu_busy_bps: None,
            staged_vram_bytes: None,
            condition: "warm".to_string(),
            limitations: Vec::new(),
            provenance: MeasurementProvenance::Measured,
            conditions: MeasurementConditions {
                measured_runs: 3,
                ..MeasurementConditions::default()
            },
            quality: None,
        }
    }

    #[test]
    fn only_uncertain_identities_are_proposed() {
        let mut store = PerformanceProfileStore::default();
        store.insert(record(4));
        let mut predictor = Predictor::new(&store);
        predictor.now_unix_ms = Some(1_100);
        let candidates = vec![identity(256, 4), identity(256, 8), identity(1024, 8)];
        let selection = propose_experiments(
            &predictor,
            &candidates,
            PlanObjective::MaxThroughput,
            &CalibrationBudget::default(),
        );
        assert_eq!(selection.schema_version, ACTIVE_CALIBRATION_SCHEMA_VERSION);
        // The unobserved identities have higher priority than the exact but
        // single-observation identity.
        let exact = selection
            .proposals
            .iter()
            .find(|proposal| proposal.identity == identity(256, 4))
            .unwrap();
        let unknown = selection
            .proposals
            .iter()
            .find(|proposal| proposal.identity == identity(1024, 8))
            .unwrap();
        assert!(unknown.priority_bps > exact.priority_bps);
        assert_eq!(selection.proposals.len(), 3);
    }

    #[test]
    fn budget_caps_experiments() {
        let store = PerformanceProfileStore::default();
        let mut predictor = Predictor::new(&store);
        predictor.now_unix_ms = Some(1_100);
        let candidates = (0..8)
            .map(|threads| identity(256, threads + 1))
            .collect::<Vec<_>>();
        let selection = propose_experiments(
            &predictor,
            &candidates,
            PlanObjective::MaxThroughput,
            &CalibrationBudget {
                max_experiments: 2,
                ..CalibrationBudget::default()
            },
        );
        assert_eq!(selection.proposals.len(), 2);
        assert!(selection.skipped.len() >= 6);
    }

    #[test]
    fn invalid_budget_is_rejected() {
        let budget = CalibrationBudget {
            max_experiments: 0,
            ..CalibrationBudget::default()
        };
        assert!(budget.validate().is_err());
    }
}
