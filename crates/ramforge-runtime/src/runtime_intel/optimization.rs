//! R10.5 predictive feedback and quality-gated optimization records.
//!
//! The module is deliberately deterministic and bounded. It does not train an
//! opaque model and it never promotes a candidate from a single favorable run.
//! Continuous workload identity is carried in the existing performance
//! identity's `context_key`, so no parallel identity system is introduced.

use serde::{Deserialize, Serialize};

use super::continuous::{ContinuousConfig, ContinuousSessionReport};
use crate::intelligence::predict::{Prediction, PredictionMetric};
use crate::intelligence::quality::QualityReport;
use crate::profiling::PerformanceRecord;

pub const OPTIMIZATION_SCHEMA_VERSION: u32 = 1;
pub const MAX_OPTIMIZATION_EXPERIMENTS: usize = 256;
pub const MAX_PROMOTED_CONFIGS: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContinuousWorkloadKey {
    pub execution_mode: String,
    pub max_active: usize,
    pub max_batch_tokens: u32,
    pub max_prefill_tokens: u32,
    pub policy: String,
    pub arrival_pattern: String,
    pub max_tokens: u32,
    pub prompt_tokens: u64,
}

impl ContinuousWorkloadKey {
    pub fn from_config(
        config: &ContinuousConfig,
        max_tokens: u32,
        prompt_tokens: u64,
        arrival_pattern: impl Into<String>,
    ) -> Self {
        Self {
            execution_mode: "continuous".to_string(),
            max_active: config.max_active,
            max_batch_tokens: config.max_batch_tokens,
            max_prefill_tokens: config.max_prefill_tokens_per_iteration,
            policy: config.policy.label().to_string(),
            arrival_pattern: arrival_pattern.into(),
            max_tokens,
            prompt_tokens,
        }
    }

    /// The existing identity stores context/precision settings in
    /// `context_key`; continuous scheduling dimensions are appended there so
    /// incompatible workloads cannot share evidence.
    pub fn context_key(&self) -> String {
        format!(
            "continuous|active={}|batch={}|prefill={}|policy={}|arrival={}|max_tokens={}|prompt_tokens={}",
            self.max_active,
            self.max_batch_tokens,
            self.max_prefill_tokens,
            self.policy,
            self.arrival_pattern,
            self.max_tokens,
            self.prompt_tokens
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredictionComparison {
    pub metric: String,
    pub predicted: Option<f64>,
    pub observed: f64,
    pub absolute_error: Option<f64>,
    pub relative_error_bps: Option<u32>,
    pub lower: Option<f64>,
    pub upper: Option<f64>,
    pub interval_covered: Option<bool>,
    pub confidence_bps: u16,
    pub evidence_count: u32,
    pub similarity_bps: u16,
    pub abstained: bool,
    pub abstention_reason: Option<String>,
    pub assumptions: Vec<String>,
}

impl PredictionComparison {
    pub fn from_prediction(prediction: &Prediction, observed: f64) -> Self {
        let absolute_error = prediction
            .estimate
            .map(|estimate| (estimate - observed).abs());
        let relative_error_bps = prediction.estimate.and_then(|estimate| {
            if observed.abs() < f64::EPSILON {
                None
            } else {
                Some(
                    (((estimate - observed).abs() / observed.abs()) * 10_000.0)
                        .min(f64::from(u32::MAX)) as u32,
                )
            }
        });
        let interval_covered = match (prediction.lower, prediction.upper) {
            (Some(lower), Some(upper)) => Some(observed >= lower && observed <= upper),
            _ => None,
        };
        Self {
            metric: prediction.metric.label().to_string(),
            predicted: prediction.estimate,
            observed,
            absolute_error,
            relative_error_bps,
            lower: prediction.lower,
            upper: prediction.upper,
            interval_covered,
            confidence_bps: prediction.confidence_bps,
            evidence_count: prediction.evidence_count,
            similarity_bps: prediction.similarity_bps,
            abstained: prediction.abstained,
            abstention_reason: prediction
                .abstention
                .map(|reason| format!("{reason:?}")),
            assumptions: prediction.assumptions.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContinuousConfigSummary {
    pub max_active: usize,
    pub max_batch_tokens: u32,
    pub max_prefill_tokens: u32,
    pub policy: String,
}

impl From<&ContinuousConfig> for ContinuousConfigSummary {
    fn from(config: &ContinuousConfig) -> Self {
        Self {
            max_active: config.max_active,
            max_batch_tokens: config.max_batch_tokens,
            max_prefill_tokens: config.max_prefill_tokens_per_iteration,
            policy: config.policy.label().to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContinuousRunSummary {
    pub config: ContinuousConfigSummary,
    pub trials: u32,
    pub wall_ns_median: u64,
    pub tokens_per_second_median: f64,
    pub time_to_first_token_ns_median: Option<u64>,
    pub completion_ns_median: Option<u64>,
    pub completion_ns_p95: Option<u64>,
    pub max_active: usize,
    pub max_batch_tokens: u64,
    pub max_host_reserved_bytes: u64,
    pub completed: u64,
    pub failed: u64,
    pub generated_tokens: u64,
    pub prompt_tokens: u64,
    pub adaptations: u64,
    pub raw_tokens_per_second: Vec<f64>,
    pub raw_generated_tokens: Vec<u64>,
    pub raw_wall_ns: Vec<u64>,
}

impl ContinuousRunSummary {
    pub fn from_reports(reports: &[ContinuousSessionReport]) -> Result<Self, String> {
        if reports.is_empty() {
            return Err("continuous run summary requires at least one report".to_string());
        }
        let mut wall = reports.iter().map(|r| r.totals.wall_ns).collect::<Vec<_>>();
        let mut tps = reports
            .iter()
            .map(|r| r.totals.tokens_per_second)
            .collect::<Vec<_>>();
        wall.sort_unstable();
        tps.sort_by(f64::total_cmp);
        let ttfts = reports
            .iter()
            .flat_map(|report| {
                report.outcomes.iter().filter_map(|outcome| {
                    outcome
                        .first_token_at_ns
                        .zip(outcome.admitted_at_ns)
                        .map(|(first, admitted)| first.saturating_sub(admitted))
                        .or_else(|| {
                            outcome.first_token_at_ms.zip(outcome.admitted_at_ms).map(
                                |(first, admitted)| first.saturating_sub(admitted) * 1_000_000,
                            )
                        })
                })
            })
            .collect::<Vec<_>>();
        let completions = reports
            .iter()
            .flat_map(|report| {
                report.outcomes.iter().filter_map(|outcome| {
                    outcome
                        .completed_at_ns
                        .zip(outcome.admitted_at_ns)
                        .map(|(completed, admitted)| completed.saturating_sub(admitted))
                        .or_else(|| {
                            outcome.completed_at_ms.zip(outcome.admitted_at_ms).map(
                                |(completed, admitted)| {
                                    completed.saturating_sub(admitted) * 1_000_000
                                },
                            )
                        })
                })
            })
            .collect::<Vec<_>>();
        let mut completions_sorted = completions.clone();
        completions_sorted.sort_unstable();
        let p95 = percentile_u64(&completions_sorted, 95);
        let first = reports.first().ok_or_else(|| "no report".to_string())?;
        Ok(Self {
            config: ContinuousConfigSummary::from(&first.config),
            trials: reports.len() as u32,
            wall_ns_median: median_u64(&wall),
            tokens_per_second_median: median_f64(&tps),
            time_to_first_token_ns_median: median_optional_u64(&ttfts),
            completion_ns_median: median_optional_u64(&completions),
            completion_ns_p95: p95,
            max_active: reports.iter().map(|r| r.observation.max_active).max().unwrap_or(0),
            max_batch_tokens: reports
                .iter()
                .map(|r| r.observation.max_batch_tokens)
                .max()
                .unwrap_or(0),
            max_host_reserved_bytes: reports
                .iter()
                .map(|r| r.observation.max_host_reserved_bytes)
                .max()
                .unwrap_or(0),
            completed: reports.iter().map(|r| r.totals.completed).sum(),
            failed: reports.iter().map(|r| r.totals.failed).sum(),
            generated_tokens: median_u64(
                &reports
                    .iter()
                    .map(|r| r.totals.generated_tokens)
                    .collect::<Vec<_>>(),
            ),
            prompt_tokens: median_u64(
                &reports
                    .iter()
                    .map(|r| r.totals.prompt_tokens)
                    .collect::<Vec<_>>(),
            ),
            adaptations: reports
                .iter()
                .map(|r| r.adaptations.len() as u64)
                .sum(),
            raw_tokens_per_second: reports.iter().map(|r| r.totals.tokens_per_second).collect(),
            raw_generated_tokens: reports.iter().map(|r| r.totals.generated_tokens).collect(),
            raw_wall_ns: reports.iter().map(|r| r.totals.wall_ns).collect(),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OptimizationDecision {
    Promote,
    Reject,
    Abstain,
}

impl OptimizationDecision {
    pub fn label(self) -> &'static str {
        match self {
            Self::Promote => "promote",
            Self::Reject => "reject",
            Self::Abstain => "abstain",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QualitySummary {
    pub status: String,
    pub acceptable: bool,
    pub prompts: u32,
    pub exact_matches: u32,
    pub baseline_deterministic: bool,
    pub candidate_deterministic: bool,
    pub mean_token_agreement_bps: u32,
    pub mean_token_edit_similarity_bps: u32,
    pub mean_text_similarity_bps: Option<u32>,
    pub reasons: Vec<String>,
}

impl QualitySummary {
    pub fn from_report(report: &QualityReport) -> Self {
        Self {
            status: format!("{:?}", report.status).to_ascii_lowercase(),
            acceptable: report.is_acceptable(false),
            prompts: report.prompts,
            exact_matches: report.exact_matches,
            baseline_deterministic: report.baseline_deterministic,
            candidate_deterministic: report.candidate_deterministic,
            mean_token_agreement_bps: report.mean_token_agreement_bps,
            mean_token_edit_similarity_bps: report.mean_token_edit_similarity_bps,
            mean_text_similarity_bps: report.mean_text_similarity_bps,
            reasons: report.reasons.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizationExperiment {
    pub schema_version: u32,
    pub experiment_id: String,
    pub workload_key: ContinuousWorkloadKey,
    pub baseline: ContinuousRunSummary,
    pub candidate: ContinuousRunSummary,
    pub prediction: Vec<PredictionComparison>,
    pub quality: QualitySummary,
    pub decision: OptimizationDecision,
    pub rationale: String,
    pub min_improvement_bps: u32,
    pub max_latency_regression_bps: u32,
    pub min_trials: u32,
    pub policy_id: String,
    pub optimization_overhead_ns: u64,
    pub created_at_unix_ms: Option<u64>,
    pub limitations: Vec<String>,
}

impl OptimizationExperiment {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != OPTIMIZATION_SCHEMA_VERSION {
            return Err(format!(
                "unsupported optimization schema {}",
                self.schema_version
            ));
        }
        if self.experiment_id.trim().is_empty() {
            return Err("optimization experiment id is empty".to_string());
        }
        if self.baseline.trials == 0 || self.candidate.trials == 0 {
            return Err("optimization experiment has no trials".to_string());
        }
        if self.decision == OptimizationDecision::Promote && !self.quality.acceptable {
            return Err("promoted candidate has unacceptable quality".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromotedContinuousConfig {
    pub schema_version: u32,
    pub experiment_id: String,
    pub max_active: usize,
    pub max_batch_tokens: u32,
    pub max_prefill_tokens: u32,
    pub policy: String,
    pub promoted_at_unix_ms: Option<u64>,
    pub quality_status: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizationRegistry {
    pub schema_version: u32,
    pub experiments: Vec<OptimizationExperiment>,
    pub promoted: Option<PromotedContinuousConfig>,
}

impl Default for OptimizationRegistry {
    fn default() -> Self {
        Self {
            schema_version: OPTIMIZATION_SCHEMA_VERSION,
            experiments: Vec::new(),
            promoted: None,
        }
    }
}

impl OptimizationRegistry {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != OPTIMIZATION_SCHEMA_VERSION {
            return Err(format!(
                "unsupported optimization registry schema {}",
                self.schema_version
            ));
        }
        if self.experiments.len() > MAX_OPTIMIZATION_EXPERIMENTS {
            return Err("optimization registry exceeds its experiment bound".to_string());
        }
        for experiment in &self.experiments {
            experiment.validate()?;
        }
        if let Some(promoted) = &self.promoted {
            if promoted.max_active == 0
                || promoted.max_batch_tokens == 0
                || promoted.max_prefill_tokens == 0
            {
                return Err("promoted continuous config has zero limits".to_string());
            }
        }
        Ok(())
    }

    pub fn record(&mut self, experiment: OptimizationExperiment) -> Result<(), String> {
        experiment.validate()?;
        if self.experiments.len() >= MAX_OPTIMIZATION_EXPERIMENTS {
            self.experiments.remove(0);
        }
        if experiment.decision == OptimizationDecision::Promote {
            self.promoted = Some(PromotedContinuousConfig {
                schema_version: OPTIMIZATION_SCHEMA_VERSION,
                experiment_id: experiment.experiment_id.clone(),
                max_active: experiment.candidate.config.max_active,
                max_batch_tokens: experiment.candidate.config.max_batch_tokens,
                max_prefill_tokens: experiment.candidate.config.max_prefill_tokens,
                policy: experiment.candidate.config.policy.clone(),
                promoted_at_unix_ms: crate::profiling::now_unix_ms(),
                quality_status: experiment.quality.status.clone(),
            });
        }
        self.experiments.push(experiment);
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptimizationPolicy {
    pub min_improvement_bps: u32,
    pub max_latency_regression_bps: u32,
    pub min_trials: u32,
}

impl Default for OptimizationPolicy {
    fn default() -> Self {
        Self {
            min_improvement_bps: 500,
            max_latency_regression_bps: 1_000,
            min_trials: 2,
        }
    }
}

/// Deterministic promotion rule. A candidate must improve median throughput by
/// at least the configured threshold, preserve quality, complete comparable
/// work and not regress p95 completion latency beyond the configured bound.
pub fn evaluate_optimization(
    baseline: &ContinuousRunSummary,
    candidate: &ContinuousRunSummary,
    quality: &QualitySummary,
    policy: &OptimizationPolicy,
) -> (OptimizationDecision, String) {
    if baseline.trials < policy.min_trials || candidate.trials < policy.min_trials {
        return (
            OptimizationDecision::Abstain,
            format!(
                "insufficient trials: baseline={} candidate={} required={}",
                baseline.trials, candidate.trials, policy.min_trials
            ),
        );
    }
    if baseline.completed == 0 || candidate.completed == 0 {
        return (
            OptimizationDecision::Reject,
            "baseline or candidate completed no work".to_string(),
        );
    }
    if candidate.completed < baseline.completed || candidate.failed > baseline.failed {
        return (
            OptimizationDecision::Reject,
            format!(
                "candidate did not complete comparable work: baseline completed={} failed={}, candidate completed={} failed={}",
                baseline.completed, baseline.failed, candidate.completed, candidate.failed
            ),
        );
    }
    if !quality.acceptable {
        return (
            OptimizationDecision::Reject,
            format!("quality gate rejected the candidate: {}", quality.reasons.join("; ")),
        );
    }
    let required = baseline.tokens_per_second_median
        * (1.0 + f64::from(policy.min_improvement_bps) / 10_000.0);
    if candidate.tokens_per_second_median < required {
        return (
            OptimizationDecision::Reject,
            format!(
                "no repeatable improvement: baseline {:.3} tok/s, candidate {:.3} tok/s, required {:.3} tok/s",
                baseline.tokens_per_second_median,
                candidate.tokens_per_second_median,
                required
            ),
        );
    }
    if let (Some(base_p95), Some(candidate_p95)) =
        (baseline.completion_ns_p95, candidate.completion_ns_p95)
    {
        let max_allowed = (base_p95 as f64
            * (1.0 + f64::from(policy.max_latency_regression_bps) / 10_000.0))
            as u64;
        if candidate_p95 > max_allowed {
            return (
                OptimizationDecision::Reject,
                format!(
                    "p95 completion latency regressed: baseline {} ns, candidate {} ns, limit {} ns",
                    base_p95, candidate_p95, max_allowed
                ),
            );
        }
    }
    (
        OptimizationDecision::Promote,
        format!(
            "candidate improved median throughput from {:.3} to {:.3} tok/s with acceptable quality and bounded p95 latency",
            baseline.tokens_per_second_median, candidate.tokens_per_second_median
        ),
    )
}

/// Build a performance record for a continuous run so the existing predictor
/// can use it as scoped evidence.
pub fn performance_record(
    identity: crate::profiling::PerformanceIdentity,
    summary: &ContinuousRunSummary,
    quality: Option<crate::profiling::QualityEvidence>,
) -> Result<PerformanceRecord, String> {
    let record = PerformanceRecord {
        identity,
        captured_at_unix_ms: crate::profiling::now_unix_ms(),
        generation_tokens_per_second: summary.tokens_per_second_median,
        decode_tokens_per_second: None,
        prompt_tokens_per_second: None,
        time_to_first_token_ns: summary.time_to_first_token_ns_median,
        total_generation_ns: summary.wall_ns_median,
        emitted_tokens: summary.generated_tokens,
        target_forwards: None,
        accepted_tokens: None,
        draft_tokens_generated: None,
        acceptance_rate_bps: None,
        storage_read_bytes: None,
        pss_bytes: None,
        target_forward_ns: None,
        draft_forward_ns: None,
        cpu_busy_bps: None,
        staged_vram_bytes: None,
        condition: "continuous".to_string(),
        limitations: vec![
            "continuous aggregate throughput is not a single-request measurement".to_string(),
        ],
        provenance: crate::profiling::MeasurementProvenance::Measured,
        conditions: crate::profiling::MeasurementConditions {
            measured_runs: summary.trials,
            prompt_tokens: summary.prompt_tokens,
            generated_tokens: summary.generated_tokens,
            peak_ram_bytes: Some(summary.max_host_reserved_bytes),
            ..crate::profiling::MeasurementConditions::default()
        },
        quality,
    };
    record.validate()?;
    Ok(record)
}

pub fn prediction_for(
    predictor: &crate::intelligence::predict::Predictor<'_>,
    identity: &crate::profiling::PerformanceIdentity,
    metric: PredictionMetric,
) -> Prediction {
    predictor.predict(identity, metric)
}

fn median_u64(sorted: &[u64]) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    sorted[sorted.len() / 2]
}

fn median_f64(sorted: &[f64]) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[sorted.len() / 2]
}

fn median_optional_u64(values: &[u64]) -> Option<u64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    Some(sorted[sorted.len() / 2])
}

fn percentile_u64(sorted: &[u64], percentile: u32) -> Option<u64> {
    if sorted.is_empty() {
        return None;
    }
    let index = ((sorted.len() - 1) as u64 * u64::from(percentile.min(100)) / 100) as usize;
    sorted.get(index).copied()
}

pub fn continuous_identity(
    mut base: crate::profiling::PerformanceIdentity,
    key: &ContinuousWorkloadKey,
) -> crate::profiling::PerformanceIdentity {
    base.context_key = key.context_key();
    base
}

#[cfg(test)]
mod tests {
    use super::*;

    fn summary(trials: u32, tps: f64, p95: u64, completed: u64, failed: u64) -> ContinuousRunSummary {
        ContinuousRunSummary {
            config: ContinuousConfigSummary {
                max_active: 2,
                max_batch_tokens: 512,
                max_prefill_tokens: 64,
                policy: "balanced".to_string(),
            },
            trials,
            wall_ns_median: 100_000_000,
            tokens_per_second_median: tps,
            time_to_first_token_ns_median: Some(10_000_000),
            completion_ns_median: Some(50_000_000),
            completion_ns_p95: Some(p95),
            max_active: 2,
            max_batch_tokens: 8,
            max_host_reserved_bytes: 1_000,
            completed,
            failed,
            generated_tokens: 4,
            prompt_tokens: 8,
            adaptations: 0,
            raw_tokens_per_second: vec![tps],
            raw_generated_tokens: vec![4],
            raw_wall_ns: vec![100_000_000],
        }
    }

    fn quality(acceptable: bool) -> QualitySummary {
        QualitySummary {
            status: if acceptable { "exact" } else { "regression" }.to_string(),
            acceptable,
            prompts: 2,
            exact_matches: if acceptable { 2 } else { 0 },
            baseline_deterministic: true,
            candidate_deterministic: true,
            mean_token_agreement_bps: if acceptable { 10_000 } else { 5_000 },
            mean_token_edit_similarity_bps: if acceptable { 10_000 } else { 5_000 },
            mean_text_similarity_bps: Some(if acceptable { 10_000 } else { 5_000 }),
            reasons: Vec::new(),
        }
    }

    #[test]
    fn insufficient_trials_abstain() {
        let (decision, _) = evaluate_optimization(
            &summary(1, 100.0, 50, 2, 0),
            &summary(1, 200.0, 50, 2, 0),
            &quality(true),
            &OptimizationPolicy::default(),
        );
        assert_eq!(decision, OptimizationDecision::Abstain);
    }

    #[test]
    fn no_improvement_is_rejected() {
        let (decision, _) = evaluate_optimization(
            &summary(2, 100.0, 50, 2, 0),
            &summary(2, 101.0, 50, 2, 0),
            &quality(true),
            &OptimizationPolicy::default(),
        );
        assert_eq!(decision, OptimizationDecision::Reject);
    }

    #[test]
    fn quality_regression_is_rejected_even_if_faster() {
        let (decision, reason) = evaluate_optimization(
            &summary(2, 100.0, 50, 2, 0),
            &summary(2, 300.0, 50, 2, 0),
            &quality(false),
            &OptimizationPolicy::default(),
        );
        assert_eq!(decision, OptimizationDecision::Reject);
        assert!(reason.contains("quality"));
    }

    #[test]
    fn latency_regression_is_rejected() {
        let (decision, reason) = evaluate_optimization(
            &summary(2, 100.0, 50, 2, 0),
            &summary(2, 200.0, 500, 2, 0),
            &quality(true),
            &OptimizationPolicy::default(),
        );
        assert_eq!(decision, OptimizationDecision::Reject);
        assert!(reason.contains("p95"));
    }

    #[test]
    fn repeatable_improvement_is_promoted() {
        let (decision, _) = evaluate_optimization(
            &summary(2, 100.0, 50, 2, 0),
            &summary(2, 200.0, 55, 2, 0),
            &quality(true),
            &OptimizationPolicy::default(),
        );
        assert_eq!(decision, OptimizationDecision::Promote);
    }

    #[test]
    fn registry_records_promotion_and_bounds_history() {
        let mut registry = OptimizationRegistry::default();
        let experiment = OptimizationExperiment {
            schema_version: OPTIMIZATION_SCHEMA_VERSION,
            experiment_id: "exp-1".to_string(),
            workload_key: ContinuousWorkloadKey::from_config(
                &ContinuousConfig::default(),
                16,
                20,
                "iteration",
            ),
            baseline: summary(2, 100.0, 50, 2, 0),
            candidate: summary(2, 200.0, 50, 2, 0),
            prediction: Vec::new(),
            quality: quality(true),
            decision: OptimizationDecision::Promote,
            rationale: "test".to_string(),
            min_improvement_bps: 500,
            max_latency_regression_bps: 1_000,
            min_trials: 2,
            policy_id: "test".to_string(),
            optimization_overhead_ns: 0,
            created_at_unix_ms: Some(1),
            limitations: Vec::new(),
        };
        registry.record(experiment).unwrap();
        assert_eq!(registry.experiments.len(), 1);
        assert_eq!(registry.promoted.as_ref().unwrap().max_prefill_tokens, 64);
        registry.validate().unwrap();
    }

    #[test]
    fn missing_evidence_abstains_and_comparison_preserves_abstention() {
        let store = crate::PerformanceProfileStore::default();
        let key = ContinuousWorkloadKey::from_config(
            &ContinuousConfig::default(),
            16,
            20,
            "iteration",
        );
        let base = crate::profiling::PerformanceIdentity {
            model_fingerprint: Some("model".to_string()),
            architecture: Some("qwen2".to_string()),
            quantization: Some("q4".to_string()),
            hardware_fingerprint: "hw".to_string(),
            backend: "cpu".to_string(),
            device_id: "cpu".to_string(),
            workload: crate::profiling::WorkloadProfile {
                context_tokens: 512,
                batch_tokens: 512,
                ubatch_tokens: 512,
                sequence_max: 2,
                threads: 8,
                gpu_layers: 0,
                kv_type_k: "f16".to_string(),
                kv_type_v: "f16".to_string(),
                load_mode: "mmap".to_string(),
                no_repack: false,
                backend: "cpu".to_string(),
                device_id: "cpu".to_string(),
                residency: "continuous".to_string(),
                draft_model_fingerprint: None,
                draft_tokens: None,
                max_tokens: Some(16),
                ram_budget_bytes: Some(1_000),
            },
            context_key: String::new(),
            multi_device_ids: Vec::new(),
            runtime_schema: crate::profiling::PROFILING_SCHEMA_VERSION,
        };
        let identity = continuous_identity(base, &key);
        let predictor = crate::intelligence::predict::Predictor::new(&store);
        let prediction = predictor.predict(
            &identity,
            crate::intelligence::predict::PredictionMetric::GenerationTokensPerSecond,
        );
        assert!(prediction.abstained);
        let comparison = PredictionComparison::from_prediction(&prediction, 100.0);
        assert!(comparison.abstained);
        assert!(comparison.predicted.is_none());
        assert!(comparison.relative_error_bps.is_none());
    }

    #[test]
    fn optimization_domain_round_trips_through_the_profile_store() {
        let mut store = crate::PerformanceProfileStore::default();
        let experiment = OptimizationExperiment {
            schema_version: OPTIMIZATION_SCHEMA_VERSION,
            experiment_id: "exp-round-trip".to_string(),
            workload_key: ContinuousWorkloadKey::from_config(
                &ContinuousConfig::default(),
                16,
                20,
                "iteration",
            ),
            baseline: summary(2, 100.0, 50, 2, 0),
            candidate: summary(2, 200.0, 50, 2, 0),
            prediction: Vec::new(),
            quality: quality(true),
            decision: OptimizationDecision::Promote,
            rationale: "round trip".to_string(),
            min_improvement_bps: 500,
            max_latency_regression_bps: 1_000,
            min_trials: 2,
            policy_id: "test".to_string(),
            optimization_overhead_ns: 1_000,
            created_at_unix_ms: Some(1),
            limitations: Vec::new(),
        };
        store.optimization.record(experiment).unwrap();
        let path = std::env::temp_dir().join(format!(
            "ramforge-optimization-roundtrip-{}.json",
            std::process::id()
        ));
        store.save(&path).unwrap();
        let loaded = crate::PerformanceProfileStore::load(&path).unwrap();
        assert_eq!(loaded.optimization.experiments.len(), 1);
        assert_eq!(
            loaded.optimization.promoted.as_ref().unwrap().experiment_id,
            "exp-round-trip"
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn continuous_identity_changes_context_key_without_new_identity_type() {
        let base = crate::profiling::PerformanceIdentity {
            model_fingerprint: Some("model".to_string()),
            architecture: Some("qwen2".to_string()),
            quantization: Some("q4".to_string()),
            hardware_fingerprint: "hw".to_string(),
            backend: "cpu".to_string(),
            device_id: "cpu".to_string(),
            workload: crate::profiling::WorkloadProfile {
                context_tokens: 512,
                batch_tokens: 512,
                ubatch_tokens: 512,
                sequence_max: 2,
                threads: 8,
                gpu_layers: 0,
                kv_type_k: "f16".to_string(),
                kv_type_v: "f16".to_string(),
                load_mode: "mmap".to_string(),
                no_repack: false,
                backend: "cpu".to_string(),
                device_id: "cpu".to_string(),
                residency: "continuous".to_string(),
                draft_model_fingerprint: None,
                draft_tokens: None,
                max_tokens: Some(16),
                ram_budget_bytes: Some(1_000),
            },
            context_key: "base".to_string(),
            multi_device_ids: Vec::new(),
            runtime_schema: crate::profiling::PROFILING_SCHEMA_VERSION,
        };
        let key = ContinuousWorkloadKey::from_config(
            &ContinuousConfig::default(),
            16,
            20,
            "iteration",
        );
        let identity = continuous_identity(base, &key);
        assert!(identity.context_key.contains("continuous"));
        assert!(identity.context_key.contains("prefill="));
    }
}
