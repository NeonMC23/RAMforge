//! R10.5 predictive feedback and quality-gated optimization records.
//!
//! The module is deliberately deterministic and bounded. It does not train an
//! opaque model and it never promotes a candidate from a single favorable run.
//! Continuous workload identity is carried in the existing performance
//! identity's `context_key`, so no parallel identity system is introduced.

use serde::{Deserialize, Serialize};

use super::continuous::{ContinuousConfig, ContinuousSessionReport};
use super::events::{ReplanRecord, RuntimeEvent};
use super::scheduler::SchedulerPolicy;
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
    #[serde(default)]
    pub corrected_predicted: Option<f64>,
    #[serde(default)]
    pub correction_bps: i32,
    #[serde(default)]
    pub correction_samples: u32,
    #[serde(default)]
    pub correction_applied: bool,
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
            corrected_predicted: prediction.estimate,
            correction_bps: 0,
            correction_samples: 0,
            correction_applied: false,
        }
    }

    pub fn with_correction(mut self, correction: &PredictionCorrection) -> Self {
        if let Some(predicted) = self.predicted {
            self.corrected_predicted = Some(correction.apply(predicted));
            self.correction_bps = correction.applied_bps();
            self.correction_samples = correction.sample_count;
            self.correction_applied = self.correction_bps != 0;
        }
        self
    }

    pub fn with_correction_optional(
        mut self,
        correction: Option<&PredictionCorrection>,
    ) -> Self {
        if let Some(correction) = correction {
            self = self.with_correction(correction);
        }
        self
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
    #[serde(default)]
    pub candidate_id: String,
    #[serde(default)]
    pub changes: Vec<ParameterChange>,
    #[serde(default)]
    pub objectives: Option<ObjectiveSummary>,
    #[serde(default)]
    pub interaction: Option<InteractionResult>,
    #[serde(default)]
    pub components: Vec<ComponentExperiment>,
    #[serde(default)]
    pub gep_plan_ids: Vec<String>,
    #[serde(default)]
    pub gep_arbitrations: Vec<OptimizationArbitration>,
    #[serde(default)]
    pub optimization_events: Vec<RuntimeEvent>,
    #[serde(default)]
    pub optimization_replans: Vec<ReplanRecord>,
    #[serde(default)]
    pub replan_count: u64,
    #[serde(default)]
    pub event_drops: u64,
    #[serde(default)]
    pub config_version: Option<String>,
    #[serde(default)]
    pub parent_version: Option<String>,
    #[serde(default)]
    pub regression_signal: Option<RegressionSignal>,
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
    #[serde(default)]
    pub workload_key: Option<ContinuousWorkloadKey>,
    #[serde(default)]
    pub evidence_count: u32,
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
    #[serde(default)]
    pub versions: Vec<VersionedConfiguration>,
    #[serde(default)]
    pub active_version: Option<String>,
    #[serde(default)]
    pub corrections: Vec<PredictionCorrection>,
    #[serde(default)]
    pub rejected_candidates: Vec<RejectedCandidate>,
    #[serde(default)]
    pub rollbacks: Vec<RollbackRecord>,
    #[serde(default)]
    pub regression_signals: Vec<RegressionSignal>,
    #[serde(default)]
    pub last_experiment_at_unix_ms: Option<u64>,
    #[serde(default)]
    pub last_promotion_at_unix_ms: Option<u64>,
    #[serde(default)]
    pub last_rollback_at_unix_ms: Option<u64>,
    #[serde(default)]
    pub recovery_policy: RecoveryPolicy,
    #[serde(default)]
    pub recovery_journal: Vec<RecoveryJournalRecord>,
}

impl Default for OptimizationRegistry {
    fn default() -> Self {
        Self {
            schema_version: OPTIMIZATION_SCHEMA_VERSION,
            experiments: Vec::new(),
            promoted: None,
            versions: Vec::new(),
            active_version: None,
            corrections: Vec::new(),
            rejected_candidates: Vec::new(),
            rollbacks: Vec::new(),
            regression_signals: Vec::new(),
            last_experiment_at_unix_ms: None,
            last_promotion_at_unix_ms: None,
            last_rollback_at_unix_ms: None,
            recovery_policy: RecoveryPolicy::default(),
            recovery_journal: Vec::new(),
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
        if self.versions.len() > MAX_PROMOTED_CONFIGS * 8
            || self.corrections.len() > 128
            || self.rejected_candidates.len() > 256
            || self.rollbacks.len() > 256
            || self.regression_signals.len() > 256
            || self.recovery_journal.len() > 256
        {
            return Err("optimization registry exceeds a bounded collection".to_string());
        }
        if let Some(active) = &self.active_version {
            if !self.versions.iter().any(|version| &version.version_id == active) {
                return Err("active optimization version is missing".to_string());
            }
        }
        self.recovery_policy.validate()?;
        Ok(())
    }

    pub fn evidence_epoch(&self) -> u64 {
        self.experiments.len() as u64
    }

    pub fn record(&mut self, experiment: OptimizationExperiment) -> Result<(), String> {
        self.record_with_guards(experiment, &OptimizationGuards::default())
    }

    pub fn record_with_guards(
        &mut self,
        mut experiment: OptimizationExperiment,
        guards: &OptimizationGuards,
    ) -> Result<(), String> {
        experiment.validate()?;
        let now = crate::profiling::now_unix_ms();
        self.last_experiment_at_unix_ms = now;
        if self.experiments.len() >= MAX_OPTIMIZATION_EXPERIMENTS {
            self.experiments.remove(0);
        }
        if experiment.decision == OptimizationDecision::Promote {
            if !self.can_promote(guards) {
                return Err("promotion cooldown or guard blocked the promotion".to_string());
            }
            self.ensure_baseline_version(&experiment, now);
            let parent = self.active_version.clone();
            if let Some(active) = parent.as_ref() {
                if let Some(version) = self
                    .versions
                    .iter_mut()
                    .find(|version| &version.version_id == active)
                {
                    version.status = ConfigurationStatus::Superseded;
                }
            }
            let version_id = format!(
                "cfg-{}-{}",
                self.versions.len(),
                experiment.experiment_id
            );
            let config = RuntimeConfigValues::from(&experiment.candidate.config);
            self.versions.push(VersionedConfiguration {
                version_id: version_id.clone(),
                parent_version: parent.clone(),
                workload_key: Some(experiment.workload_key.clone()),
                config: config.clone(),
                status: ConfigurationStatus::Promoted,
                experiment_ids: vec![experiment.experiment_id.clone()],
                quality_status: experiment.quality.status.clone(),
                throughput_tps: Some(experiment.candidate.tokens_per_second_median),
                time_to_first_token_ns: experiment.candidate.time_to_first_token_ns_median,
                completion_ns_p95: experiment.candidate.completion_ns_p95,
                created_at_unix_ms: now,
                rationale: experiment.rationale.clone(),
            });
            self.active_version = Some(version_id.clone());
            experiment.config_version = Some(version_id);
            experiment.parent_version = parent;
            self.last_promotion_at_unix_ms = now;
            self.promoted = Some(PromotedContinuousConfig {
                schema_version: OPTIMIZATION_SCHEMA_VERSION,
                experiment_id: experiment.experiment_id.clone(),
                workload_key: Some(experiment.workload_key.clone()),
                evidence_count: experiment
                    .prediction
                    .first()
                    .map(|prediction| prediction.evidence_count)
                    .unwrap_or(1),
                max_active: config.max_active,
                max_batch_tokens: config.max_batch_tokens,
                max_prefill_tokens: config.max_prefill_tokens,
                policy: config.policy,
                promoted_at_unix_ms: now,
                quality_status: experiment.quality.status.clone(),
            });
        } else {
            let signature = if experiment.candidate_id.is_empty() {
                candidate_signature(&experiment.changes)
            } else {
                experiment.candidate_id.clone()
            };
            self.rejected_candidates.push(RejectedCandidate {
                signature,
                reason: experiment.rationale.clone(),
                evidence_epoch: self.evidence_epoch(),
                rejected_at_unix_ms: now,
            });
            if self.rejected_candidates.len() > 256 {
                self.rejected_candidates.remove(0);
            }
            if let Some(signal) = detect_regression(&experiment, now) {
                experiment.regression_signal = Some(signal.clone());
                self.regression_signals.push(signal);
                if self.regression_signals.len() > 256 {
                    self.regression_signals.remove(0);
                }
            }
        }
        self.experiments.push(experiment);
        Ok(())
    }

    fn ensure_baseline_version(
        &mut self,
        experiment: &OptimizationExperiment,
        now: Option<u64>,
    ) {
        if !self.versions.is_empty() {
            return;
        }
        let config = RuntimeConfigValues::from(&experiment.baseline.config);
        let baseline_workload_key = workload_key_for_summary(
            &experiment.baseline,
            &experiment.workload_key,
        )
        .or_else(|| Some(experiment.workload_key.clone()));
        let version_id = format!("cfg-baseline-{}", experiment.experiment_id);
        self.versions.push(VersionedConfiguration {
            version_id: version_id.clone(),
            parent_version: None,
            workload_key: baseline_workload_key,
            config,
            status: ConfigurationStatus::Baseline,
            experiment_ids: vec![experiment.experiment_id.clone()],
            quality_status: experiment.quality.status.clone(),
            throughput_tps: Some(experiment.baseline.tokens_per_second_median),
            time_to_first_token_ns: experiment.baseline.time_to_first_token_ns_median,
            completion_ns_p95: experiment.baseline.completion_ns_p95,
            created_at_unix_ms: now,
            rationale: "baseline captured by the first optimization experiment".to_string(),
        });
        self.active_version = Some(version_id);
    }

    pub fn can_experiment(&self, guards: &OptimizationGuards) -> bool {
        let now = crate::profiling::now_unix_ms().unwrap_or(0);
        self.last_experiment_at_unix_ms
            .map(|last| now.saturating_sub(last) >= guards.min_experiment_interval_ms)
            .unwrap_or(true)
    }

    pub fn can_promote(&self, guards: &OptimizationGuards) -> bool {
        let now = crate::profiling::now_unix_ms().unwrap_or(0);
        self.last_promotion_at_unix_ms
            .map(|last| now.saturating_sub(last) >= guards.min_promotion_interval_ms)
            .unwrap_or(true)
    }

    pub fn can_rollback(&self, guards: &OptimizationGuards) -> bool {
        let now = crate::profiling::now_unix_ms().unwrap_or(0);
        self.last_rollback_at_unix_ms
            .map(|last| now.saturating_sub(last) >= guards.min_rollback_interval_ms)
            .unwrap_or(true)
    }

    pub fn correction_for(&self, scope: &str, metric: &str) -> Option<&PredictionCorrection> {
        self.corrections
            .iter()
            .find(|correction| correction.scope == scope && correction.metric == metric)
    }

    pub fn record_correction(&mut self, correction: PredictionCorrection) {
        if let Some(existing) = self.corrections.iter_mut().find(|existing| {
            existing.scope == correction.scope && existing.metric == correction.metric
        }) {
            *existing = correction;
        } else {
            self.corrections.push(correction);
            if self.corrections.len() > 128 {
                self.corrections.remove(0);
            }
        }
    }

    pub fn recovery_target(&self) -> Option<(String, RuntimeConfigValues)> {
        let active = self.active_version.as_ref()?;
        let version = self
            .versions
            .iter()
            .find(|version| &version.version_id == active)?;
        let parent = version.parent_version.as_ref()?;
        let target = self
            .versions
            .iter()
            .find(|version| &version.version_id == parent)?;
        Some((parent.clone(), target.config.clone()))
    }

    pub fn record_recovery(&mut self, record: RecoveryJournalRecord) {
        self.recovery_journal.push(record);
        if self.recovery_journal.len() > 256 {
            self.recovery_journal.remove(0);
        }
    }

    pub fn recent_recoveries(&self, version: &str, now_ms: u64, window_ms: u64) -> u32 {
        let start = now_ms.saturating_sub(window_ms);
        self.recovery_journal
            .iter()
            .filter(|record| record.version_id.as_deref() == Some(version))
            .filter(|record| {
                record
                    .created_at_unix_ms
                    .map(|at| at >= start)
                    .unwrap_or(true)
            })
            .filter(|record| record.verified)
            .count() as u32
    }

    pub fn recovery_cooldown_active(&self, policy: &RecoveryPolicy) -> bool {
        let now = crate::profiling::now_unix_ms().unwrap_or(0);
        self.last_rollback_at_unix_ms
            .map(|last| now.saturating_sub(last) < policy.cooldown_ms)
            .unwrap_or(false)
    }

    pub fn active_config(&self) -> Option<RuntimeConfigValues> {
        let active = self.active_version.as_ref()?;
        self.versions
            .iter()
            .find(|version| &version.version_id == active)
            .map(|version| version.config.clone())
    }

    pub fn prepare_rollback(
        &mut self,
        reason: impl Into<String>,
        guards: &OptimizationGuards,
    ) -> Result<RollbackRecord, String> {
        if !self.can_rollback(guards) {
            return Err("rollback cooldown or guard blocked the rollback".to_string());
        }
        let active_id = self
            .active_version
            .clone()
            .ok_or_else(|| "no active optimization version".to_string())?;
        let active = self
            .versions
            .iter()
            .find(|version| version.version_id == active_id)
            .ok_or_else(|| "active optimization version is missing".to_string())?;
        let parent_id = active
            .parent_version
            .clone()
            .ok_or_else(|| "active version has no previously validated parent".to_string())?;
        if !self
            .versions
            .iter()
            .any(|version| version.version_id == parent_id)
        {
            return Err("rollback target version is missing".to_string());
        }
        if let Some(version) = self
            .versions
            .iter_mut()
            .find(|version| version.version_id == active_id)
        {
            version.status = ConfigurationStatus::RollbackPending;
        }
        let record = RollbackRecord {
            schema_version: OPTIMIZATION_SCHEMA_VERSION,
            from_version: active_id,
            to_version: parent_id,
            reason: reason.into(),
            state: RollbackState::Prepared,
            verified: false,
            observed_config: None,
            session_id: None,
            created_at_unix_ms: crate::profiling::now_unix_ms(),
        };
        self.rollbacks.push(record.clone());
        if self.rollbacks.len() > 256 {
            self.rollbacks.remove(0);
        }
        Ok(record)
    }

    pub fn complete_rollback(
        &mut self,
        from_version: &str,
        verified: bool,
        observed_config: Option<RuntimeConfigValues>,
        session_id: Option<String>,
    ) -> Result<RollbackRecord, String> {
        let record = self
            .rollbacks
            .iter_mut()
            .rev()
            .find(|record| record.from_version == from_version)
            .ok_or_else(|| "rollback record is missing".to_string())?;
        let to_version = record.to_version.clone();
        let target_config = self
            .versions
            .iter()
            .find(|version| version.version_id == to_version)
            .map(|version| version.config.clone())
            .ok_or_else(|| "rollback target version is missing".to_string())?;
        let config_matches = observed_config.as_ref() == Some(&target_config);
        let success = verified && config_matches;
        record.verified = success;
        record.state = if success {
            RollbackState::Verified
        } else {
            RollbackState::Failed
        };
        record.observed_config = observed_config;
        record.session_id = session_id;
        let from_status = if success {
            ConfigurationStatus::RolledBack
        } else {
            ConfigurationStatus::RollbackFailed
        };
        if let Some(version) = self
            .versions
            .iter_mut()
            .find(|version| version.version_id == from_version)
        {
            version.status = from_status;
        }
        if success {
            if let Some(version) = self
                .versions
                .iter_mut()
                .find(|version| version.version_id == to_version)
            {
                version.status = ConfigurationStatus::Promoted;
            }
            self.active_version = Some(to_version.clone());
            self.last_rollback_at_unix_ms = crate::profiling::now_unix_ms();
            self.promoted = Some(PromotedContinuousConfig {
                schema_version: OPTIMIZATION_SCHEMA_VERSION,
                experiment_id: format!("rollback-{from_version}"),
                evidence_count: self
                    .versions
                    .iter()
                    .find(|version| version.version_id == to_version)
                    .map(|_| 1)
                    .unwrap_or(0),
                workload_key: self
                    .versions
                    .iter()
                    .find(|version| version.version_id == to_version)
                    .and_then(|version| version.workload_key.clone()),
                max_active: target_config.max_active,
                max_batch_tokens: target_config.max_batch_tokens,
                max_prefill_tokens: target_config.max_prefill_tokens,
                policy: target_config.policy,
                promoted_at_unix_ms: crate::profiling::now_unix_ms(),
                quality_status: "rollback-verified".to_string(),
            });
        }
        Ok(record.clone())
    }
}

fn workload_key_for_summary(
    summary: &ContinuousRunSummary,
    template: &ContinuousWorkloadKey,
) -> Option<ContinuousWorkloadKey> {
    let policy = SchedulerPolicy::parse(&summary.config.policy)?;
    let config = ContinuousConfig {
        policy,
        max_active: summary.config.max_active,
        max_batch_tokens: summary.config.max_batch_tokens,
        max_prefill_tokens_per_iteration: summary.config.max_prefill_tokens,
        ..ContinuousConfig::default()
    };
    Some(ContinuousWorkloadKey::from_config(
        &config,
        template.max_tokens,
        template.prompt_tokens,
        template.arrival_pattern.clone(),
    ))
}

fn detect_regression(
    experiment: &OptimizationExperiment,
    now: Option<u64>,
) -> Option<RegressionSignal> {
    let throughput_delta = delta_bps(
        experiment.baseline.tokens_per_second_median,
        experiment.candidate.tokens_per_second_median,
    );
    if throughput_delta < -500 {
        return Some(RegressionSignal {
            version_id: experiment.experiment_id.clone(),
            metric: "generation.throughput".to_string(),
            expected: experiment.baseline.tokens_per_second_median,
            observed: experiment.candidate.tokens_per_second_median,
            delta_bps: throughput_delta,
            reason: "candidate throughput regressed by more than 5%".to_string(),
            detected_at_unix_ms: now,
        });
    }
    if experiment.baseline.completion_ns_p95.is_some()
        && experiment.candidate.completion_ns_p95.is_some()
    {
        let p95_delta = delta_bps(
            experiment.baseline.completion_ns_p95.unwrap_or(1) as f64,
            experiment.candidate.completion_ns_p95.unwrap_or(1) as f64,
        );
        if p95_delta > 1_000 {
            return Some(RegressionSignal {
                version_id: experiment.experiment_id.clone(),
                metric: "completion.p95".to_string(),
                expected: experiment.baseline.completion_ns_p95.unwrap_or(0) as f64,
                observed: experiment.candidate.completion_ns_p95.unwrap_or(0) as f64,
                delta_bps: p95_delta,
                reason: "candidate p95 completion regressed by more than 10%".to_string(),
                detected_at_unix_ms: now,
            });
        }
    }
    if !experiment.quality.acceptable && experiment.quality.status != "not-evaluated" {
        return Some(RegressionSignal {
            version_id: experiment.experiment_id.clone(),
            metric: "quality".to_string(),
            expected: 1.0,
            observed: 0.0,
            delta_bps: -10_000,
            reason: format!(
                "candidate quality status {}",
                experiment.quality.status
            ),
            detected_at_unix_ms: now,
        });
    }
    None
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


// ---------------------------------------------------------------------------
// R10.6 multi-dimensional optimization, correction, versioning and rollback
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OptimizationParameter {
    MaxPrefillTokens,
    MaxBatchTokens,
    MaxActiveSequences,
}

impl OptimizationParameter {
    pub fn label(self) -> &'static str {
        match self {
            Self::MaxPrefillTokens => "max_prefill_tokens_per_iteration",
            Self::MaxBatchTokens => "max_batch_tokens",
            Self::MaxActiveSequences => "max_active_sequences",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParameterDescriptor {
    pub parameter: OptimizationParameter,
    pub unit: String,
    pub min: u64,
    pub max: u64,
    pub step: u64,
    pub default: u64,
    pub runtime_changeable: bool,
    pub requires_new_session: bool,
    pub reversible: bool,
    pub resource_implication: String,
    pub workload_applicability: String,
    pub evidence_required: u32,
}

pub fn parameter_descriptors(native_batch_limit: u32) -> Vec<ParameterDescriptor> {
    let native_batch = u64::from(native_batch_limit.max(1));
    vec![
        ParameterDescriptor {
            parameter: OptimizationParameter::MaxPrefillTokens,
            unit: "tokens".to_string(),
            min: 1,
            max: native_batch,
            step: 16,
            default: 256.min(native_batch),
            runtime_changeable: true,
            requires_new_session: true,
            reversible: true,
            resource_implication: "changes per-iteration prefill work and latency".to_string(),
            workload_applicability: "long prompts and mixed prefill/decode".to_string(),
            evidence_required: 2,
        },
        ParameterDescriptor {
            parameter: OptimizationParameter::MaxBatchTokens,
            unit: "tokens".to_string(),
            min: 1,
            max: native_batch,
            step: 16,
            default: native_batch,
            runtime_changeable: true,
            requires_new_session: true,
            reversible: true,
            resource_implication: "bounds native batch size and transient compute".to_string(),
            workload_applicability: "multi-request batches".to_string(),
            evidence_required: 2,
        },
        ParameterDescriptor {
            parameter: OptimizationParameter::MaxActiveSequences,
            unit: "sequences".to_string(),
            min: 1,
            max: 32,
            step: 1,
            default: 2,
            runtime_changeable: true,
            requires_new_session: true,
            reversible: true,
            resource_implication: "changes KV/reservation concurrency and fairness".to_string(),
            workload_applicability: "concurrent arrivals".to_string(),
            evidence_required: 2,
        },
    ]
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeConfigValues {
    pub max_active: usize,
    pub max_batch_tokens: u32,
    pub max_prefill_tokens: u32,
    pub policy: String,
}

impl From<&ContinuousConfigSummary> for RuntimeConfigValues {
    fn from(config: &ContinuousConfigSummary) -> Self {
        Self {
            max_active: config.max_active,
            max_batch_tokens: config.max_batch_tokens,
            max_prefill_tokens: config.max_prefill_tokens,
            policy: config.policy.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParameterChange {
    pub parameter: OptimizationParameter,
    pub from: u64,
    pub to: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateProposal {
    pub proposal_id: String,
    pub autonomy: String,
    pub reversible: bool,
    pub requires_new_session: bool,
    pub expected_effects: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptimizationCandidate {
    pub candidate_id: String,
    pub base_version: Option<String>,
    pub changes: Vec<ParameterChange>,
    pub dimensions: usize,
    pub interaction_signature: String,
    pub rationale: String,
    pub proposal: CandidateProposal,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateBudget {
    pub max_candidates: usize,
    pub max_experiments: u32,
    pub max_trials: u32,
}

impl Default for CandidateBudget {
    fn default() -> Self {
        Self {
            max_candidates: 6,
            max_experiments: 4,
            max_trials: 5,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RejectedCandidate {
    pub signature: String,
    pub reason: String,
    pub evidence_epoch: u64,
    pub rejected_at_unix_ms: Option<u64>,
}

pub fn candidate_signature(changes: &[ParameterChange]) -> String {
    let mut parts = changes
        .iter()
        .map(|change| format!("{}:{}", change.parameter.label(), change.to))
        .collect::<Vec<_>>();
    parts.sort();
    parts.join("|")
}

fn candidate_id(signature: &str) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in signature.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("cand-{hash:016x}")
}

fn push_change(
    out: &mut Vec<OptimizationCandidate>,
    base: &RuntimeConfigValues,
    descriptors: &[ParameterDescriptor],
    changes: Vec<ParameterChange>,
    budget: &CandidateBudget,
    rejected: &[RejectedCandidate],
    evidence_epoch: u64,
) {
    if out.len() >= budget.max_candidates || changes.is_empty() {
        return;
    }
    if changes.iter().any(|change| {
        let Some(descriptor) = descriptors
            .iter()
            .find(|descriptor| descriptor.parameter == change.parameter)
        else {
            return true;
        };
        change.to < descriptor.min
            || change.to > descriptor.max
            || change.from == change.to
    }) {
        return;
    }
    let signature = candidate_signature(&changes);
    if out
        .iter()
        .any(|candidate| candidate.interaction_signature == signature)
    {
        return;
    }
    if rejected.iter().any(|rejected| {
        rejected.signature == signature && rejected.evidence_epoch >= evidence_epoch
    }) {
        return;
    }
    let expected = changes
        .iter()
        .map(|change| {
            format!(
                "{} {} -> {} may change throughput, latency or fairness",
                change.parameter.label(),
                change.from,
                change.to
            )
        })
        .collect::<Vec<_>>();
    let interaction = if changes.len() > 1 {
        "explicit multi-dimensional interaction experiment"
    } else {
        "single-dimensional candidate"
    };
    out.push(OptimizationCandidate {
        candidate_id: candidate_id(&signature),
        base_version: None,
        changes,
        dimensions: signature.split('|').count(),
        interaction_signature: signature.clone(),
        rationale: format!(
            "bounded candidate from {}; base active={} batch={} prefill={}",
            interaction, base.max_active, base.max_batch_tokens, base.max_prefill_tokens
        ),
        proposal: CandidateProposal {
            proposal_id: format!("opt-proposal-{signature}"),
            autonomy: "B".to_string(),
            reversible: true,
            requires_new_session: true,
            expected_effects: expected,
        },
    });
}

/// Generate a bounded, deterministic candidate set: single-dimension steps
/// plus pairwise interaction candidates. No Cartesian product is generated.
pub fn generate_candidates(
    base: &RuntimeConfigValues,
    descriptors: &[ParameterDescriptor],
    budget: &CandidateBudget,
    rejected: &[RejectedCandidate],
    evidence_epoch: u64,
) -> Vec<OptimizationCandidate> {
    let mut out = Vec::new();
    let prefill_step = descriptors
        .iter()
        .find(|d| d.parameter == OptimizationParameter::MaxPrefillTokens)
        .map(|d| d.step)
        .unwrap_or(16);
    let batch_step = descriptors
        .iter()
        .find(|d| d.parameter == OptimizationParameter::MaxBatchTokens)
        .map(|d| d.step)
        .unwrap_or(16);
    let prefill_next_up = (u64::from(base.max_prefill_tokens) + prefill_step).min(u64::from(base.max_batch_tokens));
    let prefill_next_down = u64::from(base.max_prefill_tokens).saturating_sub(prefill_step).max(1);
    let batch_next_up = (u64::from(base.max_batch_tokens) + batch_step).min(
        descriptors
            .iter()
            .find(|d| d.parameter == OptimizationParameter::MaxBatchTokens)
            .map(|d| d.max)
            .unwrap_or(u64::from(base.max_batch_tokens)),
    );
    let batch_next_down = u64::from(base.max_batch_tokens).saturating_sub(batch_step).max(1);
    let active_up = (u64::try_from(base.max_active).unwrap_or(u64::MAX) + 1).min(32);
    let active_down = u64::try_from(base.max_active).unwrap_or(1).saturating_sub(1).max(1);

    for (to, from) in [
        (prefill_next_up, u64::from(base.max_prefill_tokens)),
        (prefill_next_down, u64::from(base.max_prefill_tokens)),
    ] {
        push_change(
            &mut out,
            base,
            descriptors,
            vec![ParameterChange {
                parameter: OptimizationParameter::MaxPrefillTokens,
                from,
                to,
            }],
            budget,
            rejected,
            evidence_epoch,
        );
    }
    for (to, from) in [
        (batch_next_up, u64::from(base.max_batch_tokens)),
        (batch_next_down, u64::from(base.max_batch_tokens)),
    ] {
        push_change(
            &mut out,
            base,
            descriptors,
            vec![ParameterChange {
                parameter: OptimizationParameter::MaxBatchTokens,
                from,
                to,
            }],
            budget,
            rejected,
            evidence_epoch,
        );
    }
    for (to, from) in [
        (active_up, u64::try_from(base.max_active).unwrap_or(1)),
        (active_down, u64::try_from(base.max_active).unwrap_or(1)),
    ] {
        push_change(
            &mut out,
            base,
            descriptors,
            vec![ParameterChange {
                parameter: OptimizationParameter::MaxActiveSequences,
                from,
                to,
            }],
            budget,
            rejected,
            evidence_epoch,
        );
    }
    // Pairwise prefill+active interactions in both directions.
    for (prefill_to, active_to) in [
        (prefill_next_up, active_up),
        (prefill_next_down, active_down),
        (prefill_next_up, active_down),
    ] {
        push_change(
            &mut out,
            base,
            descriptors,
            vec![
                ParameterChange {
                    parameter: OptimizationParameter::MaxPrefillTokens,
                    from: u64::from(base.max_prefill_tokens),
                    to: prefill_to,
                },
                ParameterChange {
                    parameter: OptimizationParameter::MaxActiveSequences,
                    from: u64::try_from(base.max_active).unwrap_or(1),
                    to: active_to,
                },
            ],
            budget,
            rejected,
            evidence_epoch,
        );
    }
    // Pairwise prefill+batch interaction.
    push_change(
        &mut out,
        base,
        descriptors,
        vec![
            ParameterChange {
                parameter: OptimizationParameter::MaxPrefillTokens,
                from: u64::from(base.max_prefill_tokens),
                to: prefill_next_up,
            },
            ParameterChange {
                parameter: OptimizationParameter::MaxBatchTokens,
                from: u64::from(base.max_batch_tokens),
                to: batch_next_up,
            },
        ],
        budget,
        rejected,
        evidence_epoch,
    );
    out.truncate(budget.max_candidates);
    out
}


#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PredictionCorrection {
    pub scope: String,
    pub metric: String,
    pub bias_bps: i32,
    pub sample_count: u32,
    pub updated_at_unix_ms: Option<u64>,
}

impl PredictionCorrection {
    pub fn applied_bps(&self) -> i32 {
        if self.sample_count < 3 {
            return 0;
        }
        // Conservative shrinkage: n / (n + 3), capped at +/-25%.
        let shrink = f64::from(self.sample_count) / f64::from(self.sample_count + 3);
        let applied = f64::from(self.bias_bps) * shrink;
        applied.clamp(-2_500.0, 2_500.0) as i32
    }

    pub fn apply(&self, raw: f64) -> f64 {
        if self.applied_bps() == 0 {
            raw
        } else {
            raw * (1.0 + f64::from(self.applied_bps()) / 10_000.0)
        }
    }
}

pub fn correction_scope(metric: &str, changes: &[ParameterChange]) -> String {
    let mut signature = changes
        .iter()
        .map(|change| change.parameter.label().to_string())
        .collect::<Vec<_>>();
    signature.sort();
    format!("{metric}|{}", signature.join("+"))
}

pub fn update_correction(
    existing: Option<&PredictionCorrection>,
    scope: String,
    metric: String,
    predicted: f64,
    observed: f64,
    now: Option<u64>,
) -> PredictionCorrection {
    let residual_bps = if predicted.abs() < f64::EPSILON {
        0
    } else {
        (((observed - predicted) / predicted.abs()) * 10_000.0)
            .clamp(-10_000.0, 10_000.0) as i32
    };
    let (sample_count, bias_bps) = match existing {
        Some(existing) if existing.scope == scope && existing.metric == metric => {
            let n = existing.sample_count.saturating_add(1);
            let total = i64::from(existing.bias_bps) * i64::from(existing.sample_count)
                + i64::from(residual_bps);
            (n, (total / i64::from(n)) as i32)
        }
        _ => (1, residual_bps),
    };
    PredictionCorrection {
        scope,
        metric,
        bias_bps,
        sample_count,
        updated_at_unix_ms: now,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParetoStatus {
    CandidateDominates,
    BaselineDominates,
    Tradeoff,
    Equivalent,
}

impl ParetoStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::CandidateDominates => "candidate-dominates",
            Self::BaselineDominates => "baseline-dominates",
            Self::Tradeoff => "tradeoff",
            Self::Equivalent => "equivalent",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardConstraintResult {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectiveSummary {
    pub hard_constraints: Vec<HardConstraintResult>,
    pub hard_constraints_passed: bool,
    pub pareto: ParetoStatus,
    pub throughput_delta_bps: i32,
    /// Positive means TTFT improved.
    pub ttft_improvement_bps: i32,
    /// Positive means p95 completion improved.
    pub p95_improvement_bps: i32,
    /// Positive means peak logical host reservation fell.
    pub memory_improvement_bps: i32,
    pub tradeoffs: Vec<String>,
}

fn delta_bps(base: f64, candidate: f64) -> i32 {
    if base.abs() < f64::EPSILON {
        0
    } else {
        (((candidate - base) / base.abs()) * 10_000.0).clamp(-100_000.0, 100_000.0) as i32
    }
}

pub fn evaluate_objectives(
    baseline: &ContinuousRunSummary,
    candidate: &ContinuousRunSummary,
    quality: &QualitySummary,
) -> ObjectiveSummary {
    let mut hard = Vec::new();
    hard.push(HardConstraintResult {
        name: "quality".to_string(),
        passed: quality.acceptable,
        detail: quality.status.clone(),
    });
    hard.push(HardConstraintResult {
        name: "comparable-completion".to_string(),
        passed: candidate.completed >= baseline.completed && candidate.failed <= baseline.failed,
        detail: format!(
            "baseline completed={} failed={}; candidate completed={} failed={}",
            baseline.completed, baseline.failed, candidate.completed, candidate.failed
        ),
    });
    let p95_limit = baseline.completion_ns_p95.map(|base| base as f64 * 1.10);
    let p95_passed = match (baseline.completion_ns_p95, candidate.completion_ns_p95, p95_limit) {
        (Some(_), Some(candidate_p95), Some(limit)) => candidate_p95 as f64 <= limit,
        _ => true,
    };
    hard.push(HardConstraintResult {
        name: "p95-latency-bound".to_string(),
        passed: p95_passed,
        detail: "candidate p95 must stay within 10% of baseline".to_string(),
    });
    let memory_limit = baseline.max_host_reserved_bytes.max(1) as f64 * 1.20;
    hard.push(HardConstraintResult {
        name: "memory-bound".to_string(),
        passed: candidate.max_host_reserved_bytes as f64 <= memory_limit,
        detail: format!(
            "baseline peak={} candidate peak={}",
            baseline.max_host_reserved_bytes, candidate.max_host_reserved_bytes
        ),
    });
    let hard_constraints_passed = hard.iter().all(|check| check.passed);
    let throughput_delta_bps = delta_bps(
        baseline.tokens_per_second_median,
        candidate.tokens_per_second_median,
    );
    let ttft_improvement_bps = match (
        baseline.time_to_first_token_ns_median,
        candidate.time_to_first_token_ns_median,
    ) {
        (Some(base), Some(candidate_ttft)) if base > 0 => {
            delta_bps(base as f64, candidate_ttft as f64).saturating_neg()
        }
        _ => 0,
    };
    let p95_improvement_bps = match (baseline.completion_ns_p95, candidate.completion_ns_p95) {
        (Some(base), Some(candidate_p95)) if base > 0 => {
            delta_bps(base as f64, candidate_p95 as f64).saturating_neg()
        }
        _ => 0,
    };
    let memory_improvement_bps = delta_bps(
        baseline.max_host_reserved_bytes.max(1) as f64,
        candidate.max_host_reserved_bytes.max(1) as f64,
    )
    .saturating_neg();
    let candidate_not_worse = throughput_delta_bps >= 0
        && ttft_improvement_bps >= 0
        && p95_improvement_bps >= 0
        && memory_improvement_bps >= 0;
    let candidate_strict = throughput_delta_bps > 0
        || ttft_improvement_bps > 0
        || p95_improvement_bps > 0
        || memory_improvement_bps > 0;
    let baseline_not_worse = throughput_delta_bps <= 0
        && ttft_improvement_bps <= 0
        && p95_improvement_bps <= 0
        && memory_improvement_bps <= 0;
    let baseline_strict = throughput_delta_bps < 0
        || ttft_improvement_bps < 0
        || p95_improvement_bps < 0
        || memory_improvement_bps < 0;
    let pareto = if candidate_not_worse && candidate_strict {
        ParetoStatus::CandidateDominates
    } else if baseline_not_worse && baseline_strict {
        ParetoStatus::BaselineDominates
    } else if throughput_delta_bps == 0
        && ttft_improvement_bps == 0
        && p95_improvement_bps == 0
        && memory_improvement_bps == 0
    {
        ParetoStatus::Equivalent
    } else {
        ParetoStatus::Tradeoff
    };
    let mut tradeoffs = Vec::new();
    if throughput_delta_bps > 0 && ttft_improvement_bps < 0 {
        tradeoffs.push(format!(
            "throughput +{}bps but TTFT -{}bps",
            throughput_delta_bps,
            ttft_improvement_bps.saturating_neg()
        ));
    }
    if throughput_delta_bps > 0 && p95_improvement_bps < 0 {
        tradeoffs.push(format!(
            "throughput +{}bps but p95 -{}bps",
            throughput_delta_bps,
            p95_improvement_bps.saturating_neg()
        ));
    }
    if throughput_delta_bps > 0 && memory_improvement_bps < 0 {
        tradeoffs.push(format!(
            "throughput +{}bps but memory +{}bps",
            throughput_delta_bps,
            memory_improvement_bps.saturating_neg()
        ));
    }
    if throughput_delta_bps > 0 && !quality.acceptable {
        tradeoffs.push("throughput gain vetoed by quality".to_string());
    }
    ObjectiveSummary {
        hard_constraints: hard,
        hard_constraints_passed,
        pareto,
        throughput_delta_bps,
        ttft_improvement_bps,
        p95_improvement_bps,
        memory_improvement_bps,
        tradeoffs,
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComponentExperiment {
    pub name: String,
    pub changes: Vec<ParameterChange>,
    pub summary: ContinuousRunSummary,
    pub quality: QualitySummary,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InteractionResult {
    pub baseline_tps: f64,
    pub prefill_only_tps: f64,
    pub active_only_tps: f64,
    pub combined_tps: f64,
    pub prefill_effect_bps: i32,
    pub active_effect_bps: i32,
    pub combined_effect_bps: i32,
    pub interaction_bps: i32,
    pub detected: bool,
    pub explanation: String,
}

pub fn evaluate_interaction(
    baseline: &ContinuousRunSummary,
    prefill_only: &ContinuousRunSummary,
    active_only: &ContinuousRunSummary,
    combined: &ContinuousRunSummary,
) -> InteractionResult {
    let prefill_effect_bps = delta_bps(
        baseline.tokens_per_second_median,
        prefill_only.tokens_per_second_median,
    );
    let active_effect_bps = delta_bps(
        baseline.tokens_per_second_median,
        active_only.tokens_per_second_median,
    );
    let combined_effect_bps = delta_bps(
        baseline.tokens_per_second_median,
        combined.tokens_per_second_median,
    );
    let interaction_bps = combined_effect_bps - prefill_effect_bps - active_effect_bps;
    let detected = interaction_bps.abs() >= 300;
    InteractionResult {
        baseline_tps: baseline.tokens_per_second_median,
        prefill_only_tps: prefill_only.tokens_per_second_median,
        active_only_tps: active_only.tokens_per_second_median,
        combined_tps: combined.tokens_per_second_median,
        prefill_effect_bps,
        active_effect_bps,
        combined_effect_bps,
        interaction_bps,
        detected,
        explanation: if detected {
            format!(
                "combined effect {}bps differs from additive expectation {}bps by {}bps",
                combined_effect_bps,
                prefill_effect_bps.saturating_add(active_effect_bps),
                interaction_bps
            )
        } else {
            "interaction is within the 3% detection threshold".to_string()
        },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfigurationStatus {
    Baseline,
    Experimenting,
    Validated,
    Promoted,
    Superseded,
    Rejected,
    RollbackPending,
    RolledBack,
    RollbackFailed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VersionedConfiguration {
    pub version_id: String,
    pub parent_version: Option<String>,
    #[serde(default)]
    pub workload_key: Option<ContinuousWorkloadKey>,
    pub config: RuntimeConfigValues,
    pub status: ConfigurationStatus,
    pub experiment_ids: Vec<String>,
    pub quality_status: String,
    pub throughput_tps: Option<f64>,
    pub time_to_first_token_ns: Option<u64>,
    pub completion_ns_p95: Option<u64>,
    pub created_at_unix_ms: Option<u64>,
    pub rationale: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RollbackState {
    Prepared,
    Verified,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RollbackRecord {
    pub schema_version: u32,
    pub from_version: String,
    pub to_version: String,
    pub reason: String,
    pub state: RollbackState,
    pub verified: bool,
    pub observed_config: Option<RuntimeConfigValues>,
    pub session_id: Option<String>,
    pub created_at_unix_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegressionSignal {
    pub version_id: String,
    pub metric: String,
    pub expected: f64,
    pub observed: f64,
    pub delta_bps: i32,
    pub reason: String,
    pub detected_at_unix_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptimizationGuards {
    pub min_experiment_interval_ms: u64,
    pub min_promotion_interval_ms: u64,
    pub min_rollback_interval_ms: u64,
    pub max_rollbacks: usize,
}

impl Default for OptimizationGuards {
    fn default() -> Self {
        Self {
            min_experiment_interval_ms: 0,
            min_promotion_interval_ms: 0,
            min_rollback_interval_ms: 0,
            max_rollbacks: 64,
        }
    }
}


#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredictedInterval {
    pub estimate: f64,
    pub lower: Option<f64>,
    pub upper: Option<f64>,
    pub unit: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizationProposal {
    pub schema_version: u32,
    pub proposal_id: String,
    pub source: String,
    pub workload_key: ContinuousWorkloadKey,
    pub base_version: Option<String>,
    pub candidate_id: String,
    pub candidate_config: RuntimeConfigValues,
    pub changes: Vec<ParameterChange>,
    pub predicted_throughput: Option<PredictedInterval>,
    pub predicted_ttft: Option<PredictedInterval>,
    pub confidence_bps: u16,
    pub evidence_count: u32,
    pub quality_required: bool,
    pub quality_ready: bool,
    pub estimated_host_bytes: u64,
    pub estimated_vram_bytes: u64,
    pub hard_constraints: Vec<String>,
    pub soft_objectives: Vec<String>,
    pub autonomy: String,
    pub reversible: bool,
    pub requires_new_session: bool,
    pub rationale: String,
    pub created_at_unix_ms: Option<u64>,
    pub expires_at_unix_ms: Option<u64>,
}

impl OptimizationProposal {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != OPTIMIZATION_SCHEMA_VERSION {
            return Err(format!(
                "unsupported optimization proposal schema {}",
                self.schema_version
            ));
        }
        if self.proposal_id.trim().is_empty() || self.candidate_id.trim().is_empty() {
            return Err("optimization proposal identity is empty".to_string());
        }
        if self.confidence_bps > 10_000 {
            return Err("optimization proposal confidence exceeds 10000 bps".to_string());
        }
        if self.candidate_config.max_active == 0
            || self.candidate_config.max_batch_tokens == 0
            || self.candidate_config.max_prefill_tokens == 0
        {
            return Err("optimization proposal has a zero configuration bound".to_string());
        }
        if self.estimated_host_bytes == 0 && self.estimated_vram_bytes == 0 {
            return Err("optimization proposal has no resource requirement".to_string());
        }
        Ok(())
    }

    pub fn expected_gain_bps(&self, baseline_tps: f64) -> i32 {
        match self.predicted_throughput.as_ref() {
            Some(interval) if baseline_tps > 0.0 => {
                (((interval.estimate - baseline_tps) / baseline_tps) * 10_000.0)
                    .clamp(-100_000.0, 100_000.0) as i32
            }
            _ => 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptimizationArbitrationSnapshot {
    pub stage: String,
    pub host_budget_bytes: u64,
    pub host_used_bytes: u64,
    pub vram_budget_bytes: u64,
    pub vram_used_bytes: u64,
    pub per_sequence_kv_bytes: u64,
    pub batch_transient_bytes: u64,
    pub current_config: RuntimeConfigValues,
    pub baseline_tokens_per_second: u64,
    pub active_sequences: u32,
    pub promotion_available: bool,
    pub rollback_pending: bool,
    pub quality_ready: bool,
    pub recovery_cooldown: bool,
    pub capability_supported: bool,
    pub min_confidence_bps: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OptimizationVerdict {
    Selected,
    Rejected,
    Abstained,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptimizationDecisionRecord {
    pub proposal_id: String,
    pub verdict: OptimizationVerdict,
    pub reason: String,
    pub expected_gain_bps: i32,
    pub resource_ok: bool,
    pub quality_ok: bool,
    pub confidence_ok: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptimizationConflict {
    pub kind: String,
    pub proposals: Vec<String>,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizationArbitration {
    pub schema_version: u32,
    pub arbitration_id: String,
    pub stage: String,
    pub selected: Option<OptimizationProposal>,
    pub decisions: Vec<OptimizationDecisionRecord>,
    pub conflicts: Vec<OptimizationConflict>,
    pub feasible: bool,
    pub abstained: bool,
    pub explanation: String,
    pub planning_ns: u64,
    pub committed_operations_unchanged: bool,
    pub source: String,
}

impl OptimizationArbitration {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != OPTIMIZATION_SCHEMA_VERSION {
            return Err("unsupported optimization arbitration schema".to_string());
        }
        if self.arbitration_id.trim().is_empty() {
            return Err("optimization arbitration id is empty".to_string());
        }
        if self.selected.is_some() && self.abstained {
            return Err("selected optimization proposal cannot be abstained".to_string());
        }
        Ok(())
    }
}

pub fn arbitrate_optimization_proposals(
    proposals: &[OptimizationProposal],
    snapshot: &OptimizationArbitrationSnapshot,
) -> OptimizationArbitration {
    let started = std::time::Instant::now();
    let arbitration_id = format!(
        "opt-arb-{}",
        crate::profiling::now_unix_ms().unwrap_or(0)
    );
    if proposals.is_empty() {
        return OptimizationArbitration {
            schema_version: OPTIMIZATION_SCHEMA_VERSION,
            arbitration_id,
            stage: snapshot.stage.clone(),
            selected: None,
            decisions: Vec::new(),
            conflicts: Vec::new(),
            feasible: true,
            abstained: true,
            explanation: "no optimization proposal was supplied".to_string(),
            planning_ns: started.elapsed().as_nanos() as u64,
            committed_operations_unchanged: true,
            source: "GEP optimization arbitration".to_string(),
        };
    }
    if snapshot.rollback_pending || !snapshot.capability_supported {
        let reason = if snapshot.rollback_pending {
            "rollback is pending; optimization proposals are deferred"
        } else {
            "optimization capability is unsupported"
        };
        return OptimizationArbitration {
            schema_version: OPTIMIZATION_SCHEMA_VERSION,
            arbitration_id,
            stage: snapshot.stage.clone(),
            selected: None,
            decisions: proposals
                .iter()
                .map(|proposal| OptimizationDecisionRecord {
                    proposal_id: proposal.proposal_id.clone(),
                    verdict: OptimizationVerdict::Rejected,
                    reason: reason.to_string(),
                    expected_gain_bps: 0,
                    resource_ok: false,
                    quality_ok: false,
                    confidence_ok: false,
                })
                .collect(),
            conflicts: vec![OptimizationConflict {
                kind: "safe-boundary".to_string(),
                proposals: proposals
                    .iter()
                    .map(|proposal| proposal.proposal_id.clone())
                    .collect(),
                detail: reason.to_string(),
            }],
            feasible: false,
            abstained: true,
            explanation: reason.to_string(),
            planning_ns: started.elapsed().as_nanos() as u64,
            committed_operations_unchanged: true,
            source: "GEP optimization arbitration".to_string(),
        };
    }
    let mut decisions = Vec::new();
    let mut feasible = Vec::new();
    let mut conflicts = Vec::new();
    for proposal in proposals {
        if proposal.validate().is_err() {
            decisions.push(OptimizationDecisionRecord {
                proposal_id: proposal.proposal_id.clone(),
                verdict: OptimizationVerdict::Rejected,
                reason: "proposal failed validation".to_string(),
                expected_gain_bps: 0,
                resource_ok: false,
                quality_ok: false,
                confidence_ok: false,
            });
            continue;
        }
        let active = proposal.candidate_config.max_active as u64;
        let required_host = snapshot
            .per_sequence_kv_bytes
            .saturating_mul(active)
            .saturating_add(snapshot.batch_transient_bytes);
        let required_vram = proposal.estimated_vram_bytes;
        let host_ok = snapshot
            .host_used_bytes
            .saturating_add(required_host)
            <= snapshot.host_budget_bytes;
        let vram_ok = snapshot
            .vram_used_bytes
            .saturating_add(required_vram)
            <= snapshot.vram_budget_bytes;
        let resource_ok = host_ok && vram_ok;
        let quality_ok = !proposal.quality_required || (snapshot.quality_ready && proposal.quality_ready);
        let confidence_ok = proposal.confidence_bps >= snapshot.min_confidence_bps;
        let expected_gain_bps = proposal.expected_gain_bps(
            snapshot.baseline_tokens_per_second as f64,
        );
        let hard_ok = proposal
            .hard_constraints
            .iter()
            .all(|constraint| !constraint.starts_with("violated:"));
        let promotion_stage_ok = snapshot.stage != "promotion" || snapshot.promotion_available;
        let rejection = if !resource_ok {
            Some(format!(
                "resource infeasible: host required {} of {}; vram required {} of {}",
                required_host, snapshot.host_budget_bytes, required_vram, snapshot.vram_budget_bytes
            ))
        } else if !quality_ok {
            Some("quality evidence is insufficient or failing".to_string())
        } else if !hard_ok {
            Some("a hard constraint is violated".to_string())
        } else if !promotion_stage_ok {
            Some("promotion is not available at this boundary".to_string())
        } else {
            None
        };
        let abstain_confidence = confidence_ok || snapshot.stage != "promotion";
        let verdict = if rejection.is_some() {
            OptimizationVerdict::Rejected
        } else if !abstain_confidence {
            OptimizationVerdict::Abstained
        } else {
            OptimizationVerdict::Selected
        };
        let reason = match verdict {
            OptimizationVerdict::Selected => "feasible at the candidate safe boundary".to_string(),
            OptimizationVerdict::Rejected => rejection.unwrap_or_default(),
            OptimizationVerdict::Abstained => {
                "prediction confidence is below the promotion threshold".to_string()
            }
        };
        let record = OptimizationDecisionRecord {
            proposal_id: proposal.proposal_id.clone(),
            verdict,
            reason,
            expected_gain_bps,
            resource_ok,
            quality_ok,
            confidence_ok,
        };
        if verdict == OptimizationVerdict::Selected {
            feasible.push((proposal.clone(), record.clone()));
        }
        decisions.push(record);
    }
    // Conflict: proposals changing the same parameter to different values.
    for (index, (left, _)) in feasible.iter().enumerate() {
        for (right, _) in feasible.iter().skip(index + 1) {
            for left_change in &left.changes {
                for right_change in &right.changes {
                    if left_change.parameter == right_change.parameter
                        && left_change.to != right_change.to
                    {
                        conflicts.push(OptimizationConflict {
                            kind: "parameter-conflict".to_string(),
                            proposals: vec![left.proposal_id.clone(), right.proposal_id.clone()],
                            detail: format!(
                                "both change {} to different values",
                                left_change.parameter.label()
                            ),
                        });
                    }
                }
            }
        }
    }
    feasible.sort_by(|(left, left_record), (right, right_record)| {
        let left_score = i64::from(left_record.expected_gain_bps)
            * i64::from(left.confidence_bps.max(1));
        let right_score = i64::from(right_record.expected_gain_bps)
            * i64::from(right.confidence_bps.max(1));
        right_score
            .cmp(&left_score)
            .then_with(|| left.proposal_id.cmp(&right.proposal_id))
    });
    let selected = feasible.first().map(|(proposal, _)| proposal.clone());
    let abstained = selected.is_none() && !decisions.is_empty();
    let explanation = match &selected {
        Some(selected) => format!(
            "selected {} with expected gain {}bps and confidence {}bps",
            selected.candidate_id,
            decisions
                .iter()
                .find(|record| record.proposal_id == selected.proposal_id)
                .map(|record| record.expected_gain_bps)
                .unwrap_or(0),
            selected.confidence_bps
        ),
        None => "no optimization proposal satisfied feasibility, quality and confidence gates"
            .to_string(),
    };
    OptimizationArbitration {
        schema_version: OPTIMIZATION_SCHEMA_VERSION,
        arbitration_id,
        stage: snapshot.stage.clone(),
        selected,
        decisions,
        conflicts,
        feasible: !feasible.is_empty(),
        abstained,
        explanation,
        planning_ns: started.elapsed().as_nanos() as u64,
        committed_operations_unchanged: true,
        source: "GEP optimization arbitration".to_string(),
    }
}


#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryPolicy {
    pub schema_version: u32,
    pub policy_id: String,
    pub enabled: bool,
    pub min_observations: u32,
    pub severity_bps: u32,
    pub observation_window_ms: u64,
    pub cooldown_ms: u64,
    pub max_automatic_recoveries: u32,
    pub autonomy: String,
    pub require_confirmation: bool,
    pub allowed_metrics: Vec<String>,
    pub hard_safety_only: bool,
}

impl Default for RecoveryPolicy {
    fn default() -> Self {
        Self {
            schema_version: OPTIMIZATION_SCHEMA_VERSION,
            policy_id: "default-conservative".to_string(),
            enabled: false,
            min_observations: 2,
            severity_bps: 1_000,
            observation_window_ms: 30 * 60 * 1_000,
            cooldown_ms: 15 * 60 * 1_000,
            max_automatic_recoveries: 1,
            autonomy: "C".to_string(),
            require_confirmation: true,
            allowed_metrics: vec![
                "generation.throughput".to_string(),
                "completion.p95".to_string(),
                "time-to-first-token".to_string(),
                "quality".to_string(),
            ],
            hard_safety_only: false,
        }
    }
}

impl RecoveryPolicy {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != OPTIMIZATION_SCHEMA_VERSION {
            return Err("unsupported recovery policy schema".to_string());
        }
        if self.policy_id.trim().is_empty() {
            return Err("recovery policy id is empty".to_string());
        }
        if self.min_observations == 0 || self.severity_bps == 0 || self.severity_bps > 10_000 {
            return Err("recovery policy observation/severity bounds are invalid".to_string());
        }
        if !matches!(self.autonomy.as_str(), "A" | "B" | "C" | "D") {
            return Err("recovery policy autonomy must be A/B/C/D".to_string());
        }
        if self.enabled && self.autonomy == "D" {
            return Err("disabled autonomy cannot enable automatic recovery".to_string());
        }
        Ok(())
    }

    pub fn automatic(&self) -> bool {
        self.enabled
            && !self.require_confirmation
            && matches!(self.autonomy.as_str(), "A" | "B")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecoveryDecision {
    NoSignal,
    BelowThreshold,
    AwaitingObservations,
    RequireConfirmation,
    AutomaticRollback,
    Cooldown,
    NoTarget,
    Infeasible,
    Disabled,
}

impl RecoveryDecision {
    pub fn label(self) -> &'static str {
        match self {
            Self::NoSignal => "no-signal",
            Self::BelowThreshold => "below-threshold",
            Self::AwaitingObservations => "awaiting-observations",
            Self::RequireConfirmation => "require-confirmation",
            Self::AutomaticRollback => "automatic-rollback",
            Self::Cooldown => "cooldown",
            Self::NoTarget => "no-target",
            Self::Infeasible => "infeasible",
            Self::Disabled => "disabled",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecoveryJournalRecord {
    pub schema_version: u32,
    pub recovery_id: String,
    pub version_id: Option<String>,
    pub target_version: Option<String>,
    pub metric: Option<String>,
    pub severity_bps: u32,
    pub observations: u32,
    pub decision: RecoveryDecision,
    pub reason: String,
    pub verified: bool,
    pub observed_config: Option<RuntimeConfigValues>,
    pub session_id: Option<String>,
    #[serde(default)]
    pub gep_arbitration: Option<OptimizationArbitration>,
    pub created_at_unix_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryEvaluation {
    pub decision: RecoveryDecision,
    pub reason: String,
    pub severity_bps: u32,
    pub observations: u32,
    pub active_version: Option<String>,
    pub target_version: Option<String>,
}

pub fn evaluate_recovery(
    policy: &RecoveryPolicy,
    signals: &[RegressionSignal],
    active_version: Option<&str>,
    target_version: Option<&str>,
    cooldown_active: bool,
    recent_recoveries: u32,
    now_ms: u64,
) -> RecoveryEvaluation {
    let Some(active) = active_version else {
        return RecoveryEvaluation {
            decision: RecoveryDecision::NoTarget,
            reason: "no active optimization version".to_string(),
            severity_bps: 0,
            observations: 0,
            active_version: None,
            target_version: target_version.map(|target| target.to_string()),
        };
    };
    if !policy.enabled {
        return RecoveryEvaluation {
            decision: RecoveryDecision::Disabled,
            reason: "automatic recovery is disabled by policy".to_string(),
            severity_bps: 0,
            observations: 0,
            active_version: Some(active.to_string()),
            target_version: target_version.map(|target| target.to_string()),
        };
    }
    let window_start = now_ms.saturating_sub(policy.observation_window_ms);
    let mut matching = signals
        .iter()
        .filter(|signal| signal.version_id == active)
        .filter(|signal| {
            policy
                .allowed_metrics
                .iter()
                .any(|metric| metric == &signal.metric)
        })
        .filter(|signal| {
            signal
                .detected_at_unix_ms
                .map(|at| at >= window_start)
                .unwrap_or(true)
        })
        .collect::<Vec<_>>();
    matching.sort_by(|left, right| {
        right
            .delta_bps
            .abs()
            .cmp(&left.delta_bps.abs())
            .then_with(|| right.metric.cmp(&left.metric))
    });
    if matching.is_empty() {
        return RecoveryEvaluation {
            decision: RecoveryDecision::NoSignal,
            reason: "no eligible regression signal for the active version".to_string(),
            severity_bps: 0,
            observations: 0,
            active_version: Some(active.to_string()),
            target_version: target_version.map(|target| target.to_string()),
        };
    }
    let severity = matching
        .iter()
        .map(|signal| signal.delta_bps.unsigned_abs())
        .max()
        .unwrap_or(0);
    let observations = matching.len() as u32;
    if severity < policy.severity_bps {
        return RecoveryEvaluation {
            decision: RecoveryDecision::BelowThreshold,
            reason: format!(
                "strongest signal {}bps is below policy threshold {}bps",
                severity, policy.severity_bps
            ),
            severity_bps: severity,
            observations,
            active_version: Some(active.to_string()),
            target_version: target_version.map(|target| target.to_string()),
        };
    }
    if observations < policy.min_observations {
        return RecoveryEvaluation {
            decision: RecoveryDecision::AwaitingObservations,
            reason: format!(
                "{} observation(s) of {} required before automatic recovery",
                observations, policy.min_observations
            ),
            severity_bps: severity,
            observations,
            active_version: Some(active.to_string()),
            target_version: target_version.map(|target| target.to_string()),
        };
    }
    if cooldown_active {
        return RecoveryEvaluation {
            decision: RecoveryDecision::Cooldown,
            reason: "recovery cooldown is active".to_string(),
            severity_bps: severity,
            observations,
            active_version: Some(active.to_string()),
            target_version: target_version.map(|target| target.to_string()),
        };
    }
    if recent_recoveries >= policy.max_automatic_recoveries {
        return RecoveryEvaluation {
            decision: RecoveryDecision::Cooldown,
            reason: format!(
                "automatic recovery limit {} reached",
                policy.max_automatic_recoveries
            ),
            severity_bps: severity,
            observations,
            active_version: Some(active.to_string()),
            target_version: target_version.map(|target| target.to_string()),
        };
    }
    let Some(target) = target_version else {
        return RecoveryEvaluation {
            decision: RecoveryDecision::NoTarget,
            reason: "active version has no validated parent".to_string(),
            severity_bps: severity,
            observations,
            active_version: Some(active.to_string()),
            target_version: None,
        };
    };
    if policy.automatic() {
        RecoveryEvaluation {
            decision: RecoveryDecision::AutomaticRollback,
            reason: format!(
                "{} observations with {}bps severity within policy",
                observations, severity
            ),
            severity_bps: severity,
            observations,
            active_version: Some(active.to_string()),
            target_version: Some(target.to_string()),
        }
    } else {
        RecoveryEvaluation {
            decision: RecoveryDecision::RequireConfirmation,
            reason: "policy requires explicit confirmation for recovery".to_string(),
            severity_bps: severity,
            observations,
            active_version: Some(active.to_string()),
            target_version: Some(target.to_string()),
        }
    }
}


#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidationMetricReport {
    pub metric: String,
    pub training_samples: u32,
    pub validation_samples: u32,
    pub abstained: u32,
    pub mae: f64,
    pub mape_bps: u32,
    pub interval_coverage_bps: u32,
    pub corrected_mae: f64,
    pub corrected_mape_bps: u32,
    pub correction_bps: i32,
    pub correction_samples: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredictionValidationReport {
    pub schema_version: u32,
    pub experiments: u32,
    pub training_experiments: u32,
    pub validation_experiments: u32,
    pub leakage_rule: String,
    pub metrics: Vec<ValidationMetricReport>,
    pub limitations: Vec<String>,
}

/// Leakage-resistant chronological validation of persisted prediction history.
/// Earlier experiments form the correction set; later experiments are never
/// used to fit the correction that scores them.
pub fn validate_prediction_history(
    experiments: &[OptimizationExperiment],
) -> PredictionValidationReport {
    let split = experiments.len() / 2;
    let (training, validation) = experiments.split_at(split);
    let mut metrics = std::collections::BTreeMap::<String, (Vec<(f64, f64, Option<f64>, Option<f64>, bool)>, Vec<(f64, f64, Option<f64>, Option<f64>, bool)>)>::new();

    for experiment in training {
        for comparison in &experiment.prediction {
            let Some(predicted) = comparison.predicted else { continue };
            metrics.entry(comparison.metric.clone()).or_default().0.push((
                predicted,
                comparison.observed,
                comparison.lower,
                comparison.upper,
                comparison.abstained,
            ));
        }
    }
    for experiment in validation {
        for comparison in &experiment.prediction {
            let Some(predicted) = comparison.predicted else { continue };
            metrics.entry(comparison.metric.clone()).or_default().1.push((
                predicted,
                comparison.observed,
                comparison.lower,
                comparison.upper,
                comparison.abstained,
            ));
        }
    }
    let mut reports = Vec::new();
    for (metric, (training_pairs, validation_pairs)) in metrics {
        let mut correction: Option<PredictionCorrection> = None;
        for (predicted, observed, _, _, abstained) in &training_pairs {
            if *abstained {
                continue;
            }
            correction = Some(update_correction(
                correction.as_ref(),
                format!("validation|{metric}"),
                metric.clone(),
                *predicted,
                *observed,
                None,
            ));
        }
        let correction_bps = correction.as_ref().map(|value| value.applied_bps()).unwrap_or(0);
        let correction_samples = correction.as_ref().map(|value| value.sample_count).unwrap_or(0);
        let (mut raw_abs, mut corrected_abs, mut raw_rel, mut corrected_rel) = (0.0, 0.0, 0u64, 0u64);
        let (mut covered, mut count, mut abstained, mut corrected_count) = (0u32, 0u32, 0u32, 0u32);
        for (predicted, observed, lower, upper, is_abstained) in &validation_pairs {
            if *is_abstained {
                abstained = abstained.saturating_add(1);
                continue;
            }
            count = count.saturating_add(1);
            let raw_error = (predicted - observed).abs();
            raw_abs += raw_error;
            if observed.abs() > f64::EPSILON {
                raw_rel = raw_rel.saturating_add(
                    ((raw_error / observed.abs()) * 10_000.0).min(f64::from(u32::MAX)) as u64,
                );
            }
            if let (Some(lower), Some(upper)) = (lower, upper) {
                if *observed >= *lower && *observed <= *upper {
                    covered = covered.saturating_add(1);
                }
            }
            if let Some(correction) = correction.as_ref() {
                let corrected = correction.apply(*predicted);
                let error = (corrected - observed).abs();
                corrected_abs += error;
                corrected_count = corrected_count.saturating_add(1);
                if observed.abs() > f64::EPSILON {
                    corrected_rel = corrected_rel.saturating_add(
                        ((error / observed.abs()) * 10_000.0).min(f64::from(u32::MAX)) as u64,
                    );
                }
            }
        }
        let divisor = f64::from(count.max(1));
        reports.push(ValidationMetricReport {
            metric,
            training_samples: training_pairs.len() as u32,
            validation_samples: count,
            abstained,
            mae: raw_abs / divisor,
            mape_bps: if count == 0 { 0 } else { (raw_rel / u64::from(count)) as u32 },
            interval_coverage_bps: covered
                .saturating_mul(10_000)
                .checked_div(count)
                .unwrap_or(0),
            corrected_mae: if corrected_count == 0 {
                0.0
            } else {
                corrected_abs / f64::from(corrected_count)
            },
            corrected_mape_bps: if corrected_count == 0 {
                0
            } else {
                (corrected_rel / u64::from(corrected_count)) as u32
            },
            correction_bps,
            correction_samples,
        });
    }
    PredictionValidationReport {
        schema_version: OPTIMIZATION_SCHEMA_VERSION,
        experiments: experiments.len() as u32,
        training_experiments: training.len() as u32,
        validation_experiments: validation.len() as u32,
        leakage_rule: "chronological split: earlier experiments train, later experiments validate"
            .to_string(),
        metrics: reports,
        limitations: vec![
            "small sample counts limit statistical significance".to_string(),
            "experiments are grouped by persisted order, not randomized".to_string(),
            "interval coverage is reported for the raw prediction interval".to_string(),
        ],
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkloadCompatibilityClass {
    Exact,
    CompatibleFamily,
    WeakSimilarity,
    Incompatible,
    InsufficientEvidence,
}

impl WorkloadCompatibilityClass {
    pub fn label(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::CompatibleFamily => "compatible-family",
            Self::WeakSimilarity => "weak-similarity",
            Self::Incompatible => "incompatible",
            Self::InsufficientEvidence => "insufficient-evidence",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkloadCompatibility {
    pub schema_version: u32,
    pub class: WorkloadCompatibilityClass,
    /// Ranking signal only; it never authorizes transfer by itself.
    pub similarity_bps: u16,
    pub evidence_count: u32,
    pub matched: Vec<String>,
    pub mismatched: Vec<String>,
    pub reasons: Vec<String>,
}

impl WorkloadCompatibility {
    /// Exact scope always permits reuse. Family scope requires both a
    /// compatible-family classification and at least three independent
    /// observations. Weak similarity never permits transfer.
    pub fn transfer_allowed(&self) -> bool {
        match self.class {
            WorkloadCompatibilityClass::Exact => true,
            WorkloadCompatibilityClass::CompatibleFamily => self.evidence_count >= 3,
            _ => false,
        }
    }
}

fn near_ratio(left: u64, right: u64, tolerance_bps: u32) -> bool {
    let left = left.max(1) as f64;
    let right = right.max(1) as f64;
    let ratio = if left > right {
        right / left
    } else {
        left / right
    };
    ratio * 10_000.0 >= f64::from(10_000 - tolerance_bps)
}

pub fn classify_workload_compatibility(
    source: &ContinuousWorkloadKey,
    target: &ContinuousWorkloadKey,
    evidence_count: u32,
) -> WorkloadCompatibility {
    if source.context_key() == target.context_key() {
        return WorkloadCompatibility {
            schema_version: OPTIMIZATION_SCHEMA_VERSION,
            class: WorkloadCompatibilityClass::Exact,
            similarity_bps: 10_000,
            evidence_count,
            matched: vec!["context_key".to_string()],
            mismatched: Vec::new(),
            reasons: vec!["exact workload identity".to_string()],
        };
    }
    let mut matched = Vec::new();
    let mut mismatched = Vec::new();
    let mut check = |name: &str, equal: bool| {
        if equal {
            matched.push(name.to_string());
        } else {
            mismatched.push(name.to_string());
        }
    };
    check("policy", source.policy == target.policy);
    check(
        "arrival_pattern",
        source.arrival_pattern == target.arrival_pattern,
    );
    check("max_active", source.max_active == target.max_active);
    check(
        "max_batch_tokens",
        source.max_batch_tokens == target.max_batch_tokens,
    );
    check(
        "max_prefill_tokens",
        source.max_prefill_tokens == target.max_prefill_tokens,
    );
    check("max_tokens", source.max_tokens == target.max_tokens);
    let prompt_close = near_ratio(source.prompt_tokens, target.prompt_tokens, 2_000);
    check("prompt_tokens_within_20pct", prompt_close);
    let structural = source.policy == target.policy
        && source.arrival_pattern == target.arrival_pattern
        && source.max_active == target.max_active
        && source.max_batch_tokens == target.max_batch_tokens
        && source.max_prefill_tokens == target.max_prefill_tokens
        && source.max_tokens == target.max_tokens
        && prompt_close;
    let class = if structural && evidence_count >= 3 {
        WorkloadCompatibilityClass::CompatibleFamily
    } else if structural {
        WorkloadCompatibilityClass::InsufficientEvidence
    } else if matched.len() >= 3 {
        WorkloadCompatibilityClass::WeakSimilarity
    } else {
        WorkloadCompatibilityClass::Incompatible
    };
    let similarity_bps =
        ((matched.len() * 10_000) / (matched.len() + mismatched.len()).max(1)) as u16;
    WorkloadCompatibility {
        schema_version: OPTIMIZATION_SCHEMA_VERSION,
        class,
        similarity_bps,
        evidence_count,
        matched,
        mismatched,
        reasons: vec![
            format!("classification {}", class.label()),
            "similarity is a ranking signal, not transfer authorization".to_string(),
        ],
    }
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
            candidate_id: "cand-test".to_string(),
            changes: vec![ParameterChange {
                parameter: OptimizationParameter::MaxPrefillTokens,
                from: 256,
                to: 64,
            }],
            objectives: None,
            interaction: None,
            components: Vec::new(),
            gep_plan_ids: Vec::new(),
            gep_arbitrations: Vec::new(),
            optimization_events: Vec::new(),
            optimization_replans: Vec::new(),
            replan_count: 0,
            event_drops: 0,
            config_version: None,
            parent_version: None,
            regression_signal: None,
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
            candidate_id: "cand-round-trip".to_string(),
            changes: Vec::new(),
            objectives: None,
            interaction: None,
            components: Vec::new(),
            gep_plan_ids: Vec::new(),
            gep_arbitrations: Vec::new(),
            optimization_events: Vec::new(),
            optimization_replans: Vec::new(),
            replan_count: 0,
            event_drops: 0,
            config_version: None,
            parent_version: None,
            regression_signal: None,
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

    fn experiment(
        id: &str,
        decision: OptimizationDecision,
        baseline: ContinuousRunSummary,
        candidate: ContinuousRunSummary,
        quality: QualitySummary,
        changes: Vec<ParameterChange>,
    ) -> OptimizationExperiment {
        OptimizationExperiment {
            schema_version: OPTIMIZATION_SCHEMA_VERSION,
            experiment_id: id.to_string(),
            workload_key: ContinuousWorkloadKey::from_config(
                &ContinuousConfig::default(),
                16,
                20,
                "iteration",
            ),
            baseline,
            candidate,
            prediction: Vec::new(),
            quality,
            decision,
            rationale: "test experiment".to_string(),
            candidate_id: format!("cand-{id}"),
            changes,
            objectives: None,
            interaction: None,
            components: Vec::new(),
            gep_plan_ids: vec!["shadow-test".to_string()],
            gep_arbitrations: Vec::new(),
            optimization_events: Vec::new(),
            optimization_replans: Vec::new(),
            replan_count: 2,
            event_drops: 1,
            config_version: None,
            parent_version: None,
            regression_signal: None,
            min_improvement_bps: 500,
            max_latency_regression_bps: 1_000,
            min_trials: 2,
            policy_id: "test".to_string(),
            optimization_overhead_ns: 0,
            created_at_unix_ms: Some(1),
            limitations: Vec::new(),
        }
    }

    #[test]
    fn candidate_generation_is_bounded_and_multi_dimensional() {
        let descriptors = parameter_descriptors(512);
        let base = RuntimeConfigValues {
            max_active: 2,
            max_batch_tokens: 512,
            max_prefill_tokens: 16,
            policy: "balanced".to_string(),
        };
        let candidates = generate_candidates(
            &base,
            &descriptors,
            &CandidateBudget {
                max_candidates: 6,
                max_experiments: 4,
                max_trials: 3,
            },
            &[],
            0,
        );
        assert!(!candidates.is_empty());
        assert!(candidates.len() <= 6);
        assert!(candidates.iter().any(|candidate| candidate.dimensions >= 2));
        let mut signatures = candidates
            .iter()
            .map(|candidate| candidate.interaction_signature.clone())
            .collect::<Vec<_>>();
        signatures.sort();
        signatures.dedup();
        assert_eq!(signatures.len(), candidates.len());
        for candidate in &candidates {
            for change in &candidate.changes {
                assert!(change.to >= 1);
                assert!(change.to <= 32 || change.parameter != OptimizationParameter::MaxActiveSequences);
            }
        }
    }

    #[test]
    fn rejected_candidate_is_suppressed_until_new_evidence() {
        let descriptors = parameter_descriptors(512);
        let base = RuntimeConfigValues {
            max_active: 2,
            max_batch_tokens: 512,
            max_prefill_tokens: 16,
            policy: "balanced".to_string(),
        };
        let candidates = generate_candidates(&base, &descriptors, &CandidateBudget::default(), &[], 0);
        let rejected = candidates
            .iter()
            .map(|candidate| RejectedCandidate {
                signature: candidate.interaction_signature.clone(),
                reason: "failed quality".to_string(),
                evidence_epoch: 5,
                rejected_at_unix_ms: Some(1),
            })
            .collect::<Vec<_>>();
        let suppressed =
            generate_candidates(&base, &descriptors, &CandidateBudget::default(), &rejected, 5);
        assert!(suppressed.iter().all(|candidate| {
            !rejected
                .iter()
                .any(|rejected| rejected.signature == candidate.interaction_signature)
        }));
        let allowed =
            generate_candidates(&base, &descriptors, &CandidateBudget::default(), &rejected, 6);
        assert!(allowed.iter().any(|candidate| {
            rejected
                .iter()
                .any(|rejected| rejected.signature == candidate.interaction_signature)
        }));
    }

    #[test]
    fn prediction_correction_requires_evidence_and_is_bounded() {
        let low = PredictionCorrection {
            scope: "generation.throughput|max_prefill_tokens_per_iteration".to_string(),
            metric: "generation.throughput".to_string(),
            bias_bps: 5_000,
            sample_count: 2,
            updated_at_unix_ms: Some(1),
        };
        assert_eq!(low.applied_bps(), 0);
        assert_eq!(low.apply(100.0), 100.0);
        let corrected = update_correction(
            Some(&PredictionCorrection {
                sample_count: 10,
                bias_bps: -1_000,
                ..low
            }),
            "generation.throughput|max_prefill_tokens_per_iteration".to_string(),
            "generation.throughput".to_string(),
            100.0,
            90.0,
            Some(2),
        );
        assert_eq!(corrected.sample_count, 11);
        assert!(corrected.applied_bps() <= 2_500);
        assert!(corrected.apply(100.0) < 100.0);
    }

    #[test]
    fn objectives_expose_hard_constraints_and_tradeoffs() {
        let baseline = summary(2, 100.0, 50, 2, 0);
        let mut candidate = summary(2, 120.0, 60, 2, 0);
        candidate.completion_ns_p95 = Some(60);
        let objectives = evaluate_objectives(&baseline, &candidate, &quality(true));
        assert!(!objectives.hard_constraints_passed);
        assert_eq!(objectives.pareto, ParetoStatus::Tradeoff);
        assert!(objectives.throughput_delta_bps > 0);
        assert!(objectives.p95_improvement_bps < 0);
        assert!(!objectives.tradeoffs.is_empty());
    }

    #[test]
    fn interaction_is_detected_from_component_effects() {
        let baseline = summary(2, 100.0, 50, 2, 0);
        let prefill = summary(2, 110.0, 50, 2, 0);
        let active = summary(2, 105.0, 50, 2, 0);
        let combined = summary(2, 130.0, 50, 2, 0);
        let interaction = evaluate_interaction(&baseline, &prefill, &active, &combined);
        assert!(interaction.detected);
        assert!(interaction.interaction_bps > 0);
    }

    #[test]
    fn versioned_promotion_and_rollback_restore_the_parent() {
        let mut registry = OptimizationRegistry::default();
        let changes = vec![ParameterChange {
            parameter: OptimizationParameter::MaxPrefillTokens,
            from: 256,
            to: 64,
        }];
        let first = experiment(
            "exp-v1",
            OptimizationDecision::Promote,
            summary(2, 100.0, 50, 2, 0),
            summary(2, 200.0, 50, 2, 0),
            quality(true),
            changes.clone(),
        );
        registry.record(first).unwrap();
        let active = registry.active_version.clone().unwrap();
        assert_eq!(registry.versions.len(), 2);
        let record = registry
            .prepare_rollback("forced rollback test", &OptimizationGuards::default())
            .unwrap();
        let target = registry
            .versions
            .iter()
            .find(|version| version.version_id == record.to_version)
            .unwrap()
            .config
            .clone();
        let completed = registry
            .complete_rollback(&active, true, Some(target), Some("session".to_string()))
            .unwrap();
        assert_eq!(completed.state, RollbackState::Verified);
        assert_eq!(registry.active_version, Some(record.to_version));
        assert_eq!(registry.promoted.as_ref().unwrap().max_prefill_tokens, 64);
    }

    #[test]
    fn promotion_cooldown_is_enforced() {
        let mut registry = OptimizationRegistry::default();
        let guards = OptimizationGuards {
            min_promotion_interval_ms: 60_000,
            ..OptimizationGuards::default()
        };
        let first = experiment(
            "exp-cooldown-1",
            OptimizationDecision::Promote,
            summary(2, 100.0, 50, 2, 0),
            summary(2, 200.0, 50, 2, 0),
            quality(true),
            Vec::new(),
        );
        registry.record_with_guards(first, &guards).unwrap();
        assert!(!registry.can_promote(&guards));
        let second = experiment(
            "exp-cooldown-2",
            OptimizationDecision::Promote,
            summary(2, 100.0, 50, 2, 0),
            summary(2, 210.0, 50, 2, 0),
            quality(true),
            Vec::new(),
        );
        assert!(registry.record_with_guards(second, &guards).is_err());
    }

    #[test]
    fn regression_signal_is_recorded_for_a_worse_candidate() {
        let mut registry = OptimizationRegistry::default();
        let rejected = experiment(
            "exp-regression",
            OptimizationDecision::Reject,
            summary(2, 100.0, 50, 2, 0),
            summary(2, 80.0, 60, 2, 0),
            quality(false),
            Vec::new(),
        );
        registry.record(rejected).unwrap();
        assert!(!registry.regression_signals.is_empty());
        assert!(!registry.rejected_candidates.is_empty());
    }

    fn proposal(id: &str, active: usize, tps: f64) -> OptimizationProposal {
        OptimizationProposal {
            schema_version: OPTIMIZATION_SCHEMA_VERSION,
            proposal_id: id.to_string(),
            source: "test".to_string(),
            workload_key: ContinuousWorkloadKey::from_config(
                &ContinuousConfig::default(),
                16,
                20,
                "iteration",
            ),
            base_version: Some("base".to_string()),
            candidate_id: format!("cand-{id}"),
            candidate_config: RuntimeConfigValues {
                max_active: active,
                max_batch_tokens: 512,
                max_prefill_tokens: 128,
                policy: "balanced".to_string(),
            },
            changes: vec![ParameterChange {
                parameter: OptimizationParameter::MaxActiveSequences,
                from: 2,
                to: active as u64,
            }],
            predicted_throughput: Some(PredictedInterval {
                estimate: tps,
                lower: Some(tps * 0.9),
                upper: Some(tps * 1.1),
                unit: "tokens/s".to_string(),
            }),
            predicted_ttft: None,
            confidence_bps: 8_000,
            evidence_count: 3,
            quality_required: true,
            quality_ready: true,
            estimated_host_bytes: 1_000,
            estimated_vram_bytes: 0,
            hard_constraints: Vec::new(),
            soft_objectives: vec!["throughput".to_string()],
            autonomy: "B".to_string(),
            reversible: true,
            requires_new_session: true,
            rationale: "test proposal".to_string(),
            created_at_unix_ms: Some(1),
            expires_at_unix_ms: None,
        }
    }

    fn snapshot(stage: &str) -> OptimizationArbitrationSnapshot {
        OptimizationArbitrationSnapshot {
            stage: stage.to_string(),
            host_budget_bytes: 1_000_000,
            host_used_bytes: 0,
            vram_budget_bytes: 0,
            vram_used_bytes: 0,
            per_sequence_kv_bytes: 10_000,
            batch_transient_bytes: 10_000,
            current_config: RuntimeConfigValues {
                max_active: 2,
                max_batch_tokens: 512,
                max_prefill_tokens: 16,
                policy: "balanced".to_string(),
            },
            baseline_tokens_per_second: 100,
            active_sequences: 2,
            promotion_available: true,
            rollback_pending: false,
            quality_ready: true,
            recovery_cooldown: false,
            capability_supported: true,
            min_confidence_bps: 3_000,
        }
    }

    #[test]
    fn gep_selects_a_feasible_optimization_proposal_without_applying_it() {
        let arbitration = arbitrate_optimization_proposals(
            &[proposal("a", 3, 130.0)],
            &snapshot("experiment"),
        );
        assert!(arbitration.feasible);
        assert!(!arbitration.abstained);
        assert_eq!(
            arbitration.selected.as_ref().unwrap().proposal_id,
            "a"
        );
        assert!(arbitration.committed_operations_unchanged);
    }

    #[test]
    fn gep_rejects_an_infeasible_or_low_confidence_promotion() {
        let mut constrained = snapshot("experiment");
        constrained.host_budget_bytes = 20_000;
        let arbitration = arbitrate_optimization_proposals(&[proposal("a", 3, 130.0)], &constrained);
        assert!(!arbitration.feasible);
        assert!(arbitration.abstained);
        let mut low = proposal("a", 3, 130.0);
        low.confidence_bps = 1_000;
        let arbitration = arbitrate_optimization_proposals(&[low], &snapshot("promotion"));
        assert!(!arbitration.feasible);
        assert!(arbitration.abstained);
    }

    #[test]
    fn gep_records_parameter_conflicts_and_rollback_boundary() {
        let arbitration = arbitrate_optimization_proposals(
            &[proposal("a", 3, 130.0), proposal("b", 4, 140.0)],
            &snapshot("experiment"),
        );
        assert!(!arbitration.conflicts.is_empty());
        let mut pending = snapshot("experiment");
        pending.rollback_pending = true;
        let arbitration = arbitrate_optimization_proposals(&[proposal("a", 3, 130.0)], &pending);
        assert!(arbitration.abstained);
        assert!(arbitration.committed_operations_unchanged);
    }

    fn recovery_signal(version: &str, metric: &str, delta: i32, at: u64) -> RegressionSignal {
        RegressionSignal {
            version_id: version.to_string(),
            metric: metric.to_string(),
            expected: 100.0,
            observed: 90.0,
            delta_bps: delta,
            reason: "test".to_string(),
            detected_at_unix_ms: Some(at),
        }
    }

    #[test]
    fn recovery_policy_requires_evidence_and_confirmation() {
        let signals = vec![
            recovery_signal("v1", "generation.throughput", -1500, 100),
            recovery_signal("v1", "time-to-first-token", 1800, 110),
        ];
        let mut policy = RecoveryPolicy {
            enabled: true,
            autonomy: "B".to_string(),
            require_confirmation: false,
            min_observations: 2,
            severity_bps: 1_000,
            ..RecoveryPolicy::default()
        };
        let evaluation = evaluate_recovery(
            &policy,
            &signals,
            Some("v1"),
            Some("v0"),
            false,
            0,
            200,
        );
        assert_eq!(
            evaluation.decision,
            RecoveryDecision::AutomaticRollback
        );
        policy.autonomy = "C".to_string();
        policy.require_confirmation = true;
        let evaluation = evaluate_recovery(
            &policy,
            &signals,
            Some("v1"),
            Some("v0"),
            false,
            0,
            200,
        );
        assert_eq!(
            evaluation.decision,
            RecoveryDecision::RequireConfirmation
        );
        let evaluation = evaluate_recovery(
            &policy,
            &signals,
            Some("v1"),
            Some("v0"),
            true,
            0,
            200,
        );
        assert_eq!(evaluation.decision, RecoveryDecision::Cooldown);
        let evaluation = evaluate_recovery(
            &policy,
            &[recovery_signal("v1", "generation.throughput", -500, 100)],
            Some("v1"),
            Some("v0"),
            false,
            0,
            200,
        );
        assert_eq!(evaluation.decision, RecoveryDecision::BelowThreshold);
        let evaluation = evaluate_recovery(
            &policy,
            &signals,
            Some("v1"),
            None,
            false,
            0,
            200,
        );
        assert_eq!(evaluation.decision, RecoveryDecision::NoTarget);
        policy.enabled = false;
        let evaluation = evaluate_recovery(
            &policy,
            &signals,
            Some("v1"),
            Some("v0"),
            false,
            0,
            200,
        );
        assert_eq!(evaluation.decision, RecoveryDecision::Disabled);
    }

    #[test]
    fn prediction_validation_is_chronological_and_correction_helps() {
        let mut experiments = Vec::new();
        for index in 0..6 {
            let mut experiment = experiment(
                &format!("val-{index}"),
                OptimizationDecision::Reject,
                summary(2, 100.0, 50, 2, 0),
                summary(2, 90.0, 50, 2, 0),
                quality(true),
                Vec::new(),
            );
            let prediction = Prediction {
                schema_version: crate::intelligence::predict::PREDICTION_SCHEMA_VERSION,
                metric: PredictionMetric::GenerationTokensPerSecond,
                unit: "tokens/s".to_string(),
                estimate: Some(100.0),
                lower: Some(90.0),
                upper: Some(110.0),
                confidence_bps: 8_000,
                confidence: crate::intelligence::predict::PredictionConfidence::Medium,
                basis: crate::intelligence::predict::PredictionBasis::Empirical,
                evidence_count: 3,
                similarity_bps: 9_000,
                extrapolation: crate::intelligence::predict::ExtrapolationClass::None,
                assumptions: Vec::new(),
                uncertainty_sources: Vec::new(),
                abstained: false,
                abstention: None,
                reasons: Vec::new(),
            };
            experiment.prediction = vec![PredictionComparison::from_prediction(
                &prediction,
                120.0,
            )];
            experiments.push(experiment);
        }
        let report = validate_prediction_history(&experiments);
        assert_eq!(report.training_experiments, 3);
        assert_eq!(report.validation_experiments, 3);
        let metric = report
            .metrics
            .iter()
            .find(|metric| metric.metric == "generation.throughput")
            .unwrap();
        assert_eq!(metric.training_samples, 3);
        assert_eq!(metric.validation_samples, 3);
        assert!(metric.corrected_mape_bps < metric.mape_bps);
    }
    fn compat_key(prompt_tokens: u64, max_tokens: u32) -> ContinuousWorkloadKey {
        ContinuousWorkloadKey::from_config(
            &ContinuousConfig::default(),
            max_tokens,
            prompt_tokens,
            "steady",
        )
    }

    #[test]
    fn compatibility_exact_scope_always_transfers() {
        let key = compat_key(10, 8);
        let compatibility = classify_workload_compatibility(&key, &key, 0);
        assert_eq!(compatibility.class, WorkloadCompatibilityClass::Exact);
        assert!(compatibility.transfer_allowed());
    }

    #[test]
    fn compatibility_family_requires_evidence_and_conservative_ratio() {
        let source = compat_key(10, 8);
        let target = compat_key(11, 8);
        let without_evidence = classify_workload_compatibility(&source, &target, 1);
        assert_eq!(
            without_evidence.class,
            WorkloadCompatibilityClass::InsufficientEvidence
        );
        assert!(!without_evidence.transfer_allowed());
        let with_evidence = classify_workload_compatibility(&source, &target, 3);
        assert_eq!(
            with_evidence.class,
            WorkloadCompatibilityClass::CompatibleFamily
        );
        assert!(with_evidence.transfer_allowed());
    }

    #[test]
    fn compatibility_rejects_materially_different_workloads() {
        let source = compat_key(10, 8);
        let mut target = compat_key(10, 8);
        target.policy = "priority".to_string();
        target.arrival_pattern = "bursty".to_string();
        target.max_active = 8;
        target.max_tokens = 64;
        let compatibility = classify_workload_compatibility(&source, &target, 10);
        assert!(!compatibility.transfer_allowed());
        assert!(matches!(
            compatibility.class,
            WorkloadCompatibilityClass::WeakSimilarity | WorkloadCompatibilityClass::Incompatible
        ));
        assert!(compatibility.similarity_bps < 10_000);
    }
}
