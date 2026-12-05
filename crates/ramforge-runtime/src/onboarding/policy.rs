//! Calibration selection policy.
//!
//! The policy separates "we have exact evidence", "we have compatible
//! evidence", "we can calibrate" and "we cannot/need not calibrate". It never
//! upgrades approximate evidence to exact and never treats an unsupported
//! model as a calibration failure.

use serde::{Deserialize, Serialize};

use crate::intelligence::identity::{
    assess_compatibility_with_hardware, IdentityTier, DEFAULT_MAX_AGE_MS,
};
use crate::intelligence::predict::{PredictionMetric, Predictor};
use crate::profiling::{PerformanceIdentity, PerformanceProfileStore};

use super::adapter::{select_adapter, CalibrationLevel, CalibrationStatus};
use crate::validation::ValidationMode;

use super::model::ModelIntelligence;

pub const ONBOARDING_POLICY_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnboardingBudget {
    /// User-selected validation mode. The default is inspect-only.
    pub mode: ValidationMode,
    pub max_level: CalibrationLevel,
    pub max_experiments: u32,
    pub max_runs_per_experiment: u32,
    pub max_minutes: u32,
    pub max_context_tokens: u32,
    pub allow_calibration: bool,
    pub min_measurement_quality_bps: u16,
    pub freshness_ms: u64,
    pub min_reuse_confidence_bps: u16,
}

impl Default for OnboardingBudget {
    fn default() -> Self {
        Self {
            mode: ValidationMode::None,
            max_level: CalibrationLevel::Microbenchmark,
            max_experiments: 1,
            max_runs_per_experiment: 3,
            max_minutes: 10,
            max_context_tokens: 4_096,
            allow_calibration: true,
            min_measurement_quality_bps: 3_000,
            freshness_ms: DEFAULT_MAX_AGE_MS,
            min_reuse_confidence_bps: 6_000,
        }
    }
}

impl OnboardingBudget {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_experiments == 0 || self.max_experiments > 8 {
            return Err("max experiments must be within 1..=8".to_string());
        }
        if self.max_runs_per_experiment == 0 || self.max_runs_per_experiment > 10 {
            return Err("max runs per experiment must be within 1..=10".to_string());
        }
        if self.max_minutes == 0 {
            return Err("max minutes must be greater than zero".to_string());
        }
        if self.min_reuse_confidence_bps > 10_000 || self.min_measurement_quality_bps > 10_000 {
            return Err("quality/confidence thresholds must be within 0..=10000 bps".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExistingEvidence {
    pub exact_records: u32,
    pub compatible_records: u32,
    pub best_tier: Option<IdentityTier>,
    pub best_similarity_bps: u16,
    pub newest_age_ms: Option<u64>,
    pub stale: bool,
    pub best_measurement_quality_bps: u16,
    pub decode_confidence_bps: u16,
    pub measurement_keys: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnboardingAction {
    ReuseExact,
    ReuseCompatible,
    Calibrate,
    Skip,
    Abstain,
}

impl OnboardingAction {
    pub fn label(self) -> &'static str {
        match self {
            Self::ReuseExact => "reuse-exact",
            Self::ReuseCompatible => "reuse-compatible",
            Self::Calibrate => "calibrate",
            Self::Skip => "skip",
            Self::Abstain => "abstain",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnboardingDecision {
    pub schema_version: u32,
    pub action: OnboardingAction,
    pub level: CalibrationLevel,
    pub adapter_id: Option<String>,
    pub calibration_status: CalibrationStatus,
    pub reason: String,
    pub evidence: ExistingEvidence,
    pub estimated_minutes: u32,
    pub calibration_allowed: bool,
    pub missing_metrics: Vec<PredictionMetric>,
    pub warnings: Vec<String>,
    pub limitations: Vec<String>,
}

fn estimate_minutes(level: CalibrationLevel) -> u32 {
    match level {
        CalibrationLevel::Structural => 0,
        CalibrationLevel::Smoke => 1,
        CalibrationLevel::Microbenchmark => 2,
        CalibrationLevel::Extended => 4,
    }
}

fn collect_evidence(
    model: &ModelIntelligence,
    target: &PerformanceIdentity,
    store: &PerformanceProfileStore,
    budget: &OnboardingBudget,
    now_unix_ms: Option<u64>,
) -> ExistingEvidence {
    let mut exact_records = 0;
    let mut compatible_records = 0;
    let mut best_tier: Option<IdentityTier> = None;
    let mut best_similarity_bps = 0;
    let mut newest_age_ms: Option<u64> = None;
    let mut stale = false;
    let mut best_measurement_quality_bps = 0;
    let mut measurement_keys = Vec::new();

    for record in &store.records {
        if record.identity.model_fingerprint != target.model_fingerprint {
            continue;
        }
        if record.conditions.interrupted {
            continue;
        }
        let assessment = assess_compatibility_with_hardware(
            &record.identity,
            record.captured_at_unix_ms,
            store.hardware_for(&record.identity.hardware_fingerprint),
            target,
            store.hardware_for(&target.hardware_fingerprint),
            now_unix_ms,
            budget.freshness_ms,
        );
        if !assessment.tier.is_usable() {
            continue;
        }
        if assessment.tier == IdentityTier::Exact {
            exact_records += 1;
        }
        compatible_records += 1;
        if best_tier
            .map(|current| assessment.tier < current)
            .unwrap_or(true)
        {
            best_tier = Some(assessment.tier);
        }
        best_similarity_bps = best_similarity_bps.max(assessment.similarity_bps);
        best_measurement_quality_bps =
            best_measurement_quality_bps.max(record.measurement_quality_bps());
        if let Some(age) = assessment.age_ms {
            newest_age_ms = Some(newest_age_ms.map_or(age, |current| current.min(age)));
        }
        stale |= assessment.stale;
        if measurement_keys.len() < 16 {
            measurement_keys.push(record.identity.key());
        }
    }

    let decode_confidence_bps = if let Some(hardware) = store.hardware_profiles.first() {
        Predictor::with_context(store, &model.profile, hardware)
            .predict(target, PredictionMetric::DecodeTokensPerSecond)
            .confidence_bps
    } else {
        Predictor::new(store)
            .predict(target, PredictionMetric::DecodeTokensPerSecond)
            .confidence_bps
    };

    ExistingEvidence {
        exact_records,
        compatible_records,
        best_tier,
        best_similarity_bps,
        newest_age_ms,
        stale,
        best_measurement_quality_bps,
        decode_confidence_bps,
        measurement_keys,
    }
}

/// Decide whether to reuse, calibrate, skip or abstain.
pub fn decide_onboarding(
    model: &ModelIntelligence,
    target: &PerformanceIdentity,
    store: &PerformanceProfileStore,
    budget: &OnboardingBudget,
    now_unix_ms: Option<u64>,
) -> OnboardingDecision {
    let evidence = collect_evidence(model, target, store, budget, now_unix_ms);
    let selection = select_adapter(model, budget.max_level, target.workload.context_tokens);
    let mut warnings = Vec::new();
    let limitations = Vec::new();
    let mut missing_metrics = Vec::new();

    if evidence.exact_records > 0
        && !evidence.stale
        && evidence.best_measurement_quality_bps >= budget.min_measurement_quality_bps
    {
        return OnboardingDecision {
            schema_version: ONBOARDING_POLICY_SCHEMA_VERSION,
            action: OnboardingAction::ReuseExact,
            level: CalibrationLevel::Structural,
            adapter_id: selection.adapter.as_ref().map(|adapter| adapter.id.clone()),
            calibration_status: CalibrationStatus::Completed,
            reason: format!(
                "{} exact measurement(s) match the target identity and are fresh",
                evidence.exact_records
            ),
            evidence,
            estimated_minutes: 0,
            calibration_allowed: false,
            missing_metrics,
            warnings,
            limitations,
        };
    }

    if evidence.compatible_records > 0
        && evidence.decode_confidence_bps >= budget.min_reuse_confidence_bps
        && !evidence.stale
    {
        return OnboardingDecision {
            schema_version: ONBOARDING_POLICY_SCHEMA_VERSION,
            action: OnboardingAction::ReuseCompatible,
            level: CalibrationLevel::Structural,
            adapter_id: selection.adapter.as_ref().map(|adapter| adapter.id.clone()),
            calibration_status: CalibrationStatus::Completed,
            reason: format!(
                "{} compatible measurement(s) at {:?} support reuse with confidence {} bps",
                evidence.compatible_records, evidence.best_tier, evidence.decode_confidence_bps
            ),
            evidence,
            estimated_minutes: 0,
            calibration_allowed: false,
            missing_metrics,
            warnings: vec![
                "reused evidence is compatible, not exact; inspect the compatibility tier"
                    .to_string(),
            ],
            limitations,
        };
    }

    if !budget.mode.includes_calibration() {
        let reason = match budget.mode {
            ValidationMode::None => {
                "validation mode is none; model was inspected but no test or calibration ran"
            }
            ValidationMode::QualityOnly => {
                "validation mode is quality-only; performance calibration was not requested"
            }
            ValidationMode::CalibrationOnly | ValidationMode::Full => {
                "calibration is disabled by policy"
            }
        };
        return OnboardingDecision {
            schema_version: ONBOARDING_POLICY_SCHEMA_VERSION,
            action: if evidence.compatible_records > 0 {
                OnboardingAction::ReuseCompatible
            } else {
                OnboardingAction::Skip
            },
            level: CalibrationLevel::Structural,
            adapter_id: selection.adapter.as_ref().map(|adapter| adapter.id.clone()),
            calibration_status: CalibrationStatus::Skipped,
            reason: reason.to_string(),
            evidence,
            estimated_minutes: 0,
            calibration_allowed: false,
            missing_metrics,
            warnings,
            limitations: vec![
                "no performance measurement was created by this mode".to_string(),
            ],
        };
    }

    if !budget.allow_calibration {
        warnings.push("calibration is disabled by policy".to_string());
        if evidence.compatible_records > 0 {
            return OnboardingDecision {
                schema_version: ONBOARDING_POLICY_SCHEMA_VERSION,
                action: OnboardingAction::ReuseCompatible,
                level: CalibrationLevel::Structural,
                adapter_id: selection.adapter.as_ref().map(|adapter| adapter.id.clone()),
                calibration_status: CalibrationStatus::Skipped,
                reason: "calibration disabled; compatible evidence reused with reduced confidence"
                    .to_string(),
                evidence,
                estimated_minutes: 0,
                calibration_allowed: false,
                missing_metrics,
                warnings,
                limitations,
            };
        }
        return OnboardingDecision {
            schema_version: ONBOARDING_POLICY_SCHEMA_VERSION,
            action: OnboardingAction::Skip,
            level: CalibrationLevel::Structural,
            adapter_id: selection.adapter.as_ref().map(|adapter| adapter.id.clone()),
            calibration_status: CalibrationStatus::Skipped,
            reason: "calibration disabled and no compatible evidence exists".to_string(),
            evidence,
            estimated_minutes: 0,
            calibration_allowed: false,
            missing_metrics,
            warnings,
            limitations: vec!["structural estimates only".to_string()],
        };
    }

    if budget.max_level == CalibrationLevel::Structural {
        return OnboardingDecision {
            schema_version: ONBOARDING_POLICY_SCHEMA_VERSION,
            action: OnboardingAction::Skip,
            level: CalibrationLevel::Structural,
            adapter_id: selection.adapter.as_ref().map(|adapter| adapter.id.clone()),
            calibration_status: CalibrationStatus::Skipped,
            reason: "structural-only budget; no execution".to_string(),
            evidence,
            estimated_minutes: 0,
            calibration_allowed: false,
            missing_metrics,
            warnings,
            limitations: vec!["no performance measurement was requested".to_string()],
        };
    }

    if selection.status != CalibrationStatus::Selected {
        let action = if matches!(
            selection.status,
            CalibrationStatus::NotApplicable | CalibrationStatus::InsufficientInputs
        ) {
            OnboardingAction::Abstain
        } else {
            OnboardingAction::Skip
        };
        if evidence.compatible_records > 0 {
            warnings.push(
                "compatible evidence exists but no adapter can refresh it for this model"
                    .to_string(),
            );
        }
        return OnboardingDecision {
            schema_version: ONBOARDING_POLICY_SCHEMA_VERSION,
            action,
            level: budget.max_level,
            adapter_id: selection.adapter.as_ref().map(|adapter| adapter.id.clone()),
            calibration_status: selection.status,
            reason: selection.reason.clone(),
            evidence,
            estimated_minutes: 0,
            calibration_allowed: false,
            missing_metrics,
            warnings,
            limitations: selection.limitations,
        };
    }

    if evidence.stale {
        warnings.push("existing evidence is stale and should be refreshed".to_string());
    }
    if evidence.compatible_records == 0 {
        missing_metrics.push(PredictionMetric::DecodeTokensPerSecond);
        missing_metrics.push(PredictionMetric::TimeToFirstTokenNs);
    }
    if selection.workload.is_none() {
        return OnboardingDecision {
            schema_version: ONBOARDING_POLICY_SCHEMA_VERSION,
            action: OnboardingAction::Abstain,
            level: budget.max_level,
            adapter_id: selection.adapter.as_ref().map(|adapter| adapter.id.clone()),
            calibration_status: CalibrationStatus::InsufficientInputs,
            reason: "adapter was selected but no valid bounded workload exists".to_string(),
            evidence,
            estimated_minutes: 0,
            calibration_allowed: false,
            missing_metrics,
            warnings,
            limitations: selection.limitations,
        };
    }

    OnboardingDecision {
        schema_version: ONBOARDING_POLICY_SCHEMA_VERSION,
        action: OnboardingAction::Calibrate,
        level: budget.max_level,
        adapter_id: selection.adapter.as_ref().map(|adapter| adapter.id.clone()),
        calibration_status: CalibrationStatus::Selected,
        reason: if evidence.compatible_records == 0 {
            "no compatible measurement exists for this model/hardware/runtime".to_string()
        } else {
            "existing evidence is stale or below the reuse confidence threshold".to_string()
        },
        evidence,
        estimated_minutes: estimate_minutes(budget.max_level),
        calibration_allowed: true,
        missing_metrics,
        warnings,
        limitations: selection.limitations,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_is_bounded() {
        let mut budget = OnboardingBudget::default();
        assert!(budget.validate().is_ok());
        budget.max_experiments = 0;
        assert!(budget.validate().is_err());
    }
}
