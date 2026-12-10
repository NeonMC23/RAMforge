//! Bounded autonomous feedback decisions over real execution reports.
//!
//! The loop is intentionally narrow: it evaluates a baseline and a candidate
//! observation, applies cooldowns/evidence/regression gates, and may apply an
//! already-constructed adaptation bundle through the R10.13 transactional
//! controller. It does not perform unrestricted parameter search.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub const FEEDBACK_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeedbackPolicy {
    pub min_samples: u32,
    pub min_improvement_bps: u32,
    pub max_quality_regression_bps: u32,
    pub max_latency_regression_bps: u32,
    pub cooldown_ms: u64,
    pub max_consecutive_changes: u32,
    pub max_rollbacks: u32,
    pub autonomy: String,
}

impl Default for FeedbackPolicy {
    fn default() -> Self {
        Self {
            min_samples: 2,
            min_improvement_bps: 300,
            max_quality_regression_bps: 500,
            max_latency_regression_bps: 1_500,
            cooldown_ms: 60_000,
            max_consecutive_changes: 3,
            max_rollbacks: 2,
            autonomy: "operator-authorized".to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeedbackState {
    pub schema_version: u32,
    pub last_decision_unix_ms: Option<u64>,
    pub last_change_unix_ms: Option<u64>,
    pub consecutive_changes: u32,
    pub rollbacks: u32,
    pub active_configuration_version: Option<u64>,
    pub status: String,
}

impl Default for FeedbackState {
    fn default() -> Self {
        Self {
            schema_version: FEEDBACK_SCHEMA_VERSION,
            last_decision_unix_ms: None,
            last_change_unix_ms: None,
            consecutive_changes: 0,
            rollbacks: 0,
            active_configuration_version: None,
            status: "idle".to_string(),
        }
    }
}

impl FeedbackState {
    pub fn load(path: &Path) -> Result<Self, String> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
        let state: FeedbackState =
            serde_json::from_slice(&bytes).map_err(|error| format!("feedback state: {error}"))?;
        if state.schema_version != FEEDBACK_SCHEMA_VERSION {
            return Err(format!(
                "unsupported feedback state schema {}",
                state.schema_version
            ));
        }
        Ok(state)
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
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeedbackObservation {
    pub configuration_version: u64,
    pub samples: u32,
    pub failed: u32,
    pub throughput_tokens_per_second: f64,
    pub p95_latency_ms: f64,
    pub quality_bps: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeedbackVerdict {
    Promote,
    Reject,
    Abstain,
    Cooldown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeedbackDecision {
    pub schema_version: u32,
    pub verdict: FeedbackVerdict,
    pub reason: String,
    pub baseline_version: u64,
    pub candidate_version: u64,
    pub improvement_bps: i64,
    pub latency_regression_bps: i64,
    pub autonomy: String,
    pub evaluated_at_unix_ms: u64,
}

pub fn evaluate_feedback(
    baseline: &FeedbackObservation,
    candidate: &FeedbackObservation,
    policy: &FeedbackPolicy,
    state: &FeedbackState,
    now_ms: u64,
) -> FeedbackDecision {
    let improvement_bps = if baseline.throughput_tokens_per_second <= 0.0 {
        0
    } else {
        (((candidate.throughput_tokens_per_second - baseline.throughput_tokens_per_second)
            / baseline.throughput_tokens_per_second)
            * 10_000.0) as i64
    };
    let latency_regression_bps = if baseline.p95_latency_ms <= 0.0 {
        0
    } else {
        (((candidate.p95_latency_ms - baseline.p95_latency_ms) / baseline.p95_latency_ms)
            * 10_000.0) as i64
    };
    let decision = |verdict: FeedbackVerdict, reason: String| FeedbackDecision {
        schema_version: FEEDBACK_SCHEMA_VERSION,
        verdict,
        reason,
        baseline_version: baseline.configuration_version,
        candidate_version: candidate.configuration_version,
        improvement_bps,
        latency_regression_bps,
        autonomy: policy.autonomy.clone(),
        evaluated_at_unix_ms: now_ms,
    };
    if state.rollbacks >= policy.max_rollbacks {
        return decision(
            FeedbackVerdict::Abstain,
            "rollback budget exhausted".to_string(),
        );
    }
    if state.consecutive_changes >= policy.max_consecutive_changes {
        return decision(
            FeedbackVerdict::Abstain,
            "maximum consecutive changes reached".to_string(),
        );
    }
    if let Some(last_change) = state.last_change_unix_ms {
        if now_ms.saturating_sub(last_change) < policy.cooldown_ms {
            return decision(
                FeedbackVerdict::Cooldown,
                format!(
                    "cooldown remaining {} ms",
                    policy.cooldown_ms.saturating_sub(now_ms.saturating_sub(last_change))
                ),
            );
        }
    }
    if baseline.samples.min(candidate.samples) < policy.min_samples {
        return decision(
            FeedbackVerdict::Abstain,
            "insufficient observations".to_string(),
        );
    }
    if candidate.failed > 0 {
        return decision(
            FeedbackVerdict::Reject,
            "candidate execution had failures".to_string(),
        );
    }
    let quality_regression = i64::from(baseline.quality_bps)
        .saturating_sub(i64::from(candidate.quality_bps));
    if quality_regression > i64::from(policy.max_quality_regression_bps) {
        return decision(
            FeedbackVerdict::Reject,
            format!("quality regression {quality_regression} bps"),
        );
    }
    if latency_regression_bps > i64::from(policy.max_latency_regression_bps) {
        return decision(
            FeedbackVerdict::Reject,
            format!("latency regression {latency_regression_bps} bps"),
        );
    }
    if improvement_bps < i64::from(policy.min_improvement_bps) {
        return decision(
            FeedbackVerdict::Reject,
            format!("improvement {improvement_bps} bps below minimum"),
        );
    }
    decision(
        FeedbackVerdict::Promote,
        format!("improvement {improvement_bps} bps with bounded regression"),
    )
}

pub fn record_promotion(state: &mut FeedbackState, now_ms: u64, version: u64) {
    state.last_decision_unix_ms = Some(now_ms);
    state.last_change_unix_ms = Some(now_ms);
    state.consecutive_changes = state.consecutive_changes.saturating_add(1);
    state.active_configuration_version = Some(version);
    state.status = "promoted".to_string();
}

pub fn record_rollback(state: &mut FeedbackState, now_ms: u64) {
    state.last_decision_unix_ms = Some(now_ms);
    state.last_change_unix_ms = Some(now_ms);
    state.rollbacks = state.rollbacks.saturating_add(1);
    state.status = "rollback".to_string();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observation(version: u64, samples: u32, tps: f64, latency: f64, quality: u16) -> FeedbackObservation {
        FeedbackObservation {
            configuration_version: version,
            samples,
            failed: 0,
            throughput_tokens_per_second: tps,
            p95_latency_ms: latency,
            quality_bps: quality,
        }
    }

    #[test]
    fn promotes_bounded_improvement_without_regression() {
        let policy = FeedbackPolicy::default();
        let decision = evaluate_feedback(
            &observation(1, 8, 100.0, 100.0, 10_000),
            &observation(2, 8, 110.0, 101.0, 10_000),
            &policy,
            &FeedbackState::default(),
            1_000_000,
        );
        assert_eq!(decision.verdict, FeedbackVerdict::Promote);
        assert!(decision.improvement_bps >= 300);
    }

    #[test]
    fn rejects_quality_latency_and_failure_regressions() {
        let policy = FeedbackPolicy::default();
        let base = observation(1, 8, 100.0, 100.0, 10_000);
        let quality = evaluate_feedback(
            &base,
            &observation(2, 8, 120.0, 100.0, 9_000),
            &policy,
            &FeedbackState::default(),
            1_000_000,
        );
        assert_eq!(quality.verdict, FeedbackVerdict::Reject);
        let latency = evaluate_feedback(
            &base,
            &observation(2, 8, 120.0, 130.0, 10_000),
            &policy,
            &FeedbackState::default(),
            1_000_000,
        );
        assert_eq!(latency.verdict, FeedbackVerdict::Reject);
        let mut failed = observation(2, 8, 120.0, 100.0, 10_000);
        failed.failed = 1;
        let decision = evaluate_feedback(&base, &failed, &policy, &FeedbackState::default(), 1_000_000);
        assert_eq!(decision.verdict, FeedbackVerdict::Reject);
    }

    #[test]
    fn abstains_without_evidence_and_respects_cooldown() {
        let policy = FeedbackPolicy::default();
        let decision = evaluate_feedback(
            &observation(1, 1, 100.0, 100.0, 10_000),
            &observation(2, 1, 200.0, 100.0, 10_000),
            &policy,
            &FeedbackState::default(),
            1_000_000,
        );
        assert_eq!(decision.verdict, FeedbackVerdict::Abstain);
        let state = FeedbackState {
            last_change_unix_ms: Some(999_000),
            ..FeedbackState::default()
        };
        let decision = evaluate_feedback(
            &observation(1, 8, 100.0, 100.0, 10_000),
            &observation(2, 8, 200.0, 100.0, 10_000),
            &policy,
            &state,
            1_000_000,
        );
        assert_eq!(decision.verdict, FeedbackVerdict::Cooldown);
    }
}
