//! Free-output quality gates.
//!
//! Exact token identity is a strong signal for greedy comparisons but it is not
//! the same as behavioural quality. This module separates exact-output
//! validation from a bounded similarity gate, measures determinism, and makes
//! "not evaluated" an explicit state. It never claims semantic equivalence from
//! a short token match.

use serde::{Deserialize, Serialize};

use crate::benchmark_runner::{BenchmarkReport, BenchmarkRun};

pub const QUALITY_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualityStatus {
    /// The configuration produced identical greedy tokens for every prompt and
    /// every measured run was deterministic.
    ExactValidated,
    /// Outputs differed from the baseline but stayed above the configured
    /// similarity thresholds.
    QualityValidated,
    /// At least one configured threshold failed.
    RegressionDetected,
    /// Too little data, or non-deterministic output, to make a gate decision.
    InsufficientEvidence,
    /// No quality evaluation was requested.
    NotEvaluated,
}

impl QualityStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::ExactValidated => "exact-validated",
            Self::QualityValidated => "quality-validated",
            Self::RegressionDetected => "regression-detected",
            Self::InsufficientEvidence => "insufficient-evidence",
            Self::NotEvaluated => "not-evaluated",
        }
    }

    pub fn is_acceptable(self, allow_similar: bool) -> bool {
        match self {
            Self::ExactValidated => true,
            Self::QualityValidated => allow_similar,
            Self::RegressionDetected | Self::InsufficientEvidence | Self::NotEvaluated => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputSample {
    pub token_ids: Vec<u32>,
    pub text: Option<String>,
    pub stop_reason: String,
}

impl OutputSample {
    pub fn from_run(run: &BenchmarkRun) -> Self {
        Self {
            token_ids: run.output_token_ids.clone(),
            text: run.output_text.clone(),
            stop_reason: run.stop_reason.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutputComparison {
    pub baseline_tokens: u32,
    pub candidate_tokens: u32,
    pub exact_match: bool,
    /// Length of the common token prefix.
    pub common_prefix_tokens: u32,
    /// Exact positional token agreement in basis points, with the shorter
    /// sequence as the denominator.
    pub token_agreement_bps: u32,
    /// Normalised Levenshtein similarity over token IDs in basis points.
    pub token_edit_similarity_bps: u32,
    /// Normalised Levenshtein similarity over text characters in basis points,
    /// when text is available.
    pub text_similarity_bps: Option<u32>,
    pub same_stop_reason: bool,
    pub length_delta: i64,
}

impl OutputComparison {
    pub fn compare(baseline: &OutputSample, candidate: &OutputSample) -> Self {
        let baseline_tokens = baseline.token_ids.len() as u32;
        let candidate_tokens = candidate.token_ids.len() as u32;
        let exact_match = baseline.token_ids == candidate.token_ids;
        let common_prefix_tokens = baseline
            .token_ids
            .iter()
            .zip(&candidate.token_ids)
            .take_while(|(left, right)| left == right)
            .count() as u32;
        let shared = baseline_tokens.min(candidate_tokens);
        let agreements = baseline
            .token_ids
            .iter()
            .zip(&candidate.token_ids)
            .filter(|(left, right)| left == right)
            .count() as u32;
        let token_agreement_bps = if shared == 0 {
            if exact_match {
                10_000
            } else {
                0
            }
        } else {
            ((f64::from(agreements) / f64::from(shared)) * 10_000.0)
                .round()
                .clamp(0.0, 10_000.0) as u32
        };
        let token_distance = levenshtein(&baseline.token_ids, &candidate.token_ids);
        let token_denominator = baseline_tokens.max(candidate_tokens).max(1);
        let token_edit_similarity_bps =
            ((1.0 - (token_distance as f64 / f64::from(token_denominator))) * 10_000.0)
                .round()
                .clamp(0.0, 10_000.0) as u32;
        let text_similarity_bps = match (baseline.text.as_ref(), candidate.text.as_ref()) {
            (Some(baseline), Some(candidate)) => {
                let baseline: Vec<char> = baseline.chars().take(4_096).collect();
                let candidate: Vec<char> = candidate.chars().take(4_096).collect();
                let distance = levenshtein(&baseline, &candidate);
                let denominator = baseline.len().max(candidate.len()).max(1);
                Some(
                    ((1.0 - (distance as f64 / denominator as f64)) * 10_000.0)
                        .round()
                        .clamp(0.0, 10_000.0) as u32,
                )
            }
            _ => None,
        };
        Self {
            baseline_tokens,
            candidate_tokens,
            exact_match,
            common_prefix_tokens,
            token_agreement_bps,
            token_edit_similarity_bps,
            text_similarity_bps,
            same_stop_reason: baseline.stop_reason == candidate.stop_reason,
            length_delta: i64::from(candidate_tokens) - i64::from(baseline_tokens),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QualityGateConfig {
    pub require_exact: bool,
    pub min_prompts: u32,
    pub min_token_agreement_bps: u32,
    pub min_token_edit_similarity_bps: u32,
    pub min_text_similarity_bps: u32,
    pub require_deterministic: bool,
    pub require_stop_reason_match: bool,
    pub max_length_delta_ratio_bps: u32,
}

impl Default for QualityGateConfig {
    fn default() -> Self {
        Self {
            require_exact: false,
            min_prompts: 1,
            min_token_agreement_bps: 8_500,
            min_token_edit_similarity_bps: 8_500,
            min_text_similarity_bps: 8_500,
            require_deterministic: true,
            require_stop_reason_match: false,
            max_length_delta_ratio_bps: 2_000,
        }
    }
}

impl QualityGateConfig {
    pub fn strict() -> Self {
        Self {
            require_exact: true,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.min_token_agreement_bps > 10_000
            || self.min_token_edit_similarity_bps > 10_000
            || self.min_text_similarity_bps > 10_000
            || self.max_length_delta_ratio_bps > 10_000
        {
            return Err("quality thresholds must be within 0..=10000 basis points".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualityReport {
    pub schema_version: u32,
    pub status: QualityStatus,
    pub prompts: u32,
    pub exact_matches: u32,
    pub baseline_deterministic: bool,
    pub candidate_deterministic: bool,
    pub mean_token_agreement_bps: u32,
    pub mean_token_edit_similarity_bps: u32,
    pub mean_text_similarity_bps: Option<u32>,
    pub worst_token_edit_similarity_bps: u32,
    pub stop_reason_matches: u32,
    pub max_abs_length_delta: u32,
    pub config: QualityGateConfig,
    pub comparisons: Vec<OutputComparison>,
    pub reasons: Vec<String>,
    pub limitations: Vec<String>,
}

impl QualityReport {
    pub fn not_evaluated() -> Self {
        Self {
            schema_version: QUALITY_SCHEMA_VERSION,
            status: QualityStatus::NotEvaluated,
            prompts: 0,
            exact_matches: 0,
            baseline_deterministic: false,
            candidate_deterministic: false,
            mean_token_agreement_bps: 0,
            mean_token_edit_similarity_bps: 0,
            mean_text_similarity_bps: None,
            worst_token_edit_similarity_bps: 0,
            stop_reason_matches: 0,
            max_abs_length_delta: 0,
            config: QualityGateConfig::default(),
            comparisons: Vec::new(),
            reasons: vec!["quality was not evaluated".to_string()],
            limitations: Vec::new(),
        }
    }

    pub fn is_acceptable(&self, allow_similar: bool) -> bool {
        self.status.is_acceptable(allow_similar)
    }
}

/// Evaluate free-running outputs. Baseline and candidate are matched by
/// position; each side must contain at least one run. Determinism is measured
/// within each side, not assumed.
pub fn evaluate_quality(
    baseline: &[OutputSample],
    candidate: &[OutputSample],
    config: &QualityGateConfig,
) -> QualityReport {
    let mut reasons = Vec::new();
    if baseline.is_empty() || candidate.is_empty() {
        let mut report = QualityReport::not_evaluated();
        report.config = config.clone();
        report.reasons = vec!["baseline or candidate has no generated output".to_string()];
        return report;
    }
    let prompts = baseline.len().min(candidate.len()) as u32;
    let baseline_deterministic = all_identical(baseline);
    let candidate_deterministic = all_identical(candidate);
    if config.require_deterministic && (!baseline_deterministic || !candidate_deterministic) {
        reasons.push(
            "repeated greedy runs produced different tokens; exact gating is unsafe".to_string(),
        );
    }
    let mut comparisons = Vec::new();
    for (baseline, candidate) in baseline.iter().zip(candidate.iter()) {
        comparisons.push(OutputComparison::compare(baseline, candidate));
    }

    let mean_token_agreement_bps = mean_u32(
        comparisons
            .iter()
            .map(|comparison| comparison.token_agreement_bps),
    );
    let mean_token_edit_similarity_bps = mean_u32(
        comparisons
            .iter()
            .map(|comparison| comparison.token_edit_similarity_bps),
    );
    let text_values: Vec<u32> = comparisons
        .iter()
        .filter_map(|comparison| comparison.text_similarity_bps)
        .collect();
    let mean_text_similarity_bps = if text_values.is_empty() {
        None
    } else {
        Some(mean_u32(text_values.iter().copied()))
    };
    let worst_token_edit_similarity_bps = comparisons
        .iter()
        .map(|comparison| comparison.token_edit_similarity_bps)
        .min()
        .unwrap_or(0);
    let exact_matches = comparisons
        .iter()
        .filter(|comparison| comparison.exact_match)
        .count() as u32;
    let stop_reason_matches = comparisons
        .iter()
        .filter(|comparison| comparison.same_stop_reason)
        .count() as u32;
    let max_abs_length_delta = comparisons
        .iter()
        .map(|comparison| comparison.length_delta.unsigned_abs() as u32)
        .max()
        .unwrap_or(0);

    let insufficient = prompts < config.min_prompts
        || (config.require_deterministic && (!baseline_deterministic || !candidate_deterministic));
    let exact = exact_matches == prompts;
    let length_limit = max_abs_length_delta.saturating_mul(10_000)
        <= config.max_length_delta_ratio_bps.saturating_mul(
            comparisons
                .iter()
                .map(|c| c.baseline_tokens)
                .max()
                .unwrap_or(1),
        );
    let similarity_ok = mean_token_agreement_bps >= config.min_token_agreement_bps
        && mean_token_edit_similarity_bps >= config.min_token_edit_similarity_bps
        && mean_text_similarity_bps
            .map(|value| value >= config.min_text_similarity_bps)
            .unwrap_or(true)
        && length_limit
        && (!config.require_stop_reason_match || stop_reason_matches == prompts);
    let status = if insufficient {
        QualityStatus::InsufficientEvidence
    } else if exact {
        QualityStatus::ExactValidated
    } else if config.require_exact {
        reasons.push("exact token identity was required but outputs differed".to_string());
        QualityStatus::RegressionDetected
    } else if similarity_ok {
        QualityStatus::QualityValidated
    } else {
        reasons.push("one or more free-output similarity thresholds failed".to_string());
        QualityStatus::RegressionDetected
    };

    let mut limitations = vec![
        "exact token identity is not behavioural equivalence".to_string(),
        "similarity is lexical; semantic equivalence is not measured".to_string(),
    ];
    if mean_text_similarity_bps.is_none() {
        limitations
            .push("generated text was not retained; text similarity is unavailable".to_string());
    }
    if !baseline_deterministic || !candidate_deterministic {
        limitations.push("non-deterministic repeated runs are reported, not hidden".to_string());
    }

    QualityReport {
        schema_version: QUALITY_SCHEMA_VERSION,
        status,
        prompts,
        exact_matches,
        baseline_deterministic,
        candidate_deterministic,
        mean_token_agreement_bps,
        mean_token_edit_similarity_bps,
        mean_text_similarity_bps,
        worst_token_edit_similarity_bps,
        stop_reason_matches,
        max_abs_length_delta,
        config: config.clone(),
        comparisons,
        reasons,
        limitations,
    }
}

/// Evaluate several independent prompt groups while preserving per-prompt
/// determinism. Repeated greedy runs of the same prompt must match; different
/// prompts are expected to produce different tokens and must not make the
/// whole comparison look non-deterministic.
pub fn evaluate_quality_groups(
    baseline_groups: &[Vec<OutputSample>],
    candidate_groups: &[Vec<OutputSample>],
    config: &QualityGateConfig,
) -> QualityReport {
    if baseline_groups.is_empty()
        || candidate_groups.is_empty()
        || baseline_groups.len() != candidate_groups.len()
    {
        let mut report = QualityReport::not_evaluated();
        report.config = config.clone();
        report.reasons = vec![
            "grouped quality requires the same non-zero number of baseline and candidate prompt groups"
                .to_string(),
        ];
        return report;
    }
    let mut reports = Vec::new();
    for (baseline, candidate) in baseline_groups.iter().zip(candidate_groups) {
        reports.push(evaluate_quality(baseline, candidate, config));
    }
    let status = if reports
        .iter()
        .any(|report| report.status == QualityStatus::InsufficientEvidence)
    {
        QualityStatus::InsufficientEvidence
    } else if reports
        .iter()
        .any(|report| report.status == QualityStatus::RegressionDetected)
    {
        QualityStatus::RegressionDetected
    } else if reports
        .iter()
        .all(|report| report.status == QualityStatus::ExactValidated)
    {
        QualityStatus::ExactValidated
    } else if reports.iter().all(|report| {
        matches!(
            report.status,
            QualityStatus::ExactValidated | QualityStatus::QualityValidated
        )
    }) {
        QualityStatus::QualityValidated
    } else {
        QualityStatus::InsufficientEvidence
    };
    let comparisons = reports
        .iter()
        .flat_map(|report| report.comparisons.iter().cloned())
        .collect::<Vec<_>>();
    let prompts = reports.iter().map(|report| report.prompts).sum();
    let exact_matches = reports.iter().map(|report| report.exact_matches).sum();
    let baseline_deterministic = reports.iter().all(|report| report.baseline_deterministic);
    let candidate_deterministic = reports.iter().all(|report| report.candidate_deterministic);
    let mean = |values: Vec<u32>| -> u32 {
        if values.is_empty() {
            0
        } else {
            (values.iter().map(|value| u64::from(*value)).sum::<u64>() / values.len() as u64) as u32
        }
    };
    let mean_token_agreement_bps = mean(
        comparisons
            .iter()
            .map(|comparison| comparison.token_agreement_bps)
            .collect(),
    );
    let mean_token_edit_similarity_bps = mean(
        comparisons
            .iter()
            .map(|comparison| comparison.token_edit_similarity_bps)
            .collect(),
    );
    let text_values = comparisons
        .iter()
        .filter_map(|comparison| comparison.text_similarity_bps)
        .collect::<Vec<_>>();
    let mean_text_similarity_bps = if text_values.is_empty() {
        None
    } else {
        Some(mean(text_values))
    };
    let worst_token_edit_similarity_bps = comparisons
        .iter()
        .map(|comparison| comparison.token_edit_similarity_bps)
        .min()
        .unwrap_or(0);
    let stop_reason_matches = reports.iter().map(|report| report.stop_reason_matches).sum();
    let max_abs_length_delta = reports
        .iter()
        .map(|report| report.max_abs_length_delta)
        .max()
        .unwrap_or(0);
    let mut reasons = Vec::new();
    let mut limitations = Vec::new();
    for report in &reports {
        for reason in &report.reasons {
            if !reasons.contains(reason) {
                reasons.push(reason.clone());
            }
        }
        for limitation in &report.limitations {
            if !limitations.contains(limitation) {
                limitations.push(limitation.clone());
            }
        }
    }
    QualityReport {
        schema_version: QUALITY_SCHEMA_VERSION,
        status,
        prompts,
        exact_matches,
        baseline_deterministic,
        candidate_deterministic,
        mean_token_agreement_bps,
        mean_token_edit_similarity_bps,
        mean_text_similarity_bps,
        worst_token_edit_similarity_bps,
        stop_reason_matches,
        max_abs_length_delta,
        config: config.clone(),
        comparisons,
        reasons,
        limitations,
    }
}

fn all_identical(samples: &[OutputSample]) -> bool {
    samples
        .windows(2)
        .all(|pair| pair[0].token_ids == pair[1].token_ids)
}

fn mean_u32(values: impl Iterator<Item = u32>) -> u32 {
    let mut count = 0u32;
    let mut total = 0u64;
    for value in values {
        count += 1;
        total += u64::from(value);
    }
    if count == 0 {
        0
    } else {
        (total / u64::from(count)).min(10_000) as u32
    }
}

fn levenshtein<T: PartialEq>(left: &[T], right: &[T]) -> usize {
    if left.is_empty() {
        return right.len();
    }
    if right.is_empty() {
        return left.len();
    }
    let mut previous: Vec<usize> = (0..=right.len()).collect();
    let mut current = vec![0usize; right.len() + 1];
    for (left_index, left_item) in left.iter().enumerate() {
        current[0] = left_index + 1;
        for (right_index, right_item) in right.iter().enumerate() {
            let substitution = previous[right_index] + usize::from(left_item != right_item);
            let insertion = current[right_index] + 1;
            let deletion = previous[right_index + 1] + 1;
            current[right_index + 1] = substitution.min(insertion).min(deletion);
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[right.len()]
}

/// Convenience: extract the last measured run from each benchmark as the
/// representative output, after checking cross-run determinism separately.
pub fn samples_from_report(report: &BenchmarkReport) -> Vec<OutputSample> {
    report
        .runs_detail
        .last()
        .map(|run| vec![OutputSample::from_run(run)])
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(tokens: &[u32]) -> OutputSample {
        OutputSample {
            token_ids: tokens.to_vec(),
            text: None,
            stop_reason: "max_tokens".to_string(),
        }
    }

    #[test]
    fn identical_outputs_are_exact_validated() {
        let baseline = vec![sample(&[1, 2, 3])];
        let candidate = vec![sample(&[1, 2, 3])];
        let report = evaluate_quality(&baseline, &candidate, &QualityGateConfig::default());
        assert_eq!(report.status, QualityStatus::ExactValidated);
        assert_eq!(report.comparisons[0].token_agreement_bps, 10_000);
        assert_eq!(report.comparisons[0].token_edit_similarity_bps, 10_000);
    }

    #[test]
    fn strict_gate_rejects_similar_but_different_output() {
        let baseline = vec![sample(&[1, 2, 3, 4, 5])];
        let candidate = vec![sample(&[1, 2, 3, 4, 6])];
        let report = evaluate_quality(&baseline, &candidate, &QualityGateConfig::strict());
        assert_eq!(report.status, QualityStatus::RegressionDetected);
        assert!(report.mean_token_agreement_bps < 10_000);
    }

    #[test]
    fn similar_output_passes_default_gate() {
        let baseline = vec![sample(&[1, 2, 3, 4, 5, 6, 7, 8])];
        let candidate = vec![sample(&[1, 2, 3, 4, 5, 6, 7, 9])];
        let report = evaluate_quality(&baseline, &candidate, &QualityGateConfig::default());
        // 7/8 positions and one substitution in eight tokens stays above 9000.
        assert_eq!(report.status, QualityStatus::QualityValidated);
    }

    #[test]
    fn non_deterministic_runs_are_insufficient_evidence() {
        let baseline = vec![sample(&[1, 2, 3]), sample(&[1, 2, 4])];
        let candidate = vec![sample(&[1, 2, 3]), sample(&[1, 2, 3])];
        let report = evaluate_quality(&baseline, &candidate, &QualityGateConfig::default());
        assert_eq!(report.status, QualityStatus::InsufficientEvidence);
        assert!(!report.baseline_deterministic);
    }

    #[test]
    fn empty_output_is_not_evaluated() {
        let report = evaluate_quality(&[], &[], &QualityGateConfig::default());
        assert_eq!(report.status, QualityStatus::NotEvaluated);
    }

    #[test]
    fn token_edit_similarity_handles_length_changes() {
        let comparison = OutputComparison::compare(&sample(&[1, 2, 3, 4]), &sample(&[1, 2, 3]));
        assert_eq!(comparison.length_delta, -1);
        assert!(comparison.token_edit_similarity_bps > 7_000);
    }

    #[test]
    fn grouped_evaluation_preserves_per_prompt_determinism() {
        let first = sample(&[1, 2, 3]);
        let second = sample(&[9, 8, 7]);
        let report = evaluate_quality_groups(
            &[
                vec![first.clone(), first.clone()],
                vec![second.clone(), second.clone()],
            ],
            &[vec![first.clone(), first], vec![second.clone(), second]],
            &QualityGateConfig::default(),
        );
        assert_eq!(report.status, QualityStatus::ExactValidated);
        assert!(report.baseline_deterministic);
        assert!(report.candidate_deterministic);
        assert_eq!(report.prompts, 4);
    }

    #[test]
    fn grouped_evaluation_combines_exact_and_similar_groups() {
        let exact = sample(&[1, 2, 3]);
        let baseline = sample(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let candidate = sample(&[1, 2, 3, 4, 5, 6, 7, 9]);
        let report = evaluate_quality_groups(
            &[vec![exact.clone()], vec![baseline]],
            &[vec![exact], vec![candidate]],
            &QualityGateConfig::default(),
        );
        assert_eq!(report.status, QualityStatus::QualityValidated);
    }
}
