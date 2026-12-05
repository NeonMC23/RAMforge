//! Execution observation, prediction comparison and evidence promotion.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::benchmark_runner::BenchmarkReport;
use crate::intelligence::predict::{Prediction, PredictionMetric};
use crate::memory_intel::MemorySnapshot;
use crate::validation::QualityEvidenceStatus;

use super::config::ExecutableConfiguration;
use super::reconcile::{ReconcileStatus, ReconciliationReport};

pub const OBSERVATION_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionObservation {
    pub schema_version: u32,
    pub load_ns: u64,
    pub context_create_ns: u64,
    pub prompt_tokens_per_second: Option<f64>,
    pub decode_tokens_per_second: Option<f64>,
    pub generation_tokens_per_second: f64,
    pub time_to_first_token_ns: Option<u64>,
    pub total_generation_ns: u64,
    pub generated_tokens: u64,
    pub stop_reason: String,
    pub process_pss_bytes: Option<u64>,
    pub device_memory_bytes: Option<u64>,
    pub memory_snapshot_id: Option<String>,
    pub sampled_at_unix_ms: Option<u64>,
}

impl ExecutionObservation {
    pub fn from_report(report: &BenchmarkReport, snapshot: Option<&MemorySnapshot>) -> Self {
        let last = report.runs_detail.last();
        ExecutionObservation {
            schema_version: OBSERVATION_SCHEMA_VERSION,
            load_ns: report.model_load_ns,
            context_create_ns: report.median_context_create_ns,
            prompt_tokens_per_second: report.median_prompt_tokens_per_second,
            decode_tokens_per_second: report.median_decode_tokens_per_second,
            generation_tokens_per_second: report.median_generation_tokens_per_second,
            time_to_first_token_ns: report.median_time_to_first_token_ns,
            total_generation_ns: last.map(|run| run.generation_ns).unwrap_or(0),
            generated_tokens: last.map(|run| run.generated_tokens).unwrap_or(0),
            stop_reason: last.map(|run| run.stop_reason.clone()).unwrap_or_default(),
            process_pss_bytes: snapshot
                .and_then(|snapshot| snapshot.process_pss_bytes)
                .or_else(|| last.and_then(|run| run.pss_bytes)),
            device_memory_bytes: snapshot.map(|snapshot| {
                snapshot
                    .components
                    .iter()
                    .filter(|component| {
                        component.tier == crate::memory_intel::MemoryTier::DeviceVram
                    })
                    .fold(0u64, |total, component| {
                        total.saturating_add(component.bytes)
                    })
            }),
            memory_snapshot_id: snapshot.map(|snapshot| snapshot.snapshot_id.clone()),
            sampled_at_unix_ms: crate::profiling::now_unix_ms(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComparisonStatus {
    Compared,
    NoPrediction,
    NoActual,
    Abstained,
    OutOfInterval,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricComparison {
    pub metric: PredictionMetric,
    pub predicted: Option<f64>,
    pub lower: Option<f64>,
    pub upper: Option<f64>,
    pub confidence_bps: u16,
    pub actual: Option<f64>,
    pub absolute_error: Option<f64>,
    pub relative_error_bps: Option<i64>,
    pub inside_interval: Option<bool>,
    pub status: ComparisonStatus,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredictionOutcome {
    pub schema_version: u32,
    pub metrics: Vec<MetricComparison>,
    pub notes: Vec<String>,
}

fn actual_for(
    metric: PredictionMetric,
    report: &BenchmarkReport,
    snapshot: Option<&MemorySnapshot>,
) -> Option<f64> {
    match metric {
        PredictionMetric::DecodeTokensPerSecond => report.median_decode_tokens_per_second,
        PredictionMetric::PrefillTokensPerSecond => report.median_prompt_tokens_per_second,
        PredictionMetric::GenerationTokensPerSecond => {
            Some(report.median_generation_tokens_per_second)
        }
        PredictionMetric::TimeToFirstTokenNs => report
            .median_time_to_first_token_ns
            .map(|value| value as f64),
        PredictionMetric::GenerationLatencyNs => report
            .runs_detail
            .last()
            .map(|run| run.generation_ns as f64),
        PredictionMetric::PeakRamBytes => snapshot
            .and_then(|snapshot| snapshot.process_pss_bytes)
            .or_else(|| report.runs_detail.last().and_then(|run| run.pss_bytes))
            .map(|value| value as f64),
        PredictionMetric::PeakVramBytes => snapshot.map(|snapshot| {
            snapshot
                .components
                .iter()
                .filter(|component| component.tier == crate::memory_intel::MemoryTier::DeviceVram)
                .fold(0u64, |total, component| {
                    total.saturating_add(component.bytes)
                }) as f64
        }),
        PredictionMetric::Feasibility | PredictionMetric::MemoryHeadroomBytes => None,
    }
}

pub fn compare_predictions(
    predictions: &BTreeMap<PredictionMetric, Prediction>,
    report: &BenchmarkReport,
    snapshot: Option<&MemorySnapshot>,
) -> PredictionOutcome {
    let mut metrics = Vec::new();
    let mut notes = Vec::new();
    if report.warmup_runs == 0 {
        notes.push(
            "no warmup: cold-start prefill/TTFT are not directly comparable to warm evidence"
                .to_string(),
        );
    }
    for (metric, prediction) in predictions {
        let actual = actual_for(*metric, report, snapshot);
        let status = if prediction.abstained {
            ComparisonStatus::Abstained
        } else if prediction.estimate.is_none() {
            ComparisonStatus::NoPrediction
        } else if actual.is_none() {
            ComparisonStatus::NoActual
        } else {
            ComparisonStatus::Compared
        };
        let predicted = prediction.estimate;
        let actual_value = actual;
        let absolute_error = match (predicted, actual_value) {
            (Some(predicted), Some(actual)) => Some((predicted - actual).abs()),
            _ => None,
        };
        let relative_error_bps = match (predicted, actual_value) {
            (Some(predicted), Some(actual)) if actual.abs() > 1e-9 => {
                Some((((predicted - actual).abs() / actual) * 10_000.0).round() as i64)
            }
            _ => None,
        };
        let inside_interval = match (prediction.lower, prediction.upper, actual_value) {
            (Some(lower), Some(upper), Some(actual)) => Some(actual >= lower && actual <= upper),
            _ => None,
        };
        if status == ComparisonStatus::Compared && inside_interval == Some(false) {
            notes.push(format!(
                "{} actual value {:.4} is outside predicted interval",
                metric.label(),
                actual_value.unwrap_or(0.0)
            ));
        }
        metrics.push(MetricComparison {
            metric: *metric,
            predicted,
            lower: prediction.lower,
            upper: prediction.upper,
            confidence_bps: prediction.confidence_bps,
            actual: actual_value,
            absolute_error,
            relative_error_bps,
            inside_interval,
            status,
        });
    }
    PredictionOutcome {
        schema_version: OBSERVATION_SCHEMA_VERSION,
        metrics,
        notes,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromotionDecision {
    Promoted,
    Rejected,
    NotEligible,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromotionResult {
    pub decision: PromotionDecision,
    pub reasons: Vec<String>,
    pub quality_status: QualityEvidenceStatus,
}

pub fn promotion_decision(
    config: &ExecutableConfiguration,
    reconciliation: &ReconciliationReport,
    report: &BenchmarkReport,
    quality: QualityEvidenceStatus,
    require_quality: bool,
) -> PromotionResult {
    let mut reasons = Vec::new();
    if config.validate().is_err() {
        reasons.push("execution configuration is invalid".to_string());
    }
    if report.validate().is_err() {
        reasons.push("benchmark report is invalid".to_string());
    }
    if reconciliation.overall == ReconcileStatus::Rejected {
        reasons.push("runtime reconciliation rejected the configuration".to_string());
    }
    if report.runs == 0 || report.runs_detail.is_empty() {
        reasons.push("no measured runs".to_string());
    }
    if report.warmup_runs == 0 {
        reasons.push(
            "no warmup; cold-start measurement is not comparable to warm prediction evidence"
                .to_string(),
        );
    }
    if report
        .runs_detail
        .last()
        .map(|run| run.generated_tokens)
        .unwrap_or(0)
        == 0
    {
        reasons.push("no generated tokens".to_string());
    }
    if require_quality && quality != QualityEvidenceStatus::Passed {
        reasons.push(format!(
            "quality status {} does not satisfy the promotion policy",
            quality.label()
        ));
    }
    if !reasons.is_empty() {
        return PromotionResult {
            decision: PromotionDecision::Rejected,
            reasons,
            quality_status: quality,
        };
    }
    PromotionResult {
        decision: PromotionDecision::Promoted,
        reasons: vec!["valid measurement, effective configuration observed".to_string()],
        quality_status: quality,
    }
}
