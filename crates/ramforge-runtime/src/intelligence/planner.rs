//! Objective-aware planning over predictions, constraints and quality gates.
//!
//! This planner is additive: it consumes the empirical store and returns an
//! explainable candidate ranking. It does not apply a plan and does not replace
//! the existing adaptive planner. A capacity-feasible candidate is not assumed
//! to be performance-optimal, and an unevaluated optimization is not assumed to
//! preserve quality.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::profiling::PerformanceIdentity;

use super::predict::{Prediction, PredictionMetric, Predictor};
use super::quality::{QualityReport, QualityStatus};

pub const PLAN_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanObjective {
    MaxThroughput,
    MinTtft,
    MinGenerationLatency,
    MinMemory,
    MaxFeasibleModel,
    Balanced,
    QualityConstrained,
}

impl PlanObjective {
    pub fn label(self) -> &'static str {
        match self {
            Self::MaxThroughput => "max-throughput",
            Self::MinTtft => "min-ttft",
            Self::MinGenerationLatency => "min-generation-latency",
            Self::MinMemory => "min-memory",
            Self::MaxFeasibleModel => "max-feasible-model",
            Self::Balanced => "balanced",
            Self::QualityConstrained => "quality-constrained",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().as_str() {
            "throughput" | "max-throughput" => Some(Self::MaxThroughput),
            "ttft" | "min-ttft" => Some(Self::MinTtft),
            "latency" | "min-latency" => Some(Self::MinGenerationLatency),
            "memory" | "min-memory" => Some(Self::MinMemory),
            "max-model" | "max-feasible-model" => Some(Self::MaxFeasibleModel),
            "balanced" => Some(Self::Balanced),
            "quality" | "quality-constrained" => Some(Self::QualityConstrained),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualityRequirement {
    NotRequired,
    ExactRequired,
    SimilarAllowed,
}

impl QualityRequirement {
    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().as_str() {
            "none" | "not-required" => Some(Self::NotRequired),
            "exact" => Some(Self::ExactRequired),
            "similar" | "allow-similar" => Some(Self::SimilarAllowed),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanConstraints {
    pub max_ram_bytes: Option<u64>,
    pub max_vram_bytes: Option<u64>,
    pub max_context_tokens: Option<u32>,
    pub max_ttft_ns: Option<u64>,
    pub min_decode_tokens_per_second: Option<f64>,
    pub min_confidence_bps: u16,
    pub quality: QualityRequirement,
    /// When true, a candidate without quality evidence is allowed but marked
    /// with an explicit risk. When false it is rejected.
    pub allow_unknown_quality: bool,
    /// When true, a candidate whose decisive prediction is below
    /// `min_confidence_bps` is rejected. When false it remains eligible with a
    /// calibration recommendation.
    pub strict_confidence: bool,
}

impl Default for PlanConstraints {
    fn default() -> Self {
        Self {
            max_ram_bytes: None,
            max_vram_bytes: None,
            max_context_tokens: None,
            max_ttft_ns: None,
            min_decode_tokens_per_second: None,
            min_confidence_bps: 4_000,
            quality: QualityRequirement::NotRequired,
            allow_unknown_quality: true,
            strict_confidence: false,
        }
    }
}

impl PlanConstraints {
    pub fn validate(&self) -> Result<(), String> {
        if self.min_confidence_bps > 10_000 {
            return Err("minimum confidence must be within 0..=10000 bps".to_string());
        }
        if let Some(value) = self.min_decode_tokens_per_second {
            if !value.is_finite() || value < 0.0 {
                return Err("minimum decode throughput must be finite and non-negative".to_string());
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanCandidateRequest {
    pub id: String,
    pub identity: PerformanceIdentity,
    /// Weight-file bytes, used only for `MaxFeasibleModel`.
    pub model_bytes: u64,
    pub quality: Option<QualityReport>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateEvaluation {
    pub id: String,
    pub identity: PerformanceIdentity,
    pub eligible: bool,
    pub low_confidence: bool,
    pub quality_status: QualityStatus,
    pub rejection_reasons: Vec<String>,
    pub predictions: BTreeMap<PredictionMetric, Prediction>,
    pub score: Option<f64>,
    pub explanation: Vec<String>,
    pub tradeoffs: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationAdvice {
    pub reason: String,
    pub metrics: Vec<PredictionMetric>,
    pub suggested_contexts: Vec<u32>,
    pub max_experiments: u32,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntelligencePlan {
    pub schema_version: u32,
    pub objective: PlanObjective,
    pub constraints: PlanConstraints,
    pub candidates: Vec<CandidateEvaluation>,
    pub selected: Option<String>,
    pub alternatives: Vec<String>,
    pub calibration: Option<CalibrationAdvice>,
    pub explanations: Vec<String>,
    pub notes: Vec<String>,
    pub limitations: Vec<String>,
}

impl IntelligencePlan {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != PLAN_SCHEMA_VERSION {
            return Err(format!(
                "unsupported intelligence plan schema {}",
                self.schema_version
            ));
        }
        self.constraints.validate()?;
        if let Some(selected) = &self.selected {
            if !self
                .candidates
                .iter()
                .any(|candidate| &candidate.id == selected)
            {
                return Err("selected candidate is not in the candidate set".to_string());
            }
        }
        Ok(())
    }
}

/// Evaluate candidates and select the best one for the requested objective.
///
/// Prediction coverage is explicit: a metric that cannot be predicted is
/// represented by an abstaining [`Prediction`], never by a zero.
pub fn plan_execution(
    predictor: &Predictor<'_>,
    candidates: &[PlanCandidateRequest],
    objective: PlanObjective,
    constraints: &PlanConstraints,
) -> IntelligencePlan {
    let mut evaluations = Vec::new();
    for candidate in candidates {
        evaluations.push(evaluate_candidate(
            predictor,
            candidate,
            objective,
            constraints,
        ));
    }
    let mut order: Vec<usize> = evaluations
        .iter()
        .enumerate()
        .filter(|(_, evaluation)| evaluation.eligible && evaluation.score.is_some())
        .map(|(index, _)| index)
        .collect();
    order.sort_by(|left, right| {
        let left_score = evaluations[*left].score.unwrap_or(f64::NEG_INFINITY);
        let right_score = evaluations[*right].score.unwrap_or(f64::NEG_INFINITY);
        right_score
            .total_cmp(&left_score)
            .then_with(|| {
                let left_confidence = decisive_confidence(&evaluations[*left], objective);
                let right_confidence = decisive_confidence(&evaluations[*right], objective);
                right_confidence.cmp(&left_confidence)
            })
            .then_with(|| evaluations[*left].id.cmp(&evaluations[*right].id))
    });
    let selected = order.first().map(|index| evaluations[*index].id.clone());
    let alternatives = order
        .iter()
        .skip(1)
        .map(|index| evaluations[*index].id.clone())
        .collect::<Vec<_>>();

    let mut explanations = Vec::new();
    if let Some(selected_id) = &selected {
        let evaluation = evaluations
            .iter()
            .find(|evaluation| &evaluation.id == selected_id)
            .expect("selected candidate exists");
        explanations.push(format!(
            "selected {} for {} with score {:.4}",
            selected_id,
            objective.label(),
            evaluation.score.unwrap_or(0.0)
        ));
        explanations.extend(evaluation.explanation.clone());
        for candidate in &evaluations {
            if !candidate.eligible && !candidate.rejection_reasons.is_empty() {
                explanations.push(format!(
                    "{} rejected: {}",
                    candidate.id,
                    candidate.rejection_reasons.join("; ")
                ));
            }
        }
    } else {
        explanations.push("no candidate satisfies the hard constraints".to_string());
    }

    let calibration = calibration_advice(&evaluations, selected.as_deref(), objective, constraints);
    let low_confidence = selected
        .as_ref()
        .and_then(|id| evaluations.iter().find(|evaluation| &evaluation.id == id))
        .map(|evaluation| evaluation.low_confidence)
        .unwrap_or(false);
    if low_confidence {
        explanations.push(
            "the selected candidate is supported by low-confidence predictions; calibrate before applying"
                .to_string(),
        );
    }

    let mut limitations = vec![
        "predictions are not measurements; plan selection is advisory".to_string(),
        "the plan is not applied automatically".to_string(),
    ];
    if objective == PlanObjective::QualityConstrained {
        limitations.push(
            "quality constraints apply only to configurations with evaluated free output"
                .to_string(),
        );
    }

    IntelligencePlan {
        schema_version: PLAN_SCHEMA_VERSION,
        objective,
        constraints: constraints.clone(),
        candidates: evaluations,
        selected,
        alternatives,
        calibration,
        explanations,
        notes: Vec::new(),
        limitations,
    }
}

fn evaluate_candidate(
    predictor: &Predictor<'_>,
    candidate: &PlanCandidateRequest,
    objective: PlanObjective,
    constraints: &PlanConstraints,
) -> CandidateEvaluation {
    let mut predictions = BTreeMap::new();
    for metric in [
        PredictionMetric::Feasibility,
        PredictionMetric::PeakRamBytes,
        PredictionMetric::PeakVramBytes,
        PredictionMetric::DecodeTokensPerSecond,
        PredictionMetric::TimeToFirstTokenNs,
        PredictionMetric::GenerationLatencyNs,
    ] {
        predictions.insert(metric, predictor.predict(&candidate.identity, metric));
    }

    let mut rejection_reasons = Vec::new();
    let mut tradeoffs = Vec::new();
    let mut explanation = Vec::new();

    if let Some(context) = constraints.max_context_tokens {
        if candidate.identity.workload.context_tokens > context {
            rejection_reasons.push(format!(
                "context {} exceeds constraint {}",
                candidate.identity.workload.context_tokens, context
            ));
        }
    }
    if let Some(prediction) = predictions.get(&PredictionMetric::Feasibility) {
        if prediction.estimate == Some(0.0) {
            rejection_reasons.push(
                prediction
                    .reasons
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "analytical feasibility check failed".to_string()),
            );
        }
    }
    check_memory(
        &predictions,
        constraints,
        PredictionMetric::PeakRamBytes,
        constraints.max_ram_bytes,
        "RAM",
        &mut rejection_reasons,
    );
    check_memory(
        &predictions,
        constraints,
        PredictionMetric::PeakVramBytes,
        constraints.max_vram_bytes,
        "VRAM",
        &mut rejection_reasons,
    );
    if let Some(minimum) = constraints.min_decode_tokens_per_second {
        match predictions.get(&PredictionMetric::DecodeTokensPerSecond) {
            Some(prediction) if prediction.estimate.is_some() => {
                if prediction.estimate.unwrap_or(0.0) < minimum {
                    rejection_reasons.push(format!(
                        "predicted decode throughput below minimum {} tokens/s",
                        minimum
                    ));
                }
            }
            _ => tradeoffs
                .push("decode throughput is unknown; minimum cannot be verified".to_string()),
        }
    }
    if let Some(maximum) = constraints.max_ttft_ns {
        match predictions.get(&PredictionMetric::TimeToFirstTokenNs) {
            Some(prediction) if prediction.estimate.is_some() => {
                if prediction.estimate.unwrap_or(f64::MAX) > maximum as f64 {
                    rejection_reasons
                        .push(format!("predicted TTFT exceeds maximum {} ns", maximum));
                }
            }
            _ => tradeoffs.push("TTFT is unknown; maximum cannot be verified".to_string()),
        }
    }

    let quality_status = candidate
        .quality
        .as_ref()
        .map(|quality| quality.status)
        .unwrap_or(QualityStatus::NotEvaluated);
    match constraints.quality {
        QualityRequirement::NotRequired => {}
        QualityRequirement::ExactRequired => match quality_status {
            QualityStatus::ExactValidated => {}
            QualityStatus::NotEvaluated => {
                if !constraints.allow_unknown_quality {
                    rejection_reasons.push(
                        "quality was not evaluated but exact identity is required".to_string(),
                    );
                } else {
                    tradeoffs
                        .push("quality is unevaluated; exact identity is not proven".to_string());
                }
            }
            QualityStatus::InsufficientEvidence => {
                rejection_reasons.push("quality evidence is insufficient".to_string())
            }
            QualityStatus::RegressionDetected => {
                rejection_reasons.push("quality gate detected a regression".to_string())
            }
            QualityStatus::QualityValidated => {
                rejection_reasons.push("outputs differ; exact identity was required".to_string())
            }
        },
        QualityRequirement::SimilarAllowed => match quality_status {
            QualityStatus::ExactValidated | QualityStatus::QualityValidated => {}
            QualityStatus::NotEvaluated => {
                if !constraints.allow_unknown_quality {
                    rejection_reasons.push("quality was not evaluated".to_string());
                } else {
                    tradeoffs.push("quality is unevaluated".to_string());
                }
            }
            QualityStatus::InsufficientEvidence => {
                rejection_reasons.push("quality evidence is insufficient".to_string())
            }
            QualityStatus::RegressionDetected => {
                rejection_reasons.push("quality gate detected a regression".to_string())
            }
        },
    }

    let decisive = decisive_confidence_from(&predictions, objective);
    let low_confidence = decisive < constraints.min_confidence_bps;
    if low_confidence {
        tradeoffs.push(format!(
            "decisive prediction confidence {} bps is below {} bps",
            decisive, constraints.min_confidence_bps
        ));
        if constraints.strict_confidence {
            rejection_reasons
                .push("strict confidence constraint rejected the candidate".to_string());
        }
    }

    let score = if rejection_reasons.is_empty() {
        score_candidate(objective, candidate, &predictions)
    } else {
        None
    };
    if let Some(score) = score {
        explanation.push(format!(
            "score {:.4} from objective {}",
            score,
            objective.label()
        ));
    }
    if let Some(prediction) = predictions.get(&PredictionMetric::DecodeTokensPerSecond) {
        if let Some(estimate) = prediction.estimate {
            explanation.push(format!(
                "predicted decode {:.2} tokens/s ({} confidence, {} evidence)",
                estimate,
                prediction.confidence.label(),
                prediction.evidence_count
            ));
        } else {
            explanation.push("decode throughput prediction abstained".to_string());
        }
    }
    if let Some(prediction) = predictions.get(&PredictionMetric::PeakRamBytes) {
        if let Some(estimate) = prediction.estimate {
            explanation.push(format!("predicted peak RAM {:.0} bytes", estimate));
        }
    }
    explanation.push(format!("quality status: {}", quality_status.label()));

    CandidateEvaluation {
        id: candidate.id.clone(),
        identity: candidate.identity.clone(),
        eligible: rejection_reasons.is_empty(),
        low_confidence,
        quality_status,
        rejection_reasons,
        predictions,
        score,
        explanation,
        tradeoffs,
    }
}

fn check_memory(
    predictions: &BTreeMap<PredictionMetric, Prediction>,
    _constraints: &PlanConstraints,
    metric: PredictionMetric,
    limit: Option<u64>,
    label: &str,
    rejection_reasons: &mut Vec<String>,
) {
    let Some(limit) = limit else {
        return;
    };
    match predictions.get(&metric) {
        Some(prediction) if prediction.estimate.is_some() => {
            if prediction.estimate.unwrap_or(f64::MAX) > limit as f64 {
                rejection_reasons.push(format!(
                    "predicted peak {label} exceeds the {} byte constraint",
                    limit
                ));
            }
        }
        _ => rejection_reasons.push(format!(
            "peak {label} cannot be predicted; the {label} constraint cannot be verified"
        )),
    }
}

fn score_candidate(
    objective: PlanObjective,
    candidate: &PlanCandidateRequest,
    predictions: &BTreeMap<PredictionMetric, Prediction>,
) -> Option<f64> {
    let decode = value(predictions, PredictionMetric::DecodeTokensPerSecond);
    let ttft = value(predictions, PredictionMetric::TimeToFirstTokenNs);
    let latency = value(predictions, PredictionMetric::GenerationLatencyNs);
    let ram = value(predictions, PredictionMetric::PeakRamBytes).unwrap_or(0.0);
    let vram = value(predictions, PredictionMetric::PeakVramBytes).unwrap_or(0.0);
    let memory = (ram + vram).max(1.0);
    match objective {
        PlanObjective::MaxThroughput | PlanObjective::QualityConstrained => decode,
        PlanObjective::MinTtft => ttft.map(|value| -value),
        PlanObjective::MinGenerationLatency => latency.map(|value| -value),
        PlanObjective::MinMemory => Some(-memory),
        PlanObjective::MaxFeasibleModel => Some(candidate.model_bytes as f64),
        PlanObjective::Balanced => {
            let decode = decode?;
            let ttft = ttft.unwrap_or(1.0);
            Some(
                (decode / 100.0).min(1.0) * 0.5
                    + (1.0 / (1.0 + ttft / 1e9)) * 0.25
                    + (1.0 / (1.0 + memory / 1e10)) * 0.25,
            )
        }
    }
}

fn value(
    predictions: &BTreeMap<PredictionMetric, Prediction>,
    metric: PredictionMetric,
) -> Option<f64> {
    predictions
        .get(&metric)
        .filter(|prediction| !prediction.abstained)
        .and_then(|prediction| prediction.estimate)
}

fn decisive_confidence(evaluation: &CandidateEvaluation, objective: PlanObjective) -> u16 {
    decisive_confidence_from(&evaluation.predictions, objective)
}

fn decisive_confidence_from(
    predictions: &BTreeMap<PredictionMetric, Prediction>,
    objective: PlanObjective,
) -> u16 {
    let metric = match objective {
        PlanObjective::MaxThroughput
        | PlanObjective::QualityConstrained
        | PlanObjective::Balanced => PredictionMetric::DecodeTokensPerSecond,
        PlanObjective::MinTtft => PredictionMetric::TimeToFirstTokenNs,
        PlanObjective::MinGenerationLatency => PredictionMetric::GenerationLatencyNs,
        PlanObjective::MinMemory => PredictionMetric::PeakRamBytes,
        PlanObjective::MaxFeasibleModel => PredictionMetric::Feasibility,
    };
    predictions
        .get(&metric)
        .map(|prediction| prediction.confidence_bps)
        .unwrap_or(0)
}

fn calibration_advice(
    evaluations: &[CandidateEvaluation],
    selected: Option<&str>,
    objective: PlanObjective,
    constraints: &PlanConstraints,
) -> Option<CalibrationAdvice> {
    let selected_evaluation =
        selected.and_then(|id| evaluations.iter().find(|evaluation| evaluation.id == id));
    let mut metrics = Vec::new();
    let mut contexts = Vec::new();
    let reason;
    if let Some(evaluation) = selected_evaluation {
        if !evaluation.low_confidence {
            return None;
        }
        reason = "selected candidate rests on low-confidence predictions".to_string();
        for (metric, prediction) in &evaluation.predictions {
            if prediction.abstained || prediction.confidence_bps < constraints.min_confidence_bps {
                metrics.push(*metric);
            }
        }
        contexts.push(evaluation.identity.workload.context_tokens);
    } else {
        reason = "no candidate satisfied the hard constraints".to_string();
        for evaluation in evaluations {
            for (metric, prediction) in &evaluation.predictions {
                if prediction.abstained {
                    metrics.push(*metric);
                }
            }
            contexts.push(evaluation.identity.workload.context_tokens);
        }
        contexts.sort_unstable();
        contexts.dedup();
    }
    metrics.sort();
    metrics.dedup();
    if metrics.is_empty() {
        metrics.push(match objective {
            PlanObjective::MaxThroughput
            | PlanObjective::QualityConstrained
            | PlanObjective::Balanced => PredictionMetric::DecodeTokensPerSecond,
            PlanObjective::MinTtft => PredictionMetric::TimeToFirstTokenNs,
            PlanObjective::MinGenerationLatency => PredictionMetric::GenerationLatencyNs,
            PlanObjective::MinMemory => PredictionMetric::PeakRamBytes,
            PlanObjective::MaxFeasibleModel => PredictionMetric::Feasibility,
        });
    }
    Some(CalibrationAdvice {
        reason,
        metrics,
        suggested_contexts: contexts,
        max_experiments: 3,
        notes: vec![
            "run a bounded calibration before applying a low-confidence plan".to_string(),
            "calibration must compare free-generated output, not only teacher-forced tokens"
                .to_string(),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intelligence::predict::{PredictionPolicy, Predictor};
    use crate::profiling::{
        MeasurementConditions, MeasurementProvenance, PerformanceProfileStore, PerformanceRecord,
        WorkloadProfile, PROFILING_SCHEMA_VERSION,
    };

    fn workload(context: u32, batch: u32, gpu_layers: u32) -> WorkloadProfile {
        WorkloadProfile {
            context_tokens: context,
            batch_tokens: batch,
            ubatch_tokens: batch,
            sequence_max: 1,
            threads: 4,
            gpu_layers,
            kv_type_k: "f16".to_string(),
            kv_type_v: "f16".to_string(),
            load_mode: "mmap".to_string(),
            no_repack: false,
            backend: if gpu_layers > 0 { "cuda" } else { "cpu" }.to_string(),
            device_id: if gpu_layers > 0 { "gpu0" } else { "cpu" }.to_string(),
            residency: "off".to_string(),
            draft_model_fingerprint: None,
            draft_tokens: None,
            max_tokens: Some(8),
            ram_budget_bytes: None,
        }
    }

    fn identity(context: u32, gpu_layers: u32) -> PerformanceIdentity {
        PerformanceIdentity {
            model_fingerprint: Some("m".to_string()),
            architecture: Some("qwen2".to_string()),
            quantization: Some("Q4_0".to_string()),
            hardware_fingerprint: "hw".to_string(),
            backend: if gpu_layers > 0 { "cuda" } else { "cpu" }.to_string(),
            device_id: if gpu_layers > 0 { "gpu0" } else { "cpu" }.to_string(),
            workload: workload(context, 64, gpu_layers),
            context_key: String::new(),
            multi_device_ids: Vec::new(),
            runtime_schema: PROFILING_SCHEMA_VERSION,
        }
    }

    fn record(context: u32, gpu_layers: u32, tps: f64) -> PerformanceRecord {
        PerformanceRecord {
            identity: identity(context, gpu_layers),
            captured_at_unix_ms: Some(1_000),
            generation_tokens_per_second: tps,
            decode_tokens_per_second: Some(tps),
            prompt_tokens_per_second: Some(100.0),
            time_to_first_token_ns: Some(1_000_000),
            total_generation_ns: 1_000_000,
            emitted_tokens: 8,
            target_forwards: None,
            accepted_tokens: None,
            draft_tokens_generated: None,
            acceptance_rate_bps: None,
            storage_read_bytes: Some(1_024),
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
                generated_tokens: 8,
                peak_ram_bytes: Some(2_000),
                ..MeasurementConditions::default()
            },
            quality: None,
        }
    }

    fn store() -> PerformanceProfileStore {
        let mut store = PerformanceProfileStore::default();
        store.insert(record(256, 0, 10.0));
        store.insert(record(256, 0, 11.0));
        store.insert(record(256, 0, 12.0));
        store.insert(record(256, 20, 25.0));
        store.insert(record(256, 20, 27.0));
        store.insert(record(256, 20, 26.0));
        store
    }

    #[test]
    fn throughput_objective_prefers_gpu() {
        let store = store();
        let mut predictor = Predictor::new(&store);
        predictor.now_unix_ms = Some(1_100);
        let candidates = vec![
            PlanCandidateRequest {
                id: "cpu".to_string(),
                identity: identity(256, 0),
                model_bytes: 1_000,
                quality: None,
            },
            PlanCandidateRequest {
                id: "gpu".to_string(),
                identity: identity(256, 20),
                model_bytes: 1_000,
                quality: None,
            },
        ];
        let plan = plan_execution(
            &predictor,
            &candidates,
            PlanObjective::MaxThroughput,
            &PlanConstraints::default(),
        );
        plan.validate().unwrap();
        assert_eq!(plan.selected.as_deref(), Some("gpu"));
    }

    #[test]
    fn quality_regression_rejects_candidate() {
        let store = store();
        let mut predictor = Predictor::new(&store);
        predictor.now_unix_ms = Some(1_100);
        let mut quality = QualityReport::not_evaluated();
        quality.status = QualityStatus::RegressionDetected;
        let candidates = vec![
            PlanCandidateRequest {
                id: "cpu".to_string(),
                identity: identity(256, 0),
                model_bytes: 1_000,
                quality: None,
            },
            PlanCandidateRequest {
                id: "gpu".to_string(),
                identity: identity(256, 20),
                model_bytes: 1_000,
                quality: Some(quality),
            },
        ];
        let plan = plan_execution(
            &predictor,
            &candidates,
            PlanObjective::MaxThroughput,
            &PlanConstraints {
                quality: QualityRequirement::SimilarAllowed,
                ..PlanConstraints::default()
            },
        );
        assert_eq!(plan.selected.as_deref(), Some("cpu"));
        let gpu = plan.candidates.iter().find(|c| c.id == "gpu").unwrap();
        assert!(!gpu.eligible);
        assert!(gpu
            .rejection_reasons
            .iter()
            .any(|reason| reason.contains("regression")));
    }

    #[test]
    fn strict_confidence_rejects_unknown_candidate() {
        let store = PerformanceProfileStore::default();
        let mut predictor = Predictor::new(&store);
        predictor.now_unix_ms = Some(1_100);
        let plan = plan_execution(
            &predictor,
            &[PlanCandidateRequest {
                id: "unknown".to_string(),
                identity: identity(256, 0),
                model_bytes: 1_000,
                quality: None,
            }],
            PlanObjective::MaxThroughput,
            &PlanConstraints {
                strict_confidence: true,
                ..PlanConstraints::default()
            },
        );
        assert!(plan.selected.is_none());
        assert!(plan.calibration.is_some());
    }

    #[test]
    fn calibration_advice_appears_for_low_confidence_selection() {
        let store = store();
        let mut predictor = Predictor::new(&store);
        predictor.policy = PredictionPolicy {
            min_confidence_bps: 9_000,
            ..PredictionPolicy::default()
        };
        predictor.now_unix_ms = Some(1_100);
        let plan = plan_execution(
            &predictor,
            &[PlanCandidateRequest {
                id: "gpu".to_string(),
                identity: identity(256, 20),
                model_bytes: 1_000,
                quality: None,
            }],
            PlanObjective::MaxThroughput,
            &PlanConstraints {
                min_confidence_bps: 9_000,
                ..PlanConstraints::default()
            },
        );
        assert_eq!(plan.selected.as_deref(), Some("gpu"));
        assert!(plan.calibration.is_some());
    }
}
