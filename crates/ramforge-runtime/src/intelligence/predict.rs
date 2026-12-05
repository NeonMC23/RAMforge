//! Uncertainty-aware performance prediction.
//!
//! Three layers are represented explicitly:
//!
//! 1. analytical resource accounting (weights, KV, headroom);
//! 2. empirical interpolation over compatible observations;
//! 3. calibrated confidence and abstention derived from compatibility,
//!    sample count, spread and extrapolation distance.
//!
//! The predictor never turns an estimate into a measurement. A prediction with
//! no usable evidence abstains for throughput and latency metrics instead of
//! inventing a number.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::profiling::{
    HardwareProfile, ModelProfile, PerformanceIdentity, PerformanceProfileStore, PerformanceRecord,
};

use super::envelope::{percentile_sorted, EnvelopeMetric};
use super::identity::{
    assess_compatibility_at, assess_hardware_compatibility, hardware_tier, CompatibilityAssessment,
    IdentityTier, DEFAULT_MAX_AGE_MS,
};

pub const PREDICTION_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PredictionMetric {
    PrefillTokensPerSecond,
    DecodeTokensPerSecond,
    GenerationTokensPerSecond,
    TimeToFirstTokenNs,
    GenerationLatencyNs,
    PeakRamBytes,
    PeakVramBytes,
    Feasibility,
    MemoryHeadroomBytes,
}

impl PredictionMetric {
    pub fn unit(self) -> &'static str {
        match self {
            Self::PrefillTokensPerSecond
            | Self::DecodeTokensPerSecond
            | Self::GenerationTokensPerSecond => "tokens/s",
            Self::TimeToFirstTokenNs | Self::GenerationLatencyNs => "ns",
            Self::PeakRamBytes | Self::PeakVramBytes | Self::MemoryHeadroomBytes => "bytes",
            Self::Feasibility => "boolean",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::PrefillTokensPerSecond => "prefill.throughput",
            Self::DecodeTokensPerSecond => "decode.throughput",
            Self::GenerationTokensPerSecond => "generation.throughput",
            Self::TimeToFirstTokenNs => "time-to-first-token",
            Self::GenerationLatencyNs => "generation.latency",
            Self::PeakRamBytes => "peak.ram",
            Self::PeakVramBytes => "peak.vram",
            Self::Feasibility => "feasibility",
            Self::MemoryHeadroomBytes => "memory.headroom",
        }
    }

    pub fn envelope_metric(self) -> Option<EnvelopeMetric> {
        match self {
            Self::PrefillTokensPerSecond => Some(EnvelopeMetric::PromptTokensPerSecond),
            Self::DecodeTokensPerSecond => Some(EnvelopeMetric::DecodeTokensPerSecond),
            Self::GenerationTokensPerSecond => Some(EnvelopeMetric::GenerationTokensPerSecond),
            Self::TimeToFirstTokenNs => Some(EnvelopeMetric::TimeToFirstTokenNs),
            Self::PeakRamBytes => Some(EnvelopeMetric::PeakRamBytes),
            Self::PeakVramBytes => Some(EnvelopeMetric::PeakVramBytes),
            Self::GenerationLatencyNs | Self::Feasibility | Self::MemoryHeadroomBytes => None,
        }
    }

    pub fn is_performance(self) -> bool {
        matches!(
            self,
            Self::PrefillTokensPerSecond
                | Self::DecodeTokensPerSecond
                | Self::GenerationTokensPerSecond
                | Self::TimeToFirstTokenNs
                | Self::GenerationLatencyNs
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PredictionConfidence {
    High,
    Medium,
    Low,
    VeryLow,
    None,
}

impl PredictionConfidence {
    pub fn from_bps(bps: u16) -> Self {
        match bps {
            8_000..=u16::MAX => Self::High,
            6_000..=7_999 => Self::Medium,
            3_500..=5_999 => Self::Low,
            1..=3_499 => Self::VeryLow,
            _ => Self::None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::High => "high",
            Self::Medium => "medium",
            Self::Low => "low",
            Self::VeryLow => "very-low",
            Self::None => "none",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PredictionBasis {
    Empirical,
    Analytical,
    Mixed,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtrapolationClass {
    None,
    Workload,
    Context,
    Architecture,
    High,
}

impl ExtrapolationClass {
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Workload => "workload",
            Self::Context => "context",
            Self::Architecture => "architecture",
            Self::High => "high",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbstentionReason {
    InsufficientEvidence,
    UnsupportedArchitecture,
    IncompatibleBackend,
    UnknownModelCharacteristics,
    ExcessiveExtrapolation,
    StaleEvidence,
    NonMeasuredEvidence,
}

impl AbstentionReason {
    pub fn label(self) -> &'static str {
        match self {
            Self::InsufficientEvidence => "insufficient-evidence",
            Self::UnsupportedArchitecture => "unsupported-architecture",
            Self::IncompatibleBackend => "incompatible-backend",
            Self::UnknownModelCharacteristics => "unknown-model-characteristics",
            Self::ExcessiveExtrapolation => "excessive-extrapolation",
            Self::StaleEvidence => "stale-evidence",
            Self::NonMeasuredEvidence => "non-measured-evidence",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Prediction {
    pub schema_version: u32,
    pub metric: PredictionMetric,
    pub unit: String,
    pub estimate: Option<f64>,
    pub lower: Option<f64>,
    pub upper: Option<f64>,
    pub confidence_bps: u16,
    pub confidence: PredictionConfidence,
    pub basis: PredictionBasis,
    pub evidence_count: u32,
    pub similarity_bps: u16,
    pub extrapolation: ExtrapolationClass,
    pub assumptions: Vec<String>,
    pub uncertainty_sources: Vec<String>,
    pub abstained: bool,
    pub abstention: Option<AbstentionReason>,
    pub reasons: Vec<String>,
}

impl Prediction {
    pub fn abstained(
        metric: PredictionMetric,
        reason: AbstentionReason,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            schema_version: PREDICTION_SCHEMA_VERSION,
            metric,
            unit: metric.unit().to_string(),
            estimate: None,
            lower: None,
            upper: None,
            confidence_bps: 0,
            confidence: PredictionConfidence::None,
            basis: PredictionBasis::None,
            evidence_count: 0,
            similarity_bps: 0,
            extrapolation: ExtrapolationClass::None,
            assumptions: Vec::new(),
            uncertainty_sources: Vec::new(),
            abstained: true,
            abstention: Some(reason),
            reasons: vec![detail.into()],
        }
    }

    pub fn interval_width_bps(&self) -> Option<u32> {
        let (Some(estimate), Some(lower), Some(upper)) = (self.estimate, self.lower, self.upper)
        else {
            return None;
        };
        if estimate <= 0.0 || upper < lower {
            return None;
        }
        Some(
            (((upper - lower) / estimate) * 10_000.0)
                .round()
                .clamp(0.0, 1_000_000.0) as u32,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredictionPolicy {
    pub max_age_ms: u64,
    pub min_similarity_bps: u16,
    pub min_confidence_bps: u16,
    pub max_context_extrapolation_bps: u32,
    /// A single observation never claims more than this confidence.
    pub single_observation_confidence_cap_bps: u16,
    pub include_imported: bool,
}

impl Default for PredictionPolicy {
    fn default() -> Self {
        Self {
            max_age_ms: DEFAULT_MAX_AGE_MS,
            min_similarity_bps: 3_500,
            min_confidence_bps: 3_000,
            max_context_extrapolation_bps: 2_500,
            single_observation_confidence_cap_bps: 5_500,
            include_imported: true,
        }
    }
}

struct Observation<'a> {
    record: &'a PerformanceRecord,
    value: f64,
    assessment: CompatibilityAssessment,
    weight: f64,
}

pub struct Predictor<'a> {
    pub store: &'a PerformanceProfileStore,
    pub model: Option<&'a ModelProfile>,
    pub hardware: Option<&'a HardwareProfile>,
    pub policy: PredictionPolicy,
    pub now_unix_ms: Option<u64>,
}

impl<'a> Predictor<'a> {
    pub fn new(store: &'a PerformanceProfileStore) -> Self {
        Self {
            store,
            model: None,
            hardware: None,
            policy: PredictionPolicy::default(),
            now_unix_ms: current_unix_ms(),
        }
    }

    pub fn with_context(
        store: &'a PerformanceProfileStore,
        model: &'a ModelProfile,
        hardware: &'a HardwareProfile,
    ) -> Self {
        Self {
            store,
            model: Some(model),
            hardware: Some(hardware),
            policy: PredictionPolicy::default(),
            now_unix_ms: current_unix_ms(),
        }
    }

    pub fn predict(&self, target: &PerformanceIdentity, metric: PredictionMetric) -> Prediction {
        let records: Vec<&PerformanceRecord> = self.store.records.iter().collect();
        self.predict_from(&records, target, metric)
    }

    fn predict_from(
        &self,
        records: &[&PerformanceRecord],
        target: &PerformanceIdentity,
        metric: PredictionMetric,
    ) -> Prediction {
        if metric == PredictionMetric::Feasibility {
            return self.analytical_feasibility(target);
        }
        if matches!(
            metric,
            PredictionMetric::PeakRamBytes
                | PredictionMetric::PeakVramBytes
                | PredictionMetric::MemoryHeadroomBytes
        ) {
            // Resource estimates are analytical first and empirical second.
            return self.analytical_resource(records, target, metric);
        }

        if metric.is_performance() && target.model_fingerprint.is_none() {
            return self.abstain_for_missing_evidence(target, metric);
        }
        let mut observations = self.collect_observations(records, target, metric);
        if observations.is_empty() {
            return self.abstain_for_missing_evidence(target, metric);
        }
        observations.sort_by(|left, right| {
            left.value.total_cmp(&right.value).then_with(|| {
                right
                    .assessment
                    .similarity_bps
                    .cmp(&left.assessment.similarity_bps)
            })
        });

        let (estimate, p10, p90) = weighted_quantiles(&observations, 0.1, 0.9);
        let best = observations
            .iter()
            .max_by_key(|observation| observation.assessment.similarity_bps)
            .expect("non-empty observations");
        let extrapolation = self.classify_extrapolation(&observations, target);
        let context_span = context_span(&observations);
        let stale = best.assessment.stale;
        let top_tier = observations
            .iter()
            .map(|observation| observation.assessment.tier)
            .min()
            .unwrap_or(IdentityTier::Incompatible);
        let mut uncertainty_sources = Vec::new();
        if observations.len() == 1 {
            uncertainty_sources.push("single observation".to_string());
        }
        if best.assessment.similarity_bps < 8_000 {
            uncertainty_sources.push("partial identity match".to_string());
        }
        if stale {
            uncertainty_sources.push("stale evidence".to_string());
        }
        if !matches!(extrapolation, ExtrapolationClass::None) {
            uncertainty_sources.push(format!("{} extrapolation", extrapolation.label()));
        }
        if context_span > 1 {
            uncertainty_sources.push("context lengths are pooled".to_string());
        }

        let variability_bps = relative_spread(&observations);
        let mut confidence = confidence_for(
            &observations,
            best,
            variability_bps,
            extrapolation,
            self.policy.single_observation_confidence_cap_bps,
        );
        let mut reasons = Vec::new();
        if top_tier == IdentityTier::SameHardware {
            reasons.push(
                "no observation shares this model or architecture; performance evidence is weak"
                    .to_string(),
            );
        }

        // A performance prediction from a different architecture is not
        // trustworthy enough to present as a number.
        if metric.is_performance() && top_tier > IdentityTier::SameArchitectureHardware {
            return self.abstain_for_missing_evidence(target, metric);
        }
        if metric.is_performance() && extrapolation == ExtrapolationClass::High {
            return Prediction {
                schema_version: PREDICTION_SCHEMA_VERSION,
                metric,
                unit: metric.unit().to_string(),
                estimate: None,
                lower: None,
                upper: None,
                confidence_bps: 0,
                confidence: PredictionConfidence::None,
                basis: PredictionBasis::None,
                evidence_count: observations.len() as u32,
                similarity_bps: best.assessment.similarity_bps,
                extrapolation,
                assumptions: Vec::new(),
                uncertainty_sources,
                abstained: true,
                abstention: Some(AbstentionReason::ExcessiveExtrapolation),
                reasons: vec![
                    "target context is far beyond the observed range; calibrate before predicting"
                        .to_string(),
                ],
            };
        }
        if confidence < self.policy.min_confidence_bps {
            confidence = confidence.max(1);
        }

        let (lower, upper) = widen_interval(
            estimate,
            p10,
            p90,
            top_tier,
            observations.len(),
            extrapolation,
        );
        let mut assumptions =
            vec!["empirical interpolation over locally compatible observations".to_string()];
        if observations.len() < 3 {
            assumptions.push("fewer than three observations; interval is widened".to_string());
        }
        if matches!(metric, PredictionMetric::GenerationLatencyNs) {
            assumptions.push(
                "generation latency is derived from generation throughput; prefill and queueing add overhead"
                    .to_string(),
            );
        }

        Prediction {
            schema_version: PREDICTION_SCHEMA_VERSION,
            metric,
            unit: metric.unit().to_string(),
            estimate: Some(estimate),
            lower: Some(lower),
            upper: Some(upper),
            confidence_bps: confidence,
            confidence: PredictionConfidence::from_bps(confidence),
            basis: PredictionBasis::Empirical,
            evidence_count: observations.len() as u32,
            similarity_bps: best.assessment.similarity_bps,
            extrapolation,
            assumptions,
            uncertainty_sources,
            abstained: false,
            abstention: None,
            reasons,
        }
    }

    fn collect_observations<'b>(
        &self,
        records: &[&'b PerformanceRecord],
        target: &PerformanceIdentity,
        metric: PredictionMetric,
    ) -> Vec<Observation<'b>> {
        let mut observations = Vec::new();
        for record in records {
            if record.conditions.interrupted {
                continue;
            }
            let provenance_weight = match record.provenance {
                crate::profiling::MeasurementProvenance::Measured => 1.0,
                crate::profiling::MeasurementProvenance::Imported
                    if self.policy.include_imported =>
                {
                    0.6
                }
                _ => continue,
            };
            let mut assessment = assess_compatibility_at(
                &record.identity,
                record.captured_at_unix_ms,
                target,
                self.now_unix_ms,
                self.policy.max_age_ms,
            );
            if assessment.tier == IdentityTier::Incompatible
                && record.identity.backend == target.backend
            {
                if let (Some(current), Some(observed_hardware)) = (
                    self.hardware,
                    self.store
                        .hardware_for(&record.identity.hardware_fingerprint),
                ) {
                    let similarity = assess_hardware_compatibility(observed_hardware, current);
                    let same_model = record.identity.model_fingerprint.is_some()
                        && record.identity.model_fingerprint == target.model_fingerprint;
                    if let Some(tier) = hardware_tier(similarity, same_model) {
                        assessment.tier = tier;
                        assessment.similarity_bps = similarity.min(8_000);
                        assessment.reasons.push(
                            "hardware differs but is partially compatible; confidence is reduced"
                                .to_string(),
                        );
                    }
                }
            }
            if !assessment.tier.is_usable()
                || assessment.similarity_bps < self.policy.min_similarity_bps
            {
                continue;
            }
            // GPU placement is not a continuous knob: a 14-layer hybrid and a
            // fully offloaded model have materially different execution paths.
            // Do not pool them merely because the backend matches.
            let target_layers = target.workload.gpu_layers;
            let observed_layers = record.identity.workload.gpu_layers;
            if target_layers == 0 {
                if observed_layers != 0 {
                    continue;
                }
            } else if observed_layers.abs_diff(target_layers) > (target_layers / 2).max(4) {
                continue;
            }
            let Some(value) = metric_value(record, metric) else {
                continue;
            };
            let recency = match assessment.age_ms {
                None => 0.8,
                Some(age) if age <= 7 * 24 * 60 * 60 * 1000 => 1.0,
                Some(age) if age <= 30 * 24 * 60 * 60 * 1000 => 0.85,
                Some(age) if age <= 180 * 24 * 60 * 60 * 1000 => 0.6,
                Some(_) => 0.35,
            };
            let run_quality = f64::from(record.measurement_quality_bps()) / 10_000.0;
            let similarity = f64::from(assessment.similarity_bps) / 10_000.0;
            let weight = similarity * similarity * recency * run_quality * provenance_weight;
            if weight <= 0.0 {
                continue;
            }
            observations.push(Observation {
                record,
                value,
                assessment,
                weight,
            });
        }
        observations
    }

    fn classify_extrapolation(
        &self,
        observations: &[Observation<'_>],
        target: &PerformanceIdentity,
    ) -> ExtrapolationClass {
        let best_tier = observations
            .iter()
            .map(|observation| observation.assessment.tier)
            .min()
            .unwrap_or(IdentityTier::Incompatible);
        if best_tier > IdentityTier::SameArchitectureHardware {
            return ExtrapolationClass::Architecture;
        }
        let target_context = target.workload.context_tokens.max(1);
        let min_context = observations
            .iter()
            .map(|observation| observation.record.identity.workload.context_tokens)
            .min()
            .unwrap_or(target_context);
        let max_context = observations
            .iter()
            .map(|observation| observation.record.identity.workload.context_tokens)
            .max()
            .unwrap_or(target_context);
        let outside = target_context > max_context || target_context < min_context;
        if !outside {
            return ExtrapolationClass::None;
        }
        let nearest = if target_context > max_context {
            max_context
        } else {
            min_context
        }
        .max(1);
        let ratio_bps =
            (((target_context as f64 - nearest as f64).abs() / nearest as f64) * 10_000.0) as u32;
        if ratio_bps > self.policy.max_context_extrapolation_bps.saturating_mul(4) {
            ExtrapolationClass::High
        } else if ratio_bps > self.policy.max_context_extrapolation_bps {
            ExtrapolationClass::Context
        } else {
            ExtrapolationClass::Workload
        }
    }

    fn abstain_for_missing_evidence(
        &self,
        target: &PerformanceIdentity,
        metric: PredictionMetric,
    ) -> Prediction {
        let mut reasons = Vec::new();
        let reason = if target.model_fingerprint.is_none() {
            reasons.push("target model fingerprint is unknown".to_string());
            AbstentionReason::UnknownModelCharacteristics
        } else if self
            .store
            .records
            .iter()
            .all(|record| record.identity.backend != target.backend)
        {
            reasons.push(format!("no observation uses backend {:?}", target.backend));
            AbstentionReason::IncompatibleBackend
        } else {
            reasons.push(
                "no locally compatible observation exists for this model, hardware and workload"
                    .to_string(),
            );
            AbstentionReason::InsufficientEvidence
        };
        let mut prediction = Prediction::abstained(metric, reason, reasons.join("; "));
        prediction.assumptions.push(
            "RAMforge does not convert an analytical guess into empirical evidence".to_string(),
        );
        prediction
    }

    fn analytical_feasibility(&self, target: &PerformanceIdentity) -> Prediction {
        let Some(accounting) = self.resource_accounting(target) else {
            return Prediction::abstained(
                PredictionMetric::Feasibility,
                AbstentionReason::UnknownModelCharacteristics,
                "model metadata is unavailable; feasibility cannot be computed",
            );
        };
        let mut uncertainties = Vec::new();
        if accounting.kv_is_estimate {
            uncertainties.push("KV size is estimated from metadata".to_string());
        }
        let vram_ok = self
            .hardware
            .and_then(|hardware| hardware.max_free_vram_bytes())
            .map(|free| accounting.vram_bytes <= free)
            .unwrap_or(true);
        let ram_ok = self
            .hardware
            .and_then(|hardware| hardware.available_ram_bytes.or(hardware.total_ram_bytes))
            .map(|free| accounting.ram_bytes <= free)
            .unwrap_or(true);
        let feasible = vram_ok && ram_ok;
        let mut reasons = Vec::new();
        if !vram_ok {
            reasons.push("estimated VRAM requirement exceeds free device memory".to_string());
        }
        if !ram_ok {
            reasons.push("estimated RAM requirement exceeds available memory".to_string());
        }
        Prediction {
            schema_version: PREDICTION_SCHEMA_VERSION,
            metric: PredictionMetric::Feasibility,
            unit: "boolean".to_string(),
            estimate: Some(if feasible { 1.0 } else { 0.0 }),
            lower: None,
            upper: None,
            confidence_bps: if accounting.kv_is_estimate {
                7_500
            } else {
                9_000
            },
            confidence: PredictionConfidence::Medium,
            basis: PredictionBasis::Analytical,
            evidence_count: 0,
            similarity_bps: 0,
            extrapolation: ExtrapolationClass::None,
            assumptions: vec![
                "weights + estimated KV + 512 MiB runtime headroom".to_string(),
                "fragmentation, backend buffers and concurrent processes are not modelled"
                    .to_string(),
            ],
            uncertainty_sources: uncertainties,
            abstained: false,
            abstention: None,
            reasons,
        }
    }

    fn analytical_resource(
        &self,
        records: &[&PerformanceRecord],
        target: &PerformanceIdentity,
        metric: PredictionMetric,
    ) -> Prediction {
        let empirical = self.collect_observations(records, target, metric);
        let analytical = self.resource_accounting(target);
        let Some(accounting) = analytical else {
            if empirical.is_empty() {
                return Prediction::abstained(
                    metric,
                    AbstentionReason::UnknownModelCharacteristics,
                    "model metadata is unavailable; resource use cannot be estimated",
                );
            }
            return Prediction::abstained(
                metric,
                AbstentionReason::InsufficientEvidence,
                "no compatible observation and no model metadata",
            );
        };
        let (estimate, low_confidence) = match metric {
            PredictionMetric::PeakRamBytes => (accounting.ram_bytes as f64, 8_500),
            PredictionMetric::PeakVramBytes => (accounting.vram_bytes as f64, 8_500),
            PredictionMetric::MemoryHeadroomBytes => {
                let free = self
                    .hardware
                    .and_then(|hardware| hardware.available_ram_bytes.or(hardware.total_ram_bytes))
                    .unwrap_or(accounting.ram_bytes);
                (free.saturating_sub(accounting.ram_bytes) as f64, 7_000)
            }
            _ => unreachable!("analytical_resource only handles resource metrics"),
        };
        let mut estimate = estimate;
        let mut basis = PredictionBasis::Analytical;
        let mut evidence_count = 0u32;
        let mut uncertainty_sources = vec![
            "weights + estimated KV + fixed runtime headroom".to_string(),
            "fragmentation and concurrent processes are not modelled".to_string(),
        ];
        if !empirical.is_empty() {
            let (empirical_estimate, _, _) = weighted_quantiles(&empirical, 0.1, 0.9);
            // Blend towards observations only when they are close. Resource
            // observations include allocator overhead, so a 50/50 blend is
            // honest rather than pretending the analytical model is exact.
            estimate = estimate * 0.5 + empirical_estimate * 0.5;
            basis = PredictionBasis::Mixed;
            evidence_count = empirical.len() as u32;
            uncertainty_sources
                .push("empirical resource observations exist and are blended".to_string());
        }
        let margin = if accounting.kv_is_estimate {
            0.20
        } else {
            0.12
        };
        Prediction {
            schema_version: PREDICTION_SCHEMA_VERSION,
            metric,
            unit: metric.unit().to_string(),
            estimate: Some(estimate),
            lower: Some((estimate * (1.0 - margin)).max(0.0)),
            upper: Some(estimate * (1.0 + margin)),
            confidence_bps: if evidence_count == 0 {
                low_confidence
            } else {
                low_confidence.saturating_add(500)
            },
            confidence: PredictionConfidence::Medium,
            basis,
            evidence_count,
            similarity_bps: empirical
                .iter()
                .map(|observation| observation.assessment.similarity_bps)
                .max()
                .unwrap_or(0),
            extrapolation: ExtrapolationClass::None,
            assumptions: vec!["estimated from model metadata and resolved context".to_string()],
            uncertainty_sources,
            abstained: false,
            abstention: None,
            reasons: Vec::new(),
        }
    }

    fn resource_accounting(&self, target: &PerformanceIdentity) -> Option<ResourceAccounting> {
        let model = self.model?;
        let weights = model
            .tensor_payload_bytes
            .unwrap_or(model.file_bytes)
            .max(1);
        let context = u64::from(target.workload.context_tokens.max(1));
        let layers = model.layer_count.unwrap_or(0).max(1);
        let kv_heads = model.head_count_kv.or(model.head_count).unwrap_or(0).max(1);
        let head_dim = match (model.embedding_length, model.head_count) {
            (Some(embedding), Some(heads)) if heads > 0 => embedding / heads,
            _ => 128,
        };
        // K and V, two bytes per element (f16) at the resolved context. This
        // ignores attention-window/sliding-window savings and is an upper
        // bound for models that use them.
        let kv_per_layer_token = kv_heads
            .saturating_mul(head_dim)
            .saturating_mul(2)
            .saturating_mul(2);
        let kv_bytes = layers
            .saturating_mul(kv_per_layer_token)
            .saturating_mul(context);
        let overhead = 512 * 1024 * 1024u64;
        let gpu_layers = u64::from(target.workload.gpu_layers);
        let gpu_fraction = if model.layer_count.unwrap_or(0) == 0 {
            0.0
        } else {
            (gpu_layers as f64 / model.layer_count.unwrap_or(1) as f64).clamp(0.0, 1.0)
        };
        let gpu_weights = (weights as f64 * gpu_fraction) as u64;
        let ram_bytes = weights
            .saturating_sub(gpu_weights)
            .saturating_add(kv_bytes)
            .saturating_add(overhead);
        let vram_bytes = if gpu_layers > 0 {
            gpu_weights
                .saturating_add(kv_bytes)
                .saturating_add(overhead)
        } else {
            0
        };
        Some(ResourceAccounting {
            ram_bytes,
            vram_bytes,
            kv_bytes,
            kv_is_estimate: model.head_count_kv.is_none() || model.head_count.is_none(),
        })
    }

    /// Validate predictions with leave-one-out evaluation. Each observation is
    /// predicted from the remaining store; no point is scored on the evidence
    /// that produced it.
    pub fn validate(&self, metric: PredictionMetric) -> ValidationReport {
        let records: Vec<&PerformanceRecord> = self.store.records.iter().collect();
        let values: Vec<f64> = records
            .iter()
            .filter_map(|record| metric_value(record, metric))
            .collect();
        let global_median = {
            let mut sorted = values.clone();
            sorted.sort_by(|left, right| left.total_cmp(right));
            percentile_sorted(&sorted, 0.5)
        };
        let mut points = Vec::new();
        let mut abstained = 0u32;
        let mut extrapolation_failures = 0u32;
        for (index, record) in records.iter().enumerate() {
            let Some(actual) = metric_value(record, metric) else {
                continue;
            };
            let held_out: Vec<&PerformanceRecord> = records
                .iter()
                .enumerate()
                .filter(|(other_index, _)| *other_index != index)
                .map(|(_, other)| *other)
                .collect();
            let prediction = self.predict_from(&held_out, &record.identity, metric);
            if prediction.abstained {
                abstained += 1;
                continue;
            }
            let Some(predicted) = prediction.estimate else {
                abstained += 1;
                continue;
            };
            let covered = match (prediction.lower, prediction.upper) {
                (Some(lower), Some(upper)) => actual >= lower && actual <= upper,
                _ => false,
            };
            if matches!(
                prediction.extrapolation,
                ExtrapolationClass::Context | ExtrapolationClass::High
            ) && !covered
            {
                extrapolation_failures += 1;
            }
            points.push(ValidationPoint {
                group: format!(
                    "{}|{}",
                    record.identity.backend,
                    record.identity.architecture.as_deref().unwrap_or("unknown")
                ),
                actual,
                predicted,
                lower: prediction.lower.unwrap_or(predicted),
                upper: prediction.upper.unwrap_or(predicted),
                covered,
                confidence_bps: prediction.confidence_bps,
                extrapolation: prediction.extrapolation,
            });
        }
        let mut report = ValidationReport::from_points(metric, &points);
        report.abstained = abstained;
        report.extrapolation_failures = extrapolation_failures;
        report.baseline_mae = if global_median.is_finite() {
            let errors: Vec<f64> = points
                .iter()
                .map(|point| (point.actual - global_median).abs())
                .collect();
            mean(&errors)
        } else {
            0.0
        };
        report.baseline_mape_bps = if global_median > 0.0 {
            let errors: Vec<f64> = points
                .iter()
                .map(|point| {
                    ((point.actual - global_median).abs() / point.actual.max(1e-9)) * 10_000.0
                })
                .collect();
            mean(&errors)
        } else {
            0.0
        };
        report.better_than_baseline = report.mae < report.baseline_mae;
        if report.evaluated < 3 {
            report
                .notes
                .push("fewer than three held-out points: accuracy is indicative only".to_string());
        }
        report
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidationPoint {
    pub group: String,
    pub actual: f64,
    pub predicted: f64,
    pub lower: f64,
    pub upper: f64,
    pub covered: bool,
    pub confidence_bps: u16,
    pub extrapolation: ExtrapolationClass,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupAccuracy {
    pub count: u32,
    pub mae: f64,
    pub mape_bps: f64,
    pub bias_bps: f64,
    pub coverage_bps: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidationReport {
    pub schema_version: u32,
    pub metric: PredictionMetric,
    pub unit: String,
    pub observations: u32,
    pub evaluated: u32,
    pub abstained: u32,
    pub mae: f64,
    pub rmse: f64,
    pub mape_bps: f64,
    pub bias_bps: f64,
    pub coverage_bps: u32,
    pub mean_interval_width_bps: u32,
    pub baseline_mae: f64,
    pub baseline_mape_bps: f64,
    pub better_than_baseline: bool,
    pub extrapolation_failures: u32,
    pub by_group: BTreeMap<String, GroupAccuracy>,
    pub notes: Vec<String>,
}

impl ValidationReport {
    fn from_points(metric: PredictionMetric, points: &[ValidationPoint]) -> Self {
        let observations = points.len() as u32;
        let errors: Vec<f64> = points
            .iter()
            .map(|point| (point.predicted - point.actual).abs())
            .collect();
        let mae = mean(&errors);
        let rmse = {
            let squares: Vec<f64> = points
                .iter()
                .map(|point| (point.predicted - point.actual).powi(2))
                .collect();
            mean(&squares).sqrt()
        };
        let percentage: Vec<f64> = points
            .iter()
            .map(|point| {
                ((point.predicted - point.actual).abs() / point.actual.max(1e-9)) * 10_000.0
            })
            .collect();
        let bias: Vec<f64> = points
            .iter()
            .map(|point| ((point.predicted - point.actual) / point.actual.max(1e-9)) * 10_000.0)
            .collect();
        let coverage = if points.is_empty() {
            0
        } else {
            ((points.iter().filter(|point| point.covered).count() as f64 / points.len() as f64)
                * 10_000.0) as u32
        };
        let widths: Vec<f64> = points
            .iter()
            .filter(|point| point.predicted > 0.0)
            .map(|point| ((point.upper - point.lower) / point.predicted) * 10_000.0)
            .collect();
        let mut groups: BTreeMap<String, Vec<&ValidationPoint>> = BTreeMap::new();
        for point in points {
            groups.entry(point.group.clone()).or_default().push(point);
        }
        let by_group = groups
            .into_iter()
            .map(|(group, points)| {
                let errors: Vec<f64> = points
                    .iter()
                    .map(|point| (point.predicted - point.actual).abs())
                    .collect();
                let percentage: Vec<f64> = points
                    .iter()
                    .map(|point| {
                        ((point.predicted - point.actual).abs() / point.actual.max(1e-9)) * 10_000.0
                    })
                    .collect();
                let bias: Vec<f64> = points
                    .iter()
                    .map(|point| {
                        ((point.predicted - point.actual) / point.actual.max(1e-9)) * 10_000.0
                    })
                    .collect();
                let coverage = ((points.iter().filter(|point| point.covered).count() as f64
                    / points.len() as f64)
                    * 10_000.0) as u32;
                (
                    group,
                    GroupAccuracy {
                        count: points.len() as u32,
                        mae: mean(&errors),
                        mape_bps: mean(&percentage),
                        bias_bps: mean(&bias),
                        coverage_bps: coverage,
                    },
                )
            })
            .collect();
        Self {
            schema_version: PREDICTION_SCHEMA_VERSION,
            metric,
            unit: metric.unit().to_string(),
            observations,
            evaluated: observations,
            abstained: 0,
            mae,
            rmse,
            mape_bps: mean(&percentage),
            bias_bps: mean(&bias),
            coverage_bps: coverage,
            mean_interval_width_bps: mean(&widths).round() as u32,
            baseline_mae: 0.0,
            baseline_mape_bps: 0.0,
            better_than_baseline: false,
            extrapolation_failures: 0,
            by_group,
            notes: Vec::new(),
        }
    }
}

struct ResourceAccounting {
    ram_bytes: u64,
    vram_bytes: u64,
    #[allow(dead_code)]
    kv_bytes: u64,
    kv_is_estimate: bool,
}

fn metric_value(record: &PerformanceRecord, metric: PredictionMetric) -> Option<f64> {
    match metric {
        PredictionMetric::GenerationTokensPerSecond => Some(record.generation_tokens_per_second),
        PredictionMetric::DecodeTokensPerSecond => record.decode_tokens_per_second,
        PredictionMetric::PrefillTokensPerSecond => record.prompt_tokens_per_second,
        PredictionMetric::TimeToFirstTokenNs => record.time_to_first_token_ns.map(|v| v as f64),
        PredictionMetric::GenerationLatencyNs => {
            let tokens = record
                .conditions
                .generated_tokens
                .max(record.emitted_tokens);
            if tokens == 0 || record.generation_tokens_per_second <= 0.0 {
                None
            } else {
                Some((tokens as f64 / record.generation_tokens_per_second) * 1e9)
            }
        }
        PredictionMetric::PeakRamBytes => record
            .conditions
            .peak_ram_bytes
            .or(record.pss_bytes)
            .map(|v| v as f64),
        PredictionMetric::PeakVramBytes => record
            .conditions
            .peak_vram_bytes
            .or(record.staged_vram_bytes)
            .map(|v| v as f64),
        PredictionMetric::MemoryHeadroomBytes | PredictionMetric::Feasibility => None,
    }
    .filter(|value| value.is_finite() && *value >= 0.0)
}

fn weighted_quantiles(observations: &[Observation<'_>], p10: f64, p90: f64) -> (f64, f64, f64) {
    let total: f64 = observations
        .iter()
        .map(|observation| observation.weight)
        .sum();
    if total <= 0.0 {
        let value = observations.first().map(|o| o.value).unwrap_or(0.0);
        return (value, value, value);
    }
    let quantile = |fraction: f64| -> f64 {
        let target = total * fraction;
        let mut cumulative = 0.0;
        for observation in observations {
            cumulative += observation.weight;
            if cumulative >= target {
                return observation.value;
            }
        }
        observations
            .last()
            .map(|observation| observation.value)
            .unwrap_or(0.0)
    };
    (quantile(0.5), quantile(p10), quantile(p90))
}

fn relative_spread(observations: &[Observation<'_>]) -> u32 {
    if observations.len() < 2 {
        return 0;
    }
    let min = observations
        .iter()
        .map(|observation| observation.value)
        .fold(f64::INFINITY, f64::min);
    let max = observations
        .iter()
        .map(|observation| observation.value)
        .fold(f64::NEG_INFINITY, f64::max);
    let median = observations[observations.len() / 2].value;
    if median <= 0.0 {
        return 0;
    }
    (((max - min) / median) * 10_000.0)
        .round()
        .clamp(0.0, 100_000.0) as u32
}

fn confidence_for(
    observations: &[Observation<'_>],
    best: &Observation<'_>,
    variability_bps: u32,
    extrapolation: ExtrapolationClass,
    single_cap: u16,
) -> u16 {
    let ceiling = best.assessment.tier.confidence_ceiling_bps();
    let sample_bonus = match observations.len() {
        1 => 0,
        2 => 400,
        3..=4 => 900,
        _ => 1_400,
    };
    let variance_penalty = (variability_bps / 3).min(2_000) as u16;
    let extrapolation_penalty = match extrapolation {
        ExtrapolationClass::None => 0,
        ExtrapolationClass::Workload => 400,
        ExtrapolationClass::Context => 1_200,
        ExtrapolationClass::Architecture => 2_500,
        ExtrapolationClass::High => 3_500,
    };
    let stale_penalty = if best.assessment.stale { 2_000 } else { 0 };
    let count_cap = match observations.len() {
        1 => single_cap,
        2 => 6_800,
        3..=4 => 7_800,
        _ => 9_500,
    };
    let mut confidence = ceiling
        .saturating_add(sample_bonus)
        .saturating_sub(variance_penalty)
        .saturating_sub(extrapolation_penalty)
        .saturating_sub(stale_penalty)
        .min(count_cap);
    if best.assessment.stale {
        confidence = confidence.min(4_000);
    }
    confidence
}

fn widen_interval(
    estimate: f64,
    p10: f64,
    p90: f64,
    tier: IdentityTier,
    count: usize,
    extrapolation: ExtrapolationClass,
) -> (f64, f64) {
    let tier_margin = match tier {
        IdentityTier::Exact => 0.05,
        IdentityTier::SameConfiguration => 0.08,
        IdentityTier::SameModelHardware => 0.12,
        IdentityTier::SameArchitectureHardware => 0.20,
        _ => 0.30,
    };
    let extrapolation_margin = match extrapolation {
        ExtrapolationClass::None => 0.0,
        ExtrapolationClass::Workload => 0.05,
        ExtrapolationClass::Context => 0.15,
        ExtrapolationClass::Architecture => 0.30,
        ExtrapolationClass::High => 0.50,
    };
    let sample_margin = if count < 3 { 0.10 } else { 0.0 };
    let margin = tier_margin + extrapolation_margin + sample_margin;
    let lower = p10.min(estimate * (1.0 - margin)).max(0.0);
    let upper = p90.max(estimate * (1.0 + margin));
    (lower, upper)
}

fn context_span(observations: &[Observation<'_>]) -> usize {
    let mut contexts: Vec<u32> = observations
        .iter()
        .map(|observation| observation.record.identity.workload.context_tokens)
        .collect();
    contexts.sort_unstable();
    contexts.dedup();
    contexts.len()
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

pub fn current_unix_ms() -> Option<u64> {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|duration| duration.as_millis() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiling::{
        MeasurementConditions, MeasurementProvenance, WorkloadProfile, PROFILING_SCHEMA_VERSION,
    };

    fn workload(context: u32, batch: u32) -> WorkloadProfile {
        WorkloadProfile {
            context_tokens: context,
            batch_tokens: batch,
            ubatch_tokens: batch,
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
        }
    }

    fn identity(context: u32, batch: u32, model: &str) -> PerformanceIdentity {
        PerformanceIdentity {
            model_fingerprint: Some(model.to_string()),
            architecture: Some("qwen2".to_string()),
            quantization: Some("Q4_0".to_string()),
            hardware_fingerprint: "hw".to_string(),
            backend: "cpu".to_string(),
            device_id: "cpu".to_string(),
            workload: workload(context, batch),
            context_key: String::new(),
            multi_device_ids: Vec::new(),
            runtime_schema: PROFILING_SCHEMA_VERSION,
        }
    }

    fn record(context: u32, batch: u32, tps: f64, runs: u32) -> PerformanceRecord {
        PerformanceRecord {
            identity: identity(context, batch, "m"),
            captured_at_unix_ms: Some(1_000),
            generation_tokens_per_second: tps,
            decode_tokens_per_second: Some(tps * 1.2),
            prompt_tokens_per_second: Some(80.0),
            time_to_first_token_ns: Some(900_000),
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
                measured_runs: runs,
                generated_tokens: 8,
                peak_ram_bytes: Some(2_000),
                ..MeasurementConditions::default()
            },
            quality: None,
        }
    }

    fn predictor(records: Vec<PerformanceRecord>) -> PerformanceProfileStore {
        let mut store = PerformanceProfileStore::default();
        for record in records {
            store.insert(record);
        }
        store
    }

    #[test]
    fn empirical_prediction_interpolates_and_reports_interval() {
        let store = predictor(vec![
            record(256, 64, 10.0, 3),
            record(256, 65, 12.0, 3),
            record(512, 64, 8.0, 3),
        ]);
        let mut predictor = Predictor::new(&store);
        predictor.now_unix_ms = Some(1_100);
        let prediction = predictor.predict(
            &identity(256, 64, "m"),
            PredictionMetric::GenerationTokensPerSecond,
        );
        assert!(!prediction.abstained);
        assert_eq!(prediction.evidence_count, 3);
        let estimate = prediction.estimate.unwrap();
        assert!(estimate >= 8.0 && estimate <= 12.0);
        assert!(prediction.lower.unwrap() <= estimate);
        assert!(prediction.upper.unwrap() >= estimate);
        assert!(prediction.confidence_bps > 0);
    }

    #[test]
    fn unknown_model_abstains() {
        let store = predictor(vec![record(256, 64, 10.0, 3)]);
        let predict = Predictor::new(&store);
        let mut target = identity(256, 64, "other");
        target.model_fingerprint = None;
        let prediction = predict.predict(&target, PredictionMetric::GenerationTokensPerSecond);
        assert!(prediction.abstained);
        assert_eq!(
            prediction.abstention,
            Some(AbstentionReason::UnknownModelCharacteristics)
        );
    }

    #[test]
    fn cross_architecture_estimate_has_low_confidence() {
        let store = predictor(vec![record(256, 64, 10.0, 3)]);
        let predict = Predictor::new(&store);
        let prediction = predict.predict(
            &identity(256, 64, "another-model"),
            PredictionMetric::GenerationTokensPerSecond,
        );
        assert!(!prediction.abstained);
        assert!(prediction.confidence_bps <= 5_000);
        assert_eq!(prediction.basis, PredictionBasis::Empirical);
    }

    #[test]
    fn high_context_extrapolation_abstains_for_throughput() {
        let store = predictor(vec![record(256, 64, 10.0, 3)]);
        let predict = Predictor::new(&store);
        let prediction = predict.predict(
            &identity(65_536, 64, "m"),
            PredictionMetric::GenerationTokensPerSecond,
        );
        assert!(prediction.abstained);
        assert_eq!(
            prediction.abstention,
            Some(AbstentionReason::ExcessiveExtrapolation)
        );
    }

    #[test]
    fn stale_observation_reduces_confidence() {
        let store = predictor(vec![record(256, 64, 10.0, 3)]);
        let mut fresh = Predictor::new(&store);
        fresh.now_unix_ms = Some(1_100);
        let mut stale = Predictor::new(&store);
        stale.now_unix_ms = Some(1_000 + DEFAULT_MAX_AGE_MS + 1);
        let target = identity(256, 64, "m");
        let fresh_prediction = fresh.predict(&target, PredictionMetric::GenerationTokensPerSecond);
        let stale_prediction = stale.predict(&target, PredictionMetric::GenerationTokensPerSecond);
        assert!(!fresh_prediction.abstained);
        assert!(fresh_prediction.confidence_bps > stale_prediction.confidence_bps);
    }

    #[test]
    fn leave_one_out_validation_uses_held_out_points() {
        let store = predictor(vec![
            record(256, 64, 10.0, 3),
            record(256, 65, 12.0, 3),
            record(256, 66, 11.0, 3),
            record(512, 64, 8.0, 3),
        ]);
        let mut predictor = Predictor::new(&store);
        predictor.now_unix_ms = Some(1_100);
        let report = predictor.validate(PredictionMetric::GenerationTokensPerSecond);
        assert_eq!(report.observations, 4);
        assert!(report.evaluated >= 3);
        assert!(report.mae > 0.0);
        assert!(report.coverage_bps <= 10_000);
        assert!(report.baseline_mae >= 0.0);
    }
}
