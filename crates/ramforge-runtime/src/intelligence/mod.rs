//! Persistent, uncertainty-aware performance intelligence.
//!
//! This layer sits above the existing profiling store and adaptive planner.
//! It adds explicit compatibility classification, empirical envelopes,
//! analytical + empirical prediction with abstention, free-output quality
//! gates, bounded active calibration and objective-aware planning.
//!
//! Predictions are never measurements. A low-evidence prediction abstains or
//! reports low confidence; it never invents decimal precision.

pub mod active_calibration;
pub mod envelope;
pub mod identity;
pub mod planner;
pub mod predict;
pub mod quality;

pub use active_calibration::{
    propose_experiments, CalibrationBudget, CalibrationSelection, ExperimentProposal,
    ACTIVE_CALIBRATION_SCHEMA_VERSION,
};
pub use envelope::{
    build_envelopes, context_bucket, Distribution, EnvelopeIndex, EnvelopeMetric, MetricEnvelope,
    PerformanceEnvelope, ResourceEnvelope, ENVELOPE_SCHEMA_VERSION,
};
pub use identity::{
    assess_compatibility, assess_compatibility_at, assess_compatibility_with_hardware,
    assess_hardware_compatibility, hardware_tier, CompatibilityAssessment, IdentityTier,
    DEFAULT_MAX_AGE_MS, IDENTITY_SCHEMA_VERSION,
};
pub use planner::{
    plan_execution, CalibrationAdvice, CandidateEvaluation, IntelligencePlan, PlanCandidateRequest,
    PlanConstraints, PlanObjective, QualityRequirement, PLAN_SCHEMA_VERSION,
};
pub use predict::{
    current_unix_ms, AbstentionReason, ExtrapolationClass, Prediction, PredictionBasis,
    PredictionConfidence, PredictionMetric, PredictionPolicy, Predictor, ValidationPoint,
    ValidationReport, PREDICTION_SCHEMA_VERSION,
};
pub use quality::{
    evaluate_quality, evaluate_quality_groups, samples_from_report, OutputComparison, OutputSample,
    QualityGateConfig, QualityReport, QualityStatus, QUALITY_SCHEMA_VERSION,
};
