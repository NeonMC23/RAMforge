//! R5 adaptive execution: configuration, preflight, lifecycle, reconciliation,
//! observation and learning.

pub mod config;
pub mod lifecycle;
pub mod observe;
pub mod preflight;
pub mod reconcile;
pub mod registry;

pub use config::{
    ConfigField, ConfigFieldPhase, ExecutableConfiguration, FieldCapability, FieldStatus,
    EXECUTION_CONFIG_SCHEMA_VERSION,
};
pub use lifecycle::{
    ApplicationPolicy, ApplicationState, Authorization, CompiledExecutionPlan, ExecutionSession,
    StateTransition, EXECUTION_PLAN_SCHEMA_VERSION,
};
pub use observe::{
    compare_predictions, promotion_decision, ComparisonStatus, ExecutionObservation,
    MetricComparison, PredictionOutcome, PromotionDecision, PromotionResult,
    OBSERVATION_SCHEMA_VERSION,
};
pub use preflight::{
    preflight, CheckStatus, PreflightCheck, PreflightPolicy, PreflightResult,
    PREFLIGHT_SCHEMA_VERSION,
};
pub use reconcile::{
    reconcile, FieldReconciliation, ReconcileStatus, ReconciliationReport, RECONCILE_SCHEMA_VERSION,
};
pub use registry::{
    ExecutionRegistry, EXECUTION_REGISTRY_SCHEMA_VERSION, MAX_EXECUTION_PLANS,
    MAX_EXECUTION_SESSIONS,
};
